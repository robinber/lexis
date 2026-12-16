//! Replay captured GPU reference outputs through the public Rust API.
#![cfg(feature = "native-gpu")]
#![forbid(unsafe_code)]

use lexis_engine::{AsrEngine, AsrRequest, Cohere, Control, EngineError, Mode};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    env,
    error::Error,
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
};

#[derive(Deserialize)]
struct Output {
    samples: usize,
    gguf_text_sha256: String,
    gguf_eos: bool,
    pytorch_text_sha256: String,
}

#[derive(Deserialize)]
struct Clip {
    context: String,
    whole: Output,
    steps: Vec<Output>,
}

#[derive(Deserialize)]
struct Prefix {
    mode: String,
    context: String,
    expect_too_long: bool,
    expect_special_rejected: bool,
    pytorch_len: usize,
    #[serde(default)]
    pytorch_head: Vec<u32>,
}

#[derive(Deserialize)]
struct Replay {
    clips: Vec<Clip>,
    prefixes: Vec<Prefix>,
}

fn digest(text: &str) -> String {
    format!("{:x}", Sha256::digest(text.as_bytes()))
}

fn read_pcm(dir: &Path, index: usize, samples: usize) -> Result<Vec<f32>, Box<dyn Error>> {
    let bytes = fs::read(dir.join(format!("{index}.pcm")))?;
    assert_eq!(bytes.len(), samples * 2);
    Ok(bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| f32::from(i16::from_le_bytes(*pair)) / 32768.0)
        .collect())
}

fn request<'a>(pcm: &'a [f32], context: &'a str) -> AsrRequest<'a> {
    AsrRequest {
        pcm,
        context,
        language: "fr",
        mode: Mode::Clean,
        draft: &[],
        max_tokens: 96,
    }
}

#[test]
#[ignore = "requires the pinned GGUFs, CUDA and the private reference corpus"]
fn cohere_replay() -> Result<(), Box<dyn Error>> {
    let root = PathBuf::from(env::var("LEXIS_MODEL_DIR")?);
    let dir = PathBuf::from(env::var("LEXIS_REPLAY")?);
    let replay: Replay = serde_json::from_slice(&fs::read(dir.join("cohere.json"))?)?;
    assert_eq!(replay.clips.len(), 40);
    assert_eq!(replay.prefixes.len(), 13);
    let model = root.join("cohere-decoder-bf16.gguf");
    let mmproj = root.join("cohere-mmproj-bf16.gguf");
    let adapter = root.join("prior-adapter.gguf");
    let mut engine = Cohere::load(&model, &mmproj, Some(&adapter))?;
    let control = Control::default();
    let mut whole_matches = 0;
    let mut pytorch_matches = 0;
    let mut verified = 0;
    let mut crops = 0;
    let mut streamed = 0;
    let mut matches = 0;
    let mut finals = 0;
    for (index, clip) in replay.clips.iter().enumerate() {
        let pcm = read_pcm(&dir, index, clip.whole.samples)?;
        let req = request(&pcm, &clip.context);
        let full = engine.transcribe(req, control)?;
        assert!(!full.cache_hit);
        assert_eq!(full.eos, clip.whole.gguf_eos);
        whole_matches += usize::from(digest(&full.text) == clip.whole.gguf_text_sha256);
        pytorch_matches += usize::from(digest(&full.text) == clip.whole.pytorch_text_sha256);
        if clip.steps.is_empty() {
            continue;
        }
        let mut session = engine.session()?;
        let mut draft = Vec::new();
        for step in &clip.steps {
            let partial = pcm.get(..step.samples).ok_or("bad step boundary")?;
            let got = session.transcribe(
                AsrRequest {
                    pcm: partial,
                    draft: &draft,
                    ..req
                },
                control,
            )?;
            assert!(!got.cache_hit);
            verified += got.verified;
            crops += usize::from(got.cropped > 0);
            matches +=
                usize::from(digest(&got.text) == step.gguf_text_sha256 && got.eos == step.gguf_eos);
            streamed += 1;
            if step.samples == pcm.len() {
                finals += 1;
                assert!(
                    digest(&got.text) == step.pytorch_text_sha256 && got.eos,
                    "final step {index}"
                );
            }
            draft = if got.eos && !got.text.contains(char::REPLACEMENT_CHARACTER) {
                got.tokens
            } else {
                Vec::new()
            };
        }
        let cached = session.transcribe(req, control)?;
        assert!(cached.cache_hit);
        assert!(cached.tokens == full.tokens);
        session.close()?;
    }
    eprintln!(
        "GGUF whole {whole_matches}/40, PyTorch whole {pytorch_matches}/40, GGUF steps {matches}/{streamed}, finals {finals}, verified {verified}, crops {crops}"
    );
    assert_eq!((whole_matches, matches, streamed, finals), (40, 58, 58, 10));
    assert_eq!((verified, crops), (367, 35));

    let first = replay.clips.first().ok_or("missing first clip")?;
    let pcm = read_pcm(&dir, 0, first.whole.samples)?;
    let req = request(&pcm, &first.context);
    for case in replay.prefixes {
        let mode = match case.mode.as_str() {
            "clean" => Mode::Clean,
            "verbatim" => Mode::Verbatim,
            _ => return Err("unknown mode".into()),
        };
        let checked = engine.validate_context(&case.context, mode, "fr", 96);
        let result = engine.transcribe(
            AsrRequest {
                context: &case.context,
                mode,
                ..req
            },
            control,
        );
        assert_eq!(checked.is_ok(), result.is_ok());
        if case.expect_too_long {
            assert_eq!(result.err(), Some(EngineError::ContextTooLong));
        } else if case.expect_special_rejected {
            assert!(matches!(result, Err(EngineError::InvalidInput(_))));
        } else {
            let output = result?;
            assert_eq!(output.prefix.len(), case.pytorch_len);
            assert!(output.prefix.starts_with(&case.pytorch_head));
        }
    }
    // A changed vocabulary must invalidate the prompt but reuse equal audio.
    let mut cached = engine.session()?;
    let original = cached.transcribe(req, control)?;
    // Only the last prefix token and draft inputs request logits. Check that
    // packed rows line up with predictions even when the prefix is long.
    assert!(original.eos && original.tokens.len() > 2);
    let mut draft = original.tokens.clone();
    draft.resize(req.max_tokens, 0);
    for mismatch in [None, Some(0), Some(1)] {
        let mut proposed = draft.clone();
        if let Some(i) = mismatch {
            proposed[i] = u32::from(proposed[i] == 0);
        }
        let checked = cached.transcribe(
            AsrRequest {
                draft: &proposed,
                ..req
            },
            control,
        )?;
        assert!(checked.cache_hit && checked.eos);
        assert!(checked.tokens == original.tokens && checked.text == original.text);
        assert_eq!(checked.verified, mismatch.unwrap_or(original.tokens.len()));
        assert_eq!(
            checked.cropped,
            mismatch.map_or(0, |i| req.max_tokens - i - 1)
        );
    }
    let changed = cached.transcribe(AsrRequest { context: "", ..req }, control)?;
    assert!(!original.cache_hit && changed.cache_hit && changed.prefix != original.prefix);
    cached.close()?;
    let fresh = engine.transcribe(AsrRequest { context: "", ..req }, control)?;
    assert!(!fresh.cache_hit && fresh.tokens == changed.tokens);
    let initial = engine.transcribe(req, control)?;
    let calls = AtomicUsize::new(0);
    let cancel = || calls.fetch_add(1, Ordering::Relaxed) >= 5;
    let mut session = engine.session()?;
    assert_eq!(
        session
            .transcribe(
                req,
                Control {
                    cancelled: Some(&cancel),
                    ..control
                }
            )
            .err(),
        Some(EngineError::Cancelled)
    );
    assert_eq!(
        session.transcribe(req, control).err(),
        Some(EngineError::SessionClosed)
    );
    session.close()?;
    engine.set_adapter_scale(0.0)?;
    let baseline = engine.transcribe(req, control)?;
    engine.set_adapter_scale(1.0)?;
    assert_eq!(engine.transcribe(req, control)?, initial);
    drop(engine);
    let mut base = Cohere::load(&model, &mmproj, None)?;
    assert_eq!(base.transcribe(req, control)?, baseline);
    Ok(())
}
