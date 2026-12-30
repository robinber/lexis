//! Single-session Lexis dictation client. Only the validated transcript goes to
//! stdout by default. JSON mode emits events with English status codes and local timings.

mod mic;
mod preview;
mod session;
mod terminal;

use std::fs::File;
use std::io::{self, BufReader, Read, Seek, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::{Context, Result, ensure};
use clap::{ArgGroup, Parser};
use lexis_protocol::{
    DEFAULT_PORT, DICTATION_PATH, MAX_AUDIO_MINUTES, MAX_AUDIO_SAMPLES, MAX_DICTIONARY_TERMS,
    MAX_REPLACEMENTS, MAX_TERM_BYTES, MAX_TEXT_MESSAGE_BYTES, MIN_PREVIEW_MS, SAMPLE_RATE,
    TranscriptionMode, WritingProfile, is_valid_term,
};
use preview::PreviewDisplay;
use serde_json::{Value, json};

const MAX_SAMPLES: u32 = MAX_AUDIO_SAMPLES as u32;
/// Bound of the `open` request and of the dictionary file that feeds it.
const MAX_OPEN: usize = MAX_TEXT_MESSAGE_BYTES;
const MAX_OPEN_KIB: usize = MAX_OPEN / 1024;
fn local_url() -> String {
    format!("ws://127.0.0.1:{DEFAULT_PORT}{DICTATION_PATH}")
}

#[derive(Parser)]
#[command(version, about = "Dictate on macOS or replay a WAV file in real time")]
#[command(group(ArgGroup::new("source").required(true).args(["wav", "mic"])))]
struct Args {
    /// Replay up to 30 minutes of mono 16 kHz PCM16 audio.
    #[arg(long)]
    wav: Option<PathBuf>,
    /// Capture the Mac microphone with FFmpeg. Press Ctrl+C to finish.
    #[arg(long)]
    mic: bool,
    /// AVFoundation microphone index. Defaults to the system microphone.
    #[arg(long, requires = "mic")]
    device: Option<u16>,
    /// Lexis server URL. Use an SSH tunnel for a remote server.
    #[arg(long, default_value_t = local_url())]
    url: String,
    #[arg(long, default_value_t = WritingProfile::default().to_string(), value_parser = WritingProfile::NAMES)]
    profile: String,
    #[arg(long, default_value_t = TranscriptionMode::default().to_string(), value_parser = TranscriptionMode::NAMES)]
    mode: String,
    /// Ask the server to proofread the final transcript.
    #[arg(long)]
    correction: bool,
    /// Request previews every 20 to 65535 ms. The server chooses the cadence otherwise.
    #[arg(long, value_parser = clap::value_parser!(u16).range(i64::from(MIN_PREVIEW_MS)..))]
    preview_ms: Option<u16>,
    /// Render terminal previews immediately or defer one unconfirmed trailing word.
    #[arg(long, value_enum, default_value_t = PreviewDisplay::Replace)]
    preview_display: PreviewDisplay,
    /// Read a UTF-8 dictionary with one term per line.
    #[arg(long)]
    dictionary: Option<PathBuf>,
    /// Add a dictionary term. Repeat for each term.
    #[arg(long, allow_hyphen_values = true)]
    term: Vec<String>,
    /// Read replacement pairs from a UTF-8 file with one HEARD=WRITTEN pair per line.
    #[arg(long)]
    replacements: Option<PathBuf>,
    /// Write WRITTEN wherever the server recognizes HEARD. Repeat for each HEARD=WRITTEN pair.
    #[arg(long, allow_hyphen_values = true)]
    replacement: Vec<String>,
    /// Write one JSON event per line.
    #[arg(long)]
    json: bool,
}

fn read_list(path: Option<&PathBuf>, kind: &str) -> Result<String> {
    let Some(path) = path else {
        return Ok(String::new());
    };
    let mut bytes = Vec::new();
    File::open(path)
        .with_context(|| format!("could not open {kind} {path:?}"))?
        .take(MAX_OPEN as u64 + 1)
        .read_to_end(&mut bytes)
        .with_context(|| format!("could not read {kind} {path:?}"))?;
    ensure!(bytes.len() <= MAX_OPEN, "{kind} exceeds {MAX_OPEN_KIB} KiB");
    String::from_utf8(bytes).with_context(|| format!("could not read UTF-8 {kind} {path:?}"))
}

fn entries<'a>(file: &'a str, flags: &'a [String]) -> impl Iterator<Item = &'a str> {
    file.trim_start_matches('\u{feff}')
        .lines()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .chain(flags.iter().map(|s| s.trim()))
}

impl Args {
    fn request(&self) -> Result<Value> {
        let file_terms = read_list(self.dictionary.as_ref(), "dictionary")?;
        let terms: Vec<String> = entries(&file_terms, &self.term)
            .map(str::to_owned)
            .collect();
        ensure!(
            terms.len() <= MAX_DICTIONARY_TERMS,
            "each dictation supports up to {MAX_DICTIONARY_TERMS} terms"
        );
        for term in &terms {
            ensure!(
                is_valid_term(term),
                "each term must contain 1 to {MAX_TERM_BYTES} bytes and no control characters"
            );
        }
        let file_pairs = read_list(self.replacements.as_ref(), "replacements")?;
        let pairs = entries(&file_pairs, &self.replacement)
            .map(|entry| {
                let (heard, written) = entry.split_once('=').unwrap_or((entry, ""));
                let (heard, written) = (heard.trim(), written.trim());
                ensure!(
                    is_valid_term(heard) && is_valid_term(written),
                    "each replacement must be HEARD=WRITTEN with 1 to {MAX_TERM_BYTES} bytes per form and no control characters"
                );
                Ok(json!({ "heard": heard, "written": written }))
            })
            .collect::<Result<Vec<_>>>()?;
        ensure!(
            pairs.len() <= MAX_REPLACEMENTS,
            "each dictation supports up to {MAX_REPLACEMENTS} replacements"
        );
        let profile: WritingProfile = self
            .profile
            .parse()
            .with_context(|| format!("invalid profile {:?}", self.profile))?;
        let mode = match self.mode.as_str() {
            "clean" => TranscriptionMode::Clean,
            "verbatim" => TranscriptionMode::Verbatim,
            other => anyhow::bail!("invalid mode {other:?}"),
        };
        let mut request = json!({
            "op": "open",
            "id": format!("cli-{}", std::process::id()),
            "profile": profile,
            "mode": mode,
            "correction": self.correction,
            "dictionary": terms,
        });
        if !pairs.is_empty() {
            request["replacements"] = json!(pairs);
        }
        if let Some(interval) = self.preview_ms {
            request["preview_ms"] = json!(interval);
        }
        ensure!(
            request.to_string().len() <= MAX_OPEN,
            "session request exceeds {MAX_OPEN_KIB} KiB"
        );
        Ok(request)
    }
}

type WavPcm = tokio::io::Take<tokio::io::BufReader<tokio::fs::File>>;
const WAV_BLOCK_BYTES: usize = 16 * lexis_protocol::FRAME_BYTES;

fn read_wav(path: &Path) -> Result<WavPcm> {
    let mut reader = BufReader::new(File::open(path)?);
    // Hound validates the format but ignores the declared RIFF size.
    let riff_len = hound::read_wave_header(&mut reader)?;
    ensure!(
        riff_len <= reader.get_ref().metadata()?.len(),
        "truncated WAV file"
    );
    reader.rewind()?;
    let mut wav = hound::WavReader::new(reader)?;
    let spec = wav.spec();
    ensure!(
        spec.channels == 1
            && spec.sample_rate as usize == SAMPLE_RATE
            && spec.bits_per_sample == 16
            && spec.sample_format == hound::SampleFormat::Int,
        "expected mono 16 kHz PCM16 audio"
    );
    ensure!(
        (1..=MAX_SAMPLES).contains(&wav.duration()),
        "WAV file is empty or longer than {MAX_AUDIO_MINUTES} minutes"
    );

    // A 16-bit signal may be stored in a wider container. Require hound to
    // decode one sample as i16 before streaming the little-endian bytes.
    wav.samples::<i16>()
        .next()
        .context("missing WAV sample")??;
    let bytes = u64::from(wav.duration()) * size_of::<i16>() as u64;
    wav.seek(0)?;
    let mut file = wav.into_inner().into_inner();
    let start = file.stream_position()?;
    ensure!(
        start.checked_add(bytes).is_some_and(|end| end <= riff_len),
        "WAV data exceeds RIFF size"
    );
    let pcm = tokio::io::BufReader::with_capacity(WAV_BLOCK_BYTES, tokio::fs::File::from_std(file));
    Ok(tokio::io::AsyncReadExt::take(pcm, bytes))
}

fn start(args: Args) -> Result<()> {
    let request = args.request()?;
    let wav = args
        .wav
        .as_deref()
        .map(|path| read_wav(path).with_context(|| format!("could not read WAV file {path:?}")))
        .transpose()?;
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    let result = runtime.block_on(session::dictate(&args, &request, wav));
    // Avoid blocking exit on a cancelled `tokio::io::stdout()` write to a stalled pipe.
    runtime.shutdown_background();
    result
}

/// Run the CLI. Invalid arguments exit with 2, runtime failures with 1.
pub fn run() -> ExitCode {
    match start(Args::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) if error.downcast_ref::<session::StdoutBrokenPipe>().is_some() => {
            ExitCode::SUCCESS
        }
        Err(error) => {
            // Best-effort diagnostic output; never panic when stderr is a closed pipe.
            let mut stderr = io::stderr().lock();
            let _ = writeln!(stderr, "Lexis — {error:#}");
            let _ = stderr.flush();
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    fn unique_temp_path(label: &str) -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        // Relaxed is sufficient because this counter only generates unique file names.
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "lexis-cli-unit-{}-{label}-{id}",
            std::process::id()
        ))
    }

    struct TempFileGuard(PathBuf);

    impl TempFileGuard {
        fn new(label: &str) -> Self {
            Self(unique_temp_path(label))
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempFileGuard {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    fn wav_header_claiming(samples: u32) -> [u8; 44] {
        let data_bytes = samples * 2;
        let riff_size = data_bytes + 36;
        let mut header = [0_u8; 44];
        header[0..4].copy_from_slice(b"RIFF");
        header[4..8].copy_from_slice(&riff_size.to_le_bytes());
        header[8..12].copy_from_slice(b"WAVE");
        header[12..16].copy_from_slice(b"fmt ");
        header[16..20].copy_from_slice(&16_u32.to_le_bytes());
        header[20..22].copy_from_slice(&1_u16.to_le_bytes()); // PCM
        header[22..24].copy_from_slice(&1_u16.to_le_bytes()); // mono
        header[24..28].copy_from_slice(&(SAMPLE_RATE as u32).to_le_bytes());
        header[28..32].copy_from_slice(&((SAMPLE_RATE * 2) as u32).to_le_bytes()); // byte rate
        header[32..34].copy_from_slice(&2_u16.to_le_bytes()); // block align
        header[34..36].copy_from_slice(&16_u16.to_le_bytes()); // 16 bits
        header[36..40].copy_from_slice(b"data");
        header[40..44].copy_from_slice(&data_bytes.to_le_bytes());
        header
    }

    #[tokio::test]
    async fn wav_replay_buffers_one_block_even_at_maximum_duration() -> Result<()> {
        let guard = TempFileGuard::new("max-duration");
        let mut file = File::create(guard.path())?;
        let header = wav_header_claiming(MAX_SAMPLES);
        file.write_all(&header)?;
        let bytes = u64::from(MAX_SAMPLES) * 2;
        file.set_len(header.len() as u64 + bytes)?;
        drop(file);
        let mut pcm = read_wav(guard.path())?;
        assert_eq!(pcm.limit(), bytes);
        assert!(pcm.get_ref().buffer().is_empty());
        let mut frame = [1; lexis_protocol::FRAME_BYTES];
        tokio::io::AsyncReadExt::read_exact(&mut pcm, &mut frame).await?;
        assert_eq!(frame, [0; lexis_protocol::FRAME_BYTES]);
        assert!(pcm.get_ref().buffer().len() <= WAV_BLOCK_BYTES - frame.len());
        assert_eq!(pcm.limit(), bytes - frame.len() as u64);
        Ok(())
    }

    #[tokio::test]
    async fn wav_replay_preserves_sample_bytes_across_blocks_and_skips_metadata() -> Result<()> {
        let guard = TempFileGuard::new("wav-chunks");
        let samples = WAV_BLOCK_BYTES / 2 + 1;
        let audio: Vec<_> = (0..samples)
            .flat_map(|i| (i as u16).to_le_bytes())
            .collect();
        let mut bytes = wav_header_claiming(samples.try_into()?).to_vec();
        bytes.splice(36..36, *b"JUNK\x04\0\0\0head");
        bytes.extend_from_slice(&audio);
        bytes.extend_from_slice(b"JUNK\x04\0\0\0tail");
        let riff_len = u32::try_from(bytes.len() - 8)?;
        bytes[4..8].copy_from_slice(&riff_len.to_le_bytes());
        fs::write(guard.path(), bytes)?;
        let mut pcm = read_wav(guard.path())?;
        let mut received = Vec::new();
        tokio::io::AsyncReadExt::read_to_end(&mut pcm, &mut received).await?;
        assert_eq!(received, audio);
        Ok(())
    }

    #[test]
    fn wav_rejects_empty_overlong_misaligned_and_inconsistent_headers() -> Result<()> {
        let guard = TempFileGuard::new("invalid-wav");
        for samples in [0, MAX_SAMPLES + 1] {
            let mut file = File::create(guard.path())?;
            file.write_all(&wav_header_claiming(samples))?;
            file.set_len(44 + u64::from(samples) * 2)?;
            drop(file);
            assert!(read_wav(guard.path()).is_err());
        }
        let mut valid = wav_header_claiming(2).to_vec();
        valid.extend_from_slice(&[0; 4]);
        let mut wide = valid.clone();
        wide[28..32].copy_from_slice(&((SAMPLE_RATE * 4) as u32).to_le_bytes());
        wide[32..34].copy_from_slice(&4_u16.to_le_bytes());
        fs::write(guard.path(), wide)?;
        assert!(read_wav(guard.path()).is_err());
        for size in [3, 6, u32::MAX] {
            valid[40..44].copy_from_slice(&size.to_le_bytes());
            fs::write(guard.path(), &valid)?;
            assert!(read_wav(guard.path()).is_err());
        }
        Ok(())
    }

    #[test]
    fn read_wav_rejects_truncated_44_byte_wav_claiming_max_samples() -> Result<()> {
        let guard = TempFileGuard::new("truncated-wav");
        fs::write(guard.path(), wav_header_claiming(MAX_SAMPLES))?;
        let result = read_wav(guard.path());
        assert!(result.is_err(), "truncated WAV must fail to read samples");
        Ok(())
    }

    #[test]
    fn request_reports_size_limit_when_utf8_char_straddles_64_kib_boundary() -> Result<()> {
        let guard = TempFileGuard::new("utf8-split-dict");
        // Byte 65_536 is the leading byte of 'é' (0xC3) and byte 65_537 is 0xA9, so
        // reading 65_537 bytes splits the multi-byte character.
        let mut content = vec![b'\n'; MAX_OPEN];
        content.extend_from_slice("é".as_bytes());
        assert_eq!(content.len(), MAX_OPEN + 2);
        fs::write(guard.path(), &content)?;
        let args = Args::parse_from([
            "lexis-cli",
            "--mic",
            "--dictionary",
            guard.path().to_str().unwrap(),
        ]);
        let err = args.request().unwrap_err();
        assert!(
            err.to_string().contains("dictionary exceeds 64 KiB"),
            "{err:#}"
        );
        Ok(())
    }

    #[test]
    fn request_rejects_invalid_utf8_within_64_kib_dictionary() -> Result<()> {
        let guard = TempFileGuard::new("invalid-utf8-dict");
        fs::write(guard.path(), [0xff_u8, 0xfe, b'\n'])?;
        let args = Args::parse_from([
            "lexis-cli",
            "--mic",
            "--dictionary",
            guard.path().to_str().unwrap(),
        ]);
        let err = args.request().unwrap_err();
        assert!(
            err.to_string().contains("could not read UTF-8 dictionary"),
            "{err:#}"
        );
        Ok(())
    }
}
