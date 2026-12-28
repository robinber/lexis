//! Single-session Lexis dictation client. Only the validated transcript goes to
//! stdout by default. JSON mode emits events with English status codes and local timings.

mod mic;
mod preview;
mod session;
mod terminal;

use std::fs::File;
use std::io::{self, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::{Context, Result, ensure};
use clap::{ArgGroup, Parser};
use lexis_protocol::{
    DEFAULT_PORT, DICTATION_PATH, MAX_AUDIO_MINUTES, MAX_AUDIO_SAMPLES, MAX_DICTIONARY_TERMS,
    MAX_REPLACEMENTS, MAX_TERM_BYTES, MAX_TEXT_MESSAGE_BYTES, MIN_PREVIEW_MS, OpenOp, OpenRequest,
    ReplacementPair, SAMPLE_RATE, ServerEvent, TranscriptionMode, WritingProfile, is_valid_term,
};
use preview::PreviewDisplay;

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
    fn request(&self) -> Result<OpenRequest> {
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
                Ok(ReplacementPair {
                    heard: heard.to_owned(),
                    written: written.to_owned(),
                })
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
        let request = OpenRequest {
            op: OpenOp::Open,
            id: format!("cli-{}", std::process::id()),
            profile,
            mode,
            correction: self.correction,
            dictionary: terms,
            replacements: pairs,
            first_preview_ms: None,
            preview_ms: self.preview_ms,
        };
        let serialized = serde_json::to_string(&request)?;
        ensure!(
            serialized.len() <= MAX_OPEN,
            "session request exceeds {MAX_OPEN_KIB} KiB"
        );
        Ok(request)
    }
}

fn wav_pcm_capacity(duration: u32, file_len: usize) -> usize {
    usize::try_from(duration)
        .ok()
        .and_then(|samples| samples.checked_mul(2))
        .unwrap_or(usize::MAX)
        .min(file_len)
}

fn read_wav(path: &Path) -> Result<Vec<u8>> {
    let file = File::open(path)?;
    let file_len = usize::try_from(file.metadata()?.len()).unwrap_or(usize::MAX);
    let mut wav = hound::WavReader::new(BufReader::new(file))?;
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
    let mut pcm = Vec::with_capacity(wav_pcm_capacity(wav.duration(), file_len));
    for sample in wav.samples::<i16>() {
        pcm.extend(sample?.to_le_bytes());
    }
    Ok(pcm)
}

/// Parse CLI arguments using the same validation path as the binary and build
/// the typed [`OpenRequest`] it would send.
///
/// # Errors
///
/// Returns an error if arguments, dictionary entries, replacements, or size
/// limits are invalid.
pub fn parse_open_request(args: &[&str]) -> Result<OpenRequest> {
    Args::try_parse_from(args)?.request()
}

/// Replay a mono 16 kHz PCM16 WAV file against `url` using the client's real
/// WebSocket framing, validation, and pacing, returning every typed wire event.
///
/// # Errors
///
/// Returns an error if reading the WAV, connecting, protocol validation, or
/// server handling fails.
pub async fn replay_wav_events(
    url: &str,
    request: &OpenRequest,
    wav_path: &Path,
) -> Result<Vec<ServerEvent>> {
    let pcm =
        read_wav(wav_path).with_context(|| format!("could not read WAV file {wav_path:?}"))?;
    session::replay_events(url, request, &pcm).await
}

fn start(args: Args) -> Result<()> {
    let request = serde_json::to_value(args.request()?)?;
    let wav = args
        .wav
        .as_deref()
        .map(|path| read_wav(path).with_context(|| format!("could not read WAV file {path:?}")))
        .transpose()?;
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    let result = runtime.block_on(session::dictate(&args, &request, wav.as_deref()));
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

    #[test]
    fn wav_pcm_capacity_bounds_header_duration_by_file_length() {
        assert_eq!(wav_pcm_capacity(MAX_SAMPLES, 44), 44);
        assert_eq!(wav_pcm_capacity(u32::MAX, 44), 44);
        assert_eq!(wav_pcm_capacity(100, 1024), 200);
        assert_eq!(wav_pcm_capacity(100, 0), 0);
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
