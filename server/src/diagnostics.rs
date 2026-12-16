//! Short-lived, content-free worker metrics (`lexis_trace`).
//!
//! Emitted JSON records contain only timing
//! and counter metrics—never transcript text, dictionary words, or raw PCM—and
//! are written strictly to the configured trace sink (stderr by default), never
//! to stdout or the WebSocket event stream.

use std::{
    collections::HashSet,
    io::{self, Write as _},
    sync::{Arc, Mutex},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use serde::{Serialize, Serializer};
use serde_json::Value;

use crate::{
    literals::{
        is_py_lower, is_py_whitespace, is_py_word, py_casefold, py_decimal_value, py_strip,
    },
    streaming::{
        DecodedSegment, RATE, SegmentRecognizer, SegmentStatus, StreamError, Update, UpdateKind,
    },
};

/// Maximum valid trace window duration in seconds (24 hours).
pub const MAX_TRACE_WINDOW_SECS: f64 = 86_400.0;

/// CPython's default `sys.get_int_max_str_digits()` limit for base-10 `int()`.
const MAX_INT_STR_DIGITS: usize = 4_300;

/// Round a millisecond value to 0.1 ms using exact binary-float-to-decimal
/// round-half-to-even semantics, matching Python 3's `round(ms, 1)`.
///
/// Evaluates the exact value of the IEEE-754 `f64` rather than multiplying by
/// `10.0` first (which can double-round values like `0.05` or `0.15`).
#[must_use]
pub fn round_tenths(ms: f64) -> f64 {
    if !ms.is_finite() {
        return ms;
    }
    if ms == 0.0 {
        return ms;
    }
    let abs = ms.abs();
    // Every IEEE-754 f64 with |x| >= 2^51 is already an exact multiple of 0.5
    // (and thus an exact multiple of 0.1).
    if abs >= (1u64 << 51) as f64 {
        return ms;
    }

    let bits = abs.to_bits();
    let exp_bits = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    let (mantissa, bin_exp): (u128, i32) = if exp_bits == 0 {
        (u128::from(frac), -1074)
    } else {
        ((1u128 << 52) | u128::from(frac), exp_bits - 1075)
    };

    // Since abs < 2^51, bin_exp <= -2 and shift = -(bin_exp + 1) >= 1.
    // Exact tenths value is (mantissa * 5) / 2^shift.
    let shift = (-(bin_exp + 1)) as u32;
    if shift >= 57 {
        // mantissa < 2^53 => mantissa * 5 < 2^56 <= 2^(shift - 1) => < 0.05.
        return if ms.is_sign_negative() { -0.0 } else { 0.0 };
    }
    let num = mantissa * 5;
    let q = num >> shift;
    let rem = num & ((1u128 << shift) - 1);
    let half = 1u128 << (shift - 1);
    let rounded = if rem > half || (rem == half && (q & 1) == 1) {
        q + 1
    } else {
        q
    };
    if rounded == 0 {
        return if ms.is_sign_negative() { -0.0 } else { 0.0 };
    }
    let magnitude = if rounded <= (1u128 << 53) {
        // Both `rounded as f64` and `10.0` are exact in f64, so IEEE-754 division
        // produces the exact nearest f64 to `rounded / 10`.
        (rounded as f64) / 10.0
    } else {
        let formatted = format!("{}.{}", rounded / 10, rounded % 10);
        formatted.parse::<f64>().unwrap_or(abs)
    };
    if ms.is_sign_negative() {
        -magnitude
    } else {
        magnitude
    }
}

/// Round a floating-point value to the nearest integer using round-half-to-even.
#[must_use]
pub fn round_ties_even_i64(value: f64) -> i64 {
    value.round_ties_even() as i64
}

/// Monotonic and wall-clock time source for diagnostics tracing.
pub trait TraceClock: Send + Sync {
    /// Current UNIX epoch timestamp in seconds.
    fn now_epoch_secs(&self) -> f64;
    /// Monotonic elapsed duration since an arbitrary fixed origin.
    fn now_monotonic(&self) -> Duration;
}

/// Default wall/monotonic clock backed by [`SystemTime`] and [`Instant`].
#[derive(Debug)]
pub struct SystemTraceClock {
    origin: Instant,
}

impl SystemTraceClock {
    /// Construct a new system trace clock anchored at the current instant.
    #[must_use]
    pub fn new() -> Self {
        Self {
            origin: Instant::now(),
        }
    }
}

impl Default for SystemTraceClock {
    fn default() -> Self {
        Self::new()
    }
}

impl TraceClock for SystemTraceClock {
    fn now_epoch_secs(&self) -> f64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0.0, |dur| dur.as_secs_f64())
    }

    fn now_monotonic(&self) -> Duration {
        self.origin.elapsed()
    }
}

/// Sink receiving formatted `lexis_trace` JSON lines.
pub trait TraceSink: Send + Sync {
    /// Write one complete JSON line (without trailing newline).
    fn write_line(&self, line: &str);
}

/// Default sink that writes trace lines to standard error and flushes immediately.
#[derive(Debug, Default)]
pub struct StderrSink;

impl TraceSink for StderrSink {
    fn write_line(&self, line: &str) {
        let mut stderr = io::stderr().lock();
        let _ = writeln!(stderr, "{line}");
        let _ = stderr.flush();
    }
}

/// In-memory sink capturing trace lines for tests.
#[derive(Debug, Default)]
pub struct VecSink {
    lines: Mutex<Vec<String>>,
}

impl VecSink {
    /// Construct an empty in-memory trace sink.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Return a snapshot of all recorded trace lines.
    #[must_use]
    pub fn lines(&self) -> Vec<String> {
        match self.lines.lock() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    /// Parse all recorded trace lines as JSON values.
    ///
    /// # Errors
    ///
    /// Returns [`serde_json::Error`] if any recorded line is not valid JSON.
    pub fn events(&self) -> Result<Vec<Value>, serde_json::Error> {
        self.lines()
            .iter()
            .map(|line| serde_json::from_str::<Value>(line))
            .collect()
    }
}

impl TraceSink for VecSink {
    fn write_line(&self, line: &str) {
        let mut guard = match self.lines.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.push(line.to_owned());
    }
}

/// Configuration controlling whether `lexis_trace` emission is active.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TraceConfig {
    /// Optional UNIX epoch deadline (`LEXIS_TRACE_UNTIL`).
    pub until_epoch_secs: Option<i64>,
}

impl TraceConfig {
    /// Construct a disabled trace configuration.
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            until_epoch_secs: None,
        }
    }

    /// Construct a trace configuration active until `until_epoch_secs`.
    #[must_use]
    pub const fn until(until_epoch_secs: i64) -> Self {
        Self {
            until_epoch_secs: Some(until_epoch_secs),
        }
    }

    /// Parse a raw `LEXIS_TRACE_UNTIL` string matching CPython 3's `int(raw)`.
    ///
    /// Trims CPython `int()` whitespace (excluding `U+001C..=U+001F`), accepts
    /// an optional leading `+`/`-`, accepts Unicode `Nd` decimal digits with
    /// valid single interior `_` separators up to CPython's default 4,300-digit
    /// limit (`sys.get_int_max_str_digits()`), and saturates out-of-`i64`-range
    /// valid integers so `enabled_at` matches Python's arbitrary-precision
    /// `0 < until - now <= 86400` check.
    #[must_use]
    pub fn parse(raw: &str) -> Self {
        let trimmed =
            raw.trim_matches(|ch| is_py_whitespace(ch) && !matches!(ch, '\u{001c}'..='\u{001f}'));
        let mut chars = trimmed.chars().peekable();
        let negative = match chars.peek().copied() {
            Some('+') => {
                chars.next();
                false
            }
            Some('-') => {
                chars.next();
                true
            }
            _ => false,
        };

        let mut digit_count: usize = 0;
        let mut prev_underscore = false;
        let mut mag = 0u128;

        for ch in chars {
            if ch == '_' {
                if digit_count == 0 || prev_underscore {
                    return Self::disabled();
                }
                prev_underscore = true;
            } else if let Some(digit) = py_decimal_value(ch) {
                digit_count += 1;
                if digit_count > MAX_INT_STR_DIGITS {
                    return Self::disabled();
                }
                prev_underscore = false;
                mag = mag.saturating_mul(10).saturating_add(u128::from(digit));
            } else {
                return Self::disabled();
            }
        }

        if digit_count == 0 || prev_underscore {
            return Self::disabled();
        }

        let until = if negative {
            let max_neg = (i64::MAX as u128) + 1;
            if mag >= max_neg {
                i64::MIN
            } else {
                -(mag as i64)
            }
        } else if mag >= (i64::MAX as u128) {
            i64::MAX
        } else {
            mag as i64
        };

        Self::until(until)
    }

    /// Parse `LEXIS_TRACE_UNTIL` from the process environment.
    #[must_use]
    pub fn from_env() -> Self {
        std::env::var("LEXIS_TRACE_UNTIL")
            .ok()
            .map_or_else(Self::disabled, |raw| Self::parse(&raw))
    }

    /// Check whether tracing is active at `now_epoch_secs`
    /// (`0 < until - now <= 86400`).
    #[must_use]
    pub fn enabled_at(self, now_epoch_secs: f64) -> bool {
        let Some(until) = self.until_epoch_secs else {
            return false;
        };
        let remaining = (until as f64) - now_epoch_secs;
        remaining > 0.0 && remaining <= MAX_TRACE_WINDOW_SECS
    }
}

/// Progressive proofreading counters included in `end` trace events when active.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ProgressiveCountersTrace {
    /// Number of speculative prefix attempts started.
    pub prefix_attempts: usize,
    /// Number of speculative prefixes reused in an `ok` final result.
    pub prefix_reused: usize,
    /// Number of speculative prefixes discarded (`prefix_attempts - prefix_reused`).
    pub prefix_rejected: usize,
    /// Number of confirmed blocks kept verbatim due to `protected_value`.
    pub protected_fallback_blocks: usize,
}

/// Structured fields for a `segment` trace event.
#[derive(Debug, Clone, PartialEq)]
pub struct SegmentTrace<'a> {
    /// Rounded segment start timestamp in milliseconds.
    pub start_ms: i64,
    /// Rounded segment end timestamp in milliseconds.
    pub end_ms: i64,
    /// Commit boundary reason (`"pause"`, `"limit"`, `"release"`, or `""`).
    pub reason: &'a str,
    /// Segment decode status (`"normal"`, `"quiet_tail"`, `"retried_empty"`, `"unresolved"`).
    pub status: &'a str,
    /// Decode duration rounded to 0.1 ms.
    pub decode_ms: f64,
    /// Verified draft tokens reported by the recognizer.
    pub verified_tokens: usize,
    /// Unicode character count of the committed text.
    pub characters: usize,
    /// Number of distinct dictionary terms matched in the committed text.
    pub dictionary_hits: usize,
    /// Newly matched dictionary terms compared to the last preview, or `None` if no preview ran.
    pub new_hits: Option<usize>,
    /// Whether the previous non-empty segment ended with `.` or `…` and this one starts lowercase.
    pub broken_join: bool,
}

/// Structured fields for an `end` trace event.
#[derive(Debug, Clone, PartialEq)]
pub struct EndTrace<'a> {
    /// Whether any segment required review.
    pub review: bool,
    /// Final correction status string.
    pub status: &'a str,
    /// Post-`raw` correction elapsed time rounded to 0.1 ms (`0.0` when disabled).
    pub correction_ms: f64,
    /// Count of segments with `status == "retried_empty"`.
    pub retries: usize,
    /// Count of early background proofreading jobs submitted.
    pub early_jobs: usize,
    /// Optional progressive counters (present only when progressive proofreading ran).
    pub progressive: Option<ProgressiveCountersTrace>,
}

/// Content-free diagnostics emitter bound to a clock, configuration, and sink.
pub struct Tracer {
    config: TraceConfig,
    clock: Arc<dyn TraceClock>,
    sink: Arc<dyn TraceSink>,
}

impl Tracer {
    /// Create a tracer with explicit configuration, clock, and sink.
    #[must_use]
    pub fn new(config: TraceConfig, clock: Arc<dyn TraceClock>, sink: Arc<dyn TraceSink>) -> Self {
        Self {
            config,
            clock,
            sink,
        }
    }

    /// Create a tracer reading `LEXIS_TRACE_UNTIL` and writing to stderr.
    #[must_use]
    pub fn from_env() -> Self {
        Self::new(
            TraceConfig::from_env(),
            Arc::new(SystemTraceClock::new()),
            Arc::new(StderrSink),
        )
    }

    /// Create an always-disabled tracer.
    #[must_use]
    pub fn disabled() -> Self {
        Self::new(
            TraceConfig::disabled(),
            Arc::new(SystemTraceClock::new()),
            Arc::new(StderrSink),
        )
    }

    /// Return whether tracing is currently enabled.
    #[must_use]
    pub fn enabled(&self) -> bool {
        self.config.enabled_at(self.clock.now_epoch_secs())
    }

    /// Return the current monotonic clock reading.
    #[must_use]
    pub fn now_monotonic(&self) -> Duration {
        self.clock.now_monotonic()
    }

    fn emit_record<T: Serialize>(&self, record: &T) {
        if let Ok(line) = serde_json::to_string(record) {
            self.sink.write_line(&line);
        }
    }

    /// Emit a `{"lexis_trace": "open", "dictionary_size": ...}` trace line.
    pub fn log_open(&self, dictionary_size: usize) {
        if !self.enabled() {
            return;
        }
        #[derive(Serialize)]
        struct OpenRecord {
            lexis_trace: &'static str,
            dictionary_size: usize,
        }
        self.emit_record(&OpenRecord {
            lexis_trace: "open",
            dictionary_size,
        });
    }

    /// Emit a `{"lexis_trace": "decode", "backend": ..., "verified_tokens": ...}` trace line.
    pub fn log_decode(&self, backend: &str, verified_tokens: usize) {
        if !self.enabled() {
            return;
        }
        #[derive(Serialize)]
        struct DecodeRecord<'a> {
            lexis_trace: &'static str,
            backend: &'a str,
            verified_tokens: usize,
        }
        self.emit_record(&DecodeRecord {
            lexis_trace: "decode",
            backend,
            verified_tokens,
        });
    }

    /// Emit a `{"lexis_trace": "preview", "elapsed_ms": ...}` trace line.
    pub fn log_preview(&self, elapsed_ms: f64) {
        if !self.enabled() {
            return;
        }
        #[derive(Serialize)]
        struct PreviewRecord {
            lexis_trace: &'static str,
            elapsed_ms: f64,
        }
        self.emit_record(&PreviewRecord {
            lexis_trace: "preview",
            elapsed_ms: round_tenths(elapsed_ms),
        });
    }

    /// Emit a `segment` trace line.
    pub fn log_segment(&self, seg: &SegmentTrace<'_>) {
        if !self.enabled() {
            return;
        }
        #[derive(Serialize)]
        struct SegmentRecord<'a> {
            lexis_trace: &'static str,
            start_ms: i64,
            end_ms: i64,
            reason: &'a str,
            status: &'a str,
            #[serde(serialize_with = "serialize_decode_ms")]
            decode_ms: f64,
            verified_tokens: usize,
            characters: usize,
            dictionary_hits: usize,
            new_hits: Option<usize>,
            broken_join: bool,
        }
        self.emit_record(&SegmentRecord {
            lexis_trace: "segment",
            start_ms: seg.start_ms,
            end_ms: seg.end_ms,
            reason: seg.reason,
            status: seg.status,
            decode_ms: round_tenths(seg.decode_ms),
            verified_tokens: seg.verified_tokens,
            characters: seg.characters,
            dictionary_hits: seg.dictionary_hits,
            new_hits: seg.new_hits,
            broken_join: seg.broken_join,
        });
    }

    /// Emit an `end` trace line.
    pub fn log_end(&self, end: &EndTrace<'_>) {
        if !self.enabled() {
            return;
        }
        #[derive(Serialize)]
        struct EndRecord<'a> {
            lexis_trace: &'static str,
            review: bool,
            status: &'a str,
            correction_ms: f64,
            retries: usize,
            early_jobs: usize,
            #[serde(skip_serializing_if = "Option::is_none")]
            prefix_attempts: Option<usize>,
            #[serde(skip_serializing_if = "Option::is_none")]
            prefix_reused: Option<usize>,
            #[serde(skip_serializing_if = "Option::is_none")]
            prefix_rejected: Option<usize>,
            #[serde(skip_serializing_if = "Option::is_none")]
            protected_fallback_blocks: Option<usize>,
        }
        self.emit_record(&EndRecord {
            lexis_trace: "end",
            review: end.review,
            status: end.status,
            correction_ms: round_tenths(end.correction_ms),
            retries: end.retries,
            early_jobs: end.early_jobs,
            prefix_attempts: end.progressive.map(|p| p.prefix_attempts),
            prefix_reused: end.progressive.map(|p| p.prefix_reused),
            prefix_rejected: end.progressive.map(|p| p.prefix_rejected),
            protected_fallback_blocks: end.progressive.map(|p| p.protected_fallback_blocks),
        });
    }

    /// Emit a `{"lexis_trace": "cancel"}` trace line.
    pub fn log_cancel(&self) {
        if !self.enabled() {
            return;
        }
        #[derive(Serialize)]
        struct CancelRecord {
            lexis_trace: &'static str,
        }
        self.emit_record(&CancelRecord {
            lexis_trace: "cancel",
        });
    }
}

fn serialize_decode_ms<S: Serializer>(ms: &f64, serializer: S) -> Result<S::Ok, S::Error> {
    if *ms == 0.0 {
        serializer.serialize_u8(0)
    } else {
        serializer.serialize_f64(*ms)
    }
}

/// Token and timing counters for a single proofreading generation call.
///
/// Metrics for one generation.
#[derive(Debug, Clone)]
pub struct Generation {
    started: Duration,
    /// Estimated input tokens (`max(1, (chars + 2) / 3)`).
    pub input_tokens: usize,
    /// Prompt tokens reported by the backend usage payload.
    pub prompt_tokens: usize,
    /// Output token budget passed to the backend.
    pub budget: usize,
    /// Output tokens (reported `completion_tokens`, or content chunk count fallback).
    pub output_tokens: usize,
    /// Whether the backend reported explicit token usage counts.
    pub usage_reported: bool,
    /// Whether generation terminated with `finish_reason == "length"`.
    pub length_stop: bool,
}

impl Generation {
    /// Start timing a proofreading call at the tracer's current monotonic instant.
    #[must_use]
    pub fn start(tracer: &Tracer) -> Self {
        Self {
            started: tracer.now_monotonic(),
            input_tokens: 0,
            prompt_tokens: 0,
            budget: 0,
            output_tokens: 0,
            usage_reported: false,
            length_stop: false,
        }
    }

    /// Resolve the trace cause (`incomplete` + `length_stop` -> `output_budget` or `length`)
    /// and emit a `correction` trace line.
    pub fn finish(&self, tracer: &Tracer, cause: &str, early: bool) {
        if !tracer.enabled() {
            return;
        }
        let resolved_cause = if cause == "incomplete" && self.length_stop {
            if self.usage_reported && self.output_tokens >= self.budget {
                "output_budget"
            } else {
                "length"
            }
        } else {
            cause
        };
        let elapsed_ms = round_tenths(
            tracer
                .now_monotonic()
                .saturating_sub(self.started)
                .as_secs_f64()
                * 1000.0,
        );
        #[derive(Serialize)]
        struct CorrectionRecord<'a> {
            lexis_trace: &'static str,
            early: bool,
            cause: &'a str,
            elapsed_ms: f64,
            input_tokens: usize,
            prompt_tokens: usize,
            budget: usize,
            output_tokens: usize,
            usage_reported: bool,
        }
        tracer.emit_record(&CorrectionRecord {
            lexis_trace: "correction",
            early,
            cause: resolved_cause,
            elapsed_ms,
            input_tokens: self.input_tokens,
            prompt_tokens: self.prompt_tokens,
            budget: self.budget,
            output_tokens: self.output_tokens,
            usage_reported: self.usage_reported,
        });
    }
}

/// Match Python `re.compile(r"(?<!\w)" + re.escape(needle) + r"(?!\w)").search(haystack)`.
#[must_use]
pub fn contains_word_bounded(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        let chars: Vec<char> = haystack.chars().collect();
        for pos in 0..=chars.len() {
            let left_word = pos
                .checked_sub(1)
                .and_then(|i| chars.get(i))
                .is_some_and(|&c| is_py_word(c));
            let right_word = chars.get(pos).is_some_and(|&c| is_py_word(c));
            if !left_word && !right_word {
                return true;
            }
        }
        return false;
    }

    let mut search_from = 0usize;
    while let Some(rest) = haystack.get(search_from..) {
        let Some(rel) = rest.find(needle) else {
            break;
        };
        let start = search_from + rel;
        let end = start + needle.len();
        let left_ok = haystack
            .get(..start)
            .and_then(|prefix| prefix.chars().next_back())
            .is_none_or(|ch| !is_py_word(ch));
        let right_ok = haystack
            .get(end..)
            .and_then(|suffix| suffix.chars().next())
            .is_none_or(|ch| !is_py_word(ch));
        if left_ok && right_ok {
            return true;
        }
        let step = haystack
            .get(start..)
            .and_then(|tail| tail.chars().next())
            .map_or(1, char::len_utf8);
        search_from = start + step;
    }
    false
}

/// Segment recognizer decorator recording per-session timings and hit counts.
///
/// Timing data for one session.
pub struct Timings<R: SegmentRecognizer> {
    decoder: R,
    tracer: Arc<Tracer>,
    folded_terms: Vec<String>,
    started: Duration,
    first_preview: bool,
    decode_ms: f64,
    verified: usize,
    retries: usize,
    previous_stop: bool,
    preview_hits: Option<HashSet<usize>>,
}

impl<R: SegmentRecognizer> Timings<R> {
    /// Wrap `decoder` for a session with `terms` and immediately log the `open` trace event.
    #[must_use]
    pub fn new(decoder: R, terms: &[String], tracer: Arc<Tracer>) -> Self {
        let folded_terms: Vec<String> = terms
            .iter()
            .map(|term| py_casefold(py_strip(term)))
            .collect();
        let started = tracer.now_monotonic();
        tracer.log_open(terms.len());
        Self {
            decoder,
            tracer,
            folded_terms,
            started,
            first_preview: true,
            decode_ms: 0.0,
            verified: 0,
            retries: 0,
            previous_stop: false,
            preview_hits: None,
        }
    }

    /// Return the count of committed/reviewed segments that retried with an empty dictionary.
    #[must_use]
    pub const fn retries(&self) -> usize {
        self.retries
    }

    /// Access the wrapped recognizer.
    #[must_use]
    pub const fn inner(&self) -> &R {
        &self.decoder
    }

    fn match_terms(&self, text: &str) -> HashSet<usize> {
        let folded = py_casefold(text);
        self.folded_terms
            .iter()
            .enumerate()
            .filter_map(|(idx, term)| contains_word_bounded(&folded, term).then_some(idx))
            .collect()
    }

    /// Observe one streaming update and emit `preview` or `segment` traces when enabled.
    pub fn observe(&mut self, event: &Update) {
        let enabled = self.tracer.enabled();
        match event.kind {
            UpdateKind::Preview => {
                if enabled {
                    let hits = self.match_terms(&event.text);
                    self.preview_hits = Some(hits);
                    if self.first_preview && !event.text.is_empty() {
                        let elapsed_ms = self
                            .tracer
                            .now_monotonic()
                            .saturating_sub(self.started)
                            .as_secs_f64()
                            * 1000.0;
                        self.tracer.log_preview(elapsed_ms);
                        self.first_preview = false;
                    }
                } else {
                    self.preview_hits = None;
                }
                self.decode_ms = 0.0;
                self.verified = 0;
            }
            UpdateKind::Commit | UpdateKind::Review => {
                if event.status == SegmentStatus::RetriedEmpty {
                    self.retries += 1;
                }
                let text = event.text.as_str();
                if enabled {
                    let hits = self.match_terms(text);
                    let new_hits = self
                        .preview_hits
                        .as_ref()
                        .map(|prev| hits.difference(prev).count());
                    let broken_join =
                        self.previous_stop && text.chars().next().is_some_and(is_py_lower);
                    let start_ms =
                        round_ties_even_i64((event.start as f64) * 1000.0 / (RATE as f64));
                    let end_ms = round_ties_even_i64((event.end as f64) * 1000.0 / (RATE as f64));
                    self.tracer.log_segment(&SegmentTrace {
                        start_ms,
                        end_ms,
                        reason: event.reason.map_or("", |r| r.as_str()),
                        status: event.status.as_str(),
                        decode_ms: self.decode_ms,
                        verified_tokens: self.verified,
                        characters: text.chars().count(),
                        dictionary_hits: hits.len(),
                        new_hits,
                        broken_join,
                    });
                }
                if !text.is_empty() {
                    self.previous_stop = text.ends_with('.') || text.ends_with('\u{2026}');
                }
                self.preview_hits = None;
                self.decode_ms = 0.0;
                self.verified = 0;
            }
            UpdateKind::End => {}
        }
    }
}

impl<R: SegmentRecognizer> SegmentRecognizer for Timings<R> {
    fn decode(&mut self, pcm: &[u8], final_decode: bool) -> Result<DecodedSegment, StreamError> {
        let start = self.tracer.now_monotonic();
        let result = self.decoder.decode(pcm, final_decode)?;
        let elapsed_ms = self
            .tracer
            .now_monotonic()
            .saturating_sub(start)
            .as_secs_f64()
            * 1000.0;
        self.decode_ms = round_tenths(elapsed_ms);
        self.verified = result.verified_tokens;
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use serde_json::json;

    use super::*;
    use crate::streaming::BoundaryReason;

    struct FakeClock {
        epoch_millis: AtomicU64,
        mono_millis: AtomicU64,
    }

    impl FakeClock {
        fn new(epoch_secs: u64, mono_ms: u64) -> Self {
            Self {
                epoch_millis: AtomicU64::new(epoch_secs * 1000),
                mono_millis: AtomicU64::new(mono_ms),
            }
        }

        fn set_epoch_secs(&self, secs: u64) {
            self.epoch_millis.store(secs * 1000, Ordering::Release);
        }

        fn advance_mono_ms(&self, delta_ms: u64) {
            self.mono_millis.fetch_add(delta_ms, Ordering::AcqRel);
        }
    }

    impl TraceClock for FakeClock {
        fn now_epoch_secs(&self) -> f64 {
            self.epoch_millis.load(Ordering::Acquire) as f64 / 1000.0
        }

        fn now_monotonic(&self) -> Duration {
            Duration::from_millis(self.mono_millis.load(Ordering::Acquire))
        }
    }

    struct ConstRecognizer(DecodedSegment);

    impl SegmentRecognizer for ConstRecognizer {
        fn decode(&mut self, _pcm: &[u8], _final: bool) -> Result<DecodedSegment, StreamError> {
            Ok(self.0.clone())
        }
    }

    #[test]
    fn trace_window_respects_bounds_and_expiration() -> Result<(), serde_json::Error> {
        let clock = Arc::new(FakeClock::new(100, 0));
        assert!(!TraceConfig::disabled().enabled_at(100.0));
        for until in [0, 100, 90_000] {
            assert!(!TraceConfig::until(until).enabled_at(100.0));
        }

        let sink = Arc::new(VecSink::new());
        let tracer = Tracer::new(TraceConfig::until(101), clock.clone(), sink.clone());
        tracer.log_open(2);
        clock.set_epoch_secs(101);
        tracer.log_cancel();
        let events = sink.events()?;
        assert_eq!(
            events,
            vec![json!({"lexis_trace": "open", "dictionary_size": 2})]
        );
        Ok(())
    }

    #[test]
    fn timings_tracks_dictionary_hits_new_hits_and_broken_join() -> Result<(), serde_json::Error> {
        let clock = Arc::new(FakeClock::new(100, 0));
        let sink = Arc::new(VecSink::new());
        let tracer = Arc::new(Tracer::new(
            TraceConfig::until(200),
            clock.clone(),
            sink.clone(),
        ));
        let terms = vec![
            "private-sentinel".to_owned(),
            "ate".to_owned(),
            "Rust".to_owned(),
        ];
        let mut timings = Timings::new(
            ConstRecognizer(DecodedSegment {
                text: "private-sentinel.".to_owned(),
                valid: true,
                status: SegmentStatus::RetriedEmpty,
                verified_tokens: 4,
            }),
            &terms,
            tracer.clone(),
        );
        clock.advance_mono_ms(25);
        timings.observe(&Update::preview(0, 320, "private-sentinel"));
        clock.advance_mono_ms(10);
        let decoded = timings.decode(&[0, 1], true);
        assert!(decoded.is_ok());
        timings.observe(&Update::commit(
            0,
            640,
            "private-sentinel Rust.",
            Some(BoundaryReason::Pause),
            SegmentStatus::RetriedEmpty,
        ));
        timings.observe(&Update::commit(
            640,
            960,
            "lowercase start",
            Some(BoundaryReason::Release),
            SegmentStatus::Normal,
        ));

        let raw_lines = sink.lines().join("\n");
        assert!(!raw_lines.contains("private-sentinel"));
        assert!(!raw_lines.contains("Rust"));

        let events = sink.events()?;
        assert_eq!(events.len(), 4);
        assert_eq!(events[0]["lexis_trace"], "open");
        assert_eq!(events[1]["lexis_trace"], "preview");
        assert_eq!(events[1]["elapsed_ms"], 25.0);
        assert_eq!(events[2]["lexis_trace"], "segment");
        assert_eq!(events[2]["dictionary_hits"], 2);
        assert_eq!(events[2]["new_hits"], 1);
        assert_eq!(events[2]["broken_join"], false);
        assert_eq!(events[2]["verified_tokens"], 4);
        assert_eq!(events[3]["broken_join"], true);
        assert_eq!(events[3]["new_hits"], Value::Null);
        assert_eq!(timings.retries(), 1);
        Ok(())
    }

    #[test]
    fn generation_distinguishes_output_budget_and_length_stops() -> Result<(), serde_json::Error> {
        let clock = Arc::new(FakeClock::new(100, 1000));
        let sink = Arc::new(VecSink::new());
        let tracer = Tracer::new(TraceConfig::until(200), clock.clone(), sink.clone());

        let mut g1 = Generation::start(&tracer);
        g1.budget = 64;
        g1.output_tokens = 64;
        g1.usage_reported = true;
        g1.length_stop = true;
        clock.advance_mono_ms(12);
        g1.finish(&tracer, "incomplete", false);

        let mut g2 = Generation::start(&tracer);
        g2.budget = 64;
        g2.output_tokens = 12;
        g2.usage_reported = false;
        g2.length_stop = true;
        g2.finish(&tracer, "incomplete", true);

        let events = sink.events()?;
        assert_eq!(events[0]["cause"], "output_budget");
        assert_eq!(events[0]["early"], false);
        assert_eq!(events[0]["elapsed_ms"], 12.0);
        assert_eq!(events[1]["cause"], "length");
        assert_eq!(events[1]["early"], true);
        Ok(())
    }

    #[test]
    fn round_tenths_matches_python_ieee754_decimal_ties() {
        assert_eq!(round_tenths(0.0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(round_tenths(-0.0).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(round_tenths(-0.01).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(round_tenths(-1e-20).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(round_tenths(0.05), 0.1);
        assert_eq!(
            round_tenths(Duration::from_micros(50).as_secs_f64() * 1000.0),
            0.1
        );
        assert_eq!(round_tenths(0.15), 0.1);
        assert_eq!(round_tenths(0.25), 0.2);
        assert_eq!(round_tenths(0.35), 0.3);
        assert_eq!(round_tenths(0.75), 0.8);
        assert_eq!(round_tenths(-0.15), -0.1);
        assert_eq!(round_tenths(-0.05), -0.1);
        assert_eq!(round_tenths(1e-20).to_bits(), 0.0_f64.to_bits());
        assert!(round_tenths(f64::NAN).is_nan());
        assert_eq!(round_tenths(f64::INFINITY), f64::INFINITY);
    }

    #[test]
    fn trace_config_parse_matches_python_int_rules() {
        assert_eq!(TraceConfig::parse("101"), TraceConfig::until(101));
        assert_eq!(TraceConfig::parse("+101"), TraceConfig::until(101));
        assert_eq!(TraceConfig::parse(" 1_01\n"), TraceConfig::until(101));
        assert_eq!(TraceConfig::parse("-5"), TraceConfig::until(-5));
        assert_eq!(
            TraceConfig::parse("\u{0661}\u{0660}\u{0661}"),
            TraceConfig::until(101)
        );
        let giant = TraceConfig::parse("1000000000000000000000000000000");
        assert!(giant.until_epoch_secs.is_some());
        assert!(!giant.enabled_at(100.0));
        let limit_ok = format!("{}200", "0".repeat(4_297));
        assert_eq!(TraceConfig::parse(&limit_ok), TraceConfig::until(200));
        let limit_exceeded = format!("{}200", "0".repeat(4_298));
        assert_eq!(TraceConfig::parse(&limit_exceeded), TraceConfig::disabled());
        let limit_underscored = format!("1_{}", "0".repeat(4_299));
        assert!(
            TraceConfig::parse(&limit_underscored)
                .until_epoch_secs
                .is_some()
        );
        assert!(!TraceConfig::parse(&limit_underscored).enabled_at(100.0));
        for bad in [
            "",
            "+",
            "-",
            "_1",
            "1_",
            "1__0",
            "+_1",
            "1.0",
            "invalid",
            "\u{001c}200",
            "200\u{001d}",
            "\u{001e}200",
            "\u{001f}200",
        ] {
            assert_eq!(TraceConfig::parse(bad), TraceConfig::disabled(), "{bad:?}");
        }
    }

    #[test]
    fn preview_metrics_do_not_leak_into_quiet_tail_commit() -> Result<(), serde_json::Error> {
        struct AdvancingRecognizer {
            clock: Arc<FakeClock>,
        }

        impl SegmentRecognizer for AdvancingRecognizer {
            fn decode(
                &mut self,
                _pcm: &[u8],
                _final_decode: bool,
            ) -> Result<DecodedSegment, StreamError> {
                self.clock.advance_mono_ms(17);
                Ok(DecodedSegment {
                    text: "draft".to_owned(),
                    valid: true,
                    status: SegmentStatus::Normal,
                    verified_tokens: 5,
                })
            }
        }

        let clock = Arc::new(FakeClock::new(100, 0));
        let sink = Arc::new(VecSink::new());
        let tracer = Arc::new(Tracer::new(
            TraceConfig::until(200),
            clock.clone(),
            sink.clone(),
        ));
        let mut timings = Timings::new(
            AdvancingRecognizer {
                clock: clock.clone(),
            },
            &[],
            tracer,
        );
        // Preview runs decode (recording 17 ms and 5 verified tokens) and is observed.
        let decoded = timings.decode(&[1, 0], false);
        assert!(decoded.is_ok());
        timings.observe(&Update::preview(0, 320, "draft"));
        // Subsequent QuietTail commit skips decode; it must log 0 decode_ms and 0 verified_tokens.
        timings.observe(&Update::commit(
            0,
            640,
            "",
            Some(BoundaryReason::Release),
            SegmentStatus::QuietTail,
        ));

        let events = sink.events()?;
        let seg = events
            .iter()
            .find(|ev| ev["lexis_trace"] == "segment")
            .expect("segment trace");
        assert_eq!(seg["status"], "quiet_tail");
        assert_eq!(seg["decode_ms"], 0);
        assert_eq!(seg["verified_tokens"], 0);
        Ok(())
    }

    #[test]
    fn disabled_trace_window_still_updates_retries_previous_stop_and_resets()
    -> Result<(), serde_json::Error> {
        struct AdvancingRecognizer {
            clock: Arc<FakeClock>,
        }

        impl SegmentRecognizer for AdvancingRecognizer {
            fn decode(
                &mut self,
                _pcm: &[u8],
                _final_decode: bool,
            ) -> Result<DecodedSegment, StreamError> {
                self.clock.advance_mono_ms(12);
                Ok(DecodedSegment {
                    text: "first.".to_owned(),
                    valid: true,
                    status: SegmentStatus::RetriedEmpty,
                    verified_tokens: 3,
                })
            }
        }

        // Start outside the trace window (`until = 200`, `epoch = 200` -> disabled).
        let clock = Arc::new(FakeClock::new(200, 0));
        let sink = Arc::new(VecSink::new());
        let tracer = Arc::new(Tracer::new(
            TraceConfig::until(200),
            clock.clone(),
            sink.clone(),
        ));
        let mut timings = Timings::new(
            AdvancingRecognizer {
                clock: clock.clone(),
            },
            &[],
            tracer,
        );
        assert!(timings.decode(&[1, 0], true).is_ok());
        timings.observe(&Update::commit(
            0,
            320,
            "First.",
            Some(BoundaryReason::Pause),
            SegmentStatus::RetriedEmpty,
        ));
        assert_eq!(timings.retries(), 1);
        assert!(sink.events()?.is_empty());

        // Re-enter the active trace window; the prior disabled commit must have
        // updated `previous_stop` and reset `decode_ms`/`verified`.
        clock.set_epoch_secs(150);
        timings.observe(&Update::commit(
            320,
            640,
            "continuation",
            Some(BoundaryReason::Release),
            SegmentStatus::Normal,
        ));
        let events = sink.events()?;
        assert_eq!(events.len(), 1);
        assert_eq!(events[0]["lexis_trace"], "segment");
        assert_eq!(events[0]["broken_join"], true);
        assert_eq!(events[0]["decode_ms"], 0);
        assert_eq!(events[0]["verified_tokens"], 0);
        Ok(())
    }

    #[test]
    fn tracer_serializes_exact_fields_and_short_circuits_when_disabled()
    -> Result<(), serde_json::Error> {
        let clock = Arc::new(FakeClock::new(100, 50));
        let sink = Arc::new(VecSink::new());
        let disabled = Tracer::new(TraceConfig::disabled(), clock.clone(), sink.clone());
        disabled.log_open(4);
        disabled.log_decode("graph", 2);
        disabled.log_preview(12.34);
        disabled.log_segment(&SegmentTrace {
            start_ms: 0,
            end_ms: 100,
            reason: "pause",
            status: "normal",
            decode_ms: 0.0,
            verified_tokens: 0,
            characters: 5,
            dictionary_hits: 0,
            new_hits: None,
            broken_join: false,
        });
        disabled.log_end(&EndTrace {
            review: false,
            status: "ok",
            correction_ms: 1.2,
            retries: 0,
            early_jobs: 0,
            progressive: None,
        });
        disabled.log_cancel();
        let gen_disabled = Generation::start(&disabled);
        gen_disabled.finish(&disabled, "ok", false);
        assert!(sink.lines().is_empty());

        let enabled = Tracer::new(TraceConfig::until(200), clock.clone(), sink.clone());
        enabled.log_open(3);
        enabled.log_decode("graph", 2);
        enabled.log_preview(25.05);
        enabled.log_segment(&SegmentTrace {
            start_ms: 0,
            end_ms: 100,
            reason: "pause",
            status: "normal",
            decode_ms: 0.0,
            verified_tokens: 0,
            characters: 5,
            dictionary_hits: 1,
            new_hits: None,
            broken_join: false,
        });
        enabled.log_segment(&SegmentTrace {
            start_ms: 100,
            end_ms: 200,
            reason: "release",
            status: "retried_empty",
            decode_ms: 12.5,
            verified_tokens: 3,
            characters: 8,
            dictionary_hits: 2,
            new_hits: Some(1),
            broken_join: true,
        });
        enabled.log_end(&EndTrace {
            review: false,
            status: "ok",
            correction_ms: 4.5,
            retries: 1,
            early_jobs: 0,
            progressive: None,
        });
        enabled.log_end(&EndTrace {
            review: true,
            status: "needs_review",
            correction_ms: 0.0,
            retries: 0,
            early_jobs: 2,
            progressive: Some(ProgressiveCountersTrace {
                prefix_attempts: 3,
                prefix_reused: 2,
                prefix_rejected: 1,
                protected_fallback_blocks: 4,
            }),
        });
        enabled.log_cancel();

        let lines = sink.lines();
        assert_eq!(lines[0], r#"{"lexis_trace":"open","dictionary_size":3}"#);
        assert_eq!(
            lines[1],
            r#"{"lexis_trace":"decode","backend":"graph","verified_tokens":2}"#
        );
        assert_eq!(lines[2], r#"{"lexis_trace":"preview","elapsed_ms":25.1}"#);
        assert_eq!(
            lines[3],
            r#"{"lexis_trace":"segment","start_ms":0,"end_ms":100,"reason":"pause","status":"normal","decode_ms":0,"verified_tokens":0,"characters":5,"dictionary_hits":1,"new_hits":null,"broken_join":false}"#
        );
        assert_eq!(
            lines[4],
            r#"{"lexis_trace":"segment","start_ms":100,"end_ms":200,"reason":"release","status":"retried_empty","decode_ms":12.5,"verified_tokens":3,"characters":8,"dictionary_hits":2,"new_hits":1,"broken_join":true}"#
        );
        assert_eq!(
            lines[5],
            r#"{"lexis_trace":"end","review":false,"status":"ok","correction_ms":4.5,"retries":1,"early_jobs":0}"#
        );
        assert_eq!(
            lines[6],
            r#"{"lexis_trace":"end","review":true,"status":"needs_review","correction_ms":0.0,"retries":0,"early_jobs":2,"prefix_attempts":3,"prefix_reused":2,"prefix_rejected":1,"protected_fallback_blocks":4}"#
        );
        assert_eq!(lines[7], r#"{"lexis_trace":"cancel"}"#);
        assert_eq!(sink.events()?.len(), 8);
        Ok(())
    }
}
