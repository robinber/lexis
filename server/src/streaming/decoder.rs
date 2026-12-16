//! Checked segment recognizer traits and retry-without-dictionary adapter.

use crate::prompts::TranscriptionMode;

use super::{SegmentStatus, StreamError};

/// Raw output produced by an ASR decode pass before EOS/replacement validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawDecode {
    /// Decoded text with special tokens stripped and whitespace trimmed.
    pub text: String,
    /// Whether generation terminated with the EOS token.
    pub eos: bool,
    /// Generated token sequence (used as a speculative draft on the next preview).
    pub tokens: Vec<u32>,
    /// Number of draft tokens verified in this pass.
    pub verified: usize,
}

/// Checked segment decode result consumed by the streaming driver.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedSegment {
    /// Validated transcript text (empty when `!valid`).
    pub text: String,
    /// Whether decoding ended with EOS and contained no `U+FFFD` replacement character.
    pub valid: bool,
    /// Status tag (`normal`, `retried_empty`, or `unresolved`).
    pub status: SegmentStatus,
    /// Number of verified draft tokens reported for this call.
    pub verified_tokens: usize,
}

impl DecodedSegment {
    /// Unpack a [`RawDecode`] and validate its termination.
    #[must_use]
    pub fn from_raw(raw: &RawDecode, status: SegmentStatus) -> Self {
        let ok = raw.eos && !raw.text.contains('\u{fffd}');
        Self {
            text: if ok { raw.text.clone() } else { String::new() },
            valid: ok,
            status: if ok {
                status
            } else {
                SegmentStatus::Unresolved
            },
            verified_tokens: raw.verified,
        }
    }

    /// Convenience constructor for a valid normal segment.
    #[must_use]
    pub fn normal(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            valid: true,
            status: SegmentStatus::Normal,
            verified_tokens: 0,
        }
    }
}

/// Segment-level ASR recognizer interface consumed by [`StreamProcessor`](super::StreamProcessor).
pub trait SegmentRecognizer {
    /// Decode `pcm` bytes for the active segment (`final_decode = true` on commit).
    ///
    /// # Errors
    ///
    /// Returns [`StreamError`] if the underlying ASR engine fails.
    fn decode(&mut self, pcm: &[u8], final_decode: bool) -> Result<DecodedSegment, StreamError>;
}

/// Low-level encoder + decoder backend wrapped by [`RetryDecoder`].
pub trait RawBackend {
    /// Opaque cached encoder representation for one PCM buffer.
    type Features;

    /// Check that this session may still deliver cached results.
    ///
    /// # Errors
    ///
    /// Session-aware backends reject cancelled or closed sessions here.
    fn check_active(&mut self) -> Result<(), StreamError> {
        Ok(())
    }

    /// Encode raw little-endian PCM16 audio into reusable encoder features.
    ///
    /// # Errors
    ///
    /// Returns [`StreamError`] on encoding failure.
    fn encode(
        &mut self,
        pcm: &[u8],
        mode: TranscriptionMode,
    ) -> Result<Self::Features, StreamError>;

    /// Run greedy decoding with optional `terms` dictionary and speculative `draft`.
    ///
    /// # Errors
    ///
    /// Returns [`StreamError`] on decoding failure.
    fn decode(
        &mut self,
        features: &Self::Features,
        terms: &[String],
        draft: &[u32],
    ) -> Result<RawDecode, StreamError>;
}

#[derive(Debug)]
struct CachedSegment<F> {
    pcm: Vec<u8>,
    features: F,
    last: Option<DecodedSegment>,
}

/// Control recognition, verification and retries within one segment.
///
/// Caches encoder features and last decoded segment across preview/commit calls
/// on identical PCM, forwards valid `clean`-mode draft tokens when PCM grows as
/// a prefix, clears draft/PCM caches on `final_decode`, and retries once with
/// an empty dictionary when a final decode is invalid and session terms were set.
#[derive(Debug)]
pub struct RetryDecoder<B: RawBackend> {
    backend: B,
    mode: TranscriptionMode,
    terms: Vec<String>,
    verify_preview: bool,
    cached: Option<CachedSegment<B::Features>>,
    draft: Vec<u32>,
    verified: usize,
}

impl<B: RawBackend> RetryDecoder<B> {
    /// Construct a checked decoder for one dictation session.
    #[must_use]
    pub fn new(
        backend: B,
        mode: TranscriptionMode,
        terms: Vec<String>,
        verify_preview: bool,
    ) -> Self {
        Self {
            backend,
            mode,
            terms,
            verify_preview: verify_preview && mode == TranscriptionMode::Clean,
            cached: None,
            draft: Vec::new(),
            verified: 0,
        }
    }

    /// Update suggestions for the active segment. Audio features remain valid,
    /// but both the cached transcription and its draft depend on the prompt.
    pub fn replace_terms(&mut self, terms: Vec<String>) {
        if self.terms != terms {
            self.terms = terms;
            if let Some(cached) = self.cached.as_mut() {
                cached.last = None;
            }
            self.draft.clear();
            self.verified = 0;
        }
    }

    /// Return the verified draft token count from the most recent decode call.
    #[must_use]
    pub const fn verified(&self) -> usize {
        self.verified
    }

    /// Access the wrapped backend.
    #[must_use]
    pub const fn backend(&self) -> &B {
        &self.backend
    }

    /// Mutably access the wrapped backend.
    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    fn retry_if_needed(
        &mut self,
        last: DecodedSegment,
        features: &B::Features,
    ) -> Result<DecodedSegment, StreamError> {
        if !last.valid && !self.terms.is_empty() {
            let fallback = self.backend.decode(features, &[], &[])?;
            let mut retried = DecodedSegment::from_raw(&fallback, SegmentStatus::RetriedEmpty);
            // Preserve the primary pass's verified count
            // across empty-dictionary retries (whether recovered or unresolved).
            retried.verified_tokens = self.verified;
            return Ok(retried);
        }
        Ok(last)
    }
}

impl<B: RawBackend> SegmentRecognizer for RetryDecoder<B> {
    fn decode(&mut self, pcm: &[u8], final_decode: bool) -> Result<DecodedSegment, StreamError> {
        self.verified = 0;
        // A preview can become a commit without any further native call.
        if let Err(error) = self.backend.check_active() {
            self.cached = None;
            self.draft.clear();
            self.terms.clear();
            return Err(error);
        }

        if let Some(mut cached) = self.cached.take() {
            if cached.pcm == pcm {
                let decoded = match cached.last.take() {
                    Some(mut hit) => {
                        // Match SegmentDecoder: cache hits report 0 newly verified tokens.
                        hit.verified_tokens = 0;
                        Ok(hit)
                    }
                    None => self
                        .backend
                        .decode(&cached.features, &self.terms, &self.draft)
                        .map(|raw| {
                            let unpacked = DecodedSegment::from_raw(&raw, SegmentStatus::Normal);
                            self.verified = raw.verified;
                            self.draft = if self.verify_preview && unpacked.valid {
                                raw.tokens
                            } else {
                                Vec::new()
                            };
                            unpacked
                        }),
                };
                return match decoded {
                    Ok(last) => {
                        if final_decode {
                            self.draft.clear();
                            self.retry_if_needed(last, &cached.features)
                        } else {
                            cached.last = Some(last.clone());
                            self.cached = Some(cached);
                            Ok(last)
                        }
                    }
                    Err(err) => {
                        self.cached = Some(cached);
                        Err(err)
                    }
                };
            }
            self.cached = Some(cached);
        }

        let features = self.backend.encode(pcm, self.mode)?;
        let draft_slice: &[u32] = if !self.draft.is_empty()
            && self
                .cached
                .as_ref()
                .is_some_and(|cached| pcm.starts_with(&cached.pcm))
        {
            &self.draft
        } else {
            &[]
        };
        // Commit newly encoded features and cache entries only after primary decode succeeds
        // so a failed decode cannot pair stale PCM/results with newer features.
        let raw = self.backend.decode(&features, &self.terms, draft_slice)?;
        let unpacked = DecodedSegment::from_raw(&raw, SegmentStatus::Normal);
        self.verified = raw.verified;
        if final_decode {
            self.draft.clear();
            self.cached = None;
            self.retry_if_needed(unpacked, &features)
        } else {
            self.draft = if self.verify_preview && unpacked.valid {
                raw.tokens
            } else {
                Vec::new()
            };
            if let Some(prev) = self.cached.as_mut() {
                if let Some(suffix) = pcm.strip_prefix(prev.pcm.as_slice()) {
                    prev.pcm.extend_from_slice(suffix);
                } else {
                    prev.pcm.clear();
                    prev.pcm.extend_from_slice(pcm);
                }
                prev.features = features;
                prev.last = Some(unpacked.clone());
            } else {
                self.cached = Some(CachedSegment {
                    pcm: pcm.to_vec(),
                    features,
                    last: Some(unpacked.clone()),
                });
            }
            Ok(unpacked)
        }
    }
}
