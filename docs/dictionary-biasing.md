# Teaching a dictation model your vocabulary

[Home](../README.md) · [Usage and tuning](usage.md) · [Inference engine](../engine/README.md)

French technical dictation mixes ordinary sentences with names such as
Kubernetes or Claude Code. On one speaker's recordings, Cohere Transcribe 2
alone spelled 9 of 21 dictionary terms correctly. Favouring those terms while
decoding raised that to 14, without retraining the model.

This page explains what we tried, what we kept and the defect the kept
solution introduced. The experiments ran in December 2026 on one DGX Spark.

## Listing the terms in the context breaks down quickly

The first approach writes the terms in the model's context, before the audio.
It works very well with 12 terms. With 46, it does worse than no list.

| Terms in the context | Spelled correctly | Segments retried without the list |
|---|---:|---:|
| None | 5/8 | 0/10 |
| 12 relevant terms | 8/8 | 0/10 |
| 24 terms | 6/8 | 0/10 |
| 46 terms | 4/8 | 2/10 |

These are ten short synthetic clips in one voice, decoded with a LoRA adapter.

The clearest failure came from a recorded meeting in the public
[SUMM-RE](https://huggingface.co/datasets/linagora/SUMM-RE) corpus. With 23
terms in the context, a 41-word turn came out as 6 words. With no terms, or
only the first 5 or 12, all 41 words came back. Beam search with two or four
beams did not recover them.

## Fine-tuning helped little

We then trained a LoRA adapter on synthetic sentences with technical terms.
Going from 62 to 348 training terms raised exact spellings from 16 to 18 of 24
on voices heard in training. On new voices the score stayed at 22 of 31, and
word errors rose from 27 to 33.

## Favouring the terms while decoding

The current engine changes neither the model nor its context. At each step the
decoder scores every possible token. A prefix tree adds a bonus to the tokens
that start or continue a dictionary term, and takes it back if the term is
abandoned. The tree is adapted from
[NeMo-Speech.cpp](https://github.com/NVIDIA/NeMo-Speech.cpp) and applied to
Cohere's decoder in llama.cpp.

We compared it with the adapter in the complete server, proofreading included,
on 171 clips: three synthetic voices for the technical terms and 48 human
recordings of ordinary French.

| | LoRA, 23 terms | Bias, 23 terms | Bias, 53 terms |
|---|---:|---:|---:|
| Terms of the 23-term dictionary | 46/63 | 48/63 | 49/63 |
| Other technical terms | 42/90 | 52/90 | 71/90 |
| Dictionary terms nobody said | 8 | 7 | 17 |
| Word errors on human voices | 78 | 59 | 65 |

The last column adds 30 of the "other technical terms" to the dictionary.
([Source](https://github.com/robinber/lexis/pull/5))

The bias replaced the adapter. It needs a short dictionary: with 543 terms, the
decoder wrote 65 terms nobody said.

## The trap: "Claude" becomes "Claude Code"

With "Claude Code" in the dictionary, the French for "Claude came by the office"
was written "Claude Code came by the office". Twelve sentences of this kind,
each in three synthetic voices, failed 36 times out of 36.

Abandoning a term refunds the whole bonus it has earned, so continuing it is
worth more with every token. After "Claude", the next tokens received 21.5,
then 29.4 logits. At that level the audio barely matters.

The fix caps the bonus of each token at that of the second token of a term,
about 8.1 logits with the default settings.

| Transcript before proofreading | Without the cap | With the cap |
|---|---:|---:|
| "Claude" written "Claude Code" | 36/36 | 0/36 |
| Terms written but not said, all clips | 48 | 1 |
| Terms found, synthetic clips | 64/77 | 59/77 |
| Terms found, one real speaker | 14/18 | 14/18 |

The cap costs five correct terms on synthetic speech. We accept that loss to
keep unspoken terms out of ordinary sentences.
([Source](https://github.com/robinber/lexis/pull/7))

## Results on a real speaker

The speaker read 41 sentences that were not used for tuning. They contain 21
uses of dictionary terms. These runs predate the cap.

| | Transcript | After proofreading |
|---|---:|---:|
| No dictionary | 9/21 | 9/21 |
| Dictionary | 14/21 | 16/21 |
| Dictionary and replacement pairs | 15/21 | 17/21 |

[Replacement pairs](usage.md#dictionaries-and-options) rewrite spellings the
model always gets wrong in the same way.

The proofreader was Qwen3.5-4B, since replaced by Qwen3.5-9B. It recovered a
few terms but moved away from the exact words. With the dictionary, differences
from the script rose from 28 to 36 of 443 words. Lexis therefore rejects an edit
that changes a number, a version or a slash command.

The median final text arrived 172 ms after the end of speech with that model.
([Source](https://github.com/robinber/lexis/pull/8))

## Limits

- The samples are small, and many clips use synthetic voices.
- Only one real speaker was tested with their own dictionary.
- Everything was measured in French on one machine.
- The tables come from different experiments and term counts. Compare rows
  within a table, not across tables.

[audio.cpp](https://github.com/0xShug0/audio.cpp/pull/1833) and
[cohere-context](https://github.com/rhinos0608/cohere-context) also bias Cohere
models toward a list of terms. If you add a dictionary to a decoder, first test
ordinary sentences that contain the beginning of your terms. That is where ours
failed.

The settings are described in [Tuning](usage.md#tuning), and the implementation
is in [`context_biasing.h`](../engine/csrc/context_biasing.h).
