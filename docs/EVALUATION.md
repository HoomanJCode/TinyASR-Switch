# Evaluation and next steps

## What we verified

* Ubuntu x86_64, Intel Core i7-4790K; Rust/Cargo 1.93.1; Python 3.14.4.
* Upstream revision c2e03f26442ab2e4b9e14c3919a85eede2f86d84, API v10.
* Release build with the C API and linked shared library successfully loaded
  the original bilingual pack, TinyLID, and Silero VAD. Both modes use the
  same model, beam size 4 and two CPU threads.
* Eight tests pass, including the native CLI silence test and invalid/empty input tests. The documented setup script was rerun successfully.
* Real development recordings: first six Persian-English metadata rows
  (0–5) and six selected longer-clause rows (92, 97, 155, 160, 161, 162),
  converted to mono 16 kHz PCM16. All twelve are reported.
* Normalization: Unicode NFKC, casefold-like lowercase, Persian yeh/kaf,
  zero-width nonjoiner to space, punctuation and marks removed. WER is
  total edit distance divided by total reference tokens. English recall
  is multiset intersection of ASCII alphabetic tokens, not aligned
  per-word language-identification accuracy.
* End-to-end subprocess wall time (model loading included): 20.6s for
  baseline, 29.1s for switching over all twelve clips. No mobile benchmark.
* In an example, the single-language decoder omitted an entire English
  race-condition sentence. The wrapper recovered that English sentence
  and surrounding Persian. It still missed some words in other examples.
* Short English words remained phonetic Persian transcriptions. Isolated
  word-slice tests showed weak language confidence and mostly empty English
  decoding. The first naïve algorithm even lost a whole Persian phrase;
  sustained independent switch evidence and empty-span fallback fixed
  that specific regression in the development sample.

## Second evaluation (no tuning)

The second set uses different rows: short-switch 6–11 and longer-clause
163, 164, 165, 280, 281, 285. The existing model and segmentation algorithm
were unchanged after the first evaluation. This remains a small selected
subset of the same corpus, not evidence of dataset-wide generalization.

| Subset | Baseline WER | Switching WER | Baseline English matches | Switching English matches |
|---|---:|---:|---:|---:|
| Short | 30.4% | 30.4% | 0/22 | 0/22 |
| Longer | 43.5% | 12.5% | 13/77 | 65/77 |
| All | 39.4% | 18.2% | 13/99 | 65/99 |

Wall times: baseline 28.2s; switching 34.1s, including model loading per
clip. Timing is illustrative only (one initial outlier and concurrent
local work). No mobile performance inference. All twelve results are
included; no sample was dropped. Single-word English terms remain
unresolved in the second set as well.

## Why the short-word problem is different

TinyLID is a spoken-language classifier trained on utterance context. A
short loanword surrounded by Persian cannot always be identified from a
window or a short isolated word. Cutting at model word timestamps is
imprecise. The native recognizer applies a language vector to encoder
features and restricts the available token block by language. Comparing
simple confidence scores from separate language-conditioned decoders is
not necessarily calibrated across languages. Hence changing the session
language on every weak prediction is not a robust solution.

## Next experimental milestones

1. Build a larger human-annotated Persian-English evaluation set with
   separate development and held-out examples. Include single English
   technical terms, acronyms and names, mixed morphological endings,
   longer switches, monolingual control speech, noise and pauses.
2. Compare stronger word/phrase language evidence: language-specific
   acoustic hypotheses on overlapping spans with word alignment and a
   learned/validated confidence margin. Preserve the baseline transcript
   for ambiguous spans, not simply the most confident language label.
3. Investigate joint bilingual token decoding through the Rust model's
   language-conditioned encoder and decoder. Explore a bilingual
   language-switch-aware model or fine-tuning if joint decoding is not
   viable. Do not assume the existing monolingual token logits are
   comparable across languages. Keep a separate branch/patch, not a
   modified hidden dependency.
4. An optional, explicitly supplied technical glossary could restore
   spelling of known terms when acoustic evidence is insufficient, but
   this is not true general-purpose code-switching. Evaluate it separately.
5. Require a clear increase in held-out English token recall without
   material Persian WER degradation, no missing utterances, and measured
   CPU/memory/finalization latency. Only then add streaming and Android
   IME integration. Do not claim single-word support before passing these
   tests.

The local benchmark script is reproducible and is intended for exploration.
Its metadata was obtained from the public dataset's main revision at the
time of testing; the expected metadata SHA256 is
84eb8450a23d81229b6f24c99b452f0ff91b83a4db057111e1c3688316d93894.
Raw audio, metadata and transcripts are not part of the project.

## Original compressed model SHA256

- en-fa.tzf.gz: 026ec5da9f9eede7619f2c18e1fe2766a389dd6368f998572d2edc7cb9e36411
- silero_vad.onnx.gz: 4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13
- tinylid.bin.gz: 3c5a84e8ef21c8245f07a9fe1f3ea2c0bf1366b2a2db7ecc26668d491ecf8e79
