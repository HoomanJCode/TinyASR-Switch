# Evaluation and next steps

## What the multilingual checks establish

The CLI can select several candidate languages across one or more local
TinyASR v10 recognizers. The pinned Git tree contains 38 recognition packs.
We checked the catalog names against that tree. We loaded three packs
natively. **Formal accuracy benchmarks are currently limited to Persian/English.**

| Pack loaded | Codes returned by the native API |
|---|---|
| `en-fa` | `en`, `fa` |
| `fr-de` | `fr`, `de` |
| `uz` | `en`, `uz-Latn`, `uz-Latin-Russian`, `uz-Cyrl` |

To exercise the full set of current tests, install these packs and run
the standard Python suite.

    bash scripts/setup.sh en-fa fr-de uz
    python3 -m unittest discover -s tests -v

* All 26 tests passed with these packs. With no native build or models,
  21 tests passed and five native tests skipped. Synthetic detections
  exercise adjacent switches, conflicting votes, weak boundaries and
  empty-span recovery. Mock native calls check model selection, candidate
  order, handle cleanup, and the language and beam sent to the decoder.
* A fresh `bash scripts/setup.sh fr-de` installed the French/German
  recognizer and both shared assets. A later setup can add packs.
  Native silence checks cover the default, four candidates across two
  packs, fixed decoding, and Uzbek script selection. They check routing
  and absence of text on silence. They cannot establish speech accuracy.
* On cached Persian/English clip 92, choosing `fa,en,fr,uz-Cyrl` with
  `--model` paths in the order `uz.tzf`, `en-fa.tzf`, `fr-de.tzf`
  exercised the English decoder in the Uzbek pack and the Persian decoder
  in `en-fa`. The output spans were Persian (0–4.4 s), English (4.4–11.2 s)
  and Persian (11.2–17.017 s). This was a routing check outside the scored runs.

### Three-language speech smoke test

In a separate unscored end-to-end check, we joined the English, French,
German and English speech samples from [whisper-asr-server's pinned samples](https://github.com/wudale/whisper-asr-server/tree/f86a51a04e5c9e6b82dc9f22c01ada4cb8c40c5f/samples)
with 0.4-second silences and converted them to mono 16 kHz PCM16. Using
`--languages en,fr,de` with `en-fa.tzf` and `fr-de.tzf`, the system returned
four nonempty decoded spans in the correct order (en, fr, de, en).
The 20.58-second input yielded boundaries at 5.2, 10.8 and 15.2 seconds.
This verifies actual cross-pack transcription of all three languages,
not just language selection or silence handling. These are concatenated
sample recordings, not a natural multilingual conversation or an accuracy
benchmark. A separate local eSpeak-NG synthetic English/French/German
fixture did not produce text; robust handling of synthetic speech remains
unverified. Audio and output files stay local and ignored.

TinyLID receives the canonical codes in user order. It may return a candidate
even when the spoken language is outside the set. More candidates can change
the probabilities. Variants such as `uz-Cyrl` and `uz-Latn` compete for one
spoken class, so the wrapper requires a single writing preference. It checks
the actual TinyLID classes to allow distinct variants such as Kurdish Sorani
and Kurmanji. Keeping several recognizers loaded also costs memory. We have
no accuracy, memory or latency estimates across the full pack collection.

## Persian/English benchmark protocol

The benchmark uses the original `fa,en` order and explicitly selects
`en-fa.tzf` regardless of other installed packs. The original environment
was Ubuntu x86_64 on an Intel Core i7-4790K with Rust/Cargo 1.93.1 and Python
3.14.4. Both modes use the upstream release build with the v10 C API,
Silero VAD, TinyLID, beam size 4 and two CPU threads.

1. Both modes run detection on the first 30 seconds. If there is no
   detection, the first candidate (`fa`) is the recording language.
   Baseline decodes the whole clip once in that language.
2. Switching uses 2.4 s contexts every 0.4 s. Within a continuous run of
   one alternate, two votes of at least 0.45 must be at most two hops
   apart. Votes for different languages never accumulate together.
   A confirmed run can extend up to two cells per edge at confidence
   0.1 or higher within the run.
3. Each span receives 0.25 s of context on either side where available.
   Only words with midpoints inside the span survive. Empty alternate
   spans revert to the recording language, adjacent equal spans merge,
   and the wrapper decodes the repaired segmentation once more.

The two sets come from [Perle-ai/ASR_Code_Switch](https://huggingface.co/datasets/Perle-ai/ASR_Code_Switch).
Both use mono 16 kHz PCM16 WAV. Row numbers are zero-based. The longer
clips were selected because they include English clauses. All 24 clips
are included and no tuning took place between sets.

| Set | Short English words | Longer English clauses |
|---|---|---|
| Development | 0–5 | 92, 97, 155, 160, 161, 162 |
| Second | 6–11 | 163, 164, 165, 280, 281, 285 |

Scoring lowercases and normalizes text with Unicode NFKC, maps Arabic yeh
and kaf to their Persian forms, replaces zero-width nonjoiners with spaces,
and drops punctuation, symbols and marks. Word error rate (WER) divides
total edit distance by total reference tokens. English matches count the
multiset intersection of ASCII alphabetic tokens per clip. This measure
ignores alignment and cannot assess per-word language identification.

## Persian/English results

| Set | Subset | Baseline WER | Switching WER | Baseline English matches | Switching English matches |
|---|---|---:|---:|---:|---:|
| Development | Short | 33.8% | 33.8% | 0/21 | 0/21 |
| Development | Longer | 48.9% | 30.6% | 13/74 | 48/74 |
| Development | All | 44.2% | 31.5% | 13/95 | 48/95 |
| Second | Short | 30.4% | 30.4% | 0/22 | 0/22 |
| Second | Longer | 43.5% | 12.5% | 13/77 | 65/77 |
| Second | All | 39.4% | 18.2% | 13/99 | 65/99 |

After generalization, all 48 per-clip JSON outputs and both summaries
matched the saved results from the original wrapper except for elapsed
seconds. That includes all text, language labels, word times and segment
boundaries. A separate comparison with commit `77eac65` found identical
spans on 1,000 seeded synthetic Persian/English observation sequences.

End-to-end wall times include model loading in a new subprocess for each
clip. They vary with concurrent work and give no evidence of mobile
performance.

| Set | Original baseline | Original switch | Rerun baseline | Rerun switch |
|---|---:|---:|---:|---:|
| Development | 20.6 s | 29.1 s | 18.6 s | 27.5 s |
| Second | 28.2 s | 34.1 s | 15.8 s | 28.6 s |

The gains came from longer clauses. For example, switching recovered an
English sentence about a race condition that the baseline omitted.
In both short-switch sets, the wrapper still rendered English terms
phonetically in Persian and matched zero English tokens. These selected
samples from one corpus cannot establish dataset-wide performance.

## Why isolated words remain difficult

TinyLID classifies speech in context. A short loanword can be overwhelmed by
surrounding Persian. In earlier tests, isolated word slices produced weak
language confidence and mostly empty English decodes. Word timestamps also
give imprecise cuts. TinyASR conditions encoder features and token choices
on one language. Scores from separate decoders may have different scales.
Requiring sustained evidence and restoring empty switches prevented the
loss of a full Persian phrase in one development example. Neither change
solves isolated-word switching.

## Reproduce the comparison

    bash scripts/setup.sh
    python3 scripts/benchmark.py
    python3 scripts/benchmark.py --validation

For uncached data, add `--download` to each benchmark command to fetch
public metadata and audio with curl and convert audio with FFmpeg.
The script checks the metadata from the dataset's main revision against
SHA256 `84eb8450a23d81229b6f24c99b452f0ff91b83a4db057111e1c3688316d93894`.
Audio, metadata and transcripts remain in ignored directories.

Setup reads the selected compressed model blobs from TinyASR commit
`c2e03f26442ab2e4b9e14c3919a85eede2f86d84`. It verifies each Git blob ID
and also checks these original compressed SHA256 values when applicable.

| File | SHA256 |
|---|---|
| `en-fa.tzf.gz` | `026ec5da9f9eede7619f2c18e1fe2766a389dd6368f998572d2edc7cb9e36411` |
| `silero_vad.onnx.gz` | `4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13` |
| `tinylid.bin.gz` | `3c5a84e8ef21c8245f07a9fe1f3ea2c0bf1366b2a2db7ecc26668d491ecf8e79` |

## Next experiments

1. Collect annotated development and held-out examples for each language
   combination before reporting accuracy. Include monolingual controls,
   isolated terms, names, mixed morphological endings, clauses, noise and pauses.
2. Test aligned acoustic hypotheses and calibrated confidence margins
   against a baseline that preserves ambiguous spans. Evaluate a supplied
   glossary separately from general switching.
3. Investigate joint decoding or fine-tuning separately from the pinned
   dependency. Measure missed utterances, WER by language, token recall,
   CPU, memory and finalization latency before considering streaming or
   Android keyboard integration.
