# TinyASR-Switch

An experimental offline WAV transcriber for [TinyASR](https://github.com/dkaraush/tinyasr)
v10. Choose one language, a pair, or several languages across local recognition
packs. The default remains Persian and English (`fa,en`).

**Formal accuracy benchmarks cover Persian/English; a three-language
English/French/German speech smoke test also passed.** The wrapper
targets phrase-level switches. Isolated English words in Persian speech
remain unresolved.

## Quick start on Linux

Use Python 3.10+, Bash, Git with partial clone support, Rust/Cargo with Rust
2024 support, a C compiler, gzip and sha256sum. FFmpeg is optional for audio
conversion. Inference uses the CPU and Python standard library, runs offline
and does not capture or upload audio.

    bash scripts/setup.sh
    ffmpeg -i recording.m4a -ar 16000 -ac 1 -c:a pcm_s16le recording.wav
    python3 tinyasr_switch.py recording.wav
    python3 tinyasr_switch.py recording.wav --json

Input must be a mono 16 kHz PCM16 WAV of at most ten minutes. The wrapper
reads it into memory. JSON includes the transcript, mode, spans, words and
absolute timestamps in seconds. Language labels identify the decoder used
for a span. Individual words may come from other languages.

## Choose languages and packs

Setup takes **pack names** separated by spaces. Transcription takes **language
codes** separated by commas. For example, install two packs and choose three
languages from them.

    bash scripts/setup.sh --list
    bash scripts/setup.sh en-fa fr-de
    python3 tinyasr_switch.py --list-languages
    python3 tinyasr_switch.py recording.wav --languages fa,en,fr --json

With no arguments, setup installs `en-fa`. Each setup also provides TinyLID
and Silero VAD. Additional runs keep previously installed packs. Setup uses
a sparse Git checkout in ignored `.deps/tinyasr`, verifies each compressed
blob against the pinned tree, checks the original three SHA256 hashes when
applicable, and builds the C API with Cargo offline. It refuses to switch an
existing dependency checkout away from another revision or overwrite tracked
edits. Only the selected recognizers are fetched.

`--list-languages` works without a WAV. Its `available` JSON field shows
exact codes from each local model via `tinyasr_lang_count` and `tinyasr_lang`.
The separate `pack_hints` field comes from [the setup catalog](model_packs.txt)
and is available even before setup. Use these hints to find a missing pack.
The catalog covers the 38 pack names in the pinned tree and draws on the
[upstream demo](https://github.com/dkaraush/tinyasr/blob/c2e03f26442ab2e4b9e14c3919a85eede2f86d84/web/index.html).
Native codes take precedence and may include additional languages.

By default the CLI scans `--base`'s `models/*.tzf` (base defaults to
`.deps/tinyasr`). It tries the packs with the most matching hints first,
breaking ties in favor of `en-fa`, then by filename. It stops when native
metadata covers every requested code. To control routing, repeat `--model`
with local, uncompressed files. This replaces discovery. **The first model
that reports a requested code handles that language.** Shared library, VAD
and TinyLID paths still come from `--base`.

    python3 tinyasr_switch.py recording.wav --languages fr,en,de \
        --model .deps/tinyasr/models/fr-de.tzf \
        --model .deps/tinyasr/models/en-fa.tzf

### Scripts and variants

    bash scripts/setup.sh uz fr-de
    python3 tinyasr_switch.py --list-languages --model .deps/tinyasr/models/uz.tzf --json
    python3 tinyasr_switch.py recording.wav --languages uz-Cyrl,fr,de

Use exact model codes. Matching ignores case and treats `-` and `_` alike.
Output uses the model's spelling. For example, the pinned Uzbek model offers
`en`, `uz-Latn`, `uz-Latin-Russian` and `uz-Cyrl`. Pick one Uzbek spelling.
The bare `uz` is ambiguous and TinyLID hears the same spoken class for all
three variants. The CLI rejects duplicate codes and competing spellings for
one TinyLID class. Distinct spoken classes such as `ku-Sorani` and
`ku-Kurmanji` can be candidates together when their pack is installed.

## Compare modes

| Command options | Behavior |
|---|---|
| `--languages fa,en,fr` | Switch by phrase within the selected set |
| `--languages fa,en,fr --mode baseline` | Detect once and decode the entire recording in that language |
| `--languages fr --mode single` | Force French and skip TinyLID. One candidate alone also skips detection |
| `--mode fr`, `--mode fa` or `--mode en` | Force the given code. If supplied, `--languages` must include it |

The default `switch` mode asks TinyLID to choose among the selected codes
using the first 30 seconds. If detection returns no language, the first
listed code is the fallback. Each window then votes for one candidate.
A switch needs sustained evidence for that same candidate. Weak or mixed
votes alone cannot trigger it. TinyASR v10 decodes one language per span.
Word midpoints determine ownership in padded overlaps. If a switched span
produces no owned words, the wrapper restores the recording language,
merges adjacent equal labels and decodes again. See `--help` for thresholds.

## Measured results for Persian/English only

The two sets each contain six short-switch and six longer-clause clips
selected from the Perle AI corpus. Both use the `en-fa` pack. The baseline
detects once. WER means word error rate, with lower values indicating fewer
errors.

| Set | Subset | Baseline WER | Switching WER | English token matches before → after |
|---|---|---:|---:|---:|
| Development | Short English words | 33.8% | 33.8% | 0/21 → 0/21 |
| Development | Longer English clauses | 48.9% | 30.6% | 13/74 → 48/74 |
| Development | Combined | 44.2% | 31.5% | 13/95 → 48/95 |
| Second | Short English words | 30.4% | 30.4% | 0/22 → 0/22 |
| Second | Longer English clauses | 43.5% | 12.5% | 13/77 → 65/77 |
| Second | Combined | 39.4% | 18.2% | 13/99 → 65/99 |

These small samples from one corpus cannot establish performance on other
speech or language combinations. See [evaluation and limitations](docs/EVALUATION.md)
for methodology, native smoke tests and reproduction details.

    python3 -m unittest discover -s tests -v
    python3 scripts/benchmark.py
    python3 scripts/benchmark.py --validation

The benchmark requires `en-fa` and cached fixtures. To fetch the public
dataset inputs, add `--download` to each benchmark command (requires curl
and FFmpeg). Audio and transcripts stay in ignored `.fixtures/` and `.results/`.

## Dependencies and attribution

* TinyASR, TinyLID and model packs come from pinned upstream
  [c2e03f2](https://github.com/dkaraush/tinyasr/commit/c2e03f26442ab2e4b9e14c3919a85eede2f86d84),
  Apache 2.0 at this revision.
* TinyASR supplies Silero VAD under MIT.
* The [Perle-ai/ASR_Code_Switch](https://huggingface.co/datasets/Perle-ai/ASR_Code_Switch)
  dataset card lists MIT. Benchmark audio is downloaded separately for local evaluation.

This repository contains only the experimental wrapper, tests and documentation.
It does not redistribute upstream weights or third-party audio. Retain all
upstream notices if distributing dependencies in a future release. The wrapper
license is pending owner selection. Upstream dependencies retain their own licenses.
