# TinyASR-Switch

An experimental, completely local Persian–English code-switching transcription
wrapper for [TinyASR](https://github.com/dkaraush/tinyasr). The goal is to preserve
Persian in Persian script and English in Latin script without requiring the user
to change languages while speaking.

**Status:** working offline file-transcription prototype with phrase-level
switching. Single-word switching is **not solved**. It is not a keyboard,
streaming engine, translation service, or new trained ASR model.

## Why this project?

The pinned upstream C API v10 requires a single language for each recognition.
The bilingual `en-fa` pack has both languages, but each decoder is
language-conditioned. TinyLID identifies spoken language from an audio span;
it is not a word-level code-switch detector.

We load the bilingual model once, identify overlapping language windows,
keep the initial dominant language unless sustained evidence supports a change,
and use the appropriate TinyASR decoder for each span. Timestamp ownership
helps avoid duplicated overlap. Empty alternate-language decoding falls back
to the recording-level language. This is separate code; upstream is unchanged.

## Run on Linux

Requirements: Python 3.10+, Git, Rust/Cargo with Rust 2024 support, C compiler,
gzip. FFmpeg is optional for converting recordings. No Python dependencies,
GPU, API key, or network access during inference.

    bash scripts/setup.sh
    ffmpeg -i recording.m4a -ar 16000 -ac 1 -c:a pcm_s16le recording.wav
    python3 tinyasr_switch.py recording.wav
    python3 tinyasr_switch.py recording.wav --json

Setup downloads pinned source and three model files into ignored `.deps/`.
On the development PC this has already been done. Do not run setup on a
modified dependency checkout you wish to preserve.

Compare the same recording with single-language decoding:

    python3 tinyasr_switch.py recording.wav --mode baseline
    python3 tinyasr_switch.py recording.wav --mode fa
    python3 tinyasr_switch.py recording.wav --mode en

Adjust experimental window, hop and confidence with `--help`. JSON contains
the detected span language, word text, and absolute timestamps. A span label
does not guarantee that each of its words is actually in that language.
The prototype reads up to ten minutes of mono 16 kHz PCM16 WAV into memory.
No recording is uploaded or captured automatically.

## Initial results

Initial development set: six short-word-switch recordings and six longer-clause-switch recordings
from the public Perle AI code-switching benchmark:

| Subset | Single-language WER | Switching WER | English token matches before → after |
|---|---:|---:|---:|
| Short English words | 33.8% | 33.8% | 0/21 → 0/21 |
| Longer English clauses | 48.9% | 30.6% | 13/74 → 48/74 |
| Combined | 44.2% | 31.5% | 13/95 → 48/95 |

A second set of twelve different recordings, evaluated without tuning the algorithm, yielded:

| Subset | Single-language WER | Switching WER | English token matches before → after |
|---|---:|---:|---:|
| Short English words | 30.4% | 30.4% | 0/22 → 0/22 |
| Longer English clauses | 43.5% | 12.5% | 13/77 → 65/77 |
| Combined | 39.4% | 18.2% | 13/99 → 65/99 |

These are small, selected samples from one corpus, **not an independent accuracy
benchmark or guarantee**. The first six clips contain the task's hardest
single-word switches. The longer clips were selected because they include
English clauses. See [evaluation and next steps](docs/EVALUATION.md).

    python3 -m unittest discover -s tests -v
    python3 scripts/benchmark.py --download
    python3 scripts/benchmark.py --download --validation

Benchmark inputs and output transcripts remain under ignored folders. The
download option fetches public dataset files; inference itself is local.

## Dependencies and attribution

* TinyASR, TinyLID and the en-fa model: pinned upstream
  [c2e03f2](https://github.com/dkaraush/tinyasr/commit/c2e03f26442ab2e4b9e14c3919a85eede2f86d84),
  Apache 2.0 at this revision.
* Silero VAD: MIT, supplied through TinyASR.
* Benchmark: [Perle-ai/ASR_Code_Switch](https://huggingface.co/datasets/Perle-ai/ASR_Code_Switch)
  (dataset card lists MIT); only downloaded for local evaluation, not bundled.

This repository contains only the experimental wrapper, tests and documentation.
It does not redistribute upstream weights or third-party audio. Retain all
upstream notices if distributing dependencies in a future release. The wrapper
license is pending owner selection; upstream dependencies retain their own licenses.
