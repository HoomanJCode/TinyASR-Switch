# User guide

## Install and choose packs

Use the requirements and quick start in the [project README](../README.md).
The setup script installs `en-fa` by default. List the pinned setup catalog
with `bash scripts/setup.sh --list`, then install one or more pack names:

```sh
bash scripts/setup.sh en-fa fr-de
python3 tinyasr_switch.py --list-languages
```

Pack names are setup arguments separated by spaces. Runtime language codes are
comma-separated and must match codes reported by the model. `model_packs.txt`
contains setup hints; it does not guarantee the native codes of a particular
model. The first listed language is the fallback in multilingual detection.
Setup pins TinyASR v10 source and fetches the requested packs. Once those local
files are installed, inference can run without network access.

## Offline WAV command

```sh
python3 tinyasr_switch.py recording.wav --languages fa,en --json
python3 tinyasr_switch.py recording.wav --languages fr,de --mode baseline
python3 tinyasr_switch.py recording.wav --languages fr --mode single
python3 tinyasr_switch.py recording.wav --mode fr
```

The input must be a mono, 16 kHz, signed PCM16 WAV no longer than ten minutes.
`--mode switch` is the default and detects phrase-level language changes;
`baseline` detects once and uses that decoder for the whole file; `single`
uses one supplied candidate without TinyLID; a code such as `fr` forces that
decoder. If `--languages` accompanies a fixed code, it must include the code.
One candidate also skips detection. Recognition still uses a single decoder
for each span, so a word can be spoken in a different language from its span
label.

The options shown by the current CLI are:

| Option | Meaning |
|---|---|
| `--base PATH` | Dependency directory; defaults to `.deps/tinyasr` |
| `--languages CODES` | Comma-separated candidate codes; defaults to `fa,en` |
| `--model PATH` | Use local uncompressed `.tzf` model; repeat to set priority and replace discovery |
| `--list-languages` | Show native codes from local models and pinned pack hints without a WAV |
| `--mode MODE` | `switch`, `baseline`, `single`, or a fixed language code |
| `--threads N` | CPU thread count, 1 through 16; defaults to 2 |
| `--window SECONDS` | Offline switch detection window, 0.1 through 30 seconds, at least `--hop` |
| `--hop SECONDS` | Offline detection hop, 0.1 through `--window`; defaults to 0.4 |
| `--confidence VALUE` | Offline switch confidence from 0 through 1; defaults to 0.45 |
| `--json` | Print structured JSON rather than transcript text |

The JSON result has top-level `text`, `mode` and `segments`. Each segment has
`start`, `end`, `language` and `words`. Times are absolute seconds from the WAV
start. Each word has `text`, `start`, `end`, `language`, and may include
`join: true` to attach it to the preceding text without a space. The segment
language identifies the decoder used for that span; it is not a per-word
language prediction.

Use repeated `--model` paths when model routing must be explicit. The first
model whose native metadata reports a requested language supplies its decoder.
The shared library, VAD and TinyLID assets still come from `--base`.

## Live PCM and Python API

`tinyasr_live.py` accepts a WAV path for a 1× replay, or raw signed
little-endian PCM16 on stdin when no path is given. Both inputs must be mono
at 16 kHz. It writes one UTF-8 JSON event per line. `--languages`, `--base`,
`--threads`, repeated `--model` and `--confidence` are supported; inspect
`python3 tinyasr_live.py --help` for the exact current help text.

The Python entry points are `tinyasr_switch.load_wav`,
`tinyasr_switch.transcribe_audio` and `tinyasr_switch.render_text` for offline
use, and `tinyasr_live.LiveStream` or `stream_events` for streaming. Model
ownership belongs to `TinyASR`; close the stream before closing its engine.
`LiveStream.push(bytes)` accepts arbitrary byte boundaries and returns events
synchronously. Call `finish()` once for graceful end-of-input; `close()`
cancels and discards buffered speech. Use a single caller per stream. The
[README live section](../README.md#live-transcription) documents draft/commit
handling, timestamps and a complete minimal stream loop.

For offline use from Python, the corresponding minimal flow is:

```python
from contextlib import closing
from tinyasr_models import ROOT, TinyASR
from tinyasr_switch import load_wav, render_text, transcribe_audio

pcm = load_wav("recording.wav")
with closing(TinyASR(ROOT / ".deps/tinyasr", 2, ("fa", "en"))) as engine:
    records = transcribe_audio(pcm, engine)
print(render_text(records))
```

## Troubleshooting

| Message or symptom | Check |
|---|---|
| Missing dependency, C API version, or shared library | Run `bash scripts/setup.sh PACK...` from the repository root. Setup needs Git, Rust/Cargo, a C compiler, gzip and sha256sum; the build is offline after the pinned checkout and blobs are available. |
| No selected model covers a language | Run `python3 tinyasr_switch.py --list-languages`, install a pack named by the setup hints, or pass the correct local `.tzf` using `--model`. Use the exact code reported by native metadata. |
| Ambiguous language variant | Choose one exact script/variant when TinyLID maps multiple codes to the same spoken-language class; alternatively force a single decoder with `--mode CODE`. |
| Unsupported or malformed WAV | Convert to mono 16 kHz signed PCM16 WAV. Offline WAV mode also rejects empty input and files longer than ten minutes. |
| Silence produces no live text | This is expected: multilingual live mode does not open a decoder on silence alone. Forcing one language skips detection but does not guarantee speech recognition. |
| A live partial disappears or changes | `partial.words` replaces the current draft. Save only `commit.words`; clear the draft when a language event changes decoder or the stream is cancelled. |
| No output for a short live utterance | Detection needs recent context and may wait for a second qualifying vote; the final flush can also delay output until EOF. Review the streaming timing caveats in the [evaluation report](EVALUATION.md#live-replay). |

## Validation and benchmark reproduction

The deterministic suite is run with:

```sh
python3 -m unittest discover -s tests -v
```

Some native tests skip unless their model packs and cached audio are present.
The Persian/English benchmark uses the pinned `en-fa` model and cached
fixtures; `python3 scripts/benchmark.py --download` fetches missing public
dataset inputs and needs `curl` and FFmpeg. The second set uses
`python3 scripts/benchmark.py --validation --download`. Files are written to
ignored `.fixtures/` and `.results/` directories. See the [evaluation report](EVALUATION.md)
for the recorded environment, dataset rows, scoring rules and limits of the
reported measurements.
