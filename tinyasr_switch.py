"""Experimental offline phrase-level language switching with TinyASR v10."""
import argparse
import array
from contextlib import closing
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
import wave

from tinyasr_models import (DEFAULT_LANGUAGES, RATE, ROOT, TinyASR, code_key,
                            pack_hints, parse_languages)

MODES = ("switch", "baseline", "single")


@dataclass(frozen=True)
class Segment:
    start: int
    end: int
    language: str


def merge_segments(segments):
    merged = []
    for seg in segments:
        if merged and merged[-1].language == seg.language and merged[-1].end == seg.start:
            merged[-1] = Segment(merged[-1].start, seg.end, seg.language)
        else:
            merged.append(seg)
    return merged


def segment_audio(pcm, detect, fallback=None, window=2.4, hop=0.4,
                  confidence=0.45, min_cells=2, *, languages=DEFAULT_LANGUAGES):
    """Classify overlapping contexts and retain the recording-level language
    unless there is sustained evidence within a run of one other language.

    Weak evidence may extend a confirmed switch by at most two windows.
    Silence/ambiguous regions cannot independently trigger a switch.
    """
    if not pcm:
        return []
    if not languages or (fallback is not None and fallback not in languages):
        raise ValueError("The fallback must be a selected language")
    fallback = fallback or languages[0]
    alternates = set(languages) - {fallback}
    if not alternates:
        return [Segment(0, len(pcm), fallback)]
    step = max(1, round(hop * RATE))
    half = max(1, round(window * RATE / 2))
    observations = []
    for left in range(0, len(pcm), step):
        center = (left + min(len(pcm), left + step)) // 2
        observations.append(
            detect(pcm[max(0, center-half):min(len(pcm), center+half)]))
    labels = [fallback] * len(observations)
    i = 0
    while i < len(observations):
        alternate = observations[i][0]
        if alternate not in alternates:
            i += 1
            continue
        j = i + 1
        while j < len(observations) and observations[j][0] == alternate:
            j += 1
        strong = [k for k in range(i, j) if observations[k][1] >= confidence]
        if len(strong) >= min_cells and any(
                y-x <= 2 for x, y in zip(strong, strong[1:])):
            left, right = strong[0], strong[-1]+1
            for _ in range(2):
                if left > i and observations[left-1][1] >= 0.1:
                    left -= 1
                if right < j and observations[right][1] >= 0.1:
                    right += 1
            labels[left:right] = [alternate] * (right-left)
        i = j
    return merge_segments(Segment(i * step, min(len(pcm), (i + 1) * step), lang)
                          for i, lang in enumerate(labels))


def load_wav(path):
    with wave.open(str(path), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (RATE,1,2):
            raise ValueError("Convert to mono 16 kHz signed 16-bit PCM WAV using ffmpeg")
        if wav.getnframes() > RATE * 600:
            raise ValueError("Prototype is limited to 10-minute WAV files")
        samples = array.array("h", wav.readframes(wav.getnframes()))
    if sys.byteorder != "little":
        samples.byteswap()
    return array.array("f", (sample/32768.0 for sample in samples))


def decode_segments(pcm, segments, transcribe, padding=0.25):
    """Decode context around each span, then filter by word midpoint ownership."""
    records = []
    pad = round(RATE * padding)
    for seg in segments:
        lo, hi = max(0, seg.start-pad), min(len(pcm), seg.end+pad)
        words = []
        for word in transcribe(pcm[lo:hi], seg.language):
            start = float(word["start"]) + lo/RATE
            end = float(word["end"]) + lo/RATE
            center = (start + end)/2
            if seg.start/RATE <= center < seg.end/RATE:
                words.append({"text": word["text"],
                              "start": round(max(0, start), 3),
                              "end": round(min(len(pcm)/RATE, end), 3),
                              "language": seg.language,
                              **({"join": True} if word.get("join") else {})})
        records.append({"start": seg.start/RATE, "end": seg.end/RATE,
                        "language": seg.language, "words": words})
    return records


def render_text(records):
    text = ""
    for record in records:
        for word in record["words"]:
            if text and not word.get("join"):
                text += " "
            text += word["text"]
    return text


def transcribe_audio(pcm, engine, mode="switch", window=2.4, hop=0.4, confidence=0.45):
    languages = engine.languages
    if mode not in MODES:
        first = next(c for c in languages if code_key(c) == code_key(mode))
    elif len(languages) == 1:
        first = languages[0]
    else:
        first = engine.detect(pcm[:RATE*30])[0] or languages[0]
    if mode != "switch" or len(languages) == 1:
        return decode_segments(pcm, [Segment(0, len(pcm), first)], engine.transcribe)

    segments = segment_audio(pcm, engine.detect, first, window, hop, confidence,
                             languages=languages)
    records = decode_segments(pcm, segments, engine.transcribe)
    # Restore just the unproductive switches. Redecode after merging so the
    # fallback recognizer gets continuous context across the old boundaries.
    repaired = [
        Segment(seg.start, seg.end, first) if not record["words"] else seg
        for seg, record in zip(segments, records)
    ]
    if repaired != segments:
        records = decode_segments(pcm, merge_segments(repaired), engine.transcribe)
    return records


def list_languages(engine, as_json):
    hints = pack_hints()
    if as_json:
        print(json.dumps({"available": engine.available, "pack_hints": hints},
                         ensure_ascii=False, indent=2))
        return
    print("Available languages (native model codes)")
    for path, codes in engine.available.items():
        print(f"  {path}  {', '.join(codes)}")
    if not engine.available:
        print("  No local models. Run bash scripts/setup.sh [PACK ...]")
    print("Pinned packs (language hints for setup)")
    for name, codes in hints.items():
        print(f"  {name}  {', '.join(codes)}")


def language_options(args):
    mode = args.mode[0].strip() if args.mode else "switch"
    languages = parse_languages(args.languages[0]) if args.languages else DEFAULT_LANGUAGES
    if mode == "single" and len(languages) != 1:
        raise ValueError("--mode single requires exactly one --languages code")
    if mode not in MODES:
        fixed = parse_languages(mode)
        if len(fixed) != 1:
            raise ValueError("--mode takes one fixed code, switch, baseline or single")
        if not args.languages:
            languages = fixed
        elif code_key(mode) not in map(code_key, languages):
            raise ValueError("The fixed --mode code must be selected by --languages")
    return mode, languages


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("wav", type=Path, nargs="?")
    parser.add_argument("--base", type=Path, default=ROOT/".deps/tinyasr")
    parser.add_argument("--languages", action="append", metavar="CODES",
                        help="Comma-separated codes. First is the fallback (default fa,en)")
    parser.add_argument("--model", type=Path, action="append", metavar="PATH",
                        help="Local .tzf instead of discovery. Repeat in priority order")
    parser.add_argument("--list-languages", action="store_true",
                        help="Inspect local models and show pinned packs without a WAV")
    parser.add_argument("--mode", action="append", metavar="MODE",
                        help="switch (default), baseline (detect once), single "
                             "(one --languages code), or a fixed code such as fr")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--window", type=float, default=2.4)
    parser.add_argument("--hop", type=float, default=0.4)
    parser.add_argument("--confidence", type=float, default=0.45)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if not (1 <= args.threads <= 16 and math.isfinite(args.window)
            and math.isfinite(args.hop) and 0.1 <= args.hop <= args.window <= 30
            and 0 <= args.confidence <= 1):
        parser.error("Use 1–16 threads, 0.1 <= hop <= window <= 30, confidence in [0,1]")
    if len(args.languages or []) > 1 or len(args.mode or []) > 1:
        parser.error("Specify --languages and --mode at most once each")
    if args.list_languages and (args.wav or args.mode or args.languages):
        parser.error("--list-languages cannot be combined with a WAV, --languages or --mode")
    if not args.list_languages and not args.wav:
        parser.error("Provide a WAV or use --list-languages")

    try:
        if args.list_languages:
            with closing(TinyASR(args.base, args.threads, (), args.model)) as engine:
                list_languages(engine, args.json)
            return
        mode, languages = language_options(args)
        pcm = load_wav(args.wav)
        if not pcm:
            raise ValueError("Empty file")
        with closing(TinyASR(args.base, args.threads, languages, args.model,
                             forced=mode not in MODES)) as engine:
            records = transcribe_audio(pcm, engine, mode, args.window, args.hop, args.confidence)
        output = {"text": render_text(records), "mode": mode, "segments": records}
        print(json.dumps(output, ensure_ascii=False, indent=2) if args.json else output["text"])
    except (OSError, ValueError, RuntimeError, wave.Error, EOFError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
