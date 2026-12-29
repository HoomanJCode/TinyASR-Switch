"""Experimental offline Persian-English language segmentation around TinyASR v10."""
import argparse
import array
import ctypes as C
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
import wave

RATE = 16000
ROOT = Path(__file__).resolve().parent
LANGUAGES = ("fa", "en")


@dataclass(frozen=True)
class Segment:
    start: int
    end: int
    language: str


def segment_audio(pcm, detect, fallback="fa", window=2.4, hop=0.4,
                  confidence=0.45, min_cells=2):
    """Classify overlapping contexts and retain the recording-level language
    unless there is sustained evidence of the other language.

    Weak evidence may extend a confirmed switch by at most two windows.
    Silence/ambiguous regions cannot independently trigger a switch.
    """
    if not pcm:
        return []
    step = max(1, round(hop * RATE))
    half = max(1, round(window * RATE / 2))
    observations = []
    for left in range(0, len(pcm), step):
        center = (left + min(len(pcm), left + step)) // 2
        observations.append(
            detect(pcm[max(0, center-half):min(len(pcm), center+half)]))
    labels = [fallback] * len(observations)
    alternate = "en" if fallback == "fa" else "fa"
    i = 0
    while i < len(observations):
        j = i
        while j < len(observations) and observations[j][0] == alternate:
            j += 1
        if j == i:
            i += 1
            continue
        strong = [k for k in range(i,j) if observations[k][1] >= confidence]
        if len(strong) >= min_cells and any(
                y-x <= 2 for x,y in zip(strong,strong[1:])):
            left, right = strong[0], strong[-1]+1
            for _ in range(2):
                if left > i and observations[left-1][1] >= 0.1:
                    left -= 1
                if right < j and observations[right][1] >= 0.1:
                    right += 1
            labels[left:right] = [alternate] * (right-left)
        i = j
    result = []
    for i, lang in enumerate(labels):
        left = i * step
        right = min(len(pcm), left + step)
        if result and result[-1].language == lang:
            previous = result.pop()
            result.append(Segment(previous.start, right, lang))
        else:
            result.append(Segment(left, right, lang))
    return result


class TinyASR:
    def __init__(self, base, threads):
        self.lib = C.CDLL(str(base / "target/release/libtinyasr.so"))
        self.model = self.lid = None
        self._bind()
        if self.lib.tinyasr_version() != 10:
            raise RuntimeError("Expected TinyASR C API version 10; run scripts/setup.sh")
        models = base / "models"
        err = C.create_string_buffer(1024)
        try:
            self.model = self.lib.tinyasr_load_file(
                str(models / "en-fa.tzf").encode(),
                str(models / "silero_vad.onnx").encode(), err, len(err))
            if not self.model:
                raise RuntimeError(err.value.decode(errors="replace"))
            lid_bytes = (models / "tinylid.bin").read_bytes()
            self.lid = self.lib.tinylid_load(lid_bytes, len(lid_bytes))
            if not self.lid:
                raise RuntimeError("TinyLID model rejected")
            vad = (models / "silero_vad.onnx").read_bytes()
            if self.lib.tinylid_set_vad(self.lid, vad, len(vad)) != 0:
                raise RuntimeError("TinyLID VAD model rejected")
            self.lib.tinyasr_set_threads(self.model, threads)
            self.lib.tinylid_set_threads(self.lid, threads)
            codes = {
                self.lib.tinyasr_lang(self.model, i).decode()
                for i in range(self.lib.tinyasr_lang_count(self.model))
            }
            if not set(LANGUAGES) <= codes:
                raise RuntimeError(f"Expected bilingual model, got {codes}")
        except BaseException:
            self.close()
            raise

    def _bind(self):
        p, s, n, u, i = C.c_void_p, C.c_char_p, C.c_size_t, C.c_uint32, C.c_int32
        f = C.POINTER(C.c_float)
        declarations = {
            "tinyasr_version": (u, []),
            "tinyasr_load_file": (p, [s,s,p,n]),
            "tinyasr_free": (None, [p]),
            "tinyasr_set_threads": (None, [p,u]),
            "tinyasr_lang_count": (u, [p]),
            "tinyasr_lang": (s, [p,u]),
            "tinylid_load": (p, [s,n]),
            "tinylid_free": (None, [p]),
            "tinylid_set_vad": (i, [p,s,n]),
            "tinylid_set_threads": (None, [p,u]),
            "tinylid_detect": (i, [p,f,n,s,p,n,f]),
            "tinyasr_file_new": (p, [p,s,u,p,n]),
            "tinyasr_file_push": (None, [p,f,n]),
            "tinyasr_file_finish": (None, [p]),
            "tinyasr_file_next": (s, [p]),
            "tinyasr_file_free": (None, [p]),
        }
        for name, (restype, argtypes) in declarations.items():
            fn = getattr(self.lib, name)
            fn.restype, fn.argtypes = restype, argtypes

    def close(self):
        if self.lid:
            self.lib.tinylid_free(self.lid)
            self.lid = None
        if self.model:
            self.lib.tinyasr_free(self.model)
            self.model = None

    @staticmethod
    def _float_buffer(pcm):
        return (C.c_float * len(pcm)).from_buffer_copy(pcm)

    def detect(self, pcm):
        if not pcm:
            return None, 0.0
        data = self._float_buffer(pcm)
        lang = C.create_string_buffer(32)
        prob = C.c_float()
        rc = self.lib.tinylid_detect(self.lid, data, len(data),
                                     b"fa,en", lang, len(lang), C.byref(prob))
        if rc < 0:
            raise RuntimeError("TinyLID detection failed")
        return (lang.value.decode(), prob.value) if rc == 1 else (None, 0.0)

    def transcribe(self, pcm, language):
        if not pcm:
            return []
        err = C.create_string_buffer(1024)
        file = self.lib.tinyasr_file_new(self.model, language.encode(), 4, err, len(err))
        if not file:
            raise RuntimeError(err.value.decode(errors="replace"))
        words = []
        def drain():
            while (chunk := self.lib.tinyasr_file_next(file)) is not None:
                words.extend(json.loads(chunk))
        try:
            for start in range(0, len(pcm), RATE//2):
                block = pcm[start:start+RATE//2]
                self.lib.tinyasr_file_push(file, self._float_buffer(block), len(block))
                drain()
            self.lib.tinyasr_file_finish(file)
            drain()
            return words
        finally:
            self.lib.tinyasr_file_free(file)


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--base", type=Path, default=ROOT/".deps/tinyasr")
    parser.add_argument("--mode", choices=["switch","baseline","fa","en"], default="switch")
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
    engine = None
    try:
        pcm = load_wav(args.wav)
        if not pcm:
            raise ValueError("Empty file")
        engine = TinyASR(args.base, args.threads)
        first = engine.detect(pcm[:RATE*30])[0] or "fa"
        if args.mode == "switch":
            segments = segment_audio(pcm, engine.detect, first, args.window,
                                     args.hop, args.confidence)
        else:
            segments = [Segment(0, len(pcm), first if args.mode == "baseline" else args.mode)]
        records = decode_segments(pcm, segments, engine.transcribe)
        if args.mode == "switch" and any(
                not record["words"] and record["language"] != first
                for record in records):
            # Replace just unproductive switched spans with baseline language.
            segments = [
                Segment(seg.start, seg.end, first)
                if not record["words"] and seg.language != first else seg
                for seg, record in zip(segments, records)
            ]
            merged = []
            for seg in segments:
                if merged and merged[-1].language == seg.language:
                    merged[-1] = Segment(merged[-1].start, seg.end, seg.language)
                else:
                    merged.append(seg)
            records = decode_segments(pcm, merged, engine.transcribe)
        output = {"text": render_text(records), "mode": args.mode, "segments": records}
        print(json.dumps(output, ensure_ascii=False, indent=2) if args.json else output["text"])
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    finally:
        if engine:
            engine.close()


if __name__ == "__main__":
    main()
