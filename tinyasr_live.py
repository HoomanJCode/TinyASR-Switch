"""Stream mono 16 kHz PCM16LE (stdin) or replay a WAV at 1x. Emit NDJSON."""
import argparse
import array
from contextlib import closing
import json
from pathlib import Path
import sys
import time
import wave

from tinyasr_models import RATE, ROOT, TinyASR, parse_languages

HOP = RATE * 2 // 5
WINDOW = 6 * HOP
SESSION_LIMIT = 60 * RATE


def speech_cut(pcm):
    """Split near the first winning window's center, preferring a pause."""
    target = len(pcm) - WINDOW // 2 - HOP
    frame = RATE // 25
    best = None
    quiet = 0
    # Ignore the newest 0.8 s (the evidence for the new language).
    for end in range(frame, len(pcm) - 2*HOP + 1, frame):
        if max(map(abs, pcm[end-frame:end])) < 0.01:
            quiet += frame
            if quiet >= 4 * frame:
                mid = end - quiet // 2
                best = max(best or (), (quiet, -abs(mid-target), mid))
        else:
            quiet = 0
    return best[2] if best else max(0, target)


class LiveStream:
    """Single caller, borrowed TinyASR engine. push(bytes) and finish() return events."""

    def __init__(self, engine, confidence=0.2):
        if not engine.languages or not 0 <= confidence <= 1:
            raise ValueError("Select languages and a confidence in [0,1]")
        self.engine = engine
        self.confidence = confidence
        self.single = len(engine.languages) == 1
        self.language = self.vote = self.session = None
        self.partial = self.closed = False
        self.onset = None
        self.raw = bytearray()
        self.recent = array.array("f")
        self.received = self.sent = self.origin = 0

    def close(self):
        """Cancel without flushing. A graceful stop calls finish() instead."""
        if self.session:
            self.session.close()
            self.session = None
        self.closed = True
        self.partial = False
        self.raw.clear()
        del self.recent[:]

    def _event(self, kind, **data):
        return dict(type=kind, language=self.language, audio=self.received/RATE, **data)

    def _translate(self, events):
        for event in events:
            kind = event["type"]
            if kind == "eou":
                continue
            if kind == "partial":
                words = event["open"] + event["tail"]
                if not words and not self.partial:
                    continue
                self.partial = bool(words)
            elif kind == "commit":
                words = event["words"]
                self.partial = False
            else:
                raise RuntimeError(f"Unexpected session event {kind}")
            for w in words:
                for key in ("start", "end"):
                    sample = self.origin + round(w[key] * RATE)
                    w[key] = min(self.sent, max(self.origin, sample)) / RATE
            yield self._event(kind, words=words)

    def _end(self):
        if self.session:
            yield from self._translate(self.session.finish())
            self.session = None
        if self.partial:
            self.partial = False
            yield self._event("partial", words=[])

    def _send(self, end):
        # Disjoint ranges: no old-session audio is replayed to a new decoder.
        while self.sent < end:
            if not self.session:
                self.origin = self.sent
                self.session = self.engine.session(self.language)
            limit = self.origin + SESSION_LIMIT
            start = self.received - len(self.recent)
            stop = min(limit, end)
            block = self.recent[self.sent-start:stop-start]
            self.sent = stop
            yield from self._translate(self.session.push(block))
            if self.sent == limit:
                # Bound even native state that has never seen an utterance end.
                yield from self._end()

    def _step(self, final=False):
        samples = array.array("h", self.raw)
        self.raw.clear()
        if sys.byteorder != "little":
            samples.byteswap()
        self.recent.extend(x / 32768 for x in samples)
        self.received += len(samples)
        if not self.received:
            return

        if self.single:
            code = self.engine.languages[0]
        elif samples and (not final or not self.language):
            detected, score = self.engine.detect(self.recent[-WINDOW:])
            vote = detected if score >= self.confidence else None
            code = vote if vote and vote == self.vote else None
            self.vote = vote
            # Keep pre-roll during uncertainty. Silence alone never opens
            # a decoder. Weak speech eventually gets the first candidate.
            if detected and self.onset is None:
                self.onset = self.received - len(samples)
        else:
            code = None

        if not self.language and not code and self.onset is not None:
            if final or self.received - self.onset >= WINDOW:
                code = self.engine.languages[0]
        if code and code != self.language:
            if self.language:
                cut = self.received - len(self.recent) + speech_cut(self.recent)
                yield from self._send(max(self.sent, cut))
                yield from self._end()
            self.language = code
            yield self._event("language", start=self.sent/RATE)

        end = self.received if self.single or final else max(0, self.received - WINDOW)
        if self.language:
            yield from self._send(end)
        else:
            self.sent = end
        if self.single:
            del self.recent[:]
        else:
            del self.recent[:-WINDOW]

    def push(self, data):
        if self.closed:
            raise RuntimeError("Stream closed")
        events = []
        try:
            view = memoryview(data).cast("B")
            while view:
                n = min(len(view), 2*HOP - len(self.raw))
                self.raw.extend(view[:n])
                view = view[n:]
                if len(self.raw) == 2*HOP:
                    events.extend(self._step())
            return events
        except BaseException:
            self.close()
            raise

    def finish(self):
        if self.closed:
            return []
        try:
            if len(self.raw) % 2:
                raise ValueError("Truncated PCM16 sample")
            events = list(self._step(final=True))
            events.extend(self._end())
            return events
        finally:
            self.close()


def wav_blocks(path):
    with wave.open(str(path), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (RATE, 1, 2):
            raise ValueError("Expected mono 16 kHz PCM16 WAV")
        while data := wav.readframes(RATE//10):
            yield data
        if wav.tell() != wav.getnframes():
            raise ValueError("Truncated WAV")


def raw_blocks(source):
    while data := source.read1(RATE//5):
        yield data


def stream_events(engine, blocks, *, paced=False, confidence=0.2):
    """Consume bounded blocks synchronously. elapsed excludes engine setup."""
    with closing(LiveStream(engine, confidence)) as stream:
        start = time.monotonic()
        size = 0
        for data in blocks:
            size += len(data)
            if paced:
                time.sleep(max(0, start + size/(2*RATE) - time.monotonic()))
            for event in stream.push(data):
                yield dict(event, elapsed=round(time.monotonic()-start, 3), eof=False)
        for event in stream.finish():
            yield dict(event, elapsed=round(time.monotonic()-start, 3), eof=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("wav", type=Path, nargs="?", help="1x WAV replay (omit for raw stdin)")
    p.add_argument("--languages", default="fa,en")
    p.add_argument("--base", type=Path, default=ROOT/".deps/tinyasr")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--model", type=Path, action="append")
    p.add_argument("--confidence", type=float, default=0.2)
    a = p.parse_args(argv)
    try:
        if not 1 <= a.threads <= 16:
            raise ValueError("Use 1–16 threads")
        blocks = wav_blocks(a.wav) if a.wav else raw_blocks(sys.stdin.buffer)
        with closing(TinyASR(a.base, a.threads, parse_languages(a.languages), a.model)) as engine:
            for event in stream_events(engine, blocks, paced=bool(a.wav), confidence=a.confidence):
                print(json.dumps(event, ensure_ascii=False), flush=True)
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, RuntimeError, wave.Error, EOFError) as exc:
        p.exit(1, f"Error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
