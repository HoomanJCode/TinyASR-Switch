import array
from contextlib import closing
from itertools import groupby
import unittest
from unittest.mock import Mock, patch

from tinyasr_live import HOP, WINDOW, LiveStream, stream_events, wav_blocks
from tinyasr_models import ROOT, TinyASR

BLOCK = b"\x00\x40" * HOP
SILENCE = (None, 0)
EN, FR, DE = ("en", .8), ("fr", .7), ("de", .9)


def decoder():
    session = Mock()
    session.push.side_effect = lambda pcm: [
        dict(type="partial", open=[], tail=[dict(text="draft", start=0, end=.1)])]
    session.finish.side_effect = lambda: [
        dict(type="commit", words=[dict(text="ok", start=.02, end=.1, join=True)])]
    return session


def fake(votes=(), languages=("en", "fr", "de")):
    engine = Mock(languages=languages)
    engine.detect.side_effect = votes
    engine.session.side_effect = lambda lang: decoder()
    return engine


class LiveTests(unittest.TestCase):
    def test_silence_and_bounded_history(self):
        engine = fake([SILENCE]*40)
        stream = LiveStream(engine)
        for _ in range(40):
            self.assertEqual(stream.push(BLOCK), [])
            self.assertLessEqual(len(stream.recent), WINDOW)
        self.assertEqual(stream.finish(), [])
        self.assertTrue(all(len(c.args[0]) <= WINDOW for c in engine.detect.call_args_list))
        engine.session.assert_not_called()

    def test_mixed_weak_and_silent_votes_reset_confirmation(self):
        votes = [EN, EN, FR, DE, FR, ("fr", .1), FR, SILENCE, DE, DE, DE]
        events = list(stream_events(fake(votes), [BLOCK]*len(votes)))
        changes = [e for e in events if e["type"] == "language"]
        self.assertEqual([(e["language"], e["audio"]) for e in changes],
                         [("en", .8), ("de", 4)])
        self.assertEqual(changes[1]["start"], 2.4)
        commits = [e for e in events if e["type"] == "commit"]
        self.assertEqual([e["words"][0]["start"] for e in commits], [.02, 2.42])
        self.assertEqual([e["eof"] for e in commits], [False, True])
        self.assertTrue(commits[1]["words"][0]["join"])

    def test_uncertain_start_and_short_eof_preserve_audio(self):
        for count in (1, 7):
            with self.subTest(count=count):
                events = list(stream_events(fake([("fr", .01)]*count), [BLOCK]*count))
                self.assertEqual(events[0]["language"], "en")
                self.assertEqual(events[0]["start"], 0)
                self.assertEqual(events[-1]["type"], "commit")

    def test_partition_independent_disjoint_session_audio(self):
        data = b"".join(bytes((0, i))*HOP for i in range(10, 23)) + b"\0\x01"
        votes = [EN]*8 + [FR]*5
        for size in (199, 2*HOP, len(data)):
            engine = fake(votes)
            sessions = [decoder(), decoder()]
            engine.session.side_effect = sessions
            stream = LiveStream(engine)
            events = []
            for i in range(0, len(data), size):
                events.extend(stream.push(data[i:i+size]))
            events.extend(stream.finish())
            self.assertEqual([e["language"] for e in events if e["type"] == "commit"],
                             ["en", "fr"])
            sent = array.array("f", (x for s in sessions for c in s.push.call_args_list
                                     for x in c.args[0]))
            self.assertEqual(sent, array.array("f", (x/128 for x in data[1::2])))
            self.assertEqual(stream.finish(), [])
            with self.assertRaises(RuntimeError):
                stream.push(BLOCK)

    def test_single_skips_lid_rotates_and_clears_draft(self):
        engine = fake(languages=("fr",))
        blank = decoder()
        blank.finish.side_effect = lambda: []
        engine.session.side_effect = [blank, decoder()]
        with patch("tinyasr_live.SESSION_LIMIT", HOP*2):
            events = list(stream_events(engine, [BLOCK]*3))
        engine.detect.assert_not_called()
        self.assertEqual(events[1]["words"][0]["text"], "draft")
        self.assertEqual(events[3]["words"], [])
        self.assertEqual(events[-1]["words"][0]["start"], .82)
        self.assertEqual(sum(e["type"] == "language" for e in events), 1)

    def test_cancel_truncation_and_push_failure_free_session(self):
        for action in ("cancel", "odd", "fail"):
            engine = fake(languages=("en",))
            session = decoder()
            engine.session.side_effect = [session]
            stream = LiveStream(engine)
            stream.push(BLOCK)
            if action == "odd":
                stream.push(b"x")
                with self.assertRaises(ValueError):
                    stream.finish()
            if action == "fail":
                session.push.side_effect = RuntimeError("native error")
                with self.assertRaises(RuntimeError):
                    stream.push(BLOCK)
            stream.close()
            self.assertEqual(stream.finish(), [])
            session.close.assert_called_once()
            session.finish.assert_not_called()

    def test_native_error_paths_and_model_lifetime(self):
        engine = TinyASR.__new__(TinyASR)
        engine._sessions, engine._decoders = set(), {"en": 12}
        engine._handles, engine.lid, engine.lib = [12], None, Mock()
        lib = engine.lib
        lib.tinyasr_session_new.side_effect = [None, 3, 4, 5]
        with self.assertRaises(RuntimeError):
            engine.session("en")
        lib.tinyasr_session_push.return_value = None
        with self.assertRaises(RuntimeError):
            engine.session("en").push(array.array("f", [0]))
        lib.tinyasr_session_finish.return_value = b"bad"
        with self.assertRaises(ValueError):
            engine.session("en").finish()
        session = engine.session("en")
        engine.close()
        session.close()
        self.assertEqual([c.args[0] for c in lib.tinyasr_session_free.call_args_list],
                         [3, 4, 5])
        self.assertEqual(lib.method_calls[-1][0], "tinyasr_free")


class NativeTests(unittest.TestCase):
    base = ROOT/".deps/tinyasr"

    def replay(self, path, languages):
        if not (path.is_file() and (self.base/"target/release/libtinyasr.so").is_file()
                and (self.base/"models/en-fa.tzf").is_file()):
            self.skipTest(f"requires en-fa and cached {path.name}")
        with closing(TinyASR(self.base, 2, languages)) as engine:
            events = list(stream_events(engine, wav_blocks(path)))
        for kind in ("partial", "commit"):
            self.assertTrue(any(e["type"] == kind and e["words"] and not e["eof"]
                                for e in events))
        commits = [e for e in events if e["type"] == "commit"]
        words = [w for e in commits for w in e["words"]]
        self.assertTrue(all(a["end"] <= b["start"] for a, b in zip(words, words[1:])))
        return [lang for lang, _ in groupby(e["language"] for e in commits)]

    def test_persian_english(self):
        order = self.replay(ROOT/".fixtures/092.wav", ("fa", "en"))
        self.assertEqual(order, ["fa", "en", "fa"])

    def test_across_packs(self):
        if not (self.base/"models/fr-de.tzf").is_file():
            self.skipTest("requires fr-de")
        order = self.replay(ROOT/".results/real-en-fr-de.wav", ("en", "fr", "de"))
        self.assertEqual(order, ["en", "fr", "de", "en"])
