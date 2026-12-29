import array
import unittest
from unittest.mock import Mock

from tinyasr_switch import (RATE, Segment, segment_audio, decode_segments,
                            render_text, transcribe_audio)


class SwitchTests(unittest.TestCase):
    def test_long_switches(self):
        pcm = [1]*RATE*3 + [-1]*RATE*3 + [1]*RATE*3
        def detect(xs):
            return ("fa" if sum(xs)>=0 else "en", 1.0)
        spans = segment_audio(pcm, detect)
        self.assertEqual([x.language for x in spans], ["fa","en","fa"])
        self.assertEqual(spans[0].start,0)
        self.assertEqual(spans[-1].end,len(pcm))
        for a,b in zip(spans, spans[1:]):
            self.assertEqual(a.end,b.start)
            self.assertLessEqual(abs(a.end/RATE-round(a.end/RATE/3)*3),.4)

    def test_uncertain_and_empty(self):
        self.assertEqual(segment_audio([],lambda x: (None,0)),[])
        self.assertEqual(segment_audio([0]*RATE,lambda x: (None,0),"en"),
                         [Segment(0,RATE,"en")])

    def test_short_glitch(self):
        observations = iter([("fa",1),("fa",1),("en",1),("fa",1),("fa",1)])
        self.assertEqual(segment_audio([0]*RATE*2,lambda x:next(observations)),
                         [Segment(0,RATE*2,"fa")])

    def test_single_confident_window_does_not_replace_recording(self):
        observations = iter([(None,0),("en",.99),(None,0),("en",.2),(None,0)])
        self.assertEqual(segment_audio([0]*RATE*2,lambda x:next(observations)),
                         [Segment(0,RATE*2,"fa")])

    def test_adjacent_switches_have_independent_evidence_and_weak_edges(self):
        observations = iter([
            ("fr", .2), ("fr", .2), ("fr", .2), ("fr", .9), ("fr", .8),
            ("de", .8), ("de", .2), ("de", .9), ("de", .2), (None, 0),
        ])
        step = round(.4 * RATE)
        pcm = [0] * (10 * step - 11)
        spans = segment_audio(pcm, lambda _: next(observations), "es",
                              languages=("de", "es", "fr"))
        self.assertEqual(spans, [
            Segment(0, step, "es"), Segment(step, 5*step, "fr"),
            Segment(5*step, 9*step, "de"), Segment(9*step, len(pcm), "es"),
        ])

    def test_neither_mixed_nor_distant_votes_confirm_a_switch(self):
        observations = iter([
            ("fr", .9), ("de", .9), ("fr", .9), (None, 0),
            ("de", .9), ("de", .2), ("de", .2), ("de", .9),
            ("en", 1), ("en", 1),  # outside the selected set
        ])
        pcm = [0] * (4 * RATE)
        spans = segment_audio(pcm, lambda _: next(observations),
                              languages=("es", "de", "fr"))
        self.assertEqual(spans, [Segment(0, len(pcm), "es")])

    def test_only_empty_alternate_is_replaced_and_merged(self):
        engine = Mock(languages=("fr", "es", "de"))
        engine.detect.side_effect = [(code, 1) for code in
                                     ("es", "es", "fr", "fr", "es", "de", "de")]
        engine.transcribe.side_effect = lambda _, lang: (
            [] if lang == "fr" else [{"text": lang, "start": .3, "end": .4}])
        records = transcribe_audio([0] * (6 * RATE), engine, hop=1)
        self.assertEqual([(r["language"], r["start"], r["end"]) for r in records],
                         [("es", 0, 4), ("de", 4, 6)])
        self.assertEqual(render_text(records), "es de")

    def test_baseline_detects_once_and_single_never_detects(self):
        engine = Mock(languages=("fr", "es", "de"))
        engine.detect.return_value = (None, 0)
        engine.transcribe.return_value = []
        pcm = [0] * RATE
        self.assertEqual(transcribe_audio(pcm, engine, "baseline")[0]["language"], "fr")
        engine.detect.assert_called_once()
        engine.detect.reset_mock()
        engine.languages = ("de",)
        self.assertEqual(transcribe_audio(pcm, engine, "single")[0]["language"], "de")
        self.assertEqual(segment_audio(pcm, engine.detect, languages=engine.languages),
                         [Segment(0, RATE, "de")])
        engine.detect.assert_not_called()

    def test_overlap_ownership(self):
        pcm = array.array("f",[0]*RATE*2)
        segments = [Segment(0,RATE,"fa"),Segment(RATE,2*RATE,"en")]
        def decode(xs,lang):
            if lang=="fa":
                return [{"text":"سلام","start":.1,"end":.5},
                        {"text":"noise","start":1.02,"end":1.15}]
            return [{"text":"noise","start":.01,"end":.1},
                    {"text":"Unity","start":.3,"end":.7}]
        records = decode_segments(pcm,segments,decode)
        self.assertEqual(render_text(records),"سلام Unity")
        self.assertEqual(records[1]["words"][0]["start"],1.05)


if __name__ == "__main__":
    unittest.main()
