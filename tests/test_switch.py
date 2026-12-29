import array
import unittest
from tinyasr_switch import RATE, Segment, segment_audio, decode_segments, render_text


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
