"""Integration smoke tests; native inference runs only after setup.sh."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import wave

ROOT = Path(__file__).resolve().parents[1]


class CLITests(unittest.TestCase):
    def invoke(self, filename, rate, frames):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/filename
            with wave.open(str(path), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(rate)
                w.writeframes(b"\x00\x00"*frames)
            return subprocess.run([sys.executable,str(ROOT/"tinyasr_switch.py"),
                                   str(path),"--json"],capture_output=True,
                                  text=True,timeout=60)

    def test_bad_rate(self):
        result = self.invoke("bad_rate.wav",8000,8000)
        self.assertEqual(result.returncode,1)
        self.assertIn("16 kHz",result.stderr)

    def test_empty_audio(self):
        result = self.invoke("empty.wav",16000,0)
        self.assertEqual(result.returncode,1)
        self.assertIn("Empty file",result.stderr)

    @unittest.skipUnless((ROOT/".deps/tinyasr/target/release/libtinyasr.so").is_file()
                         and (ROOT/".deps/tinyasr/models/en-fa.tzf").is_file(),
                         "Run scripts/setup.sh for native smoke test")
    def test_silence_no_hallucination(self):
        result = self.invoke("silence.wav",16000,32000)
        self.assertEqual(result.returncode,0,result.stderr)
        output=json.loads(result.stdout)
        self.assertEqual(output["text"],"")
        self.assertEqual(output["segments"][0]["end"],2.0)


if __name__ == "__main__":
    unittest.main()
