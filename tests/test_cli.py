"""CLI and setup checks. Native smoke tests run when the packs are installed."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import wave

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / ".deps/tinyasr"
MODELS = BASE / "models"


def installed(*packs):
    files = [BASE / "target/release/libtinyasr.so", MODELS / "silero_vad.onnx",
             MODELS / "tinylid.bin", *(MODELS / f"{pack}.tzf" for pack in packs)]
    return unittest.skipUnless(all(p.is_file() for p in files),
                               f"Run bash scripts/setup.sh {' '.join(packs)}")


def cli(*args):
    return subprocess.run([sys.executable, ROOT / "tinyasr_switch.py", "--json", *args],
                          capture_output=True, text=True, timeout=60)


class CLITests(unittest.TestCase):
    def invoke(self, *args, rate=16000, frames=32000):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "silence.wav"
            with wave.open(str(path), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(rate)
                w.writeframes(b"\x00\x00" * frames)
            return cli(path, *args)

    def test_bad_rate(self):
        result = self.invoke(rate=8000, frames=8000)
        self.assertEqual(result.returncode, 1)
        self.assertIn("16 kHz", result.stderr)

    def test_empty_audio(self):
        result = self.invoke(frames=0)
        self.assertEqual(result.returncode, 1)
        self.assertIn("Empty file", result.stderr)

    def test_invalid_or_conflicting_options(self):
        cases = [
            (["--languages", "fr,,de"], "Invalid language"),
            (["--languages", "de,DE"], "Duplicate language"),
            (["--languages", "fr", "--languages", "de"], "at most once"),
            (["--mode", "single", "--languages", "fr,de"], "exactly one"),
            (["--mode", "de", "--languages", "fr,en"], "must be selected"),
            (["--model", "a.tzf", "--model", "./a.tzf"], "Duplicate --model"),
            (["--list-languages"], "cannot be combined"),
        ]
        for args, reason in cases:
            with self.subTest(args=args):
                result = self.invoke(*args)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(reason, result.stderr)
                self.assertNotIn("Traceback", result.stderr)

    def test_no_setup_catalog_and_missing_model_guidance(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = cli("--base", tmp, "--list-languages")
            self.assertEqual(result.returncode, 0, result.stderr)
            listing = json.loads(result.stdout)
            self.assertEqual(listing["available"], {})
            self.assertIn("uz-Cyrl", listing["pack_hints"]["uz"])
            result = self.invoke("--base", tmp, "--languages", "fr,xx")
            self.assertEqual(result.returncode, 1)
            self.assertIn("setup.sh fr-de", result.stderr)
            self.assertIn("Unsupported language 'xx'", result.stderr)
            result = self.invoke("--model", Path(tmp) / "absent.tzf")
            self.assertEqual(result.returncode, 1)
            self.assertIn("Missing --model file", result.stderr)

    def test_setup_rejects_non_pack_names_before_download(self):
        for args in (["../fr-de"], ["en-fa", "en-fa"], ["https://example.invalid/x"]):
            with self.subTest(args=args):
                result = subprocess.run(["bash", ROOT / "scripts/setup.sh", *args],
                                        capture_output=True, text=True, timeout=5)
                self.assertEqual(result.returncode, 1)
                self.assertIn("pack", result.stderr)

    @installed("en-fa")
    def test_silence_no_hallucination(self):
        result = self.invoke()
        self.assertEqual(result.returncode, 0, result.stderr)
        output = json.loads(result.stdout)
        self.assertEqual(output["text"], "")
        self.assertEqual(output["segments"], [
            {"start": 0.0, "end": 2.0, "language": "fa", "words": []}])

    @installed("en-fa", "fr-de")
    def test_four_candidates_across_explicit_packs(self):
        result = self.invoke("--languages", " FR, de,en,fa",
                             "--model", MODELS / "en-fa.tzf", "--model", MODELS / "fr-de.tzf")
        self.assertEqual(result.returncode, 0, result.stderr)
        output = json.loads(result.stdout)
        self.assertEqual(output["text"], "")
        self.assertEqual(output["segments"][0]["language"], "fr")

    @installed("en-fa")
    def test_original_fixed_modes(self):
        for code in ("fa", "en"):
            with self.subTest(code=code):
                result = self.invoke("--mode", code)
                self.assertEqual(result.returncode, 0, result.stderr)
                output = json.loads(result.stdout)
                self.assertEqual(output["mode"], code)
                self.assertEqual(output["segments"][0]["language"], code)

    @installed("fr-de")
    def test_forced_and_single_mode(self):
        for opts in (["--mode", "de"], ["--mode", "single", "--languages", "de"]):
            with self.subTest(opts=opts):
                result = self.invoke(*opts)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(json.loads(result.stdout)["segments"][0]["language"], "de")

    @installed("uz")
    def test_native_variants_listing_selection_and_ambiguity(self):
        model = MODELS / "uz.tzf"
        result = cli("--list-languages", "--model", model)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["available"],
                         {str(model): ["en", "uz-Latn", "uz-Latin-Russian", "uz-Cyrl"]})
        result = self.invoke("--model", model, "--languages", "UZ_cyrl,en")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["segments"][0]["language"], "uz-Cyrl")
        for value, reason in (("uz", "exact model code"), ("uz-Cyrl,uz-Latn", "Ambiguous")):
            result = self.invoke("--model", model, "--languages", value)
            self.assertEqual(result.returncode, 1)
            self.assertIn(reason, result.stderr)


if __name__ == "__main__":
    unittest.main()
