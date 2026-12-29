"""Model selection tests independent of the native build and model downloads."""
import array
from contextlib import closing
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from tinyasr_models import TinyASR, model_paths, parse_languages, validate_detection


class LanguageTests(unittest.TestCase):
    def test_duplicates_use_native_case_and_separator_rules(self):
        for value in ("en, EN", "sr_latn,sr-Latn", "no-Bokmål,NO-BOKMÅL"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "Duplicate"):
                parse_languages(value)

    def test_distinct_lid_classes_can_share_a_base(self):
        classes = ["ku-Sorani", "ku-Kurmanji", "uz", "no", "other"]
        validate_detection(["ku-Sorani", "ku-Kurmanji", "uz-Cyrl", "no-Bokmål"], classes)
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            validate_detection(["uz-Cyrl", "uz-Latn"], classes)
        with self.assertRaisesRegex(ValueError, "cannot detect"):
            validate_detection(["no-Nynorsk", "fr"], classes)


class ModelTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.paths = [self.base / name for name in ("one.tzf", "two.tzf")]
        for path in [*self.paths, self.base / "target/release/libtinyasr.so",
                     self.base / "models/silero_vad.onnx", self.base / "models/tinylid.bin"]:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()

        lib = self.lib = Mock()
        codes = {1: [b"en", b"sr_latn"], 2: [b"en", b"fr", b"de"]}
        lib.tinyasr_version.return_value = 10
        lib.tinyasr_load_file.side_effect = [1, 2]
        lib.tinyasr_lang_count.side_effect = lambda handle: len(codes[handle])
        lib.tinyasr_lang.side_effect = lambda handle, i: codes[handle][i]
        lib.tinylid_num_languages.return_value = 4
        lib.tinylid_language.side_effect = [b"en", b"fr", b"de", b"sr"]
        lib.tinylid_set_vad.return_value = 0
        lib.tinyasr_file_next.return_value = None
        lib.tinylid_detect.return_value = 0
        loader = patch("tinyasr_models.C.CDLL", return_value=lib)
        loader.start()
        self.addCleanup(loader.stop)

    def test_discovery_prefers_coverage_then_original_pack(self):
        for pack in ("en-es-it-pt", "en-fa", "uz", "fr-de"):
            (self.base / f"models/{pack}.tzf").touch()
        for languages, expected in [(("fa", "en"), "en-fa"), (("en",), "en-fa"),
                                    (("en", "uz-Cyrl"), "uz"), (("es", "it"), "en-es-it-pt")]:
            with self.subTest(languages=languages):
                paths = model_paths(self.base, None, languages)
                self.assertEqual(paths[0].stem, expected)

    def test_native_codes_in_user_order_and_first_pack_wins_overlaps(self):
        pcm = array.array("f", [0.0] * 100)
        with closing(TinyASR(self.base, 2, ("FR", "sr-Latn", "en"), self.paths)) as engine:
            self.assertEqual(engine.languages, ("fr", "sr_latn", "en"))
            engine.detect(pcm)
            self.assertEqual(self.lib.tinylid_detect.call_args.args[3], b"fr,sr_latn,en")
            for code in engine.languages:
                engine.transcribe(pcm, code)
            calls = self.lib.tinyasr_file_new.call_args_list
            self.assertEqual([call.args[:3] for call in calls],
                             [(2, b"fr", 4), (1, b"sr_latn", 4), (1, b"en", 4)])
        self.assertEqual(self.lib.tinyasr_file_free.call_count, 3)
        self.assertEqual(self.lib.tinyasr_free.call_count, 2)
        self.lib.tinylid_free.assert_called_once()

    def test_failed_second_load_releases_first_handle(self):
        self.lib.tinyasr_load_file.side_effect = [1, None]
        with self.assertRaisesRegex(RuntimeError, "two.tzf"):
            TinyASR(self.base, 2, ("en", "de"), self.paths)
        self.lib.tinyasr_free.assert_called_once_with(1)
        self.lib.tinylid_load.assert_not_called()

    def test_single_skips_lid_and_frees_unused_model_once(self):
        with closing(TinyASR(self.base, 2, ("de",), self.paths)) as engine:
            self.assertEqual(engine.languages, ("de",))
            self.lib.tinyasr_free.assert_called_once_with(1)
            self.lib.tinylid_load.assert_not_called()
        engine.close()
        self.assertEqual([call.args[0] for call in self.lib.tinyasr_free.call_args_list],
                         [1, 2])

    def test_missing_native_code_reports_pack_and_cleans_up(self):
        with self.assertRaisesRegex(ValueError, "setup.sh fr-de"):
            TinyASR(self.base, 2, ("en", "fr"), self.paths[:1])
        self.lib.tinyasr_free.assert_called_once_with(1)
