"""Local model discovery and bindings for the pinned TinyASR and TinyLID C APIs."""
import ctypes as C
import json
from pathlib import Path

RATE = 16000
ROOT = Path(__file__).resolve().parent
DEFAULT_LANGUAGES = ("fa", "en")


def pack_hints():
    """Setup names and discovery hints only. The recognizers define their codes."""
    lines = (ROOT / "model_packs.txt").read_text(encoding="utf-8").splitlines()
    return {name: codes for name, *codes in (line.split() for line in lines)}


def code_key(code):
    return code.casefold().replace("_", "-")


def parse_languages(value):
    codes = tuple(item.strip() for item in value.split(","))
    seen = set()
    for code in codes:
        name = code_key(code)
        if not all(part.isalpha() for part in name.split("-")):
            raise ValueError(f"Invalid language code {code!r}. Use comma-separated codes")
        if name in seen:
            raise ValueError(f"Duplicate language {code!r}")
        seen.add(name)
    return codes


def validate_detection(codes, lid_codes):
    """Match TinyLID's exact or base classes, including distinct Kurdish classes."""
    classes = {code_key(code) for code in lid_codes} - {"other", "nospeech"}
    used = {}
    for code in codes:
        name = code_key(code)
        spoken = name if name in classes else name.partition("-")[0]
        if spoken not in classes:
            raise ValueError(f"TinyLID cannot detect {code}. Use --mode {code} alone")
        if spoken in used:
            raise ValueError(f"Ambiguous candidates {used[spoken]} and {code}: "
                             "TinyLID cannot distinguish them. Choose one variant")
        used[spoken] = code


def missing_languages(missing, available):
    hints = pack_hints()
    messages = []
    install = []
    for code in missing:
        name = code_key(code)
        packs = [p for p, codes in hints.items() if name in map(code_key, codes)]
        if packs:
            messages.append(f"No selected model covers {code!r}")
            pack = "en-fa" if "en-fa" in packs else packs[0]
            if pack not in install:
                install.append(pack)
            continue
        base = name.partition("-")[0]
        variants = [c for c in available if code_key(c).partition("-")[0] == base]
        if not variants:
            variants = [c for codes in hints.values() for c in codes
                        if code_key(c).partition("-")[0] == base]
        if variants:
            reason = "Ambiguous" if name == base and len(variants) > 1 else "Unsupported"
            messages.append(f"{reason} {code!r}. Use an exact model code ({', '.join(variants)})")
        else:
            messages.append(f"Unsupported language {code!r}")
    if install:
        messages.append(f"Run bash scripts/setup.sh {' '.join(install)} "
                        "or supply the matching --model paths")
    return ValueError(". ".join(messages) + ". See --list-languages")


def model_paths(base, explicit, languages):
    if explicit:
        if len(set(p.resolve() for p in explicit)) != len(explicit):
            raise ValueError("Duplicate --model path")
        for path in explicit:
            if not path.is_file():
                raise ValueError(f"Missing --model file {path}. Run bash scripts/setup.sh --list")
        return explicit

    # Prefer broad coverage, breaking ties in favor of the original en-fa pack.
    # Never infer actual support from a filename.
    requested = {code_key(c) for c in languages}
    hints = pack_hints()

    def priority(path):
        matches = requested.intersection(map(code_key, hints.get(path.stem, ())))
        return (-len(matches), path.stem != "en-fa", path.name)

    return sorted((base / "models").glob("*.tzf"), key=priority)


class TinyASR:
    def __init__(self, base, threads, languages=DEFAULT_LANGUAGES, models=None,
                 *, forced=False):
        """With no languages, inspect all packs, releasing each immediately."""
        self.available = {}
        self._handles = []
        self._sessions = set()
        self._decoders = {}
        self.lid = None
        self.languages = ()
        paths = model_paths(base, models, languages)
        if not paths:
            if languages:
                raise missing_languages(languages, ())
            return
        library = base / "target/release/libtinyasr.so"
        self.vad_path = base / "models/silero_vad.onnx"
        for path in (library, self.vad_path):
            if not path.is_file():
                raise RuntimeError(f"Missing {path}. Run bash scripts/setup.sh")
        self.lib = C.CDLL(str(library))
        try:
            self._bind()
            if self.lib.tinyasr_version() != 10:
                raise RuntimeError("Expected TinyASR C API version 10. Run bash scripts/setup.sh")
        except AttributeError as exc:
            raise RuntimeError("Incomplete TinyASR C API. Run bash scripts/setup.sh") from exc

        try:
            self._select(paths, languages, threads, explicit=bool(models))
            if len(languages) > 1 and not forced:
                self._load_lid(base / "models/tinylid.bin", threads)
        except BaseException:
            self.close()
            raise

    def _select(self, paths, languages, threads, explicit):
        selected = {}
        wanted = {code_key(code) for code in languages}
        for path in paths:
            err = C.create_string_buffer(1024)
            handle = self.lib.tinyasr_load_file(
                str(path).encode(), str(self.vad_path).encode(), err, len(err))
            if not handle:
                raise RuntimeError(f"{path}: {err.value.decode(errors='replace')}")
            self._handles.append(handle)
            codes = [self.lib.tinyasr_lang(handle, i).decode()
                     for i in range(self.lib.tinyasr_lang_count(handle))]
            self.available[str(path)] = codes
            needed = [c for c in codes if code_key(c) in wanted and code_key(c) not in selected]
            if needed:
                self.lib.tinyasr_set_threads(handle, threads)
                for code in needed:
                    selected[code_key(code)] = code
                    self._decoders[code] = handle
            else:
                self.lib.tinyasr_free(self._handles.pop())
            if languages and not explicit and wanted == selected.keys():
                break

        missing = [c for c in languages if code_key(c) not in selected]
        if missing:
            available = dict.fromkeys(c for codes in self.available.values() for c in codes)
            raise missing_languages(missing, available)
        self.languages = tuple(selected[code_key(c)] for c in languages)
        self._candidates = ",".join(self.languages).encode()

    def _load_lid(self, path, threads):
        if not path.is_file():
            raise RuntimeError(f"Missing {path}. Run bash scripts/setup.sh")
        data = path.read_bytes()
        self.lid = self.lib.tinylid_load(data, len(data))
        if not self.lid:
            raise RuntimeError("TinyLID model rejected")
        classes = [self.lib.tinylid_language(self.lid, i).decode()
                   for i in range(self.lib.tinylid_num_languages(self.lid))]
        validate_detection(self.languages, classes)
        vad = self.vad_path.read_bytes()
        if self.lib.tinylid_set_vad(self.lid, vad, len(vad)) != 0:
            raise RuntimeError("TinyLID VAD model rejected")
        self.lib.tinylid_set_threads(self.lid, threads)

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
            "tinylid_num_languages": (u, [p]),
            "tinylid_language": (s, [p,u]),
            "tinylid_free": (None, [p]),
            "tinylid_set_vad": (i, [p,s,n]),
            "tinylid_set_threads": (None, [p,u]),
            "tinylid_detect": (i, [p,f,n,s,p,n,f]),
            # NULL clock selects the library's monotonic clock.
            "tinyasr_session_new": (p, [p,s,p,u,C.c_int,p,n]),
            "tinyasr_session_push": (s, [p,f,n]),
            "tinyasr_session_finish": (s, [p]),
            "tinyasr_session_free": (None, [p]),
            "tinyasr_file_new": (p, [p,s,u,p,n]),
            "tinyasr_file_push": (None, [p,f,n]),
            "tinyasr_file_finish": (None, [p]),
            "tinyasr_file_next": (s, [p]),
            "tinyasr_file_free": (None, [p]),
        }
        for name, (restype, argtypes) in declarations.items():
            fn = getattr(self.lib, name)
            fn.restype, fn.argtypes = restype, argtypes

    def session(self, language):
        if language not in self._decoders:
            raise ValueError("Select an available language on an open engine")
        return Session(self, language)

    def close(self):
        for session in tuple(self._sessions):
            session.close()
        if self.lid:
            self.lib.tinylid_free(self.lid)
            self.lid = None
        self._decoders.clear()
        while self._handles:
            self.lib.tinyasr_free(self._handles.pop())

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
                                     self._candidates, lang, len(lang), C.byref(prob))
        if rc < 0:
            raise RuntimeError("TinyLID detection failed")
        if rc == 0:
            return None, 0.0
        code = lang.value.decode()
        if code not in self._decoders:
            raise RuntimeError(f"TinyLID returned an unselected language {code!r}")
        return code, prob.value

    def transcribe(self, pcm, language):
        if not pcm:
            return []
        err = C.create_string_buffer(1024)
        file = self.lib.tinyasr_file_new(
            self._decoders[language], language.encode(), 4, err, len(err))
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


class Session:
    """One v10 decoder. Its borrowed model must survive until session_free."""

    def __init__(self, engine, language):
        self.engine = engine
        err = C.create_string_buffer(1024)
        self.handle = engine.lib.tinyasr_session_new(
            engine._decoders[language], language.encode(), None, 4, 1, err, len(err))
        if not self.handle:
            raise RuntimeError(err.value.decode(errors="replace") or "Cannot create session")
        engine._sessions.add(self)

    def close(self):
        if self.handle:
            self.engine.lib.tinyasr_session_free(self.handle)
            self.handle = None
            self.engine._sessions.discard(self)

    @staticmethod
    def _events(raw):
        # c_char_p copied the borrowed JSON before the next native call.
        if not raw:
            raise RuntimeError("Missing native session response")
        events = json.loads(raw)
        if not isinstance(events, list):
            raise RuntimeError("Invalid native session response")
        return events

    def push(self, pcm):
        if not self.handle:
            raise RuntimeError("Session closed")
        try:
            return self._events(self.engine.lib.tinyasr_session_push(
                self.handle, self.engine._float_buffer(pcm), len(pcm)))
        except BaseException:
            self.close()
            raise

    def finish(self):
        if not self.handle:
            return []
        try:
            return self._events(self.engine.lib.tinyasr_session_finish(self.handle))
        finally:
            self.close()
