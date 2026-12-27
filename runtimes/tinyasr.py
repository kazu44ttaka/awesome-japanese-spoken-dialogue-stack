"""TinyASR（C API の共有ライブラリを ctypes で呼ぶ。CPU だけ）。

公式のリポジトリ（GPL-3.0）を models/src/tinyasr に置いて自分でビルドする（入れ方は docs/runtimes.md）。モデル
（日本語 ja.tzf と Silero VAD）は、そのリポジトリに gzip で入っている。このリポジトリには、どちらも入れていない。
"""

from __future__ import annotations

import ctypes as C
import gzip
import json
import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "models" / "src" / "tinyasr"
LIBRARY = SRC / "target" / "release" / {"win32": "tinyasr.dll", "darwin": "libtinyasr.dylib"}.get(sys.platform, "libtinyasr.so")
_P, _Z = C.c_void_p, C.c_size_t


def _unpacked(name: str) -> Path:
    """models/<name>.gz を展開して返す（2 回目からは展開したものを使う）。"""
    out = SRC / "models" / "unpacked" / name
    if not out.is_file():
        out.parent.mkdir(exist_ok=True)
        part = out.with_name(out.name + ".part")
        part.write_bytes(gzip.decompress((SRC / "models" / f"{name}.gz").read_bytes()))
        part.replace(out)
    return out


def _join(words: list[dict]) -> str:
    return "".join(w["text"] for w in words).strip()


class TinyASR:
    """beam は公式の既定の 4（1 は貪欲で最速）。streaming の途中の文字は、beam によらず貪欲。"""

    def __init__(self, threads: int = 8, beam: int = 4, lang: str = "ja") -> None:
        if not LIBRARY.is_file():
            raise RuntimeError(f"{LIBRARY} がありません（ビルドの仕方は docs/runtimes.md）")
        self.lib = lib = C.CDLL(str(LIBRARY))
        for name, res, args in [
            ("load_file", _P, [C.c_char_p, C.c_char_p, C.c_char_p, _Z]), ("free", None, [_P]),
            ("set_threads", None, [_P, C.c_uint32]),
            ("file_new", _P, [_P, C.c_char_p, C.c_uint32, C.c_char_p, _Z]), ("file_push", None, [_P, _P, _Z]),
            ("file_finish", None, [_P]), ("file_next", C.c_char_p, [_P]), ("file_free", None, [_P]),
            ("session_new", _P, [_P, C.c_char_p, _P, C.c_uint32, C.c_int, C.c_char_p, _Z]),
            ("session_push", C.c_char_p, [_P, _P, _Z]), ("session_finish", C.c_char_p, [_P]), ("session_free", None, [_P]),
        ]:
            f = getattr(lib, "tinyasr_" + name)
            f.restype, f.argtypes = res, args
        self.device, self.beam, self.lang = "cpu", beam, lang.encode()
        self.err = C.create_string_buffer(512)
        self.model = lib.tinyasr_load_file(str(_unpacked("ja.tzf")).encode(), str(_unpacked("silero_vad.onnx")).encode(),
                                           self.err, 512)
        if not self.model:
            raise RuntimeError(self.err.value.decode("utf-8", "replace"))
        lib.tinyasr_set_threads(self.model, threads)
        self.stream = None

    def __call__(self, audio: np.ndarray) -> str:
        """区間全体を一度に認識する（公式のファイル用の処理）。"""
        lib, x = self.lib, np.ascontiguousarray(audio, dtype=np.float32)
        f = lib.tinyasr_file_new(self.model, self.lang, self.beam, self.err, 512)
        if not f:
            raise RuntimeError(self.err.value.decode("utf-8", "replace"))
        try:
            lib.tinyasr_file_push(f, x.ctypes.data, len(x))
            lib.tinyasr_file_finish(f)
            words: list[dict] = []
            while (piece := lib.tinyasr_file_next(f)) is not None:
                words += json.loads(piece)
            return _join(words)
        finally:
            lib.tinyasr_file_free(f)

    # 真のストリーミング（asrkit のほかのモデルと同じ start / feed / finish）
    def start(self) -> None:
        self._drop()
        self.stream = self.lib.tinyasr_session_new(self.model, self.lang, None, self.beam, 0, self.err, 512)
        if not self.stream:
            raise RuntimeError(self.err.value.decode("utf-8", "replace"))
        self.fixed: list[dict] = []
        self.open: list[dict] = []

    def _apply(self, events: bytes | None) -> str:
        for e in json.loads(events or b"[]"):
            if e["type"] == "commit":
                self.fixed += e["words"]
                self.open = []
            elif e["type"] == "replace":
                self.fixed, self.open = list(e["words"]), []
            elif e["type"] == "partial":
                self.open = e["open"] + e["tail"]
        return _join(self.fixed + self.open)

    def feed(self, audio: np.ndarray) -> str:
        x = np.ascontiguousarray(audio, dtype=np.float32)
        return self._apply(self.lib.tinyasr_session_push(self.stream, x.ctypes.data, len(x)))

    def finish(self) -> str:
        try:
            return self._apply(self.lib.tinyasr_session_finish(self.stream))
        finally:
            self._drop()

    def _drop(self) -> None:
        if self.stream:
            self.lib.tinyasr_session_free(self.stream)
        self.stream = None

    def close(self) -> None:
        self._drop()
        if self.model:
            self.lib.tinyasr_free(self.model)
            self.model = None


class TinyASRStream(TinyASR):
    """アプリの真のストリーミング用。呼び出すと 0.1 秒ずつ送る（ウォームアップ用）。"""

    def __call__(self, audio: np.ndarray) -> str:
        self.start()
        for i in range(0, len(audio), 1600):
            self.feed(audio[i:i + 1600])
        return self.finish()
