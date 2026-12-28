"""JavaScript と WebAssembly の TTS（mame-tts・kome-tts。どちらも Apache-2.0）を、Node.js の子プロセスで動かす。

重みはリポジトリに入っている。clone の場所と版は docs/runtimes.md。
"""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
import threading
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "models" / "src"
ENTRY = {"mame": SRC / "mame-tts" / "src" / "index.js", "kome": SRC / "kome-tts" / "standalone" / "index.js"}
# kome-tts の声の大きさ。standalone の付属は min
KOME_VOICES = {"full": SRC / "kome-tts" / "ios" / "App" / "Data" / "voice.lzma",
               "min": SRC / "kome-tts" / "standalone" / "voice-16kb.lzma"}


class JsWorker:
    """1 行に 1 つの JSON でやり取りする。"""

    def __init__(self, kind: str, size: str = "full") -> None:
        node = shutil.which("node")
        if node is None or not ENTRY[kind].is_file():
            raise RuntimeError(f"Node.js 20.12 以降と {kind}-tts が要ります（入れ方は docs/runtimes.md）")
        args = [node, str(REPO / "runtimes" / "js_tts_worker.mjs"), kind, ENTRY[kind].as_uri()]
        if kind == "kome":
            args.append(str(KOME_VOICES[size]))
        self.lock = threading.Lock()
        self.process = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                        text=True, encoding="utf-8", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            self.info = self._read()
        except Exception:
            self.close()
            raise

    def _read(self) -> dict:
        res = json.loads(self.process.stdout.readline() or '{"error": "子プロセスが終了しました"}')
        if "error" in res:
            raise RuntimeError(res["error"])
        return res

    def _send(self, **req) -> None:
        self.process.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
        self.process.stdin.flush()

    @staticmethod
    def _audio(res: dict) -> np.ndarray:
        return np.frombuffer(base64.b64decode(res["audio"]), dtype="<f4").copy()

    def speak(self, text: str, voice: str, speed: float) -> np.ndarray:
        with self.lock:
            self._send(text=text, voice=voice, speed=speed)
            return self._audio(self._read())

    def stream(self, text: str, voice: str, speed: float):
        with self.lock:
            self._send(text=text, voice=voice, speed=speed, stream=True)
            res = self._read()
            try:
                while "end" not in res:
                    yield self._audio(res)
                    res = self._read()
            finally:  # 途中で止められたら、残りを読み捨てる
                while "end" not in res:
                    res = self._read()

    def close(self) -> None:
        if self.process.poll() is None:
            try:
                self.process.stdin.close()
                self.process.wait(timeout=5)
            except Exception:  # noqa: BLE001
                self.process.kill()
