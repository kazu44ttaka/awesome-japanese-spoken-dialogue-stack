"""Simulacra の chibi-asr・chibi-tts（2026-12-19・Apache-2.0）を動かすための共通の部品。

- fetch: 重みを、測った版に固定して models/chibi/<モデル>/ に取る
- Node: 公式の実行系 chibi-runtime（WebAssembly・CPU 1 スレッド。ブラウザ用だが Node.js 22 以降でも動く）を
  Node.js の子プロセス（runtimes/chibi_worker.mjs）で動かす。入れ方は docs/runtimes.md
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import threading
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
MODELS = REPO / "models" / "chibi"
PACKAGE = REPO / "models" / "src" / "chibi-runtime" / "node_modules" / "chibi-runtime"
REVISIONS = {"chibi-asr": "bee9f64dd4298ae1edae0ddcab22ff058512387f",
             "chibi-asr-v2": "c05b8dc0157a695824faab52aace6818b1aa3812",
             "chibi-tts": "dbf18c4be44f3f77beb3187d861aacb60336462f",
             "chibi-yomi": "d76d99c3c193db5bdd3086cb1723e80fb70749fd"}
TORCH_FILES = ("model.safetensors", "config.json")


def fetch(model: str, *files: str) -> Path:
    """simulacra-inc/<model> のファイルを取り、置いたフォルダーを返す。"""
    from huggingface_hub import hf_hub_download

    folder = MODELS / model
    for f in files:
        hf_hub_download(f"simulacra-inc/{model}", f, revision=REVISIONS[model], local_dir=folder)
    return folder


class Node:
    """chibi-runtime の子プロセス。1 行に 1 つの JSON でやり取りする。"""

    def __init__(self, kind: str, weights: str) -> None:
        node = shutil.which("node")
        if node is None or not PACKAGE.is_dir():
            raise RuntimeError("Node.js 22 以降と chibi-runtime が要ります（入れ方は docs/runtimes.md）")
        fetch(f"chibi-{kind}", f"chibi-runtime/chibi-{kind}-{weights}.gguf")
        if kind == "tts":  # 読みは chibi-yomi（int4 と英単語の辞書）
            fetch("chibi-yomi", "chibi-runtime/chibi-yomi-int4.gguf", "words.tsv")
        self.lock = threading.Lock()
        self.process = subprocess.Popen(
            [node, str(REPO / "runtimes" / "chibi_worker.mjs"), PACKAGE.as_uri(), MODELS.as_uri(), kind, weights],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), env=dict(os.environ))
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

    def call(self, req: dict) -> dict:
        with self.lock:
            self.process.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
            self.process.stdin.flush()
            return self._read()

    def recognize(self, audio: np.ndarray) -> str:
        pcm = (np.clip(np.asarray(audio, dtype=np.float32), -1, 1) * 32767).astype("<i2")
        return str(self.call({"audio": base64.b64encode(pcm.tobytes()).decode("ascii")})["text"]).strip()

    def speak(self, text: str, voice: str, speed: float) -> np.ndarray:
        return np.frombuffer(base64.b64decode(self.call({"text": text, "voice": voice, "speed": speed})["audio"]), dtype="<f4").copy()

    def close(self) -> None:
        if self.process.poll() is None:
            try:
                self.process.stdin.close()
                self.process.wait(timeout=5)
            except Exception:  # noqa: BLE001
                self.process.kill()
