"""日本語 TTS の各エンジンを同じ形（文字列 → (波形 float32, サンプリング周波数)）で呼べるようにする。

    from ttskit.backends import BACKENDS, create, load_config
    tts = create("aivisspeech", load_config())
    voices = tts.voices()                  # [(id, 表示名), ...]
    audio, rate = tts.synthesize("こんにちは。", voice=voices[0][0])

エンジンごとの場所（モデル・実行ファイル・辞書など）は apps/tts_engines.toml に書く
（apps/tts_engines.example.toml をコピーする）。必要なパッケージはエンジンごとに違う（README 参照）。
"""

from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class BackendInfo:
    name: str
    label: str
    note: str


BACKENDS: dict[str, BackendInfo] = {b.name: b for b in [
    BackendInfo("aivisspeech", "AivisSpeech（エンジンに HTTP で接続）", "AivisSpeech を入れて起動しておく（または「エンジンを起動」）"),
    BackendInfo("voicevox", "VOICEVOX（エンジンに HTTP で接続）", "VOICEVOX を入れて起動しておく（または「エンジンを起動」）"),
    BackendInfo("voicevox_core", "VOICEVOX Core（アプリの中で動かす）", "voicevox_core の wheel と、ダウンローダーで取った一式（runtime_dir）"),
    BackendInfo("voicevox_core_v2", "VOICEVOX Core 0.17.1（ストリーミング・別の環境）",
                "voicevox_core 0.17.1 を別の環境に入れ、新形式（v2）の VVM の一式を runtime_dir に置く。約 0.3 秒ずつ届いた音から再生する"),
    BackendInfo("irodori", "Irodori-TTS v4.1 Small（PyTorch）", "irodori-tts（README の手順）。声は文章で指定する"),
    BackendInfo("irodori-v5", "Irodori-TTS v5 Small（PyTorch・別の環境）", "v5 のコードを別の環境に入れ、tts_engines.toml の python に書く。声は文章で指定する"),
    BackendInfo("irodori-v5-mf", "Irodori-TTS v5 Small MF（PyTorch・BF16・別の環境）", "v5 と同じ環境。4 ステップ。声は参照音声で決める（文章では指定できない）"),
    BackendInfo("irodori-v5-mf-fp32", "Irodori-TTS v5 Small MF（PyTorch・FP32・別の環境）", "公式の既定の精度。BF16 より GPU メモリを使う"),
    BackendInfo("supertonic", "Supertonic 3（ONNX・CPU）", "pip install supertonic"),
    BackendInfo("supertonic_cpp", "Supertonic 3（audio.cpp のサーバー・GPU）",
                "audiocpp_server と Supertonic 3 の GGUF を tts_engines.toml に書く（MaAI-SDS と同じ動かし方）"),
    BackendInfo("mio", "mio-tts-cpp（サーバーに HTTP で接続・CPU/GPU）", "mio-tts-server をビルドしておく（または起動済み）"),
    BackendInfo("qwen3_tts_cpp", "Qwen3-TTS 1.7B（audio.cpp のサーバー・GPU）", "audiocpp_server をビルドし、GGUF を置く"),
    BackendInfo("qwen3-tts", "Qwen3-TTS 0.6B（PyTorch・GPU）", "pip install qwen-tts（別の環境を推奨）"),
    BackendInfo("tsukasa", "Tsukasa Speech（GPU・非商用）", "Tsukasa のフォルダーと参照音声を tts_engines.toml に書く"),
    BackendInfo("kokoro", "Kokoro 82M（比較用・日本語は崩れやすい）", "pip install kokoro \"misaki[ja]\""),
    BackendInfo("zonos3", "ZONOS3-Mini（C++ サーバー・GPU）", "zonos3-server をビルドし、GGUF を置く（apps/README.md）"),
    BackendInfo("kitten", "Kitten TTS 2（別の環境）", "pip install kittenml（別の環境 .venv-kitten）。商用は登録が要る"),
    BackendInfo("kitten-mini", "Kitten TTS 2 Mini（kittenml・ONNX int8・CPU・別の環境）", "kittenml を別の環境 .venv-kitten に入れる（docs/runtimes.md）。重みは初回に取る（83 MB）"),
    BackendInfo("kitten-mini-gpu", "Kitten TTS 2 Mini（kittenml・PyTorch・GPU・別の環境）", "同じ環境。重みは初回に取る（327 MB）"),
    BackendInfo("pokka-mini", "Pokka Mini（公式の pokka-tts・q8・CPU・ストリーミング・別の環境）", "pokka-tts[cjk] を別の環境 .venv-pokka に入れる（docs/runtimes.md）。重みは初回に取る（162 MB）"),
    BackendInfo("pokka-mini-gpu", "Pokka Mini（公式の pokka-tts・q8・GPU（WebGPU）・ストリーミング・別の環境）", "同じ環境"),
    BackendInfo("pokka", "Pokka 1.0（公式の pokka-tts・q8・CPU・ストリーミング・別の環境）", "同じ環境。重みは初回に取る（497 MB）"),
    BackendInfo("pokka-gpu", "Pokka 1.0（公式の pokka-tts・q8・GPU（WebGPU）・ストリーミング・別の環境）", "同じ環境"),
    BackendInfo("hojo-ja", "Hojo-TTS-Light-V2-ja（PyTorch・GPU・クローン・ストリーミング・別の環境）", "有志の日本語版。コードを clone し、別の環境 .venv-hojo に入れる（docs/runtimes.md）"),
    BackendInfo("hojo-ja-4step", "Hojo-TTS-Light-V2-ja（PyTorch・GPU・拡散 4 回・音質優先・別の環境）", "同じ環境"),
    BackendInfo("hojo-ja-cpu", "Hojo-TTS-Light-V2-ja（ONNX・CPU・クローン・ストリーミング・別の環境）", "同じ環境"),
    BackendInfo("lfm_audio", "LFM2.5-Audio-1.5B-JP（別の環境・GPU）", "pip install liquid-audio（別の環境 .venv-lfm）"),
    BackendInfo("pocket-tts-ja", "Pocket TTS ja 6 層（CC BY 版・CPU・ストリーミング・別の環境）",
                "pocket-tts を別の環境 .venv-pocket に入れる。重みは初回に Hugging Face から取る（219 MB）"),
    BackendInfo("pocket-tts-ja-24l", "Pocket TTS ja 24 層（CC BY 版・CPU・ストリーミング・別の環境）",
                "pocket-tts を別の環境 .venv-pocket に入れる。重みは初回に Hugging Face から取る（1.3 GB）"),
    BackendInfo("irodori-cpu-win", "Irodori-TTS v5 Small MF（irodori-cpu・int8・CPU だけ）",
                "irodori-cpu を Windows 用にビルドしておく（docs/runtimes.md）。サーバーは自動で立ち上げる"),
    BackendInfo("irodori-cpu-win-f32", "Irodori-TTS v5 Small MF（irodori-cpu・f32・CPU だけ）", "同じもの。公式に最も近い精度で、int8 より遅い"),
    BackendInfo("irodori-cpu-win-fast", "Irodori-TTS v5 Small MF（irodori-cpu・Fast Decoder・24 kHz・int8・CPU だけ）", "irodori-cpu 0.2.1 以降。fast-24k は先に irodori-cpu pull fast-24k"),
    BackendInfo("irodori-cpu-win-pdd2", "Irodori-TTS v5 Small PDD 2-step（irodori-cpu・元のデコーダー・int8・CPU だけ）", "irodori-cpu 0.2.1 以降。fast-24k は先に irodori-cpu pull fast-24k"),
    BackendInfo("irodori-cpu-win-pdd2-w768", "Irodori-TTS v5 Small PDD 2-step（irodori-cpu・デコーダー w768・int8・CPU だけ）", "irodori-cpu 0.2.1 以降。fast-24k は先に irodori-cpu pull fast-24k"),
    BackendInfo("irodori-cpu-win-pdd2-w384", "Irodori-TTS v5 Small PDD 2-step（irodori-cpu・デコーダー w384・int8・CPU だけ）", "irodori-cpu 0.2.1 以降。fast-24k は先に irodori-cpu pull fast-24k"),
    BackendInfo("irodori-cpu-win-pdd2-fast", "Irodori-TTS v5 Small PDD 2-step（irodori-cpu・Fast Decoder・24 kHz・int8・CPU だけ）", "irodori-cpu 0.2.1 以降。fast-24k は先に irodori-cpu pull fast-24k"),
    BackendInfo("irodori-cpu-win-pdd4", "Irodori-TTS v5 Small PDD 4-step（irodori-cpu・元のデコーダー・int8・CPU だけ）", "irodori-cpu 0.2.1 以降。fast-24k は先に irodori-cpu pull fast-24k"),
    BackendInfo("irodori-cpu-win-pdd4-w768", "Irodori-TTS v5 Small PDD 4-step（irodori-cpu・デコーダー w768・int8・CPU だけ）", "irodori-cpu 0.2.1 以降。fast-24k は先に irodori-cpu pull fast-24k"),
    BackendInfo("irodori-cpu-win-pdd4-w384", "Irodori-TTS v5 Small PDD 4-step（irodori-cpu・デコーダー w384・int8・CPU だけ）", "irodori-cpu 0.2.1 以降。fast-24k は先に irodori-cpu pull fast-24k"),
    BackendInfo("irodori-cpu-win-pdd4-fast", "Irodori-TTS v5 Small PDD 4-step（irodori-cpu・Fast Decoder・24 kHz・int8・CPU だけ）", "irodori-cpu 0.2.1 以降。fast-24k は先に irodori-cpu pull fast-24k"),
    BackendInfo("sarashina2.2-tts-gguf", "Sarashina2.2-TTS（llama.cpp + PyTorch・クローン・非商用・別の環境）",
                "言語モデルだけを llama.cpp で動かす。.venv-sarashina と llama-server（apps/README.md）が要る"),
    BackendInfo("sarashina2.2-tts", "Sarashina2.2-TTS（PyTorch・クローン・非商用・別の環境）",
                "公式のコードを別の環境 .venv-sarashina に入れる。重みは初回に取る（3.8 GB）。使うとライセンスに同意したことになる"),
    BackendInfo("phonon-40m-ja", "Phonon 40M ja（q8・CPU・ストリーミング・非商用・別の環境）",
                "ptts を別の環境 .venv-phonon に入れる。Hugging Face で利用条件に同意してログインしておく（75 MB）"),
    BackendInfo("koyori-large", "Koyori-TTS Large（公式の koyori-tts・CPU・別の環境）", "koyori-tts を別の環境 .venv-koyori に入れる（docs/runtimes.md）。重みは初回に取る"),
    BackendInfo("koyori-lite", "Koyori-TTS Lite（公式の koyori-tts・CPU・別の環境）", "koyori-tts を別の環境 .venv-koyori に入れる（docs/runtimes.md）。重みは初回に取る"),
    BackendInfo("chibi-tts", "chibi-tts（PyTorch・CPU）", "chibi-tts と chibi-yomi を入れる（apps/README.md）。重みは初回に取る（60 MB）"),
    BackendInfo("chibi-tts-wasm", "chibi-tts（chibi-runtime・int4・CPU・Node.js）", "Node.js と chibi-runtime を入れる（docs/runtimes.md）。重みは初回に取る（10 MB）"),
    BackendInfo("mame-tts", "mame-tts（JavaScript・CPU・ストリーミング・Node.js）", "Node.js と、clone した mame-tts（docs/runtimes.md）。重みは同梱（560 KB）"),
    BackendInfo("kome-tts", "kome-tts（辞書内蔵版・WebAssembly・CPU・Node.js）", "Node.js と、clone した kome-tts（docs/runtimes.md）。重みは同梱（270 KB）"),
    BackendInfo("kome-tts-min", "kome-tts の最小版 kome-min（辞書内蔵版・WebAssembly・CPU・Node.js）", "同じもの。声のモデルが 16 KB"),
    BackendInfo("kotolite-f1", "KotoLite（ONNX・CPU・JVNV の F1 の声・別の環境）", "KotoLite を clone し、別の環境 .venv-kotolite に入れる（docs/runtimes.md）。重みは初回に取る（77 MB）"),
    BackendInfo("ming-3.0-tts", "Ming-3.0-tts 0.5B（PyTorch・クローン・別の環境）",
                "公式リポジトリを clone し、別の環境 .venv-ming に入れる（apps/README.md）。参照音声は data/voices/default.wav"),
    BackendInfo("moss_nano", "MOSS-TTS-Nano 0.1B（別の環境）", "MOSS-TTS-Nano を clone して入れる（別の環境 .venv-nano）"),
    # ggml の実行系と比べるための元の実装（docs/runtimes.md の「比べるための元の実装」）
    BackendInfo("qwen3-tts-0.6b-base", "Qwen3-TTS 0.6B Base（PyTorch・クローン・別の環境）", "qwen-tts を別の環境に入れ、tts_engines.toml の python に書く"),
    BackendInfo("qwen3-tts-0.6b-customvoice", "Qwen3-TTS 0.6B CustomVoice（PyTorch・別の環境）", "qwen-tts を別の環境に入れ、tts_engines.toml の python に書く"),
    BackendInfo("qwen3-tts-1.7b-base", "Qwen3-TTS 1.7B Base（PyTorch・クローン・別の環境）", "qwen-tts を別の環境に入れ、tts_engines.toml の python に書く"),
    BackendInfo("qwen3-tts-1.7b-customvoice", "Qwen3-TTS 1.7B CustomVoice（PyTorch・別の環境）", "qwen-tts を別の環境に入れ、tts_engines.toml の python に書く"),
    BackendInfo("omnivoice", "OmniVoice（PyTorch・クローン・別の環境）", "omnivoice を別の環境に入れ、tts_engines.toml の python に書く"),
    BackendInfo("cosyvoice3", "CosyVoice3 0.5B（PyTorch・クローン・別の環境）", "公式リポジトリを別の環境に入れる。日本語はカタカナに直して渡す（kana = true）"),
    BackendInfo("style-bert-vits2", "Style-Bert-VITS2（PyTorch・別の環境）", "style-bert-vits2 を別の環境に入れ、tts_engines.toml の python に書く"),
    BackendInfo("gpt-sovits", "GPT-SoVITS v2ProPlus（PyTorch・クローン・別の環境）", "公式リポジトリを別の環境に入れる（docs/runtimes.md）"),
]}


def _add_runtime_backends() -> None:
    """ggml 系の実行系（CrispASR・audio.cpp・speech.cpp）の構成を、測定と同じ一覧（runtimes/catalog.py）から足す。"""
    try:
        from runtimes.catalog import TTS, label
    except ImportError:  # リポジトリの外から ttskit だけを使うとき
        return
    note = "実行系を入れておく（docs/runtimes.md）。サーバーは自動で立ち上げる。クローンの参照音声は data/voices/default.wav"
    for runtime, models in TTS.items():
        for key, spec in models.items():
            name = f"{runtime}-{key}"
            BACKENDS[name] = BackendInfo(name, label(runtime, key, spec), note)


_add_runtime_backends()


def load_config(path: Path | None = None) -> dict:
    """apps/tts_engines.toml（無ければ example）を読む。"""
    for candidate in ([path] if path else [REPO / "apps" / "tts_engines.toml", REPO / "apps" / "tts_engines.example.toml"]):
        if candidate and candidate.is_file():
            return tomllib.loads(candidate.read_text(encoding="utf-8"))
    return {}


def _path(value: str) -> Path:
    p = Path(str(value))
    return p if p.is_absolute() else REPO / p


def _ref_wav(value: str, rate: int = 24000) -> Path:
    """設定の ref_wav。"ref" なら、ほかのクローンするモデルと共通の参照音声（runtimes/voices.py）。"""
    from runtimes import voices

    return voices.wav(rate) if value == "ref" else _path(value)


def _ref_text() -> str:
    from runtimes import voices

    return voices.text()


def split_sentences(text: str) -> list[str]:
    """句点・感嘆符・疑問符・改行で文に分ける（文ごとに合成して、最初の文から再生するため）。"""
    parts = re.split(r"(?<=[。！？!?])|\n+", text)
    return [p.strip() for p in parts if p and p.strip()]


def _read_wav(data: bytes) -> tuple[np.ndarray, int]:
    import soundfile as sf

    audio, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    return audio.mean(axis=1), int(rate)


def _http(url: str, data: bytes | None = None, timeout: float = 120.0, method: str | None = None) -> bytes:
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method or ("POST" if data is not None else "GET"))
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


class _Server:
    """設定に書いた実行ファイルを、つながらないときだけ起動して待つ（アプリ終了時に止める）。"""

    def __init__(self, health_url: str) -> None:
        self.health_url = health_url
        self.process: subprocess.Popen | None = None

    def alive(self) -> bool:
        try:
            _http(self.health_url, timeout=2.0)
            return True
        except Exception:  # noqa: BLE001
            return False

    def ensure(self, args: list[str], cwd: Path, dll_dirs: list[str] | None = None, wait_sec: float = 180.0) -> None:
        if self.alive():
            return
        exe = Path(args[0])
        if not exe.is_file():
            raise RuntimeError(f"サーバーにつながらず、実行ファイルもありません: {exe}")
        # ビルドによっては DLL（llama.dll・ggml*.dll・CUDA ランタイム）が bin/ などにあるので PATH に足す
        dirs = [exe.parent, exe.parent / "bin", *(_path(d) for d in (dll_dirs or []))]
        env = dict(os.environ)
        env["PATH"] = os.pathsep.join([str(d) for d in dirs if d.is_dir()] + [env.get("PATH", "")])
        self.process = subprocess.Popen(args, cwd=str(cwd), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        deadline = time.monotonic() + wait_sec
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"サーバーが終了しました（exit {self.process.returncode}）")
            if self.alive():
                return
            time.sleep(0.5)
        raise RuntimeError("サーバーの起動がタイムアウトしました")

    def close(self) -> None:
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
        self.process = None


# ---------------------------------------------------------------------------- HTTP engines
class VoicevoxCompatible:
    """VOICEVOX 互換の HTTP API（AivisSpeech も同じ形）。"""

    def __init__(self, base_url: str, exe_candidates: list[Path]) -> None:
        self.base_url = base_url.rstrip("/")
        self.exe_candidates = exe_candidates
        self.process: subprocess.Popen | None = None  # このアプリが起動したエンジン（close で止める）

    def available(self) -> bool:
        try:
            _http(self.base_url + "/version", timeout=1.0)
            return True
        except Exception:  # noqa: BLE001
            return False

    def start_engine(self, use_gpu: bool = True, wait_sec: float = 90.0, cpu_num_threads: int | None = None) -> bool:
        """既定のインストール先のエンジンを起動し、応答するまで待つ（use_gpu で --use_gpu を付ける）。"""
        if self.available():
            return True
        exe = next((p for p in self.exe_candidates if p.is_file()), None)
        if exe is None:
            return False
        args = [str(exe), *(["--use_gpu"] if use_gpu else []),
                *(["--cpu_num_threads", str(cpu_num_threads)] if cpu_num_threads else [])]
        self.process = subprocess.Popen(args, cwd=str(exe.parent),
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        deadline = time.monotonic() + wait_sec
        while time.monotonic() < deadline:
            if self.available():
                return True
            if self.process.poll() is not None:
                return False
            time.sleep(1.0)
        return False

    def close(self) -> None:
        """このアプリが起動したエンジンだけ止める（前から動いていたエンジンはそのまま）。"""
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except Exception:  # noqa: BLE001
                self.process.kill()
        self.process = None

    def voices(self) -> list[tuple[str, str]]:
        out = []
        for sp in json.loads(_http(self.base_url + "/speakers", timeout=10)):
            for st in sp.get("styles", []):
                out.append((str(st["id"]), f"{sp.get('name', '')}（{st.get('name', '')}）"))
        return out

    def synthesize(self, text: str, voice: str, speed: float = 1.0) -> tuple[np.ndarray, int]:
        q = urllib.parse.urlencode({"text": text, "speaker": voice})
        query = json.loads(_http(f"{self.base_url}/audio_query?{q}", data=b"", method="POST"))
        query["speedScale"] = float(speed)
        wav = _http(f"{self.base_url}/synthesis?speaker={urllib.parse.quote(voice)}", json.dumps(query).encode("utf-8"))
        return _read_wav(wav)


class Mio:
    """mio-tts-cpp のサーバー（POST /mio/tts。結果の WAV はサーバーがファイルに書く）。"""

    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.url = str(cfg.get("url", "http://127.0.0.1:18089")).rstrip("/")
        self.server = _Server(self.url + "/health")

    def available(self) -> bool:
        if not self.server.alive() and self.cfg.get("server_exe"):
            exe = _path(self.cfg["server_exe"])
            refs = [{"key": k, "path": str(_path(v))} for k, v in self.cfg.get("references", {}).items()]
            port = urllib.parse.urlparse(self.url).port or 18089
            self.server.ensure([str(exe), "-m", str(_path(self.cfg["model"])), "-mv", str(_path(self.cfg["vocoder"])),
                                "--tts-wavlm-model", str(_path(self.cfg["wavlm"])), "--port", str(port),
                                # 既定の 768 では長い文（参照 + 生成 800 トークン）が入らず 400 になる
                                "--ctx-size", str(int(self.cfg.get("ctx_size", 2048))),
                                *(["-ngl", str(self.cfg["ngl"])] if "ngl" in self.cfg else []),
                                *(["--threads", str(self.cfg["threads"])] if "threads" in self.cfg else []),
                                "--reference-file-json", json.dumps(refs)], cwd=exe.parent,
                               dll_dirs=self.cfg.get("dll_dirs"))
        return self.server.alive()

    def voices(self) -> list[tuple[str, str]]:
        try:
            keys = json.loads(_http(self.url + "/mio/references", timeout=5))
            keys = keys.get("references", keys) if isinstance(keys, dict) else keys
            keys = [k.get("key", k) if isinstance(k, dict) else k for k in keys]
        except Exception:  # noqa: BLE001
            keys = list(self.cfg.get("references", {}))
        return [(str(k), str(k)) for k in keys] or [("jp_female", "jp_female")]

    def synthesize(self, text: str, voice: str, speed: float = 1.0) -> tuple[np.ndarray, int]:
        out = Path(tempfile.gettempdir()) / f"mio-tts-{os.getpid()}-{threading.get_ident()}.wav"
        body = {"text": text, "reference_key": voice, "n_predict": 800, "top_k": 50, "top_p": 1.0, "temp": 0.8,
                "repeat_penalty": 1.0, "output_file": str(out)}
        _http(self.url + "/mio/tts", json.dumps(body, ensure_ascii=False).encode("utf-8"))
        data = out.read_bytes()
        out.unlink(missing_ok=True)
        return _read_wav(data)

    def close(self) -> None:
        self.server.close()


class Qwen3TTSCpp:
    """Qwen3-TTS CustomVoice を audio.cpp のサーバーで動かす（POST /v1/audio/speech）。"""

    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.url = str(cfg.get("url", "http://127.0.0.1:18081")).rstrip("/")
        self.server = _Server(self.url + "/health")
        self.model_id = "qwen3-tts-customvoice"

    def available(self) -> bool:
        if not self.server.alive() and self.cfg.get("server_exe"):
            exe = _path(self.cfg["server_exe"])
            port = urllib.parse.urlparse(self.url).port or 18081
            config = {"host": "127.0.0.1", "port": port, "backend": "cuda", "device": 0, "threads": 8, "lazy_load": False,
                      "models": [{"id": self.model_id, "family": "qwen3_tts", "path": str(_path(self.cfg["model"])),
                                  "task": "tts", "mode": "offline"}]}
            cfg_file = Path(tempfile.gettempdir()) / f"qwen3-tts-cpp-{port}.json"
            cfg_file.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
            self.server.ensure([str(exe), "--config", str(cfg_file)], cwd=exe.parent, dll_dirs=self.cfg.get("dll_dirs"))
        return self.server.alive()

    def voices(self) -> list[tuple[str, str]]:
        return [(v, v + ("（日本語）" if v == "Ono_Anna" else "")) for v in self.cfg.get("voices", ["Ono_Anna"])]

    def synthesize(self, text: str, voice: str, speed: float = 1.0) -> tuple[np.ndarray, int]:
        options = {"speaker": voice, "instruct": "", "language": "japanese", "do_sample": True, "temperature": 0.9,
                   "top_k": 50, "top_p": 1.0, "repetition_penalty": 1.05}
        body = {"model": self.model_id, "input": text, "voice": voice, "response_format": "wav", "options": options}
        return _read_wav(_http(self.url + "/v1/audio/speech", json.dumps(body, ensure_ascii=False).encode("utf-8")))

    def close(self) -> None:
        self.server.close()


# ---------------------------------------------------------------------------- in-process engines
class VoicevoxCore:
    """VOICEVOX Core（voicevox_core の blocking API）。声は使うときにその VVM だけ読み込む。"""

    def __init__(self, cfg: dict) -> None:
        from voicevox_core.blocking import Onnxruntime, OpenJtalk, Synthesizer, VoiceModelFile

        root = _path(cfg.get("runtime_dir", "voicevox_runtime"))
        ort_name = "voicevox_onnxruntime.dll" if sys.platform == "win32" else "libvoicevox_onnxruntime.so"
        ort_file = next(iter(sorted(root.glob(f"onnxruntime/**/{ort_name}*"))), None)
        if ort_file is None:
            raise RuntimeError(f"{root} に onnxruntime が見つかりません（ダウンローダーで取った一式を置く）")
        dict_dir = next(iter(sorted(root.glob("dict/open_jtalk_dic_utf_8-*"))), None)
        mode = str(cfg.get("acceleration", "CPU")).upper()
        if mode in ("GPU", "AUTO"):
            # CUDA 版の ONNX Runtime は cuDNN 9・cuBLAS などの DLL を要る。PyTorch（CUDA 版）が入っていればその DLL を使う
            dll_dirs = [_path(d) for d in cfg.get("dll_dirs", [])]
            try:
                import torch

                dll_dirs.append(Path(torch.__file__).parent / "lib")
            except ImportError:
                pass
            for d in dll_dirs:
                if d.is_dir():
                    os.add_dll_directory(str(d))
                    os.environ["PATH"] = str(d) + os.pathsep + os.environ.get("PATH", "")
        ort = Onnxruntime.load_once(filename=str(ort_file))
        # cpu_num_threads を省くと遅い（24 コアの PC で 8 スレッドの約半分の速さだった）
        self.synth = Synthesizer(ort, OpenJtalk(str(dict_dir)), acceleration_mode=mode,
                                 cpu_num_threads=int(cfg.get("cpu_threads", 8)))
        self.VoiceModelFile = VoiceModelFile
        self.style_to_vvm: dict[int, Path] = {}
        self.names: list[tuple[str, str]] = []
        for vvm in sorted((root / "models" / "vvms").glob("*.vvm"), key=lambda p: int(p.stem) if p.stem.isdigit() else 0):
            with VoiceModelFile.open(str(vvm)) as model:
                for character in model.metas:
                    for style in character.styles:
                        self.style_to_vvm[style.id] = vvm
                        self.names.append((str(style.id), f"{character.name}（{style.name}）"))
        self.loaded: set[Path] = set()

    def available(self) -> bool:
        return True

    def voices(self) -> list[tuple[str, str]]:
        return self.names

    def synthesize(self, text: str, voice: str, speed: float = 1.0) -> tuple[np.ndarray, int]:
        style = int(voice)
        vvm = self.style_to_vvm[style]
        if vvm not in self.loaded:
            with self.VoiceModelFile.open(str(vvm)) as model:
                self.synth.load_voice_model(model)
            self.loaded.add(vvm)
        query = self.synth.create_audio_query(text, style)
        query.speed_scale = float(speed)
        query.pre_phoneme_length = 0.0  # 先頭の無音（既定 0.1 秒）を入れない
        return _read_wav(bytes(self.synth.synthesis(query, style)))

    @property
    def can_stream(self) -> bool:
        """ストリーミング合成ができるか（voicevox_core 0.17.1 から）。"""
        return hasattr(self.synth, "streaming_synthesis")

    def synthesize_stream(self, text: str, voice: str = "", speed: float = 1.0):
        """voicevox_core 0.17.1 のストリーミング合成（新形式 v2 の VVM が要る）。約 0.3 秒ずつ音を返す
        （benchmarks/tts/scripts/stream_tts.py とアプリ）。声を省くと最初の声（測定と同じ）。"""
        style = int(voice or self.names[0][0])
        vvm = self.style_to_vvm[style]
        if vvm not in self.loaded:
            with self.VoiceModelFile.open(str(vvm)) as model:
                self.synth.load_voice_model(model)
            self.loaded.add(vvm)
        query = self.synth.create_audio_query(text, style)
        query.speed_scale = float(speed)
        query.pre_phoneme_length = 0.0
        self._rate = int(query.output_sampling_rate)
        chunks = iter(self.synth.streaming_synthesis(query, style))
        next(chunks)  # 先頭の 44 バイトは WAV のヘッダー
        for pcm in chunks:
            yield np.frombuffer(bytes(pcm), dtype=np.int16).astype(np.float32) / 32768.0

    @property
    def sample_rate(self) -> int:
        return getattr(self, "_rate", 24000)


class Irodori:
    """Irodori-TTS v4.1（irodori_tts の InferenceRuntime。参照音声なしで、声はキャプションで指定）。"""

    def __init__(self, cfg: dict) -> None:
        import torch
        from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest, download_hf_checkpoint

        device = str(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
        precision = "bf16" if device.startswith("cuda") else "fp32"
        if device.startswith("cuda"):
            torch.set_float32_matmul_precision("high")
        self.SamplingRequest = SamplingRequest
        self.steps = int(cfg.get("steps", 40))  # 公式の既定（MeanFlow でないチェックポイント）
        # 参照音声（声のクローン）。省くとキャプションだけで声を決める（MaAI-SDS は参照音声と 16 ステップ）
        self.reference_audio = str(cfg.get("reference_audio", "") or "")
        if self.reference_audio:
            # Windows の torchaudio 2.9 以降の load は FFmpeg の DLL を要る torchcodec を使うので、soundfile で読む
            import soundfile as sf
            import torchaudio

            def _load(path, *args, **kwargs):
                x, rate = sf.read(str(path), dtype="float32", always_2d=True)
                return torch.from_numpy(x.T.copy()), rate

            torchaudio.load = _load
        self.schedule = str(cfg.get("t_schedule_mode", "linear"))  # 公式の高速化の例は steps=6 と sway
        self.captions = list(cfg.get("captions", ["明るく自然な日本語の声"]))
        self.runtime = InferenceRuntime.from_key(RuntimeKey(
            checkpoint=download_hf_checkpoint(str(cfg.get("checkpoint", "Aratako/Irodori-TTS-v4.1-Small"))),
            model_device=device, codec_repo="Aratako/Semantic-DACVAE-Japanese-32dim", model_precision=precision,
            codec_device=device, codec_precision=precision, codec_deterministic_encode=True,
            codec_deterministic_decode=True, compile_model=False, compile_dynamic=False,
        ))

    def available(self) -> bool:
        return True

    def voices(self) -> list[tuple[str, str]]:
        return [(c, c) for c in self.captions]

    def synthesize(self, text: str, voice: str, speed: float = 1.0) -> tuple[np.ndarray, int]:
        ref = {"ref_wav": str(_path(self.reference_audio))} if self.reference_audio else {"no_ref": True}
        req = self.SamplingRequest(text=text, caption=voice, num_steps=self.steps, cfg_scale_text=3.0,
                                   cfg_scale_caption=3.0, cfg_scale_speaker=5.0, seed=42,
                                   t_schedule_mode=self.schedule, **ref)
        result = self.runtime.synthesize(req, log_fn=None)
        return result.audio.detach().float().cpu().numpy().reshape(-1), int(result.sample_rate)


class IrodoriV5:
    """Irodori-TTS v5（2026-12-07。v5 専用のコードなので別の環境 .venv-irodori5 で動かす）。

    v5 Small は声を voice_caption（v4.1 の caption と同じ文）で指定し、参照音声は使わない。ステップ数・CFG は
    公式の既定（40 ステップ、text 3.0・voice 3.0）。
    v5 Small MF（MeanFlow で 4 ステップに縮めたもの）は voice_caption を受け付けないので、設定の ref_wav の参照音声で
    声を決める。ステップ数は設定に steps が無ければモデルの既定（MF は 4、RF は 40）。
    精度は設定の precision（既定は bf16。公式の CLI の既定は fp32）。透かし（SilentCipher）は入れていない環境で測る。
    DeNA の PDD 蒸留版（2026-12-16。設定の pdd_steps に 2 か 4）は、モデルカードのコードのとおり出力層と sampler を差し替える。"""

    def __init__(self, cfg: dict) -> None:
        import torch
        from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest, download_hf_checkpoint

        _soundfile_without_torchcodec()
        if cfg.get("pdd_steps"):
            _patch_irodori_pdd(int(cfg["pdd_steps"]))
        device = str(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
        precision = str(cfg.get("precision", "bf16")) if device.startswith("cuda") else "fp32"
        if device.startswith("cuda"):
            torch.set_float32_matmul_precision("high")
        else:
            torch.set_num_threads(int(cfg.get("threads", 8)))
        self.SamplingRequest = SamplingRequest
        self.steps = int(cfg["steps"]) if cfg.get("steps") else None
        self.ref_wav = str(_ref_wav(cfg["ref_wav"])) if cfg.get("ref_wav") else ""
        self.captions = list(cfg.get("captions", ["明るく自然な日本語の声"]))
        self.runtime = InferenceRuntime.from_key(RuntimeKey(
            checkpoint=download_hf_checkpoint(str(cfg.get("checkpoint", "Aratako/Irodori-TTS-v5-Small"))),
            model_device=device, model_precision=precision, codec_device=device, codec_precision=precision,
        ))
        if cfg.get("decoder"):  # DeNA の蒸留したデコーダー（w768-48k / w384-48k。48 kHz のものだけ差し替えられる）
            self.runtime.codec.model.quantizer.out_proj = torch.nn.Identity()
            self.runtime.codec.model.decoder = _distilled_decoder(str(cfg["decoder"])).to(
                self.runtime.codec.device, self.runtime.codec.dtype)

    def available(self) -> bool:
        return True

    def voices(self) -> list[tuple[str, str]]:
        if self.ref_wav:
            return [("ref", f"参照音声（{Path(self.ref_wav).name}）")]
        return [(c, c) for c in self.captions]

    def synthesize(self, text: str, voice: str, speed: float = 1.0) -> tuple[np.ndarray, int]:
        if self.ref_wav:
            req = self.SamplingRequest(text=text, ref_wav=self.ref_wav, num_steps=self.steps, seed=42)
        else:
            req = self.SamplingRequest(text=text, voice_caption=voice, num_steps=self.steps or 40, seed=42)
        result = self.runtime.synthesize(req, log_fn=None)
        return result.audio.detach().float().cpu().numpy().reshape(-1), int(result.sample_rate)


def _distilled_decoder(folder: str):
    """dena-ai/Semantic-DACVAE-Japanese-32dim-Distilled-Decoder の 1 つ（モデルカードのコードのとおり）。"""
    import torch
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    from torch import nn

    strides = {48000: (12, 10, 8, 2), 24000: (12, 10, 4, 2)}

    class Snake(nn.Module):
        def __init__(self, channels):
            super().__init__()
            self.alpha = nn.Parameter(torch.ones(1, channels, 1))

        def forward(self, x):
            return x + (self.alpha + 1e-9).reciprocal() * torch.sin(self.alpha * x).square()

    class Residual(nn.Module):
        def __init__(self, channels, dilation):
            super().__init__()
            self.layers = nn.Sequential(Snake(channels), nn.Conv1d(channels, channels, 7, padding=3 * dilation, dilation=dilation),
                                        Snake(channels), nn.Conv1d(channels, channels, 1))

        def forward(self, x):
            return x + self.layers(x)

    class DistilledDecoder(nn.Module):
        def __init__(self, width, sample_rate):
            super().__init__()
            self.projection = nn.Conv1d(32, 1024, 1)
            self.intro = nn.Conv1d(1024, width, 7, padding=3)
            self.blocks = nn.ModuleList()
            for i, stride in enumerate(strides[sample_rate]):
                before, after = width // 2**i, width // 2 ** (i + 1)
                self.blocks.append(nn.Sequential(Snake(before), nn.ConvTranspose1d(before, after, 2 * stride, stride=stride,
                                                                                   padding=stride // 2),
                                                 *(Residual(after, d) for d in (1, 3, 9))))
            last = width // 16
            self.post = nn.Sequential(Snake(last), nn.Conv1d(last, 1, 7, padding=3), nn.Tanh())

        def forward(self, latent):
            x = self.intro(self.projection(latent))
            for block in self.blocks:
                x = block(x)
            return self.post(x)

    d = Path(snapshot_download("dena-ai/Semantic-DACVAE-Japanese-32dim-Distilled-Decoder", allow_patterns=[f"{folder}/*"])) / folder
    config = json.loads((d / "config.json").read_text(encoding="utf-8"))
    if int(config["sample_rate"]) != 48000:
        raise ValueError("Irodori の実行系に差し替えられるのは 48 kHz のデコーダーだけ")
    decoder = DistilledDecoder(**config)
    decoder.load_state_dict(load_file(str(d / "model.safetensors")))
    return decoder.eval().requires_grad_(False)


class OpenAISpeech:
    """OpenAI の音声合成 API（POST /v1/audio/speech）を話すサーバー。irodori-cpu serve などに使う。
    設定: url（/v1 の手前まで）、model、voice、extra（リクエストに足す項目）。
    server_exe（irodori-cpu の実行ファイル）があれば、空いているポートで自分で立ち上げる。そのときは precision（int8 / f32）・
    threads・ref_wav（この録音から声のファイルを作る）・model_dir（モデルの置き場所）も使う。"""

    def __init__(self, cfg: dict) -> None:
        self.url = str(cfg.get("url", "http://127.0.0.1:8080")).rstrip("/")
        self.model = cfg.get("model")
        self.voice = str(cfg.get("voice", "none"))
        self.extra = dict(cfg.get("extra", {}))
        self.server = None
        if cfg.get("server_exe"):
            self._start(cfg)

    def _start(self, cfg: dict) -> None:
        from runtimes.servers import Server, free_port

        exe = _path(cfg["server_exe"])
        if not exe.is_file():
            raise RuntimeError(f"{exe} がありません。docs/runtimes.md の「irodori-cpu」の手順でビルドしてください")
        env = {"SPEECH_MODEL_DIR": str(_path(cfg.get("model_dir", "models/speechcpp")))}
        wav = _ref_wav(cfg.get("ref_wav", "ref"))
        voice = exe.parent / "voices" / f"{wav.stem}.voice.gguf"  # 版で中身が変わる（0.1.8 と 0.2.1 は別）ので、ビルドごとに作る
        if not voice.is_file() or voice.stat().st_mtime < wav.stat().st_mtime:
            voice.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run([str(exe), "voice", "--model", str(self.model), str(wav), str(voice)], check=True, env={**os.environ, **env},
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        port = free_port()
        self.url = f"http://127.0.0.1:{port}"
        self.server = Server([str(exe), "serve", str(self.model), "--host", "127.0.0.1", "--port", str(port), "--threads", str(cfg.get("threads", 8)),
                              "--precision", str(cfg.get("precision", "int8")), "--add-voice", f"{self.voice}={voice}"], self.url + "/health",
                             env=env, log=REPO / "data" / "runtime_irodori_cpu.log")

    def close(self) -> None:
        if self.server is not None:
            self.server.close()
            self.server = None

    def available(self) -> bool:
        try:
            _http(self.url + "/health", timeout=2.0)
            return True
        except Exception:  # noqa: BLE001
            return False

    def voices(self) -> list[tuple[str, str]]:
        return [(self.voice, "参照音声（クローン）" if self.server else self.voice)]

    def synthesize(self, text: str, voice: str, speed: float = 1.0) -> tuple[np.ndarray, int]:
        body = {"input": text, "voice": voice or self.voice, "response_format": "wav", **self.extra}
        if self.model:
            body["model"] = self.model
        return _read_wav(_http(self.url + "/v1/audio/speech", json.dumps(body, ensure_ascii=False).encode("utf-8"), timeout=600))


def _patch_irodori_pdd(steps: int) -> None:
    """dena-ai/Irodori-TTS-v5-Small-PDD-* のモデルカードのコード（irodori-tts 671c62b で確かめたもの）。出力層はステップごとに
    速度の頭を持ち、ガイダンスは重みに蒸留されているので 1 ステップ 1 回の順伝播。ステップ数・CFG の指定は無視される。"""
    import math

    import irodori_tts.checkpoint
    import irodori_tts.generation
    import torch

    base = irodori_tts.checkpoint.TextToLatentRFDiT
    if getattr(base, "_pdd_steps", None) == steps:
        return
    base = getattr(base, "_pdd_base", base)

    class PDDModel(base):
        _pdd_steps, _pdd_base = steps, base

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            out = self.out_proj
            self.out_proj = torch.nn.Linear(out.in_features, steps * out.out_features)

    def schedule() -> torch.Tensor:
        grid = torch.cos(torch.arange(129, dtype=torch.float64) * math.pi / 256)
        grid[0], grid[-1] = 1.0, 0.0
        return grid.float()[:: 128 // steps]

    @torch.inference_mode()
    def sample_pdd(model, conditions, latent_mask, *, initial_noise, use_context_kv_cache=True, **_):
        x = initial_noise.float()
        context = model.project_context(conditions) if use_context_kv_cache else None
        times = schedule().to(x.device)
        for i in range(steps):
            t = times[i].expand(x.shape[0]).to(model.dtype)
            out = model.velocity(x.to(model.dtype), t, conditions, latent_mask, context_kv=context)
            velocity = out.reshape(*x.shape[:2], steps, x.shape[2])[:, :, i].float()
            x = x + (times[i + 1] - times[i]) * velocity
        return x.to(model.dtype)

    irodori_tts.checkpoint.TextToLatentRFDiT = PDDModel
    irodori_tts.generation.sample_euler_rf_cfg = sample_pdd


def _soundfile_without_torchcodec() -> None:
    """torchaudio 2.9 以降の load は torchcodec（FFmpeg の DLL）を使う。無い Windows では ImportError になり、
    Irodori-TTS v5 の soundfile への切り替え（RuntimeError しか拾わない）が効かず参照音声を読めないので、差し替える。"""
    try:
        import torchcodec  # noqa: F401
        return
    except Exception:  # noqa: BLE001
        pass
    import soundfile as sf
    import torch
    import torchaudio

    def _load(path, *args, **kwargs):
        data, rate = sf.read(str(path), dtype="float32", always_2d=True)
        return torch.from_numpy(np.ascontiguousarray(data.T)), int(rate)

    torchaudio.load = _load


class SupertonicCpp:
    """Supertonic 3 を audio.cpp の常駐サーバー（GGUF・CUDA）で動かす（MaAI-SDS の SupertonicEngine と同じ）。"""

    def __init__(self, cfg: dict) -> None:
        self.port = int(cfg.get("port", 18082))
        self.url = f"http://127.0.0.1:{self.port}"
        self.model_id = "supertonic-3"
        self.steps = max(1, min(int(cfg.get("steps", 8)), 8))
        self.server_exe = _path(cfg.get("server_exe", "audio.cpp/build/windows-cuda-release/bin/audiocpp_server.exe"))
        self.model_path = _path(cfg.get("model", "audio.cpp/models/Supertonic-3-GGUF/supertonic-3-orig.gguf"))
        self.server = _Server(self.url + "/health")
        if not self.server.alive():
            config = {"host": "127.0.0.1", "port": self.port, "backend": "cuda", "device": 0, "threads": 8,
                      "lazy_load": False,
                      "models": [{"id": self.model_id, "family": "supertonic", "path": str(self.model_path), "task": "tts",
                                  "mode": "offline",
                                  "default_request_options": {"voice_id": "F1", "num_inference_steps": self.steps,
                                                              "language": "ja", "speaking_rate": 1.0}}]}
            config_file = Path(tempfile.gettempdir()) / f"ttskit-supertonic-{self.port}.json"
            config_file.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
            self.server.ensure([str(self.server_exe), "--config", str(config_file)], cwd=self.server_exe.parent.parent.parent.parent)

    def available(self) -> bool:
        return self.server.alive()

    def voices(self) -> list[tuple[str, str]]:
        return [(v, f"{'女性' if v.startswith('F') else '男性'} {v}") for v in
                ["F1", "F2", "F3", "F4", "F5", "M1", "M2", "M3", "M4", "M5"]]

    def synthesize(self, text: str, voice: str, speed: float = 1.0) -> tuple[np.ndarray, int]:
        voice = voice or "F1"
        body = {"model": self.model_id, "input": text, "voice": voice, "response_format": "wav",
                "options": {"voice_id": voice, "num_inference_steps": self.steps, "language": "ja", "speaking_rate": float(speed)}}
        return _read_wav(_http(self.url + "/v1/audio/speech", json.dumps(body, ensure_ascii=False).encode("utf-8")))

    def close(self) -> None:
        self.server.close()


class Supertonic:
    """Supertonic 3（ONNX・CPU。リポジトリは 2026-07 にアーカイブ済み）。"""

    def __init__(self, cfg: dict | None = None) -> None:
        from supertonic import TTS

        threads = (cfg or {}).get("threads")  # 省くと ONNX Runtime の既定（全コア。E コアも含む）
        kwargs = {"intra_op_num_threads": int(threads)} if threads else {}
        self.tts = TTS(model="supertonic-3", auto_download=True, **kwargs)
        self._styles: dict[str, object] = {}

    def available(self) -> bool:
        return True

    def voices(self) -> list[tuple[str, str]]:
        return [(v, f"{'女性' if v.startswith('F') else '男性'} {v}") for v in
                ["F1", "F2", "F3", "F4", "F5", "M1", "M2", "M3", "M4", "M5"]]

    def synthesize(self, text: str, voice: str, speed: float = 1.0) -> tuple[np.ndarray, int]:
        style = self._styles.get(voice) or self.tts.get_voice_style(voice)
        self._styles[voice] = style
        wav, _dur = self.tts.synthesize(text=text, voice_style=style, lang="ja", total_steps=8, speed=1.05 * speed)
        return np.asarray(wav, dtype=np.float32).reshape(-1), int(self.tts.sample_rate)


class Qwen3TTS:
    """Qwen3-TTS（qwen-tts・PyTorch）。

    CustomVoice は日本語の声 Ono_Anna、Base は参照音声（data/voices/default_24k.wav）で声をクローンする。
    ggml の実行系（CrispASR・speech.cpp・audio.cpp）と同じモデル・同じ声で比べるための元の実装。
    """

    MODEL = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"

    def __init__(self, cfg: dict | None = None) -> None:
        import torch
        from qwen_tts import Qwen3TTSModel

        cfg = cfg or {}
        self.repo = str(cfg.get("model", self.MODEL))
        self.clone = "-Base" in self.repo
        self.model = Qwen3TTSModel.from_pretrained(
            self.repo, device_map="cuda:0" if torch.cuda.is_available() else "cpu",
            dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        )
        self.prompt = None
        if self.clone:
            self.prompt = self.model.create_voice_clone_prompt(
                ref_audio=str(_ref_wav("ref")),
                ref_text=_ref_text())

    def available(self) -> bool:
        return True

    def voices(self) -> list[tuple[str, str]]:
        return [("", "参照音声（クローン）")] if self.clone else [("Ono_Anna", "Ono_Anna（日本語）")]

    def synthesize(self, text: str, voice: str, speed: float = 1.0) -> tuple[np.ndarray, int]:
        limit = min(1024, max(256, len(text) * 6 + 120))
        if self.clone:
            wavs, rate = self.model.generate_voice_clone(text=text, language="Japanese",
                                                         voice_clone_prompt=self.prompt, max_new_tokens=limit)
        else:
            wavs, rate = self.model.generate_custom_voice(
                text=text, language="Japanese", speaker=voice or "Ono_Anna", instruct="",
                max_new_tokens=limit, do_sample=True, temperature=0.9,
            )
        return np.asarray(wavs[0], dtype=np.float32), int(rate)


class OmniVoiceTTS:
    """OmniVoice（k2-fsa の omnivoice・PyTorch・FP16）。参照音声も声の説明も付けない（実行系の測定と同じ）。"""

    def __init__(self, cfg: dict | None = None) -> None:
        import torch
        from omnivoice import OmniVoice

        cuda = torch.cuda.is_available()
        self.model = OmniVoice.from_pretrained(str((cfg or {}).get("model", "k2-fsa/OmniVoice")),
                                               device_map="cuda:0" if cuda else "cpu",
                                               dtype=torch.float16 if cuda else torch.float32)

    def available(self) -> bool:
        return True

    def voices(self) -> list[tuple[str, str]]:
        return [("", "既定の声")]

    def synthesize(self, text: str, voice: str, speed: float = 1.0) -> tuple[np.ndarray, int]:
        audio = self.model.generate(text=text, language="ja")
        return np.asarray(audio[0], dtype=np.float32).reshape(-1), 24000


class CosyVoice3:
    """Fun-CosyVoice3-0.5B（公式の CosyVoice・PyTorch）。参照音声 data/voices/default.wav で声をクローンする。

    公式の例のとおり、日本語は文も参照音声の書き起こしもカタカナで渡す（設定の kana = true で、親の VenvEngine が
    pyopenjtalk で直してから渡す。書き起こしは設定の ref_text に入る）。
    """

    def __init__(self, cfg: dict | None = None) -> None:
        import sys

        from huggingface_hub import snapshot_download

        cfg = cfg or {}
        root = _path(cfg.get("root", "models/src/CosyVoice"))
        for sub in (root, root / "third_party" / "Matcha-TTS"):
            if str(sub) not in sys.path:
                sys.path.insert(0, str(sub))
        # Windows の torchaudio 2.9 以降の load は FFmpeg の DLL を要る torchcodec を使うので、soundfile で読む
        import soundfile as sf
        import torch
        import torchaudio

        def _load(path, *args, **kwargs):
            x, rate = sf.read(str(path), dtype="float32", always_2d=True)
            return torch.from_numpy(x.T.copy()), rate

        torchaudio.load = _load
        from cosyvoice.cli.cosyvoice import AutoModel

        self.model = AutoModel(model_dir=snapshot_download(str(cfg.get("model", "FunAudioLLM/Fun-CosyVoice3-0.5B-2512"))))
        self.ref_wav = str(_ref_wav("ref", 16000))
        ref_text = str(cfg.get("ref_text") or _ref_text())
        self.prompt = "You are a helpful assistant.<|endofprompt|>" + ref_text

    def available(self) -> bool:
        return True

    def voices(self) -> list[tuple[str, str]]:
        return [("", "参照音声（クローン）")]

    def synthesize(self, text: str, voice: str, speed: float = 1.0) -> tuple[np.ndarray, int]:
        parts = [j["tts_speech"] for j in self.model.inference_zero_shot(text, self.prompt, self.ref_wav, stream=False)]
        audio = np.concatenate([p.cpu().numpy().reshape(-1) for p in parts]) if parts else np.zeros(0)
        return audio.astype(np.float32), int(self.model.sample_rate)

    def synthesize_stream(self, text: str, voice: str = ""):
        """公式のストリーミング（stream=True）。音のかたまりを作れた順に返す（benchmarks/tts/scripts/stream_tts.py）。"""
        for j in self.model.inference_zero_shot(text, self.prompt, self.ref_wav, stream=True):
            yield j["tts_speech"].cpu().numpy().reshape(-1).astype(np.float32)

    @property
    def sample_rate(self) -> int:
        return int(self.model.sample_rate)


class StyleBertVITS2:
    """Style-Bert-VITS2 JP-Extra（litagin の pip 版・PyTorch）。声は JVNV コーパス（CC BY-SA 4.0）で学習した
    公式の例のモデル（設定の voice、既定 jvnv-F1-jp）。AivisSpeech はこの系統のモデルを ONNX で動かす。"""

    def __init__(self, cfg: dict | None = None) -> None:
        from huggingface_hub import hf_hub_download
        from style_bert_vits2.constants import Languages
        from style_bert_vits2.nlp import bert_models
        from style_bert_vits2.tts_model import TTSModel

        cfg = cfg or {}
        bert = str(cfg.get("bert", "ku-nlp/deberta-v2-large-japanese-char-wwm"))
        bert_models.load_model(Languages.JP, bert)
        bert_models.load_tokenizer(Languages.JP, bert)
        repo, voice = str(cfg.get("repo", "litagin/style_bert_vits2_jvnv")), str(cfg.get("voice", "jvnv-F1-jp"))
        files = {"jvnv-F1-jp": "jvnv-F1-jp_e160_s14000.safetensors", "jvnv-F2-jp": "jvnv-F2_e166_s20000.safetensors",
                 "jvnv-M1-jp": "jvnv-M1-jp_e158_s14000.safetensors", "jvnv-M2-jp": "jvnv-M2-jp_e159_s17000.safetensors"}
        get = lambda f: hf_hub_download(repo, f"{voice}/{f}")  # noqa: E731
        self.voice = voice
        self.model = TTSModel(model_path=get(files[voice]), config_path=get("config.json"),
                              style_vec_path=get("style_vectors.npy"), device=str(cfg.get("device", "cuda")))
        self.model.load()

    def available(self) -> bool:
        return True

    def voices(self) -> list[tuple[str, str]]:
        return [(self.voice, self.voice)]

    def synthesize(self, text: str, voice: str, speed: float = 1.0) -> tuple[np.ndarray, int]:
        rate, audio = self.model.infer(text=text, length=1.0 / max(0.1, speed))
        audio = np.asarray(audio)
        if audio.dtype == np.int16:
            audio = audio.astype(np.float32) / 32768.0
        return audio.astype(np.float32), int(rate)


class GPTSoVITS:
    """GPT-SoVITS（公式のリポジトリ models/src/GPT-SoVITS・PyTorch）。学習なしで、参照音声 data/voices/default.wav
    （と書き起こし）から声をクローンする。版は設定の version（既定 v2ProPlus）。"""

    WEIGHTS = {"v2ProPlus": ("s1v3.ckpt", "v2Pro/s2Gv2ProPlus.pth"), "v2Pro": ("s1v3.ckpt", "v2Pro/s2Gv2Pro.pth"),
               "v4": ("s1v3.ckpt", "gsv-v4-pretrained/s2Gv4.pth")}

    def __init__(self, cfg: dict | None = None) -> None:
        import sys

        cfg = cfg or {}
        root = _path(cfg.get("root", "models/src/GPT-SoVITS"))
        for sub in (root, root / "GPT_SoVITS"):
            if str(sub) not in sys.path:
                sys.path.insert(0, str(sub))
        os.chdir(root)  # 中で pretrained_models などをリポジトリからの相対パスで読む
        from TTS_infer_pack.TTS import TTS, TTS_Config

        version = str(cfg.get("version", "v2ProPlus"))
        pm = root / "GPT_SoVITS" / "pretrained_models"
        t2s, vits = self.WEIGHTS[version]
        dev = str(cfg.get("device", "cuda"))
        conf = TTS_Config({"custom": {"device": dev, "is_half": dev.startswith("cuda"), "version": version,
                                      "t2s_weights_path": str(pm / t2s), "vits_weights_path": str(pm / vits),
                                      "bert_base_path": str(pm / "chinese-roberta-wwm-ext-large"),
                                      "cnhuhbert_base_path": str(pm / "chinese-hubert-base")}})
        self.tts = TTS(conf)
        self.ref_wav = str(_ref_wav("ref", 16000))
        self.ref_text = _ref_text()

    def available(self) -> bool:
        return True

    def voices(self) -> list[tuple[str, str]]:
        return [("", "参照音声（クローン）")]

    def _inputs(self, text: str, speed: float, streaming: bool = False) -> dict:
        return {"text": text, "text_lang": "ja", "ref_audio_path": self.ref_wav, "prompt_text": self.ref_text,
                "prompt_lang": "ja", "text_split_method": "cut5", "speed_factor": speed, "seed": 0,
                "streaming_mode": streaming, "parallel_infer": not streaming}

    def synthesize(self, text: str, voice: str, speed: float = 1.0) -> tuple[np.ndarray, int]:
        parts, rate = [], 32000
        for rate, audio in self.tts.run(self._inputs(text, speed)):
            parts.append(np.asarray(audio))
        audio = np.concatenate(parts) if parts else np.zeros(0, np.int16)
        if audio.dtype == np.int16:
            audio = audio.astype(np.float32) / 32768.0
        return audio.astype(np.float32), int(rate)

    def synthesize_stream(self, text: str, voice: str = ""):
        """公式のストリーミング（streaming_mode）。音のかたまりを作れた順に返す。"""
        for rate, audio in self.tts.run(self._inputs(text, 1.0, streaming=True)):
            self._rate = int(rate)
            a = np.asarray(audio)
            yield (a.astype(np.float32) / 32768.0) if a.dtype == np.int16 else a.astype(np.float32)

    @property
    def sample_rate(self) -> int:
        return getattr(self, "_rate", 32000)


class Tsukasa:
    """Tsukasa Speech（Respair/Tsukasa_Speech のフォルダーを読み込む。参照音声の声で話す）。"""

    def __init__(self, cfg: dict) -> None:
        self.root = _path(cfg.get("root", "Tsukasa-HF"))
        self.reference = str(cfg.get("reference_audio", "")).strip()
        if not self.root.is_dir():
            raise RuntimeError(f"Tsukasa のフォルダーがありません: {self.root}")
        if not self.reference or not _path(self.reference).is_file():
            raise RuntimeError("tts_engines.toml の [tsukasa] reference_audio に、使ってよい参照音声の WAV を書いてください")
        import transformers

        if not hasattr(transformers.PreTrainedModel, "all_tied_weights_keys"):
            transformers.PreTrainedModel.all_tied_weights_keys = {}  # 新しい transformers との互換
        old = Path.cwd()
        sys.path.insert(0, str(self.root))
        try:
            os.chdir(self.root)  # importable.py は設定ファイルを今いるフォルダーから読む
            import importable
            from Utils.phonemize import mixed_phon
        finally:
            os.chdir(old)
        self.module, self.phonemizer = importable, mixed_phon
        self.style = self.module.compute_style_through_clip(str(_path(self.reference)))

    def available(self) -> bool:
        return True

    def voices(self) -> list[tuple[str, str]]:
        return [("ref", f"参照音声: {Path(self.reference).name}")]

    def synthesize(self, text: str, voice: str, speed: float = 1.0) -> tuple[np.ndarray, int]:
        phonemes = self.phonemizer.smart_phonemize(text)  # 生の日本語を渡すと波形が崩れる
        wav = self.module.inference(phonemes, self.style, alpha=0.3, beta=0.7, diffusion_steps=5,
                                    embedding_scale=1, rate_of_speech=float(speed))
        return np.nan_to_num(np.asarray(wav, dtype=np.float32).reshape(-1)), 24000


class Kokoro:
    """Kokoro 82M（日本語は misaki の音素化。読みが崩れやすいので比較用）。"""

    def __init__(self, cfg: dict) -> None:
        from kokoro import KPipeline

        self.pipeline = KPipeline(lang_code="j")
        self.voice_names = list(cfg.get("voices", ["jf_alpha"]))

    def available(self) -> bool:
        return True

    def voices(self) -> list[tuple[str, str]]:
        return [(v, v) for v in self.voice_names]

    def synthesize(self, text: str, voice: str, speed: float = 1.0) -> tuple[np.ndarray, int]:
        chunks = [np.asarray(audio, dtype=np.float32) for _g, _p, audio in self.pipeline(text, voice=voice, speed=speed)]
        return (np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)), 24000


class Zonos3:
    """Zyphra ZONOS3-Mini を C++/ggml のサーバー（zonos3-server）で動かす（POST /v2/generate）。

    コマンドラインの zonos3-cli は Windows で日本語の引数が文字化けするので、UTF-8 の JSON を送れるサーバーを使う。
    日本語の既定の声は無いので、ほかの言語の既定の声で日本語を読ませる（参照音声で声を変えることもできる）。
    """

    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.url = str(cfg.get("url", "http://127.0.0.1:1919")).rstrip("/")
        self.server = _Server(self.url + "/v2/capabilities")
        self._voices: list[tuple[str, str]] | None = None

    def available(self) -> bool:
        if not self.server.alive() and self.cfg.get("server_exe"):
            exe = _path(self.cfg["server_exe"])
            model = _path(self.cfg.get("model", "models/src/ZONOS3-Mini/servers/ggml/gguf/backbone-ptq.gguf"))
            port = urllib.parse.urlparse(self.url).port or 1919
            args = [str(exe), str(model), "--gpu" if self.cfg.get("gpu", True) else "--cpu", "--port", str(port)]
            if self.cfg.get("voices_dir"):
                args += ["--tts-default-voices-dir", str(_path(self.cfg["voices_dir"]))]
            self.server.ensure(args, cwd=model.parent.parent, dll_dirs=self.cfg.get("dll_dirs"))
        return self.server.alive()

    def voices(self) -> list[tuple[str, str]]:
        if self._voices is None:
            speakers = json.loads(_http(self.url + "/v2/speakers"))["speakers"]
            self._voices = [("", "既定の声")] + [(s["id"], s["label"]) for s in speakers]
        return self._voices

    def synthesize(self, text: str, voice: str, speed: float = 1.0) -> tuple[np.ndarray, int]:
        body = {"text": text, "language": "ja", "stream": False, "format": "wav", "seed": int(self.cfg.get("seed", 1))}
        if voice:
            body["speaker_embedding_id"] = voice
        return _read_wav(_http(self.url + "/v2/generate", json.dumps(body, ensure_ascii=False).encode("utf-8")))

    def close(self) -> None:
        self.server.close()


# ---------------------------------------------------------------------------- 別の環境で動かすエンジン
class Kitten:
    """KittenML Kitten TTS 2（kittenml）。日本語の声が 4 つある。商用は Stellon Labs への登録が要る。"""

    def __init__(self, cfg: dict) -> None:
        from kittenml import KittenTTS

        self.model = KittenTTS(str(cfg.get("model", "KittenML/kitten-tts-2")), device=str(cfg.get("device", "cuda")))

    def available(self) -> bool:
        return True

    def voices(self) -> list[tuple[str, str]]:
        return [(v, v) for v in self.model.available_voices if v.startswith("Japanese")]

    def synthesize(self, text: str, voice: str, speed: float = 1.0) -> tuple[np.ndarray, int]:
        # 英語以外は normalize=False（英語向けの数字の読み替えをしない）
        audio = self.model.generate(text, voice=voice or "JapaneseGrandma", normalize=False)
        return np.asarray(audio, dtype=np.float32).reshape(-1), int(self.model.sample_rate)


class KittenMini:
    """KittenML Kitten TTS 2 Mini（8,200 万パラメータ。Apache-2.0）。日本語の声が 5 つある。

    設定: runtime（onnx / torch。onnx は CPU の int8）、threads。
    """

    REVISION = "8e89ae2a718ee4bb893c67d67657e520e6112faf"

    def __init__(self, cfg: dict) -> None:
        from huggingface_hub import snapshot_download
        from kittenml import KittenTTS

        torch_ = str(cfg.get("runtime", "onnx")) == "torch"
        root = snapshot_download("KittenML/kitten-tts-2-mini", revision=self.REVISION,
                                 allow_patterns=["*.json", "voices_ja.npz", "g2p/**", "*.safetensors" if torch_ else "kitten_tts_2_mini.onnx"])
        if torch_:
            self.model = KittenTTS(root, backend="torch", device=str(cfg.get("device", "cuda")))
            return
        self.model = KittenTTS(root, backend="onnx")
        self.model.threads = int(cfg.get("threads", 8))  # 最初の合成で読み込むときに使われる

    def available(self) -> bool:
        return True

    def voices(self) -> list[tuple[str, str]]:
        return [(v, v) for v in self.model.available_voices["ja"]]

    def synthesize(self, text: str, voice: str = "", speed: float = 1.0) -> tuple[np.ndarray, int]:
        audio = self.model.generate(text, voice=voice or None, language="ja", speed=speed)
        return np.asarray(audio, dtype=np.float32).reshape(-1), int(self.model.sample_rate)


class PokkaTTS:
    """Pokka 1.0 と Pokka Mini（bgub。Apache-2.0）。公式の実行系 pokka-tts（Rust）。

    声は付属の ja-f・ja（CC BY 4.0）か、参照音声（ref）。設定: variant（mini / pokka）、backend（cpu / wgpu）、threads。
    """

    REVISION = "b446ce463298e0b45565b8885c6ab5d74b5e141e"

    def __init__(self, cfg: dict) -> None:
        os.environ["RAYON_NUM_THREADS"] = str(cfg.get("threads", 8))  # 読み込む前に決める
        from pokka import PokkaTTS as Model

        backend = str(cfg.get("backend", "cpu"))
        self.tts = Model.from_pretrained("bgub/pokka", variant=str(cfg.get("variant", "mini")), backend=backend, revision=self.REVISION)
        if self.tts.backend != backend:
            raise RuntimeError(f"{backend} で動かせない（{self.tts.backend} になった）")
        self.ref = None
        self.can_stream = True

    def available(self) -> bool:
        return True

    def voices(self) -> list[tuple[str, str]]:
        return [("ja-f", "付属の女性の声"), ("ja", "付属の男性の声"), ("ref", "参照音声をクローン")]

    def _voice(self, voice: str):
        if voice != "ref":
            return voice or "ja-f"
        if self.ref is None:
            self.ref = self.tts.encode_voice(str(_ref_wav("ref", 24000)))
        return self.ref

    @property
    def sample_rate(self) -> int:
        return int(self.tts.SAMPLE_RATE)

    def synthesize(self, text: str, voice: str = "", speed: float = 1.0) -> tuple[np.ndarray, int]:
        wav, _info = self.tts.generate(text, lang="ja", voice=self._voice(voice))
        return np.asarray(wav, dtype=np.float32).reshape(-1), self.sample_rate

    def synthesize_stream(self, text: str, voice: str = "", speed: float = 1.0):
        for a in self.tts.stream(text, lang="ja", voice=self._voice(voice)):
            yield np.asarray(a, dtype=np.float32).reshape(-1)


class HojoTTS:
    """Hojo-TTS-Light-V2 を有志が日本語で追加学習したもの（ayousanz/Hojo-TTS-Light-V2-ja。Apache-2.0）。声は参照音声で決める。

    文は Mecari で読みとアクセントの表記に直して渡す（モデルカードの手順）。
    設定: repo_dir（clone した場所）、device（cuda は PyTorch、cpu は ONNX）、threads、
    steps（拡散の回数。1・2・4。公式の既定は 1 だが、4 のほうがはっきりした声になる。ONNX は 1 だけ）。
    """

    REVISION = "92a90bf8e6ae95677e42eb6dd702908f63977f74"

    def __init__(self, cfg: dict) -> None:
        from huggingface_hub import snapshot_download

        sys.path.insert(0, str(_path(cfg.get("repo_dir", "models/src/hojo-tts-ja"))))
        from hojo_jp.text import to_synth_text

        root = snapshot_download("ayousanz/Hojo-TTS-Light-V2-ja", revision=self.REVISION)
        kw = {"model_dir": root, "reference_audio": str(_ref_wav("ref", 24000)), "stop_threshold": 0.3}  # 推奨の設定
        if str(cfg.get("device", "cuda")) == "cuda":
            from hojo_jp.eval.adapters import hojo_torch

            self.synth = hojo_torch.create(device="cuda", diffusion_steps=int(cfg.get("steps", 1)), **kw)
        else:
            from hojo_jp.eval.adapters import hojo_onnx

            self.synth = hojo_onnx.create(num_threads=int(cfg.get("threads", 8)), **kw)
        self.to_text = to_synth_text
        self.can_stream = True

    def available(self) -> bool:
        return True

    def voices(self) -> list[tuple[str, str]]:
        return [("ref", "参照音声をクローン")]

    @property
    def sample_rate(self) -> int:
        return int(self.synth.sample_rate)

    def synthesize_stream(self, text: str, voice: str = "", speed: float = 1.0):
        out = self.synth(self.to_text(text))
        for a in [out] if isinstance(out, np.ndarray) else out:
            yield np.asarray(a, dtype=np.float32).reshape(-1)

    def synthesize(self, text: str, voice: str = "", speed: float = 1.0) -> tuple[np.ndarray, int]:
        parts = list(self.synthesize_stream(text))
        return (np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)), self.sample_rate


class LfmAudio:
    """Liquid AI LFM2.5-Audio-1.5B-JP の TTS（system に「Perform TTS in japanese.」）。声は選べない。"""

    def __init__(self, cfg: dict) -> None:
        from liquid_audio import LFM2AudioModel, LFM2AudioProcessor

        repo = str(cfg.get("model", "LiquidAI/LFM2.5-Audio-1.5B-JP"))
        self.processor = LFM2AudioProcessor.from_pretrained(repo).eval()
        self.model = LFM2AudioModel.from_pretrained(repo).eval()

    def available(self) -> bool:
        return True

    def voices(self) -> list[tuple[str, str]]:
        return [("", "既定の声（女性）")]

    def synthesize(self, text: str, voice: str, speed: float = 1.0) -> tuple[np.ndarray, int]:
        import torch
        from liquid_audio import ChatState

        chat = ChatState(self.processor)
        chat.new_turn("system")
        chat.add_text("Perform TTS in japanese.")
        chat.end_turn()
        chat.new_turn("user")
        chat.add_text(text)
        chat.end_turn()
        chat.new_turn("assistant")
        frames = [t for t in self.model.generate_sequential(**chat, max_new_tokens=1024, audio_temperature=0.8,
                                                            audio_top_k=64) if t.numel() > 1]
        if len(frames) < 2:
            return np.zeros(0, dtype=np.float32), 24000
        wav = self.processor.decode(torch.stack(frames[:-1], 1).unsqueeze(0))  # 最後のフレームは終わりの印
        return wav.cpu()[0].float().numpy().reshape(-1), 24000


class MossNano:
    """OpenMOSS MOSS-TTS-Nano（0.1B・CPU で動く）。日本語の声は配布物の jp_2.wav（Yui）。

    Windows では torchaudio 2.9 以降の load / save が FFmpeg の DLL を要る torchcodec を使うので、soundfile に置き換える。
    文章の正規化（WeTextProcessing、Windows で入れにくい）は使わない。
    """

    def __init__(self, cfg: dict) -> None:
        import soundfile as sf
        import torch
        import torchaudio

        def _load(path, *args, **kwargs):
            x, rate = sf.read(str(path), dtype="float32", always_2d=True)
            return torch.from_numpy(x.T.copy()), rate

        def _save(path, wav, rate, *args, **kwargs):
            sf.write(str(path), wav.detach().cpu().float().numpy().T, rate)

        torchaudio.load, torchaudio.save = _load, _save
        sys.path.insert(0, str(_path(cfg.get("root", "models/src/MOSS-TTS-Nano"))))
        from moss_tts_nano_runtime import NanoTTSService

        self.seed = int(cfg.get("seed", 42))  # サンプリングするので、測り直しても同じ結果になるよう固定する
        self.service = NanoTTSService(device=str(cfg.get("device", "cpu")),
                                      output_dir=Path(tempfile.gettempdir()) / "moss-tts-nano")

    def available(self) -> bool:
        return True

    def voices(self) -> list[tuple[str, str]]:
        presets = self.service.voice_presets
        found = [(k, f"{k}（{v.description}）") for k, v in presets.items()
                 if v.prompt_audio_path.is_file() and "Japanese" in v.description]
        return found or [("Yui", "Yui")]

    def synthesize(self, text: str, voice: str, speed: float = 1.0) -> tuple[np.ndarray, int]:
        result = self.service.synthesize(text=text, voice=voice or "Yui", seed=self.seed)
        return np.asarray(result["waveform_numpy"], dtype=np.float32).reshape(-1), int(result["sample_rate"])


class PocketTTS:
    """Kyutai の Pocket TTS を日本語向けに追加学習した pocket-tts-ja（takuma104。公式の pocket-tts 3.3 以降で読める）。

    CPU で動く。声はモデルに付いてくる 10 種類（Irodori-TTS で作った誰のものでもない声）から選ぶ。
    generate_audio_stream で、できた音から返すストリーミングもできる（アプリでは文の途中から再生する）。
    設定: repo（既定は CC BY 版の takuma104/pocket-tts-ja-cc）、variant（japanese = 6 層 / japanese_24l = 24 層）、threads。
    """

    VOICES = [f"female_{i:02d}" for i in range(1, 6)] + [f"male_{i:02d}" for i in range(1, 6)]

    def __init__(self, cfg: dict) -> None:
        import torch
        from pocket_tts import TTSModel

        self.torch = torch
        torch.set_num_threads(int(cfg.get("threads", 8)))
        self.repo = str(cfg.get("repo", "takuma104/pocket-tts-ja-cc"))
        self.model = TTSModel.load_model(config=f"hf://{self.repo}/{cfg.get('variant', 'japanese')}.yaml")
        self.states: dict[str, object] = {}
        self.can_stream = True

    def _state(self, voice: str):
        voice = voice or "female_03"  # モデルカードの例の声
        if voice not in self.states:
            self.states[voice] = self.model.get_state_for_audio_prompt(f"hf://{self.repo}/voices/{voice}.wav")
        return self.states[voice]

    def available(self) -> bool:
        return True

    def voices(self) -> list[tuple[str, str]]:
        return [("female_03", "female_03（モデルカードの例）")] + [(v, v) for v in self.VOICES if v != "female_03"]

    @property
    def sample_rate(self) -> int:
        return int(self.model.sample_rate)

    def synthesize(self, text: str, voice: str = "", speed: float = 1.0) -> tuple[np.ndarray, int]:
        audio = self.model.generate_audio(self._state(voice), text)
        return audio.reshape(-1).float().numpy(), self.sample_rate

    def synthesize_stream(self, text: str, voice: str = "", speed: float = 1.0):
        for chunk in self.model.generate_audio_stream(self._state(voice), text):
            yield chunk.reshape(-1).float().numpy()


class Phonon:
    """Gradium の Phonon 40M ja（Pocket TTS と Mimi を基にした 4,000 万パラメータ。CC BY-NC 4.0）。

    公式の実行系 ptts（Rust。PyTorch は要らない）で、CPU で動く。声はモデルに付いてくる 1 つ。
    設定: quant（q8 / q4k）、threads。
    """

    def __init__(self, cfg: dict) -> None:
        import ptts

        ptts.set_num_threads(int(cfg.get("threads", 8)))
        self.tts = ptts.TTS("hf://gradium/phonon-40m-ja", device="cpu", lang="ja", quant=str(cfg.get("quant", "q8")))
        self.can_stream = True

    def available(self) -> bool:
        return True

    def voices(self) -> list[tuple[str, str]]:
        return [("", "付属の声")]

    @property
    def sample_rate(self) -> int:
        return int(self.tts.sample_rate)

    def synthesize(self, text: str, voice: str = "", speed: float = 1.0) -> tuple[np.ndarray, int]:
        return np.asarray(self.tts.synth(text), dtype=np.float32), self.sample_rate

    def synthesize_stream(self, text: str, voice: str = "", speed: float = 1.0):
        with self.tts.stream(text) as chunks:
            yield from (np.asarray(c, dtype=np.float32) for c in chunks)


class ChibiTTS:
    """Simulacra の chibi-tts（450 万パラメータ）と、読みを決める chibi-yomi（1,030 万）。どちらも Apache-2.0。

    声は付属の mio と yamato。設定: runtime（torch / wasm）、threads（torch だけ。wasm は 1 スレッド）。
    """

    def __init__(self, cfg: dict) -> None:
        from runtimes.chibi import TORCH_FILES, Node, fetch

        self.node = None
        if cfg.get("runtime") == "wasm":
            self.node = Node("tts", "int4")
            self.names, self.rate = list(self.node.info["voices"]), int(self.node.info["rate"])
            return
        import chibi_tts
        import torch
        from chibi_tts.text import reader

        torch.set_num_threads(int(cfg.get("threads", 8)))
        self.speak = chibi_tts.speak
        self.model = chibi_tts.load(str(fetch("chibi-tts", *TORCH_FILES)))
        yomi = fetch("chibi-yomi", *TORCH_FILES, "words.tsv")
        self.reader = reader(str(yomi), str(yomi / "words.tsv"))
        self.names, self.rate = list(self.model.config.voices), int(self.model.config.sample_rate)

    def available(self) -> bool:
        return True

    def voices(self) -> list[tuple[str, str]]:
        return [(v, v) for v in self.names]

    @property
    def sample_rate(self) -> int:
        return self.rate

    def synthesize(self, text: str, voice: str = "", speed: float = 1.0) -> tuple[np.ndarray, int]:
        voice = voice or self.voices()[0][0]
        if self.node is not None:
            return self.node.speak(text, voice, speed), self.rate
        wave, _ = self.speak(self.model, self.reader, text, voice, speed=speed)
        return wave.numpy().astype(np.float32), self.rate

    def close(self) -> None:
        if self.node is not None:
            self.node.close()


class JsTTS:
    """JavaScript と WebAssembly の小さな TTS。mame-tts（声は yamato・mio・heart・michael）と、kome-tts の辞書内蔵版（mio だけ）。

    どちらも Apache-2.0 で、chibi-tts から作った非公式の派生。設定: kind（mame / kome）、size（kome の声のモデル。full / min）。
    """

    def __init__(self, cfg: dict) -> None:
        from runtimes.js_tts import JsWorker

        self.worker = JsWorker(str(cfg.get("kind", "mame")), str(cfg.get("size", "full")))
        self.names, self.sample_rate = list(self.worker.info["voices"]), int(self.worker.info["rate"])
        self.can_stream = cfg.get("kind", "mame") == "mame"

    def available(self) -> bool:
        return True

    def voices(self) -> list[tuple[str, str]]:
        return [(v, v) for v in self.names]

    def synthesize(self, text: str, voice: str = "", speed: float = 1.0) -> tuple[np.ndarray, int]:
        return self.worker.speak(text, voice or self.names[0], speed), self.sample_rate

    def synthesize_stream(self, text: str, voice: str = "", speed: float = 1.0):
        yield from self.worker.stream(text, voice or self.names[0], speed)

    def close(self) -> None:
        self.worker.close()


class KotoLite:
    """KotoLite（Style-Bert-VITS2 JP-Extra から BERT を外して小さくしたもの。コードは AGPL-3.0）。

    声は、JVNV コーパスの F1 で作者が学習した ONNX（CC BY-SA 4.0）。前処理と設定は公式の webui/app.py と同じ。
    設定: repo_dir（clone した場所）、threads。
    """

    REVISION = "7ece0852e6c4a99a37646174c9499d69ea490377"

    def __init__(self, cfg: dict) -> None:
        import importlib.util

        import onnxruntime as ort
        from huggingface_hub import snapshot_download

        repo = _path(cfg.get("repo_dir", "models/src/KotoLite"))
        sys.path.insert(0, str(repo / "kotolite" / "vendor" / "sbv2"))
        spec = importlib.util.spec_from_file_location("kotolite_vocab", repo / "kotolite" / "vocab.py")  # kotolite 本体は torch が要る
        self.vocab = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.vocab)
        root = Path(snapshot_download("Untitled-Story/KotoLite-JVNV-F1-ONNX", revision=self.REVISION))
        self.chars = self.vocab.load_char_vocab(root / "char_vocab.json")
        self.styles = np.load(root / "F1_anchors.npy").astype(np.float32).reshape(-1, 256)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads, opts.inter_op_num_threads = int(cfg.get("threads", 8)), 1
        self.session = ort.InferenceSession(str(root / "F1_tiered.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])

    def available(self) -> bool:
        return True

    def voices(self) -> list[tuple[str, str]]:
        return [(str(i), f"F1（スタイル {i}）") for i in range(len(self.styles))]

    def synthesize(self, text: str, voice: str = "", speed: float = 1.0) -> tuple[np.ndarray, int]:
        from style_bert_vits2.constants import Languages
        from style_bert_vits2.nlp import clean_text, cleaned_text_to_sequence

        norm, phones, tones, word2ph = clean_text(text, Languages.JP, use_jp_extra=True)
        phones, tones, _ = cleaned_text_to_sequence(phones, tones, Languages.JP)
        chars = self.vocab.expand_char_ids(norm, list(word2ph), self.chars, add_blank=True)
        phones, tones = self.vocab.intersperse(phones, 0), self.vocab.intersperse(tones, 0)
        i = int(voice or 0)
        out = self.session.run(["audio"], {
            "x": np.asarray([phones], dtype=np.int64), "x_lengths": np.asarray([len(phones)], dtype=np.int64),
            "tone": np.asarray([tones], dtype=np.int64), "char_ids": np.asarray([chars], dtype=np.int64),
            "sid": np.asarray([0], dtype=np.int64), "style_vec": self.styles[i:i + 1],
            **{k: np.asarray([v], dtype=np.float32) for k, v in
               {"sdp_ratio": 0.2, "noise_scale": 0.5, "noise_scale_w": 0.8, "length_scale": 1.0 / speed}.items()}})[0]
        return np.clip(out.reshape(-1).astype(np.float32), -0.999, 0.999), 44100


class KoyoriTTS:
    """Koyori-TTS 2.0（公式の koyori-tts。onnxruntime の CPU 1 スレッドと、付属の音の合成）。声は付属の koyori だけ。

    設定: size（large / lite）。話す速さは変えられない。
    """

    REVISIONS = {"large": "9f80654b5a17678cd4b09d59ffe369ed1485f114", "lite": "80d8b0e2af64cad0f9cd3a3dea080ea53798285d"}

    def __init__(self, cfg: dict) -> None:
        from huggingface_hub import snapshot_download
        from koyori_tts import Koyori

        size = str(cfg.get("size", "large"))
        # パッケージは全部のファイルを SHA-256 で照合するので、規約などの文書も要る
        root = snapshot_download(f"yossy79/Koyori-TTS-{size.capitalize()}", revision=self.REVISIONS[size],
                                 allow_patterns=["cfg.json", "model.xz", "interp.bin", "*.js", "*.wasm", "*.md", "*.txt",
                                                 "LICENSE", "NOTICE", "speakers/koyori/*"])
        self.model = Koyori(model=size, speaker="koyori", root=root)

    def available(self) -> bool:
        return True

    def voices(self) -> list[tuple[str, str]]:
        return [("koyori", "koyori")]

    @property
    def sample_rate(self) -> int:
        return int(self.model.sample_rate)

    def synthesize(self, text: str, voice: str = "", speed: float = 1.0) -> tuple[np.ndarray, int]:
        return np.asarray(self.model.synthesize(text), dtype=np.float32), self.sample_rate

    def close(self) -> None:
        self.model.close()


class SarashinaTTS:
    """SB Intuitions の Sarashina2.2-TTS（公式の PyTorch・transformers。非商用の独自ライセンス）。

    声は参照音声と、その書き起こしで決める。聞こえない透かし（SilentCipher）は、公式の求めどおり入れたままにする。
    設定に gguf があれば、言語モデルだけを llama.cpp（llama-server）で動かす。音を作る部分と透かしは公式のまま。
    """

    GGUF_REPO, GGUF_REV = "orsele/sarashina2.2-tts-gguf", "8e53a1cd672ed84287af806160832047829fe253"

    REPO = "sbintuitions/sarashina2.2-tts"

    def __init__(self, cfg: dict) -> None:
        import logging

        import torch
        from huggingface_hub import snapshot_download
        from sarashina_tts.generate.generate import SarashinaTTSGenerator

        logging.getLogger().setLevel(logging.WARNING)
        self.torch = torch
        self.llama = None
        if cfg.get("gguf"):
            SarashinaTTSGenerator._init_text_generator = lambda gen, _use_vllm: setattr(gen, "text_generator", self._llama(gen.tokenizer, cfg))
        self.gen = SarashinaTTSGenerator(model_dir=snapshot_download(self.REPO, ignore_patterns=["samples/*"]))
        if not self.gen.watermark_enabled:
            raise RuntimeError("透かし（SilentCipher）を読み込めませんでした。公式の求めで、外しては使わない")
        ref = str(_ref_wav("ref"))
        self.prompt = {"flow_embedding": self.gen._extract_zero_shot_embedding(audio_prompt_path=ref),
                       "audio_prompt_tokens": self.gen._extract_audio_prompt_tokens(audio_prompt_path=ref),
                       "audio_prompt_feat": self.gen._extract_audio_prompt_feat(audio_prompt_path=ref),
                       "audio_prompt_text": _ref_text(), "audio_prompt_path": ref}

    def available(self) -> bool:
        return True

    def voices(self) -> list[tuple[str, str]]:
        return [("ref", "参照音声（クローン）")]

    def synthesize(self, text: str, voice: str = "", speed: float = 1.0) -> tuple[np.ndarray, int]:
        from sarashina_tts.flow_matching.decoder import FlowDecoder

        self.torch.manual_seed(42)
        wav = self.gen.generate([text], **self.prompt)[0]
        return wav.detach().float().cpu().numpy().reshape(-1), int(FlowDecoder.sample_rate)

    def _llama(self, tokenizer, cfg: dict):
        """公式の HuggingFaceGenerator と同じ呼び方で、GGUF を llama-server に生成させるもの。"""
        from huggingface_hub import hf_hub_download
        from sarashina_tts.additional_tokens import SEMANTIC_TOKENS

        from runtimes.servers import Server, free_port

        port = free_port()
        url = f"http://127.0.0.1:{port}"
        gguf = hf_hub_download(self.GGUF_REPO, str(cfg["gguf"]), revision=self.GGUF_REV)
        self.llama = Server([str(_path(cfg["llama_server"])), "-m", gguf, "--host", "127.0.0.1", "--port", str(port), "-ngl", "99",
                             "-c", "4096", "-np", "1"], url + "/health", log=REPO / "data" / "runtime_llama_tts.log")
        base = tokenizer.convert_tokens_to_ids(SEMANTIC_TOKENS[0])
        self.last_tokens = 0

        class Generator:
            def generate(_, prompts: list[str], kw: dict) -> list[str]:
                out = []
                for prompt in prompts:  # 文字の分け方を公式とそろえるため、番号にしてから渡す。top_k は transformers の既定の 50
                    body = {"prompt": tokenizer(prompt, add_special_tokens=True).input_ids, "n_predict": kw.get("max_tokens", 2048),
                            "temperature": kw.get("temperature", 0.9), "top_p": kw.get("top_p", 0.95), "top_k": 50, "min_p": 0.0,
                            "repeat_penalty": 1.0, "seed": 42, "return_tokens": True}
                    r = json.loads(_http(url + "/completion", json.dumps(body).encode("utf-8")))
                    ids = [i - base for i in r["tokens"] if 0 <= i - base < len(SEMANTIC_TOKENS)]
                    self.last_tokens = len(ids)
                    out.append("".join(SEMANTIC_TOKENS[i] for i in ids))
                return out

        return Generator()

    def close(self) -> None:
        if self.llama is not None:
            self.llama.close()


class MingTTS3:
    """Ming-3.0-tts-0.5B（inclusionAI。MIT）。公式リポジトリ（GitHub）の ming_tts.MingTTS を使う。

    日本語は MULTILINGUAL のタスクで language_id="Japanese"。参照音声（data/voices/default.wav と書き起こし）で声を
    クローンする。数字などの正規化（pynini）は Windows に入れにくいので切る（text_normalization=False）。
    設定: repo_dir（clone した場所）、model、device。
    """

    def __init__(self, cfg: dict) -> None:
        repo_dir = _path(cfg.get("repo_dir", "models/src/Ming-3.0-tts"))
        sys.path.insert(0, str(repo_dir))
        from ming_tts import MingTTS

        device = str(cfg.get("device", "cuda"))
        self.tts = MingTTS(str(cfg.get("model", "inclusionAI/Ming-3.0-tts-0.5B")),
                           device="cuda:0" if device == "cuda" else device, text_normalization=False)
        self.ref_wav = str(_ref_wav("ref", 16000))
        self.ref_text = _ref_text()

    def available(self) -> bool:
        return True

    def voices(self) -> list[tuple[str, str]]:
        return [("ref", "参照音声をクローン")]

    def synthesize(self, text: str, voice: str = "", speed: float = 1.0) -> tuple[np.ndarray, int]:
        wav = self.tts.synthesize(task="MULTILINGUAL", text=text, language_id="Japanese", prompt_wav_path=self.ref_wav,
                                  prompt_text=self.ref_text, use_spk_emb=True)
        return wav.reshape(-1).float().cpu().numpy(), int(self.tts.sample_rate)


class VenvEngine:
    """エンジンを別の Python 環境の子プロセス（ttskit.worker）で動かす。設定の python にその環境の python を書く。"""

    def __init__(self, name: str, cfg: dict) -> None:
        self.name, self.cfg = name, dict(cfg)
        self.process: subprocess.Popen | None = None
        # kana = true の設定は、文（と参照音声の書き起こし）をこちらでカタカナの読みにしてから子に渡す
        # （子の環境に pyopenjtalk が無くてもよいように）
        self.kana = bool(self.cfg.get("kana"))
        if self.kana:
            from runtimes.servers import _ref_text

            self.cfg["ref_text"] = _ref_text(kana=True)
        self.lock = threading.Lock()
        self.can_stream = False  # 子のエンジンがストリーミング合成できるか（起動したときに子が知らせる）

    def _start(self) -> None:
        if self.process is not None and self.process.poll() is None:
            return
        env = dict(os.environ, TTSKIT_CONFIG=json.dumps(self.cfg, ensure_ascii=False), PYTHONIOENCODING="utf-8",
                   HF_HUB_DISABLE_PROGRESS_BARS="1")
        # 親の環境の Python を指す変数を引き継ぐと、版の違う子の Python が親の標準ライブラリを読んで落ちる
        for key in ("__PYVENV_LAUNCHER__", "PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV"):
            env.pop(key, None)
        if self.cfg.get("hf_cache"):
            env["HF_HUB_CACHE"] = str(_path(self.cfg["hf_cache"]))
        self.process = subprocess.Popen([str(_path(self.cfg["python"])), "-m", "ttskit.worker", self.name],
                                        cwd=str(REPO), env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.DEVNULL, text=True, encoding="utf-8",
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        first = json.loads(self.process.stdout.readline() or '{"error": "子プロセスが終了しました"}')
        if "error" in first:
            self.close()
            raise RuntimeError(first["error"])
        self.can_stream = bool(first.get("stream"))

    def _call(self, req: dict) -> dict:
        with self.lock:
            self._start()
            self.process.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
            self.process.stdin.flush()
            line = self.process.stdout.readline()
        res = json.loads(line or '{"error": "子プロセスが終了しました"}')
        if "error" in res:
            raise RuntimeError(res["error"])
        return res

    def available(self) -> bool:
        self._start()
        return True

    def voices(self) -> list[tuple[str, str]]:
        return [tuple(v) for v in self._call({"cmd": "voices"})["voices"]]

    def synthesize(self, text: str, voice: str, speed: float = 1.0) -> tuple[np.ndarray, int]:
        import base64

        if self.kana:
            from runtimes.servers import to_kana

            text = to_kana(text)
        res = self._call({"cmd": "synth", "text": text, "voice": voice, "speed": speed})
        return np.frombuffer(base64.b64decode(res["audio"]), dtype=np.float32).copy(), int(res["rate"])

    def synthesize_stream(self, text: str, voice: str = "", speed: float = 1.0):
        """子のストリーミング合成（can_stream のとき）。届いたかたまりから返す。"""
        import base64

        with self.lock:
            self._start()
            self.process.stdin.write(json.dumps({"cmd": "stream", "text": text, "voice": voice, "speed": speed},
                                                ensure_ascii=False) + "\n")
            self.process.stdin.flush()
            while True:
                res = json.loads(self.process.stdout.readline() or '{"error": "子プロセスが終了しました"}')
                if "error" in res:
                    raise RuntimeError(res["error"])
                if res.get("end"):
                    return
                self._rate = int(res["rate"])
                yield np.frombuffer(base64.b64decode(res["chunk"]), dtype=np.float32).copy()

    @property
    def sample_rate(self) -> int:
        return getattr(self, "_rate", 24000)

    def close(self) -> None:
        if self.process is not None and self.process.poll() is None:
            try:
                self.process.stdin.close()
                self.process.wait(timeout=5)
            except Exception:  # noqa: BLE001
                self.process.kill()
        self.process = None


def _program_files(*parts: str) -> list[Path]:
    local = os.environ.get("LOCALAPPDATA", "")
    return [Path(local, "Programs", *parts)] if local else []


_LOCAL = {"voicevox_core": "VoicevoxCore", "voicevox_core_v2": "VoicevoxCore", "irodori": "Irodori", "irodori-v5": "IrodoriV5", "irodori-v5-mf": "IrodoriV5", "irodori-v5-mf-fp32": "IrodoriV5", "irodori-v5-pdd2": "IrodoriV5", "irodori-v5-pdd4": "IrodoriV5", "irodori-v5-pdd2-dec768": "IrodoriV5", "irodori-v5-pdd2-dec384": "IrodoriV5", "irodori-cpu": "OpenAISpeech", "irodori-cpu-f32": "OpenAISpeech", "irodori-cpu-win": "OpenAISpeech", "irodori-cpu-win-f32": "OpenAISpeech", "irodori-cpu-win-fast": "OpenAISpeech", "irodori-cpu-win-pdd2": "OpenAISpeech", "irodori-cpu-win-pdd2-w768": "OpenAISpeech", "irodori-cpu-win-pdd2-w384": "OpenAISpeech", "irodori-cpu-win-pdd2-fast": "OpenAISpeech", "irodori-cpu-win-pdd4": "OpenAISpeech", "irodori-cpu-win-pdd4-w768": "OpenAISpeech", "irodori-cpu-win-pdd4-w384": "OpenAISpeech", "irodori-cpu-win-pdd4-fast": "OpenAISpeech", "supertonic": "Supertonic", "mio": "Mio",
          "supertonic_cpp": "SupertonicCpp",
          "qwen3_tts_cpp": "Qwen3TTSCpp", "qwen3-tts": "Qwen3TTS", "tsukasa": "Tsukasa", "kokoro": "Kokoro",
          "zonos3": "Zonos3", "kitten": "Kitten", "kitten-mini": "KittenMini", "kitten-mini-gpu": "KittenMini", "pokka": "PokkaTTS", "pokka-gpu": "PokkaTTS", "pokka-mini": "PokkaTTS",
          "pokka-mini-gpu": "PokkaTTS", "hojo-ja": "HojoTTS", "hojo-ja-4step": "HojoTTS", "hojo-ja-cpu": "HojoTTS", "lfm_audio": "LfmAudio", "moss_nano": "MossNano",
          "pocket-tts-ja": "PocketTTS", "pocket-tts-ja-24l": "PocketTTS", "phonon-40m-ja": "Phonon", "koyori-large": "KoyoriTTS", "koyori-lite": "KoyoriTTS", "chibi-tts": "ChibiTTS", "chibi-tts-wasm": "ChibiTTS", "mame-tts": "JsTTS", "kome-tts": "JsTTS", "kome-tts-min": "JsTTS", "kotolite-f1": "KotoLite", "sarashina2.2-tts": "SarashinaTTS", "sarashina2.2-tts-gguf": "SarashinaTTS", "sarashina2.2-tts-gguf-q4": "SarashinaTTS", "ming-3.0-tts": "MingTTS3",
          # ggml の実行系と比べるための元の実装（PyTorch）。モデルは設定の model で選ぶ
          "qwen3-tts-0.6b-base": "Qwen3TTS", "qwen3-tts-0.6b-customvoice": "Qwen3TTS",
          "qwen3-tts-1.7b-base": "Qwen3TTS", "qwen3-tts-1.7b-customvoice": "Qwen3TTS", "omnivoice": "OmniVoiceTTS",
          "style-bert-vits2": "StyleBertVITS2",
          "gpt-sovits": "GPTSoVITS",
          "cosyvoice3": "CosyVoice3"}


def create_local(name: str, cfg: dict):
    """この Python 環境の中でエンジンを作る。"""
    if name == "aivisspeech":
        return VoicevoxCompatible(cfg.get("url", "http://127.0.0.1:10101"),
                                  _program_files("AivisSpeech", "AivisSpeech-Engine", "run.exe"))
    if name == "voicevox":
        return VoicevoxCompatible(cfg.get("url", "http://127.0.0.1:50021"),
                                  _program_files("VOICEVOX", "vv-engine", "run.exe"))
    if name not in _LOCAL:
        raise ValueError(f"unknown backend: {name}")
    if name == "chibi-tts-wasm":
        cfg = {**cfg, "runtime": "wasm"}
    if name == "hojo-ja-4step":
        cfg = {**cfg, "steps": 4}
    if name.startswith("kome-tts"):
        cfg = {**cfg, "kind": "kome", "size": "min" if name.endswith("-min") else "full"}
    return globals()[_LOCAL[name]](cfg)


def create(name: str, config: dict | None = None):
    """設定（apps/tts_engines.toml の節）に python があれば、その環境の子プロセスで動かす。

    crispasr-<名前>・speechcpp-<名前>・audiocpp-<名前> は ggml 系の実行系のサーバー（runtimes/catalog.py の TTS）。
    """
    runtime, _, key = name.partition("-")
    if runtime in ("crispasr", "speechcpp", "audiocpp"):
        from runtimes.servers import create_tts

        cfg = (config if config is not None else load_config()).get(name, {})
        return create_tts(runtime, key, device=str(cfg.get("device", "cuda")), threads=int(cfg.get("threads", 8)))
    cfg = (config if config is not None else load_config()).get(name, {})
    if cfg.get("python"):
        return VenvEngine(name, cfg)
    return create_local(name, cfg)
