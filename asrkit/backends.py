"""日本語 ASR の各モデルを同じ形（16 kHz mono float32 の配列 → 文字列）で呼べるようにする。

    from asrkit.backends import BACKENDS, create
    recognize = create("moonshine-tiny-ja", device="cpu")
    text = recognize(audio)   # audio: np.ndarray（16 kHz・mono・float32）

transformers / funasr / sherpa-onnx のうち、使うモデルに必要なものだけ入っていればよい。
sherpa-onnx のモデルは model_dir を省略すると models/ に自動でダウンロードする。
"""

from __future__ import annotations

import os
import re
import socket
import subprocess
import sys
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .models import ensure_sherpa_model

REPO = Path(__file__).resolve().parents[1]


def load_config(path: Path | None = None) -> dict:
    """apps/asr_engines.toml（無ければ example）を読む。NeMo の環境など。"""
    for candidate in ([path] if path else [REPO / "apps" / "asr_engines.toml", REPO / "apps" / "asr_engines.example.toml"]):
        if candidate and candidate.is_file():
            return tomllib.loads(candidate.read_text(encoding="utf-8"))
    return {}


@dataclass(frozen=True)
class BackendInfo:
    name: str
    label: str
    runtime: str  # "transformers" / "funasr" / "sherpa-onnx"
    gpu: bool  # GPU で動かせるか（sherpa-onnx は CUDA 版が入っていれば GPU、無ければ CPU で動く）
    streaming: bool = False  # 真のストリーミング（create_streaming で作る）
    cpu: bool = True  # CPU で動かせるか（False なら GPU だけ。haas-asr は Triton のカーネルを使うので GPU でしか動かない）


BACKENDS: dict[str, BackendInfo] = {b.name: b for b in [
    BackendInfo("nemotron-560ms", "Nemotron 3.5 streaming 0.6B・560 ms（sherpa-onnx・真のストリーミング）", "sherpa-onnx", True, True),
    BackendInfo("nemotron-80ms", "Nemotron 3.5 streaming 0.6B・80 ms（sherpa-onnx・真のストリーミング）", "sherpa-onnx", True, True),
    BackendInfo("nemotron-nemo", "Nemotron 3.5 streaming 0.6B（NeMo・真のストリーミング・専用の環境）", "nemo", True, True),
    BackendInfo("sherpa-sensevoice", "SenseVoiceSmall（sherpa-onnx）", "sherpa-onnx", True),
    BackendInfo("sherpa-parakeet-ctc", "Parakeet TDT-CTC 0.6B ja（sherpa-onnx・CTC）", "sherpa-onnx", True),
    # SONATSUKI が、響く部屋・雑音・こもった音を足した声で Parakeet TDT-CTC 0.6B ja を追加学習したもの（2026-12-22・CC-BY-4.0）
    BackendInfo("sherpa-parakeet-ctc-far-field", "parakeet-ctc-0.6b-ja-far-field・SONATSUKI（sherpa-onnx・CTC）", "sherpa-onnx", True),
    BackendInfo("sherpa-reazonspeech-k2", "ReazonSpeech k2-v2（sherpa-onnx）", "sherpa-onnx", True),
    BackendInfo("sherpa-cohere", "Cohere Transcribe（sherpa-onnx）", "sherpa-onnx", True),
    BackendInfo("sherpa-funasr-nano", "Fun-ASR-Nano-2512（sherpa-onnx）", "sherpa-onnx", True),
    BackendInfo("sherpa-qwen3-asr", "Qwen3-ASR 0.6B（sherpa-onnx）", "sherpa-onnx", True),
    BackendInfo("faster-whisper", "Whisper large-v3-turbo（faster-whisper）", "faster-whisper", True),
    BackendInfo("faster-whisper-sds", "Kotoba-Whisper v2.2（faster-whisper・MaAI-SDS の設定）", "faster-whisper", True),
    BackendInfo("sherpa-reazonspeech-k2-sds", "ReazonSpeech k2-v2（sherpa-onnx・CPU だけ・MaAI-SDS の設定）", "sherpa-onnx", False),
    BackendInfo("qwen3-asr-0.6b", "Qwen3-ASR 0.6B（qwen-asr・PyTorch）", "qwen-asr", True),
    BackendInfo("qwen3-asr-1.7b", "Qwen3-ASR 1.7B（qwen-asr・PyTorch）", "qwen-asr", True),
    BackendInfo("moonshine-tiny-ja", "Moonshine tiny-ja（transformers）", "transformers", True),
    BackendInfo("granite", "Granite Speech 5.0 470M TurboCTC（transformers）", "transformers", True),
    BackendInfo("granite-4.0-1b", "Granite 4.0 1B Speech（transformers）", "transformers", True),
    BackendInfo("voxtral-realtime", "Voxtral Mini 4B Realtime・480 ms（transformers・GPU 約 9 GB）", "transformers", True),
    BackendInfo("moonshine-base-ja", "Moonshine base-ja（transformers）", "transformers", True),
    BackendInfo("haas-ja", "Haas-ja v1.0（haas-asr・GPU だけ・専用の環境）", "haas-asr", True, cpu=False),
    BackendInfo("parakeet-ctc-1.1b-ja", "Parakeet CTC 1.1B ja（NeMo・専用の環境）", "nemo", True),
    BackendInfo("reazonspeech-nemo-v2", "ReazonSpeech NeMo v2（NeMo・専用の環境）", "nemo", True),
    BackendInfo("parakeet-tdt-ctc-0.6b-ja", "Parakeet TDT-CTC 0.6B ja（NeMo・専用の環境）", "nemo", True),
    BackendInfo("whisper-large-v3-turbo", "Whisper large-v3-turbo（transformers）", "transformers", True),
    BackendInfo("kotoba-whisper-v2.0", "Kotoba-Whisper v2.0（transformers）", "transformers", True),
    BackendInfo("anime-whisper", "anime-whisper（transformers）", "transformers", True),
    BackendInfo("anime-whisper-faster", "anime-whisper（faster-whisper・CTranslate2 fp16）", "faster-whisper", True),
    BackendInfo("fun-asr-nano", "Fun-ASR-Nano-2512（funasr）", "funasr", True),
    BackendInfo("fun-asr-mlt-nano", "Fun-ASR-MLT-Nano-2512（funasr）", "funasr", True),
    BackendInfo("cohere-transcribe-2", "Cohere Transcribe 2（transformers・専用の環境）", "transformers", True),
    # DeNA が音声対話向けに追加学習した 3 種（2026-11-25。相づち・短い応答・雑音だけの区間）
    BackendInfo("haas-ja-dialogue", "Haas-ja v1.0 対話版・DeNA（haas-asr・GPU だけ・専用の環境）", "haas-asr", True, cpu=False),
    BackendInfo("parakeet-tdt-ctc-0.6b-ja-dialogue", "Parakeet TDT-CTC 0.6B ja 対話版・DeNA（NeMo・専用の環境）", "nemo", True),
    BackendInfo("nemotron-nemo-dialogue", "Nemotron 3.5 streaming 0.6B ja 対話版・DeNA（NeMo・真のストリーミング・専用の環境）", "nemo", True, True),
    BackendInfo("cohere-transcribe-2-nano", "Cohere Transcribe 2 Nano（transformers・専用の環境）", "transformers", True),
    BackendInfo("hkomi-nano-ja", "hKomi Transcribe Nano ja（transformers・専用の環境）", "transformers", True),
    # Moonshine Streaming の日本語版（2026-08-24・MIT）。transformers 版は発話ごとに一括、moonshine-voice は公式の
    # 実行系（量子化 ONNX・CPU）で、VAD で区切りながら約 0.56 秒ごとに途中の文字を出す真のストリーミング
    # Parakeet 社の Kanaria v1.0（2026-12-09・Apache-2.0。ReazonSpeech k2-v2 から追加学習した 262M の RNN-T）。
    # 公式の推論（onnxruntime。CPU は q8、GPU は fp32 の encoder）と、同じ ONNX を sherpa-onnx で読んだもの
    BackendInfo("kanaria", "Kanaria v1.0（公式の onnxruntime）", "onnxruntime", True),
    BackendInfo("sherpa-kanaria", "Kanaria v1.0（sherpa-onnx）", "sherpa-onnx", True),
    # Parakeet TDT-CTC 0.6B ja を配信・雑談（関西弁が多め）で追加学習したもの（FazonNexus、2026-12-08、CC-BY-4.0）
    # Parakeet 社の Nemotron 3.5 ASR Streaming Japanese v0.1（2026-12-08・OpenMDW）。配布の ONNX を sherpa-onnx で読める形に
    # 写したもの（benchmarks/asr/scripts/make_parakeet_nemotron_ja_sherpa.py）。320 ms ずつ
    BackendInfo("parakeet-nemotron-ja", "Nemotron 3.5 streaming ja v0.1・Parakeet（sherpa-onnx・320 ms・真のストリーミング）",
                "sherpa-onnx", True, True),
    BackendInfo("parakeet-ja-fazon", "parakeet-ja-fazon（NeMo・専用の環境）", "nemo", True),
    BackendInfo("klab-asr", "KLab-ASR v1.0（NeMo・専用の環境・非商用）", "nemo", True),
    BackendInfo("haas-ja-ternary", "Haas-ja v1.0 三値圧縮版（付属の PyTorch）", "pytorch", True),
    # Haas-ja v1.5（2026-12-18・Apache-2.0）。同じ重みで一括の認識も真のストリーミングもできる
    BackendInfo("haas-ja-v1.5", "Haas-ja v1.5（haas-asr・専用の環境）", "haas-asr", True),
    BackendInfo("haas-ja-v1.5-stream", "Haas-ja v1.5（haas-asr・800 ms・真のストリーミング・専用の環境）", "haas-asr", True, True),
    BackendInfo("haas-ja-v1.5-ternary", "Haas-ja v1.5 三値圧縮版（付属の PyTorch）", "pytorch", True),
    BackendInfo("haas-ja-v1.5-q4", "Haas-ja v1.5 4bit 圧縮版（付属の PyTorch）", "pytorch", True),
    # 公式の ONNX 版（int8）。公式リポジトリの ondevice/onnx のコードで動かす
    BackendInfo("haas-ja-v1.5-onnx", "Haas-ja v1.5（公式の ONNX・int8・CPU だけ）", "onnxruntime", False),
    BackendInfo("haas-ja-v1.5-onnx-stream", "Haas-ja v1.5（公式の ONNX・int8・CPU だけ・800 ms・真のストリーミング）", "onnxruntime", False, True),
    # TinyASR（GPL-3.0）。モデルは日本語の ja.tzf
    BackendInfo("tinyasr-ja", "TinyASR ja（公式の実行系・int4・CPU だけ）", "tinyasr", False),
    BackendInfo("tinyasr-ja-stream", "TinyASR ja（公式の実行系・int4・CPU だけ・真のストリーミング）", "tinyasr", False, True),
    # Simulacra の chibi-asr（2026-12-19・Apache-2.0。2,770 万パラメータ）。PyTorch と、公式の実行系（WebAssembly・CPU 1 スレッド）
    BackendInfo("chibi-asr", "chibi-asr（PyTorch）", "pytorch", True),
    BackendInfo("chibi-asr-wasm", "chibi-asr（chibi-runtime・int8・CPU だけ・Node.js）", "chibi-runtime", False),
    # chibi-asr-v2（2026-12-31・Apache-2.0。2,500 万パラメータ。同じ重みで、発話全体でも 320 ms ずつでも認識できる）
    BackendInfo("chibi-asr-v2", "chibi-asr-v2（PyTorch）", "pytorch", True),
    BackendInfo("chibi-asr-v2-stream", "chibi-asr-v2（PyTorch・320 ms・真のストリーミング）", "pytorch", True, True),
    BackendInfo("chibi-asr-v2-stream-greedy", "chibi-asr-v2（PyTorch・320 ms・貪欲法・真のストリーミング）", "pytorch", True, True),
    BackendInfo("moonshine-streaming-small-ja", "Moonshine Streaming small-ja（transformers）", "transformers", True),
    BackendInfo("moonshine-streaming-tiny-ja", "Moonshine Streaming tiny-ja（transformers）", "transformers", True),
    BackendInfo("moonshine-voice-small-ja", "Moonshine Streaming small-ja（moonshine-voice・CPU・真のストリーミング・専用の環境）",
                "moonshine-voice", False, True),
    BackendInfo("moonshine-voice-tiny-ja", "Moonshine Streaming tiny-ja（moonshine-voice・CPU・真のストリーミング・専用の環境）",
                "moonshine-voice", False, True),
]}


def _add_runtime_backends() -> None:
    """ggml 系の実行系（CrispASR・audio.cpp・speech.cpp）の構成を、測定と同じ一覧（runtimes/catalog.py）から足す。"""
    try:
        from runtimes.catalog import APP_CPU_ONLY, APP_STREAMING_ASR, ASR, label
    except ImportError:  # リポジトリの外から asrkit だけを使うとき
        return
    for runtime, models in ASR.items():
        for key, spec in models.items():
            name = f"{runtime}-{key}"
            cpu_only = name in APP_CPU_ONLY
            BACKENDS[name] = BackendInfo(name, label(runtime, key, spec, "CPU だけ" if cpu_only else ""), runtime,
                                         not cpu_only, name in APP_STREAMING_ASR)


_add_runtime_backends()


class GraniteCTC:
    """IBM Granite Speech 5.0 TurboCTC（transformers>=5.16、AutoModelForCTC）。"""

    def __init__(self, model_id: str, device: str) -> None:
        import torch
        from transformers import AutoModelForCTC, AutoProcessor

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model_id)
        # transformers 5 は既定で設定どおりの型（このモデルは bfloat16）で読む。CPU の bfloat16 は遅いので float32 にする
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self.model = AutoModelForCTC.from_pretrained(model_id, dtype=dtype).to(device).eval()
        self.device = device

    def __call__(self, audio: np.ndarray) -> str:
        sr = self.processor.feature_extractor.sampling_rate
        inputs = self.processor(audio, sampling_rate=sr, return_tensors="pt", device=self.device)
        inputs = inputs.to(self.device, dtype=self.model.dtype)
        with self.torch.inference_mode():
            outputs = self.model.generate(**inputs)
        return self.processor.batch_decode(outputs, skip_special_tokens=True)[0]


class Granite4Speech:
    """IBM Granite 4.0 1B Speech（音声エンコーダ + LLM。chat の形で「書き起こして」と頼む）。"""

    PROMPT = "<|audio|>can you transcribe the speech into a written format?"

    def __init__(self, model_id: str, device: str) -> None:
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.tokenizer = self.processor.tokenizer
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, dtype=dtype).to(device).eval()
        self.prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": self.PROMPT}], tokenize=False, add_generation_prompt=True)
        self.device = device

    def __call__(self, audio: np.ndarray) -> str:
        wav = self.torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)).unsqueeze(0)
        inputs = self.processor(self.prompt, wav, device=self.device, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=200, do_sample=False, num_beams=1)
        new = out[0, inputs["input_ids"].shape[-1]:]
        return self.tokenizer.decode(new, skip_special_tokens=True).strip()


class CohereTranscribe2:
    """Cohere Transcribe 2 / Nano（2026-12-07。transformers の開発版が要るので専用の環境 .venv-cohere2 で動かす）。

    言語は ja に固定し、書き起こしは verbatim（言いよどみも残す。既定）。生成は貪欲。"""

    def __init__(self, model_id: str, device: str) -> None:
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model_id)
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, dtype=dtype).to(device).eval()
        # hKomi 版は generation_config に max_length が無く、transformers の既定（20 トークン）で文が切れる。元のモデルと同じ 512 にする
        config = self.model.generation_config
        if (config.max_length or 20) <= 20:
            config.max_length = 512
        self.device, self.dtype = device, dtype

    def __call__(self, audio: np.ndarray) -> str:
        inputs = self.processor.apply_transcription_request(np.ascontiguousarray(audio, dtype=np.float32), language="ja")
        inputs = inputs.to(self.device, dtype=self.dtype)
        with self.torch.inference_mode():
            out = self.model.generate(**inputs)
        return self.processor.decode(out, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"])[0].strip()


class VoxtralRealtime:
    """Mistral Voxtral Mini 4B Realtime を一括で認識する（transformers>=5.2）。

    遅延は既定の 480 ms（6 トークン）。少しずつ入れる使い方は transformers の
    VoxtralRealtime の説明（is_streaming=True）を参照。
    """

    def __init__(self, model_id: str, device: str) -> None:
        import torch
        from transformers import AutoProcessor, VoxtralRealtimeForConditionalGeneration

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model_id)
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self.model = VoxtralRealtimeForConditionalGeneration.from_pretrained(model_id, dtype=dtype).to(device).eval()
        self.device = device

    def __call__(self, audio: np.ndarray) -> str:
        return self.batch([audio])[0]

    def batch(self, audios: list[np.ndarray]) -> list[str]:
        """複数の発話をまとめて認識する（1 トークンごとの CPU の手間がまとめて減る。評価を速くする用）。"""
        inputs = self.processor([np.ascontiguousarray(a, dtype=np.float32) for a in audios], return_tensors="pt")
        inputs = inputs.to(self.device, dtype=self.model.dtype)
        with self.torch.inference_mode():
            out = self.model.generate(**inputs)
        return [t.strip() for t in self.processor.batch_decode(out, skip_special_tokens=True)]


class VenvASR:
    """モデルを別の Python 環境の子プロセス（asrkit.worker）で動かす。

    Haas-ja と Parakeet CTC 1.1B ja は NeMo 2.7 を使う専用の環境（.venv-haas）にしか入らないので、
    いまの環境に haas_asr / nemo が無いときはこれで動かす（デモアプリから選べるように）。
    """

    def __init__(self, name: str, python: Path, device: str = "cuda", threads: int | None = None) -> None:
        import json

        env = dict(os.environ, PYTHONIOENCODING="utf-8", HF_HUB_DISABLE_PROGRESS_BARS="1")
        if threads and device == "cpu":  # 別の環境の PyTorch も CPU のスレッド数をそろえる
            env["OMP_NUM_THREADS"] = env["MKL_NUM_THREADS"] = str(threads)
        # 親の環境の Python を指す変数を引き継ぐと、版の違う子の Python が親の標準ライブラリを読んで落ちる
        for key in ("__PYVENV_LAUNCHER__", "PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV"):
            env.pop(key, None)
        env.setdefault("HF_HUB_CACHE", str(REPO / "models" / "hf"))
        self.device = device
        self.process = subprocess.Popen([str(python), "-m", "asrkit.worker", name, device], cwd=str(REPO), env=env,
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                        text=True, encoding="utf-8",
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        first = json.loads(self.process.stdout.readline() or '{"error": "子プロセスが終了しました"}')
        if "error" in first:
            self.close()
            raise RuntimeError(first["error"])

    def __call__(self, audio: np.ndarray) -> str:
        import base64
        import json

        pcm = base64.b64encode(np.ascontiguousarray(audio, dtype=np.float32).tobytes()).decode("ascii")
        self.process.stdin.write(json.dumps({"audio": pcm}) + "\n")
        self.process.stdin.flush()
        res = json.loads(self.process.stdout.readline() or '{"error": "子プロセスが終了しました"}')
        if "error" in res:
            raise RuntimeError(res["error"])
        return str(res["text"])

    # 真のストリーミングのモデル（moonshine-voice）は、子の start / feed / finish をそのまま呼ぶ
    def _cmd(self, req: dict) -> str:
        import json

        self.process.stdin.write(json.dumps(req) + "\n")
        self.process.stdin.flush()
        res = json.loads(self.process.stdout.readline() or '{"error": "子プロセスが終了しました"}')
        if "error" in res:
            raise RuntimeError(res["error"])
        return str(res.get("text", ""))

    def start(self) -> None:
        self._cmd({"cmd": "start"})

    def feed(self, audio: np.ndarray) -> str:
        import base64

        pcm = base64.b64encode(np.ascontiguousarray(audio, dtype=np.float32).tobytes()).decode("ascii")
        return self._cmd({"cmd": "feed", "audio": pcm})

    def finish(self) -> str:
        return self._cmd({"cmd": "finish"})

    def close(self) -> None:
        if self.process is not None and self.process.poll() is None:
            try:
                self.process.stdin.close()
                self.process.wait(timeout=5)
            except Exception:  # noqa: BLE001
                self.process.kill()
        self.process = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass


# 専用の環境で動かすモデル → (いまの環境に要るモジュール, 専用の環境の python)
_VENV_MODELS = {
    "haas-ja": ("haas_asr", REPO / ".venv-haas" / "Scripts" / "python.exe"),
    "parakeet-ctc-1.1b-ja": ("nemo", REPO / ".venv-haas" / "Scripts" / "python.exe"),
    "reazonspeech-nemo-v2": ("nemo", REPO / ".venv-haas" / "Scripts" / "python.exe"),
    "parakeet-tdt-ctc-0.6b-ja": ("nemo", REPO / ".venv-haas" / "Scripts" / "python.exe"),
    "haas-ja-v1.5": ("haas_asr", REPO / ".venv-haas" / "Scripts" / "python.exe"),
    "haas-ja-v1.5-stream": ("haas_asr", REPO / ".venv-haas" / "Scripts" / "python.exe"),
    "haas-ja-dialogue": ("haas_asr", REPO / ".venv-haas" / "Scripts" / "python.exe"),
    "parakeet-tdt-ctc-0.6b-ja-dialogue": ("nemo", REPO / ".venv-haas" / "Scripts" / "python.exe"),
    # transformers の開発版（Cohere Transcribe 2 は 2026-12 の時点で未リリース）
    "cohere-transcribe-2": ("transformers.models.cohere_asr_v2", REPO / ".venv-cohere2" / "Scripts" / "python.exe"),
    "cohere-transcribe-2-nano": ("transformers.models.cohere_asr_v2", REPO / ".venv-cohere2" / "Scripts" / "python.exe"),
    "hkomi-nano-ja": ("transformers.models.cohere_asr_v2", REPO / ".venv-cohere2" / "Scripts" / "python.exe"),
    "parakeet-ja-fazon": ("nemo", REPO / ".venv-haas" / "Scripts" / "python.exe"),
    "klab-asr": ("nemo", REPO / ".venv-haas" / "Scripts" / "python.exe"),
    "moonshine-voice-small-ja": ("moonshine_voice", REPO / ".venv-moonshine" / "Scripts" / "python.exe"),
    "moonshine-voice-tiny-ja": ("moonshine_voice", REPO / ".venv-moonshine" / "Scripts" / "python.exe"),
}


# GPU で動かすときだけ専用の環境を使うモデル → (いまの環境で GPU が使えるか, 専用の環境の python)
_GPU_VENV_MODELS = {
    "kanaria": (lambda: ort_has_cuda(), REPO / ".venv-ort-gpu" / "Scripts" / "python.exe"),
    "sherpa-kanaria": (lambda: sherpa_has_cuda(), REPO / ".venv-sherpa-gpu" / "Scripts" / "python.exe"),
}


class HaasASR:
    """Third Intelligence の Haas-ja（haas-asr。NeMo 2.7 と flash-linear-attention を使う）。CPU で動くのは v1.5 のコードから。

    公式は Linux 専用だが、Windows でも triton-windows を入れれば動く（別の環境 .venv-haas。apps/README.md）。
    1 回目の認識は Triton のカーネルを作るので 10 秒ほどかかる。
    """

    def __init__(self, model_id: str, filename: str | None = None, device: str = "cuda") -> None:
        import haas_asr

        if filename:  # リポジトリの .nemo（DeNA の対話版など）
            from huggingface_hub import hf_hub_download

            model_id = hf_hub_download(model_id, filename)
        self.model = haas_asr.load_model(model_id, device=device)

    def __call__(self, audio: np.ndarray) -> str:
        out = self.model.transcribe([np.ascontiguousarray(audio, dtype=np.float32)])
        return out[0].text.strip() if out else ""


class HaasStreaming(HaasASR):
    """Haas-ja-v1.5 の真のストリーミング（haas_asr.StreamSession）。

    160 ms ずつ、右に 640 ms 待ってから文字を出す（公式の既定。計算を除いた遅れは 800 ms）。出した文字は変わらない。
    """

    def start(self) -> None:
        import haas_asr

        self.session = haas_asr.StreamSession(self.model, chunk=2, right=8)

    def feed(self, audio: np.ndarray) -> str:
        self.session.push(np.array(audio, dtype=np.float32))
        while self.session.step():
            pass
        return self.session.text if self.session.decoded else ""

    def finish(self) -> str:
        return self.session.flush().strip()


class HaasONNX:
    """Haas-ja-v1.5 の公式の ONNX 版（int8・CPU）。公式リポジトリ（models/src/Haas-ASR）の ondevice/onnx で動かす。

    stream=True は HaasStreaming と同じ真のストリーミング（公式の既定。計算を除いた遅れは 800 ms）。
    """

    REPO, REV = "third-intelligence/Haas-ja-v1.5-ONNX", "c456bae7792f550169e40c6141ce311f112795c7"

    def __init__(self, threads: int = 8, stream: bool = False) -> None:
        from huggingface_hub import snapshot_download

        src = REPO / "models" / "src" / "Haas-ASR"
        if not (src / "ondevice" / "onnx" / "run.py").is_file():
            raise RuntimeError("Haas-ASR を models/src/Haas-ASR に clone してください（docs/runtimes.md）")
        d = snapshot_download(self.REPO, revision=self.REV, allow_patterns=["Haas-ja-v1.5-int8/*"])
        if str(src) not in sys.path:
            sys.path.append(str(src))
        from ondevice.onnx.run import OnnxTranscriber

        self.model = OnnxTranscriber(Path(d) / "Haas-ja-v1.5-int8", provider="cpu", threads=threads)
        self.device, self.streaming, self.session = "cpu", stream, None

    def __call__(self, audio: np.ndarray) -> str:
        x = np.ascontiguousarray(audio, dtype=np.float32)
        return (self.model.transcribe_streaming(x) if self.streaming else self.model.transcribe(x)).strip()

    def start(self) -> None:
        self.session = self.model.make_stream_session()

    def feed(self, audio: np.ndarray) -> str:
        self.session.push(audio)
        while self.session.step():
            pass
        return self.session.text

    def finish(self) -> str:
        return self.session.flush().strip()


class NemoASR:
    """.nemo の ASR モデルを NeMo で読み込む（parakeet-ctc-1.1b-ja など）。"""

    def __init__(self, repo: str, filename: str, device: str) -> None:
        import nemo.collections.asr as nemo_asr
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(repo, filename)
        self.model = nemo_asr.models.ASRModel.restore_from(path, map_location=device).eval()

    def __call__(self, audio: np.ndarray) -> str:
        out = self.model.transcribe([np.ascontiguousarray(audio, dtype=np.float32)], batch_size=1, verbose=False)
        r = out[0] if out else ""
        return str(getattr(r, "text", r)).replace("⁇", "").lstrip("…").strip()


class HaasTernary:
    """StudioYebisu の Haas-ja 圧縮版（非公式。v1.0 の三値 167 MiB、v1.5 の三値 168 MiB と 4bit 323 MiB）。

    付属の haas.py（PyTorch だけで動く）を、中身を確かめた版に固定して使う。重みは読み込むときに元の大きさへ展開されるので、
    小さいのはファイルだけ。精度は GPU が bf16、CPU は AVX-512 BF16 か AMX が無ければ fp32（配布元の既定）。
    """

    V10 = ("StudioYebisu-ship-it/Haas-ja-v1.0-Ternary", "ca524571ffb88d048abf3fba3211e2e2d1fad9e4")
    V15 = ("StudioYebisu-ship-it/Haas-ja-v1.5-Ternary-4bit", "fcf26b08e09086a101995644c6d29cfc28cf9563")

    def __init__(self, device: str, threads: int = 8, source: tuple[str, str] = V10,
                 weights: str = "haas-ja-ternary.safetensors") -> None:
        import torch
        from huggingface_hub import snapshot_download

        d = snapshot_download(source[0], revision=source[1],
                              allow_patterns=["haas.py", "packing.py", "fetch_data.py", f"*{weights}"])
        for m in ("haas", "packing", "fetch_data"):  # 版ごとに同じ名前の別のコードなので、前に読んだものを使わない
            sys.modules.pop(m, None)
        sys.path.insert(0, d)
        try:
            import haas
            import packing  # noqa: F401  （haas.py が読み込むときに使う）
        finally:
            sys.path.remove(d)
        self.torch, self.segments = torch, haas.segments
        if not device.startswith("cuda"):
            torch.set_num_threads(threads)
        self.model = haas.Haas.load(next(Path(d).rglob(weights)), device=device, dtype=haas.inference_dtype(device))

    def __call__(self, audio: np.ndarray) -> str:
        wave = self.torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))
        return "".join(self.model.transcribe([y])[0] for y in self.segments(wave)).strip()


class ChibiASR:
    """Simulacra の chibi-asr（公式の PyTorch）。

    公式の recognize は、前後に 0.5 秒の無音を足し、デコーダーのビームサーチと CTC の候補を合わせて選ぶ。時間の 9 割近くは
    ビームサーチ。
    """

    def __init__(self, device: str, threads: int = 8) -> None:
        import chibi_asr
        import torch

        from runtimes.chibi import TORCH_FILES, fetch

        if not device.startswith("cuda"):
            torch.set_num_threads(threads)
        self.device = device
        self.rec = chibi_asr.load(str(fetch("chibi-asr", *TORCH_FILES)), device=device)

    def __call__(self, audio: np.ndarray) -> str:
        return self.rec.recognize(np.asarray(audio, dtype=np.float32)).text.strip()


class ChibiASRv2:
    """Simulacra の chibi-asr-v2（公式の PyTorch）。設定は公式の既定（ビーム 8・言いよどみも書く）。

    stream=True は、音声を 320 ms ずつ入れたときの最後の文字。beam=1 は貪欲法（公式がマイク入力に勧める設定）。
    """

    def __init__(self, device: str, threads: int = 8, stream: bool = False, beam: int | None = None) -> None:
        import chibi_asr_v2
        import torch

        from runtimes.chibi import TORCH_FILES, fetch

        if not device.startswith("cuda"):
            torch.set_num_threads(threads)
        self.torch, self.device, self.streaming, self.beam = torch, device, stream, beam
        self.rec = chibi_asr_v2.load(str(fetch("chibi-asr-v2", *TORCH_FILES)), device=device)

    def __call__(self, audio: np.ndarray) -> str:
        samples = np.ascontiguousarray(audio, dtype=np.float32)
        with self.torch.inference_mode():
            if not self.streaming:
                return self.rec.recognize(samples, beam=self.beam).text.strip()
            s = self.rec.stream(beam=self.beam)
            for i in range(0, len(samples), 5120):
                s.accept(samples[i:i + 5120])
            return s.finish().strip()

    def start(self) -> None:
        self.session, self.shown = self.rec.stream(beam=self.beam), ""

    def feed(self, audio: np.ndarray) -> str:
        with self.torch.inference_mode():
            for self.shown in self.session.accept(np.ascontiguousarray(audio, dtype=np.float32)):
                pass
        return self.shown

    def finish(self) -> str:
        with self.torch.inference_mode():
            return self.session.finish().strip()


class ChibiASRWasm:
    """chibi-asr を公式の実行系 chibi-runtime（WebAssembly・int8・CPU 1 スレッド）で動かす。"""

    def __init__(self) -> None:
        from runtimes.chibi import Node

        self.node, self.device = Node("asr", "int8"), "cpu"

    def __call__(self, audio: np.ndarray) -> str:
        return self.node.recognize(audio)

    def close(self) -> None:
        self.node.close()


class Moonshine:
    """Moonshine（transformers の MoonshineForConditionalGeneration）。"""

    def __init__(self, model_id: str, device: str) -> None:
        import torch
        from transformers import AutoProcessor, MoonshineForConditionalGeneration

        self.torch = torch
        self.dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = MoonshineForConditionalGeneration.from_pretrained(model_id).to(device, self.dtype).eval()
        self.device = device

    def __call__(self, audio: np.ndarray) -> str:
        sr = self.processor.feature_extractor.sampling_rate
        inputs = self.processor(audio, sampling_rate=sr, return_tensors="pt").to(self.device, self.dtype)
        # 公式の例と同じく、音声 1 秒あたり 13 トークンを上限にする（繰り返しの暴走を防ぐ）
        max_length = int((inputs.attention_mask.sum(dim=-1) * (13 / sr)).max().item())
        with self.torch.inference_mode():
            ids = self.model.generate(**inputs, max_length=max(8, max_length))
        return self.processor.decode(ids[0], skip_special_tokens=True)


KANARIA_REPO, KANARIA_REV = "Parakeet-Inc/kanaria", "f3a3e7d8d36931e281bebc41764d705b64895339"


def kanaria_dir() -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(KANARIA_REPO, revision=KANARIA_REV, allow_patterns=["onnx/v1_0/*"])) / "onnx" / "v1_0"


def ort_has_cuda() -> bool:
    import importlib.util

    if importlib.util.find_spec("onnxruntime") is None:
        return False
    import onnxruntime as ort

    return "CUDAExecutionProvider" in ort.get_available_providers()


class KanariaONNX:
    """Kanaria v1.0 の公式の推論（examples/v1_0/python/recognize.py と同じ。kaldi-native-fbank の特徴量・
    2 トークンの文脈 [-1, 0] から始める貪欲デコード）。公式の例は CPU で、encoder は q8。

    device="cuda" では encoder だけ GPU（fp32）で動かす（CUDA 版の onnxruntime。文字は CPU の fp32 と同じ）。
    q8 の結果は ONNX Runtime の版で変わる（1.28.0 と 1.32.0 で、timing100 の 100 発話中 13 の文字が違う）。fp32 では変わらない。
    """

    def __init__(self, threads: int = 8, encoder: str = "", device: str = "cpu") -> None:
        import kaldi_native_fbank as knf
        import onnxruntime as ort

        gpu = device.startswith("cuda")
        encoder = encoder or ("encoder.onnx" if gpu else "encoder.q8.onnx")
        d = kanaria_dir()
        self.knf = knf
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        one = ort.SessionOptions()
        one.intra_op_num_threads = 1
        cpu = ["CPUExecutionProvider"]
        if gpu:
            ort.preload_dlls(directory="")  # nvidia-* の wheel の CUDA・cuDNN の DLL を先に読む
        self.encoder = ort.InferenceSession(str(d / encoder), opts,
                                            providers=["CUDAExecutionProvider", *cpu] if gpu else cpu)
        if gpu and self.encoder.get_providers()[0] != "CUDAExecutionProvider":  # 黙って CPU に落ちるのを防ぐ
            raise RuntimeError("onnxruntime が GPU を使えません（onnxruntime-gpu[cuda,cudnn] を入れる）")
        self.decoder = ort.InferenceSession(str(d / "decoder.onnx"), one, providers=cpu)
        self.joiner = ort.InferenceSession(str(d / "joiner.onnx"), one, providers=cpu)
        pairs = (line.rsplit(" ", 1) for line in (d / "tokens.txt").read_text(encoding="utf-8").splitlines())
        self.tokens = {int(i): t for t, i in pairs}
        self.device = "cuda" if gpu else "cpu"
        self.precision = "fp32" if encoder == "encoder.onnx" else "q8"

    def _features(self, audio: np.ndarray) -> np.ndarray:
        knf = self.knf
        o = knf.FbankOptions()
        o.frame_opts.samp_freq = 16000
        o.frame_opts.frame_length_ms = 25
        o.frame_opts.frame_shift_ms = 10
        o.frame_opts.dither = 0
        o.frame_opts.snip_edges = False
        o.frame_opts.window_type = "povey"
        o.frame_opts.preemph_coeff = 0.97
        o.mel_opts.num_bins = 80
        o.mel_opts.low_freq = 20
        o.mel_opts.high_freq = 7600
        fb = knf.OnlineFbank(o)
        fb.accept_waveform(16000, np.asarray(audio, dtype=np.float32).tolist())
        fb.input_finished()
        return np.asarray([fb.get_frame(i) for i in range(fb.num_frames_ready)], dtype=np.float32)

    def __call__(self, audio: np.ndarray) -> str:
        feats = self._features(audio)
        if len(feats) < 9:  # 公式の例は 0.09 秒未満を受け付けない
            return ""
        frames, lengths = self.encoder.run(["encoder_out", "encoder_out_lens"],
                                           {"x": feats[None], "x_lens": np.array([len(feats)], dtype=np.int64)})
        context = np.array([[-1, 0]], dtype=np.int64)
        dec = self.decoder.run(["decoder_out"], {"y": context})[0]
        out = []
        for i in range(int(lengths[0])):
            logits = self.joiner.run(["logit"], {"encoder_out": frames[0, i:i + 1], "decoder_out": dec})[0]
            tok = int(logits.argmax())
            if tok != 0:
                out.append(self.tokens[tok])
                context[0] = [context[0, 1], tok]
                dec = self.decoder.run(["decoder_out"], {"y": context})[0]
        return "".join(out).replace("▁", " ").strip()


class MoonshineStreamingHF:
    """Moonshine Streaming の日本語版（transformers の MoonshineStreamingForConditionalGeneration）。発話ごとに一括で認識する。

    公式の例どおり attention_mask を渡す（渡さないとスライディング窓が効かず、学習と違うモデルになる）。
    出力の長さは音声 1 秒あたり 6.5 トークン＋2 まで（繰り返しの暴走を防ぐ。公式の例と同じ）。
    """

    def __init__(self, model_id: str, device: str) -> None:
        import torch
        from transformers import AutoProcessor, MoonshineStreamingForConditionalGeneration

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = MoonshineStreamingForConditionalGeneration.from_pretrained(model_id).to(device).eval()
        self.device = device

    def __call__(self, audio: np.ndarray) -> str:
        inputs = self.processor(np.asarray(audio, dtype=np.float32), sampling_rate=16000, return_tensors="pt").to(self.device)
        max_new = int((inputs.attention_mask.sum(dim=-1) * 6.5 / 16000).max().item()) + 2
        with self.torch.inference_mode():
            ids = self.model.generate(**inputs, max_new_tokens=max_new)
        return self.processor.batch_decode(ids, skip_special_tokens=True)[0].strip()


class MoonshineVoice:
    """公式の実行系 moonshine-voice（量子化した ONNX・CPU）。モデルは models/moonshine に取る（MOONSHINE_VOICE_CACHE）。

    一括の認識は transcribe_without_streaming、ストリーミングは create_stream。どちらも中の VAD で区切った行を
    つなげて返す。途中の文字は約 0.56 秒ごとに更新される（moonshine-voice の既定）。
    """

    def __init__(self, size: str) -> None:
        os.environ.setdefault("MOONSHINE_VOICE_CACHE", str(REPO / "models" / "moonshine"))
        from moonshine_voice import ModelArch, Transcriber, get_model_for_language

        arch = {"small": ModelArch.SMALL_STREAMING, "tiny": ModelArch.TINY_STREAMING}[size]
        path, arch = get_model_for_language("ja", arch)
        self.transcriber = Transcriber(path, arch)
        self.device = "cpu"
        self.stream = None
        self._last = None

    @staticmethod
    def _text(transcript) -> str:
        return "".join(line.text for line in (transcript.lines if transcript is not None else [])).strip()

    def __call__(self, audio: np.ndarray) -> str:
        return self._text(self.transcriber.transcribe_without_streaming(np.asarray(audio, dtype=np.float32).tolist(), 16000))

    def start(self) -> None:
        if self.stream is not None:
            self.stream.close()
        self.stream = self.transcriber.create_stream(update_interval=0.08)
        self._last = None
        update = self.stream.update_transcription

        def keep(flags: int = 0):  # add_audio の中で更新された結果を取っておく
            self._last = update(flags)
            return self._last

        self.stream.update_transcription = keep
        self.stream.start()

    def feed(self, audio: np.ndarray) -> str:
        self.stream.add_audio(np.asarray(audio, dtype=np.float32).tolist(), 16000)
        return self._text(self._last)

    def finish(self) -> str:
        self.stream.stop()
        text = self._text(self._last)
        self.stream.close()
        self.stream = None
        return text


class FunASRNano:
    """Fun-ASR-Nano / Fun-ASR-MLT-Nano（funasr の AutoModel）。"""

    def __init__(self, model_id: str, device: str, language: str = "日文") -> None:
        from funasr import AutoModel
        from huggingface_hub import snapshot_download

        local = Path(snapshot_download(model_id))
        kwargs = {"trust_remote_code": True, "device": device, "disable_update": True}
        if (local / "model.py").is_file():
            kwargs["remote_code"] = str(local / "model.py")
        self.model = AutoModel(model=str(local), **kwargs)
        self.language = language

    def __call__(self, audio: np.ndarray) -> str:
        import torch

        # funasr の Fun-ASR-Nano は音声を torch.Tensor かファイルパスでしか受け取らない
        res = self.model.generate(
            input=[torch.from_numpy(np.ascontiguousarray(audio))], cache={}, batch_size=1,
            language=self.language, itn=True, llm_kwargs={"do_sample": False},
        )
        text = str(res[0].get("text", "")) if res else ""
        return re.sub(r"<\|[^|]+\|>", "", text)


class WhisperHF:
    """Whisper 系（transformers の pipeline。日本語・書き起こしを指定）。"""

    def __init__(self, model_id: str, device: str) -> None:
        import torch
        from transformers import pipeline

        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.pipe = pipeline("automatic-speech-recognition", model=model_id, dtype=dtype, device=device)

    def __call__(self, audio: np.ndarray) -> str:
        # 繰り返しの暴走を止める: 圧縮率（トークン空間、transformers の推奨 1.35）や平均の対数確率が悪い出力は、
        # 温度を上げて出し直す（OpenAI の Whisper や faster-whisper の既定と同じ考え方）
        out = self.pipe({"raw": audio, "sampling_rate": 16000},
                        generate_kwargs={"language": "ja", "task": "transcribe",
                                         "temperature": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
                                         "compression_ratio_threshold": 1.35, "logprob_threshold": -1.0})
        return str(out.get("text", ""))


def add_cuda_dll_dirs() -> None:
    """CUDA 版の ONNX Runtime（sherpa-onnx など）が要る cuDNN 9・cuBLAS の DLL を、PyTorch か nvidia-* の wheel から探す。"""
    if sys.platform != "win32":
        return
    dirs = []
    try:
        import torch

        dirs.append(Path(torch.__file__).parent / "lib")
    except ImportError:
        pass
    try:
        import nvidia

        for base in nvidia.__path__:
            dirs += [d for d in Path(base).glob("*/bin") if d.is_dir()]
    except ImportError:
        pass
    for d in dirs:
        if d.is_dir():
            os.add_dll_directory(str(d))
            os.environ["PATH"] = str(d) + os.pathsep + os.environ.get("PATH", "")


def sherpa_has_cuda() -> bool:
    """入っている sherpa-onnx が CUDA 版（版に +cuda が付く）か。CPU 版に cuda を頼むと黙って CPU で動くため確かめる。"""
    from importlib.metadata import PackageNotFoundError, version

    try:
        return "cuda" in version("sherpa-onnx")
    except PackageNotFoundError:
        return False


FAR_FIELD_REV = "21901ae3ed34118d6458a568d085a972e224482f"


class Sherpa:
    """sherpa-onnx のオフライン認識（k2-fsa の配布物）。CUDA 版の sherpa-onnx なら GPU でも動く。

    CPU では int8 を使う。int8 は一部の演算（MatMulInteger など）が CUDA に載らず CPU に戻って遅くなるので、
    GPU では fp32 の配布があるもの（sensevoice・reazonspeech-k2・funasr-nano）は fp32 を使う。
    """

    def __init__(self, kind: str, model_dir: Path | None, threads: int, provider: str = "cpu") -> None:
        import sherpa_onnx

        if provider == "cuda":
            add_cuda_dll_dirs()
        self.device = provider
        self.kind = kind
        fp32 = provider == "cuda" and kind in ("sensevoice", "reazonspeech-k2", "funasr-nano", "kanaria")
        self.precision = "fp32" if fp32 else "int8"
        q = "" if fp32 else ".int8"
        if kind == "kanaria":
            d = kanaria_dir()
        elif kind == "parakeet-ctc-far-field":
            from huggingface_hub import snapshot_download

            d = Path(snapshot_download("SONATSUKI/parakeet-ctc-0.6b-ja-far-field", revision=FAR_FIELD_REV))
        elif model_dir:
            d = Path(model_dir)
        elif fp32 and kind != "reazonspeech-k2":
            d = ensure_sherpa_model(f"{kind}-fp32")
        else:
            d = ensure_sherpa_model(kind)
        R = sherpa_onnx.OfflineRecognizer
        if kind == "sensevoice":
            self.rec = R.from_sense_voice(model=str(d / f"model{q}.onnx"), tokens=str(d / "tokens.txt"),
                                          num_threads=threads, provider=provider, language="ja", use_itn=True)
        elif kind in ("parakeet-ctc", "parakeet-ctc-far-field"):
            self.rec = R.from_nemo_ctc(model=str(d / "model.int8.onnx"), tokens=str(d / "tokens.txt"),
                                       num_threads=threads, provider=provider)
        elif kind == "reazonspeech-k2":
            self.rec = R.from_transducer(
                encoder=str(d / f"encoder-epoch-99-avg-1{q}.onnx"), decoder=str(d / "decoder-epoch-99-avg-1.onnx"),
                joiner=str(d / f"joiner-epoch-99-avg-1{q}.onnx"), tokens=str(d / "tokens.txt"), num_threads=threads, provider=provider)
        elif kind == "kanaria":
            self.rec = R.from_transducer(
                encoder=str(d / ("encoder.onnx" if fp32 else "encoder.q8.onnx")), decoder=str(d / "decoder.onnx"),
                joiner=str(d / "joiner.onnx"), tokens=str(d / "tokens.txt"), num_threads=threads, provider=provider)
        elif kind == "cohere":
            self.rec = R.from_cohere_transcribe(encoder=str(d / "encoder.int8.onnx"), decoder=str(d / "decoder.int8.onnx"),
                                                tokens=str(d / "tokens.txt"), num_threads=threads, provider=provider, language="ja",
                                                use_punct=True, use_itn=True)
        elif kind == "qwen3-asr":
            # fp32 の配布が無い。言語は認識のたびに stream.set_option("language", "Japanese") で指定する（__call__）
            self.rec = R.from_qwen3_asr(conv_frontend=str(d / "conv_frontend.onnx"), encoder=str(d / "encoder.int8.onnx"),
                                        decoder=str(d / "decoder.int8.onnx"), tokenizer=str(d / "tokenizer"),
                                        num_threads=threads, provider=provider, sample_rate=16000, feature_dim=128)
        elif kind == "funasr-nano":
            self.rec = R.from_funasr_nano(encoder_adaptor=str(d / f"encoder_adaptor{q}.onnx"), llm=str(d / ("llm.fp32.onnx" if fp32 else "llm.int8.onnx")),
                                          embedding=str(d / f"embedding{q}.onnx"), tokenizer=str(d / "Qwen3-0.6B"),
                                          num_threads=threads, provider=provider, language="ja", itn=True, max_new_tokens=128)
        else:
            raise ValueError(kind)

    def __call__(self, audio: np.ndarray) -> str:
        stream = self.rec.create_stream()
        if self.kind == "qwen3-asr":
            # 言語を日本語に固定する（MaAI-SDS の engines_local.py と同じ）。指定しないと自動判定で
            # 韓国語・英語・中国語に流れることがある
            stream.set_option("language", "Japanese")
        stream.accept_waveform(16000, np.ascontiguousarray(audio, dtype=np.float32))
        self.rec.decode_stream(stream)
        text = re.sub(r"<\|[^|]+\|>", "", stream.result.text)
        return clean_qwen_text(text) if self.kind == "qwen3-asr" else text


def clean_qwen_text(text: str) -> str:
    """Qwen3-ASR の "language Japanese<asr_text>本文" から本文だけを取り出す（MaAI-SDS の _clean_qwen_text と同じ）。"""
    cleaned = str(text or "").strip()
    if not cleaned:
        return ""
    m = re.search(r"<\s*asr_text\s*>", cleaned, flags=re.IGNORECASE)
    if m:
        cleaned = cleaned[m.end():]
    cleaned = re.sub(r"</?\s*asr_text\s*>", "", cleaned, flags=re.IGNORECASE)
    if m is None:
        cleaned = re.sub(r"^\s*language\s+[A-Za-z\-]+\s*[:：]?\s*", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


class FasterWhisper:
    """faster-whisper（CTranslate2）。既定は GPU で float16・CPU で int8・beam 1。

    MaAI-SDS の設定（faster-whisper-sds）は、Kotoba-Whisper v2.2 を int8_float16・beam 5 で動かし、
    先頭に 0.5 秒の無音を足す（MaAI-SDS の engines_local.py と同じ）。
    """

    def __init__(self, model_id: str, device: str, threads: int = 0, beam_size: int = 1,
                 compute_type: str | None = None, lead_silence_sec: float = 0.0) -> None:
        from faster_whisper import WhisperModel

        cuda = device.startswith("cuda")
        self.model = WhisperModel(model_id, device="cuda" if cuda else "cpu",
                                  compute_type=compute_type or ("float16" if cuda else "int8"), cpu_threads=threads)
        self.beam_size = beam_size
        self.lead = np.zeros(int(16000 * lead_silence_sec), dtype=np.float32)

    def __call__(self, audio: np.ndarray) -> str:
        audio = np.concatenate([self.lead, np.asarray(audio, dtype=np.float32)]) if len(self.lead) else audio
        segments, _info = self.model.transcribe(np.ascontiguousarray(audio, dtype=np.float32), language="ja",
                                                beam_size=self.beam_size, vad_filter=False, condition_on_previous_text=False)
        return "".join(s.text for s in segments)


class LeadSilence:
    """認識の前に先頭へ無音を足す（MaAI-SDS は zipformer に 0.5 秒足して先頭を安定させている）。"""

    def __init__(self, inner, sec: float = 0.5) -> None:
        self.inner = inner
        self.lead = np.zeros(int(16000 * sec), dtype=np.float32)
        self.device = getattr(inner, "device", "cpu")
        self.precision = getattr(inner, "precision", None)

    def __call__(self, audio: np.ndarray) -> str:
        return self.inner(np.concatenate([self.lead, np.asarray(audio, dtype=np.float32)]))

    def close(self) -> None:
        close = getattr(self.inner, "close", None)
        if callable(close):
            close()


class Qwen3ASRTorch:
    """Qwen3-ASR（qwen-asr パッケージの transformers 実装）。"""

    def __init__(self, model_id: str, device: str) -> None:
        import torch
        from qwen_asr import Qwen3ASRModel

        cuda = device.startswith("cuda")
        self.model = Qwen3ASRModel.from_pretrained(model_id, dtype=torch.bfloat16 if cuda else torch.float32,
                                                   device_map="cuda:0" if cuda else "cpu",
                                                   max_inference_batch_size=1, max_new_tokens=256)

    def __call__(self, audio: np.ndarray) -> str:
        results = self.model.transcribe(audio=(np.ascontiguousarray(audio, dtype=np.float32), 16000), language="Japanese")
        return str(results[0].text) if results else ""


class NemoNemotron:
    """Nemotron 3.5 streaming を NeMo（PyTorch）で動かす。MaAI-SDS と同じく専用の環境のサーバーに TCP でつなぐ。

    NeMo は依存が重く nemo-toolkit==3.0.0 に固定が要るので、別の環境（apps/asr_engines.toml の
    [nemotron_nemo] python）で asrkit/nemo/nemotron_asr_server.py を起動する。
    使い方は NemotronStreaming と同じ（start / feed / finish）。
    """

    def __init__(self, cfg: dict) -> None:
        from .nemo.nemotron_asr import encode_audio_f32, recv_frame, send_frame

        self._enc, self._recv, self._send = encode_audio_f32, recv_frame, send_frame
        python = str(cfg.get("python", "")).strip()
        python_path = Path(python) if Path(python).is_absolute() else REPO / python
        if not python or not python_path.is_file():
            raise RuntimeError("apps/asr_engines.toml の [nemotron_nemo] python に、nemo-toolkit を入れた環境の python を書いてください")
        self.chunk_ms = int(cfg.get("chunk_ms", 560))
        self.device = str(cfg.get("device", "cuda"))
        with socket.socket() as s:  # 空いているポート
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        server = Path(__file__).resolve().parent / "nemo" / "nemotron_asr_server.py"
        self.proc = subprocess.Popen(
            [str(python_path), str(server), "--port", str(port), "--chunk-size", str(self.chunk_ms), "--lang", "ja-JP",
             "--device", str(cfg.get("device", "cuda")), *(["--model", str(cfg["model"])] if cfg.get("model") else [])],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        deadline = time.monotonic() + float(cfg.get("load_timeout_sec", 300))
        while True:  # モデルを読み込み終わると READY を出して待ち受ける
            if time.monotonic() > deadline:
                self.proc.terminate()
                raise RuntimeError("NeMo のサーバーの起動がタイムアウトしました")
            line = self.proc.stdout.readline()
            if not line and self.proc.poll() is not None:
                raise RuntimeError(f"NeMo のサーバーが終了しました（exit {self.proc.returncode}）")
            if line.strip() == "READY":
                break
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=60)
        self.stream = None

    def _call(self, req: dict) -> dict:
        self._send(self.sock, req)
        res = self._recv(self.sock)
        if "error" in res:
            raise RuntimeError(res["error"])
        return res

    def start(self) -> None:
        self._call({"op": "reset"})
        self.stream = True

    def feed(self, audio: np.ndarray) -> str:
        return str(self._call({"op": "feed", "audio_b64": self._enc(np.asarray(audio, dtype=np.float32))}).get("text", ""))

    def finish(self) -> str:
        text = str(self._call({"op": "finalize"}).get("text", ""))
        self.stream = None
        return text

    def __call__(self, audio: np.ndarray) -> str:
        self.start()
        self.feed(audio)
        return self.finish()

    def close(self) -> None:
        try:
            self.sock.close()
        finally:
            if self.proc.poll() is None:
                self.proc.terminate()


class NemotronStreaming:
    """Nemotron 3.5 streaming（sherpa-onnx の OnlineRecognizer）。音声を少しずつ入れて内部状態を引き継ぐ。

        s = NemotronStreaming(560)
        s.start()
        for chunk in mic: text = s.feed(chunk)   # 途中経過
        text = s.finish()                        # 確定
    PyPI の sherpa-onnx 2.0.1 で、MaAI-SDS のカスタムビルドと同じくらいの精度（JSUT 20 発話で確認）。
    """

    def __init__(self, chunk_ms: int = 560, threads: int = 4, model_dir: Path | None = None, provider: str = "cpu",
                 files: tuple[str, str, str] = ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx"),
                 prompt: bool = True) -> None:
        import sherpa_onnx

        if provider == "cuda":
            add_cuda_dll_dirs()
        self.device = provider

        d = Path(model_dir) if model_dir else ensure_sherpa_model(f"nemotron-{chunk_ms}ms")
        self.chunk_ms = chunk_ms
        self.prompt = prompt  # 多言語の元の版は言語を指定する。日本語だけの版（Parakeet）には指定が無い
        self.rec = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(d / "tokens.txt"), encoder=str(d / files[0]), decoder=str(d / files[1]),
            joiner=str(d / files[2]), num_threads=threads, sample_rate=16000, feature_dim=128,
            decoding_method="greedy_search", dither=0.0, provider=provider)
        self.stream = None

    def start(self) -> None:
        self.stream = self.rec.create_stream()
        if self.prompt:
            self.stream.set_option("language", "ja")

    def feed(self, audio: np.ndarray) -> str:
        self.stream.accept_waveform(16000, np.ascontiguousarray(audio, dtype=np.float32))
        while self.rec.is_ready(self.stream):
            self.rec.decode_stream(self.stream)
        return str(self.rec.get_result(self.stream)).strip()

    def finish(self) -> str:
        # 最後のチャンクを押し出すため、チャンク 1 つ分と少しの無音を足してから終える
        self.stream.accept_waveform(16000, np.zeros(int(16000 * (self.chunk_ms / 1000 + 0.2)), dtype=np.float32))
        self.stream.input_finished()
        while self.rec.is_ready(self.stream):
            self.rec.decode_stream(self.stream)
        text = str(self.rec.get_result(self.stream)).strip()
        self.stream = None
        return text

    def __call__(self, audio: np.ndarray) -> str:
        """一括で認識する（ほかのモデルと同じ呼び方）。"""
        self.start()
        self.feed(audio)
        return self.finish()


class RuntimeStreaming:
    """ggml 系の実行系のストリーミング（runtimes/streaming.py）を、アプリの真のストリーミングと同じ形
    （start / feed / finish、.stream、audio → text）で使う。実行系のサーバーは自動で立ち上げ、close で止める。"""

    FINISH_TIMEOUT = 10.0  # 確定の文字が返らないときは、最後の途中経過を確定にする

    def __init__(self, runtime: str, key: str, device: str = "cuda", threads: int = 4) -> None:
        from runtimes.streaming import create_stream_asr

        self.inner = create_stream_asr(runtime, key, device=device, threads=threads)
        self.device = getattr(self.inner, "device", device)
        self.stream = None

    def _latest(self) -> str:
        return self.inner.events[-1][1] if self.inner.events else ""

    def start(self) -> None:
        self.inner.start()
        self.stream = True

    def feed(self, audio: np.ndarray) -> str:
        self.inner.feed(np.ascontiguousarray(audio, dtype=np.float32))
        return self._latest()

    def finish(self) -> str:
        try:
            return self.inner.finish(self.FINISH_TIMEOUT)
        except TimeoutError:
            return self._latest()
        finally:
            self.stream = None

    def __call__(self, audio: np.ndarray) -> str:
        """区間全体を一度に認識する（ウォームアップ用）。0.1 秒ずつ送る。"""
        self.start()
        for i in range(0, len(audio), RATE_16K // 10):
            self.feed(audio[i:i + RATE_16K // 10])
        return self.finish()

    def close(self) -> None:
        self.inner.close()


RATE_16K = 16000


def create_streaming(name: str, threads: int = 4, model_dir: Path | None = None, config: dict | None = None,
                     device: str = "cpu"):
    """真のストリーミングのモデルを作る。device="cuda" は CUDA 版の sherpa-onnx のときだけ GPU になる。"""
    runtime, _, key = name.partition("-")
    if runtime in ("crispasr", "speechcpp", "audiocpp"):
        return RuntimeStreaming(runtime, key, device, threads)
    if name.startswith("moonshine-voice-"):
        import importlib.util

        if importlib.util.find_spec("moonshine_voice") is None:
            return VenvASR(name, _VENV_MODELS[name][1], "cpu", threads)
        return MoonshineVoice(name.split("-")[2])
    if name in ("haas-ja-v1.5-stream", "haas-ja-v1.5-onnx-stream", "tinyasr-ja-stream", "chibi-asr-v2-stream", "chibi-asr-v2-stream-greedy"):
        return create(name, device, threads)
    if name in ("nemotron-nemo", "nemotron-nemo-dialogue"):
        cfg = dict((config if config is not None else load_config()).get("nemotron_nemo", {}))
        cfg["device"] = "cuda" if device.startswith("cuda") else "cpu"  # アプリで選んだデバイスを使う
        if name == "nemotron-nemo-dialogue":  # DeNA の対話版（同じ構造の .nemo を渡す）
            from huggingface_hub import hf_hub_download

            cfg["model"] = hf_hub_download("dena-ai/nemotron-3.5-asr-streaming-0.6b-ja-dialogue",
                                           "nemotron-3.5-asr-streaming-0.6b-ja-dialogue.nemo")
        return NemoNemotron(cfg)
    if name == "parakeet-nemotron-ja":
        d = REPO / "models" / "parakeet-nemotron-ja-sherpa"
        if not (d / "encoder.q8.onnx").is_file():
            raise RuntimeError("先に python benchmarks/asr/scripts/make_parakeet_nemotron_ja_sherpa.py で写しを作る")
        provider = "cuda" if device.startswith("cuda") and sherpa_has_cuda() else "cpu"
        return NemotronStreaming(320, threads, d, provider, ("encoder.q8.onnx", "decoder.onnx", "joiner.onnx"), prompt=False)
    chunk = {"nemotron-560ms": 560, "nemotron-80ms": 80}[name]
    provider = "cuda" if device.startswith("cuda") and sherpa_has_cuda() else "cpu"
    return NemotronStreaming(chunk, threads, model_dir, provider)


def _tinyasr(cls: str, threads: int):
    from runtimes import tinyasr

    return getattr(tinyasr, cls)(threads)


def create(name: str, device: str = "cpu", threads: int = 8, model_dir: Path | None = None) -> Callable[[np.ndarray], str]:
    """名前からモデルを読み込み、audio → text の関数を返す。"""
    table = {
        "granite": lambda: GraniteCTC("ibm-granite/granite-speech-5.0-470m-turboctc", device),
        "granite-nc": lambda: GraniteCTC("ibm-granite/granite-speech-5.0-470m-turboctc-nc", device),
        "moonshine-tiny-ja": lambda: Moonshine("UsefulSensors/moonshine-tiny-ja", device),
        "moonshine-base-ja": lambda: Moonshine("UsefulSensors/moonshine-base-ja", device),
        "moonshine-streaming-small-ja": lambda: MoonshineStreamingHF("moonshine-ai/moonshine-streaming-small-ja", device),
        "moonshine-streaming-tiny-ja": lambda: MoonshineStreamingHF("moonshine-ai/moonshine-streaming-tiny-ja", device),
        "moonshine-voice-small-ja": lambda: MoonshineVoice("small"),
        "kanaria": lambda: KanariaONNX(threads, device=device),
        "parakeet-ja-fazon": lambda: NemoASR("FazonNexus/parakeet-ja-fazon", "parakeet-ja-fazon.nemo", device),
        "haas-ja-ternary": lambda: HaasTernary(device, threads),
        "haas-ja-v1.5": lambda: HaasASR("third-intelligence/Haas-ja-v1.5", "Haas-ja-v1.5.nemo", device),
        "haas-ja-v1.5-stream": lambda: HaasStreaming("third-intelligence/Haas-ja-v1.5", "Haas-ja-v1.5.nemo", device),
        "haas-ja-v1.5-ternary": lambda: HaasTernary(device, threads, HaasTernary.V15),
        "haas-ja-v1.5-q4": lambda: HaasTernary(device, threads, HaasTernary.V15, "haas-ja-q4.safetensors"),
        "haas-ja-v1.5-onnx": lambda: HaasONNX(threads),
        "haas-ja-v1.5-onnx-stream": lambda: HaasONNX(threads, stream=True),
        "tinyasr-ja": lambda: _tinyasr("TinyASR", threads),
        "tinyasr-ja-stream": lambda: _tinyasr("TinyASRStream", threads),
        "chibi-asr": lambda: ChibiASR(device, threads),
        "chibi-asr-wasm": lambda: ChibiASRWasm(),
        "chibi-asr-v2": lambda: ChibiASRv2(device, threads),
        "chibi-asr-v2-stream": lambda: ChibiASRv2(device, threads, stream=True),
        "chibi-asr-v2-stream-greedy": lambda: ChibiASRv2(device, threads, stream=True, beam=1),
        "klab-asr": lambda: NemoASR("TUT-SLP-lab/KLab-ASR-v1.0", "KLab-ASR-v1.0.nemo", device),
        "moonshine-voice-tiny-ja": lambda: MoonshineVoice("tiny"),
        "granite-4.0-1b": lambda: Granite4Speech("ibm-granite/granite-4.0-1b-speech", device),
        "voxtral-realtime": lambda: VoxtralRealtime("mistralai/Voxtral-Mini-4B-Realtime-2602", device),
        "haas-ja": lambda: HaasASR("third-intelligence/Haas-ja-v1.0"),
        "parakeet-ctc-1.1b-ja": lambda: NemoASR("grider-transwithai/parakeet-ctc-1.1b-ja", "parakeet-ja.nemo", device),
        # ggml の実行系（speech.cpp・CrispASR）と比べるための元の実装（NeMo）
        "reazonspeech-nemo-v2": lambda: NemoASR("reazon-research/reazonspeech-nemo-v2", "reazonspeech-nemo-v2.nemo", device),
        "parakeet-tdt-ctc-0.6b-ja": lambda: NemoASR("nvidia/parakeet-tdt_ctc-0.6b-ja", "parakeet-tdt_ctc-0.6b-ja.nemo", device),
        "fun-asr-mlt-nano": lambda: FunASRNano("FunAudioLLM/Fun-ASR-MLT-Nano-2512", device),
        "fun-asr-nano": lambda: FunASRNano("FunAudioLLM/Fun-ASR-Nano-2512", device),
        "whisper-large-v3-turbo": lambda: WhisperHF("openai/whisper-large-v3-turbo", device),
        "kotoba-whisper-v2.0": lambda: WhisperHF("kotoba-tech/kotoba-whisper-v2.0", device),
        # アニメ・ゲームの台詞で追加学習した Kotoba-Whisper v2.0（MIT）。faster-whisper 版は有志の変換
        "anime-whisper": lambda: WhisperHF("litagin/anime-whisper", device),
        "anime-whisper-faster": lambda: FasterWhisper("quantumcookie/anime-whisper-ct2-fp16", device, threads),
        "faster-whisper": lambda: FasterWhisper("deepdml/faster-whisper-large-v3-turbo-ct2", device, threads),
        "faster-whisper-sds": lambda: FasterWhisper("RoachLin/kotoba-whisper-v2.2-faster", device, threads, beam_size=5,
                                                    compute_type="int8_float16" if device.startswith("cuda") else "int8",
                                                    lead_silence_sec=0.5),
        # MaAI-SDS と同じく CPU の int8 エンコーダ・fp32 デコーダで、先頭に 0.5 秒の無音を足す
        "sherpa-reazonspeech-k2-sds": lambda: LeadSilence(Sherpa("reazonspeech-k2", model_dir, threads, "cpu"), 0.5),
        "qwen3-asr-0.6b": lambda: Qwen3ASRTorch("Qwen/Qwen3-ASR-0.6B", device),
        "qwen3-asr-1.7b": lambda: Qwen3ASRTorch("Qwen/Qwen3-ASR-1.7B", device),
        "cohere-transcribe-2": lambda: CohereTranscribe2("CohereLabs/cohere-transcribe-2.0", device),
        "haas-ja-dialogue": lambda: HaasASR("dena-ai/Haas-ja-v1.0-dialogue", "Haas-ja-v1.0-dialogue.nemo"),
        "parakeet-tdt-ctc-0.6b-ja-dialogue": lambda: NemoASR("dena-ai/parakeet-tdt_ctc-0.6b-ja-dialogue",
                                                             "parakeet-tdt_ctc-0.6b-ja-dialogue.nemo", device),
        "cohere-transcribe-2-nano": lambda: CohereTranscribe2("CohereLabs/cohere-transcribe-2.0-nano", device),
        # Cohere Transcribe 2 Nano を日本語で追加学習したもの（hKomi・Apache-2.0。書き起こしは同じく既定の verbatim）
        "hkomi-nano-ja": lambda: CohereTranscribe2("hKomi/hkomi-transcribe-nano-ja", device),
    }
    runtime, _, key = name.partition("-")
    if runtime in ("crispasr", "speechcpp", "audiocpp"):
        # ggml 系の実行系のサーバー（runtimes/servers.py・runtimes/catalog.py）。例: speechcpp-haas-ja
        from runtimes.servers import create_asr as create_runtime_asr

        return create_runtime_asr(runtime, key, device=device, threads=threads)
    if name in _GPU_VENV_MODELS and device.startswith("cuda"):
        has_gpu, python = _GPU_VENV_MODELS[name]
        if not has_gpu():
            if python.is_file():
                return VenvASR(name, python, device, threads)
            device = "cpu"  # GPU 用の環境が無ければ CPU で動かす
            if name == "kanaria":
                return KanariaONNX(threads)
    if name in _VENV_MODELS:
        import importlib.util

        module, python = _VENV_MODELS[name]
        try:
            missing = importlib.util.find_spec(module) is None
        except ModuleNotFoundError:  # 親のパッケージ（transformers など）が無い
            missing = True
        if missing and python.is_file():
            return VenvASR(name, python, device, threads)
    if name in table:
        return table[name]()
    if name.startswith("sherpa-"):
        provider = "cuda" if device.startswith("cuda") and sherpa_has_cuda() else "cpu"
        return Sherpa(name[len("sherpa-"):], model_dir, threads, provider)
    if name in BACKENDS and BACKENDS[name].streaming:
        return create_streaming(name, threads, model_dir, device=device)
    raise ValueError(f"unknown backend: {name}")
