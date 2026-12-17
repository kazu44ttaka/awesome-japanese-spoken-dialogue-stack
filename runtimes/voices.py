"""声のクローンに使う参照音声の場所（data/voices/README.md）。

ふだん（アプリ・例）は default：MaAI-SDS の既定の声と同じ、Irodori-TTS で作った合成音声。
環境変数 TTSKIT_REF_VOICE=bench で、測定用の声（Common Voice の録音・CC0）に替わる。benchmarks/tts/scripts はこちらを使う。
"""

from __future__ import annotations

import os
from pathlib import Path

VOICES = Path(__file__).resolve().parents[1] / "data" / "voices"


def name() -> str:
    return os.environ.get("TTSKIT_REF_VOICE", "default")


def wav(rate: int = 16000) -> Path:
    """16 kHz か 24 kHz の参照音声。"""
    return VOICES / (f"{name()}.wav" if rate == 16000 else f"{name()}_{rate // 1000}k.wav")


def text() -> str:
    return (VOICES / f"{name()}.txt").read_text(encoding="utf-8").strip()
