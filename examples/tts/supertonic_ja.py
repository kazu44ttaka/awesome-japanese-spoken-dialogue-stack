"""Supertonic 3 で文を 1 つ読み上げ、WAV に保存する（ONNX・CPU。PyTorch は要らない）。

    pip install supertonic soundfile
    python supertonic_ja.py "こんにちは。今日はいい天気ですね。"
    python supertonic_ja.py "こんにちは。" M1    # 声は F1〜F5 / M1〜M5
"""

import sys

import soundfile as sf
from supertonic import TTS

text = sys.argv[1]
voice = sys.argv[2] if len(sys.argv) > 2 else "F1"
tts = TTS(model="supertonic-3", auto_download=True)  # モデルは OpenRAIL-M
style = tts.get_voice_style(voice)
wav, _ = tts.synthesize(text=text, voice_style=style, lang="ja", total_steps=8)  # total_steps を減らすと速いが粗い
sf.write("output.wav", wav.reshape(-1), tts.sample_rate)
print("output.wav に保存しました")
