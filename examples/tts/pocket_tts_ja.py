"""Pocket TTS ja で文を 1 つ読み上げ、WAV に保存する（CPU だけで動く）。

    pip install pocket-tts soundfile
    python pocket_tts_ja.py "こんにちは。今日はいい天気ですね。"
    python pocket_tts_ja.py "こんにちは。" male_01    # 声は female_01〜05 / male_01〜05
"""

import sys
import time

import soundfile as sf
import torch
from pocket_tts import TTSModel

REPO = "takuma104/pocket-tts-ja-cc"  # CC BY 4.0（使うときは作者の表示が要る）

text = sys.argv[1]
voice = sys.argv[2] if len(sys.argv) > 2 else "female_03"
torch.set_num_threads(8)
model = TTSModel.load_model(config=f"hf://{REPO}/japanese.yaml")  # 6 層。japanese_24l.yaml は 24 層（遅い）
state = model.get_state_for_audio_prompt(f"hf://{REPO}/voices/{voice}.wav")

# できた音から順に届く。対話では、最初のかたまりが届いた時点で再生を始められる
start = time.perf_counter()
chunks = []
for chunk in model.generate_audio_stream(state, text):
    if not chunks:
        print(f"最初の音まで {(time.perf_counter() - start) * 1000:.0f} ms")
    chunks.append(chunk.reshape(-1))
sf.write("output.wav", torch.cat(chunks).float().numpy(), model.sample_rate)
print("output.wav に保存しました")
