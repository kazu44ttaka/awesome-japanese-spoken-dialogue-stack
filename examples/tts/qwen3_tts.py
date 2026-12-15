"""Qwen3-TTS で文を 1 つ読み上げ、WAV に保存する（GPU 推奨）。

    pip install qwen-tts soundfile
    python qwen3_tts.py "こんにちは。"                                              # 付属の声（Ono_Anna）
    python qwen3_tts.py "こんにちは。" --ref ref.wav --ref-text "ref.wav の書き起こし"  # 声を真似る
    python qwen3_tts.py "こんにちは。" --voice "落ち着いた低い声の男性"              # 声を文章で指定

公式の PyTorch は 1 文に 8〜9 秒かかる（RTX 5070 Ti Laptop）。対話に使うなら、同じモデルを audio.cpp などで動かす
（docs/runtimes.md。1 文 約 0.6 秒、ストリーミングなら最初の声まで 0.1 秒以下）。
他人の声を真似るときは、本人の同意を得る。
"""

import argparse

import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

ap = argparse.ArgumentParser()
ap.add_argument("text")
ap.add_argument("--ref", help="真似る声の WAV（24 kHz 以上・数秒）")
ap.add_argument("--ref-text", help="--ref で話している文")
ap.add_argument("--voice", help="声の説明")
args = ap.parse_args()
if args.ref and not args.ref_text:
    ap.error("--ref には --ref-text も要る")

# 使い方ごとにモデルが違う（どれも Apache-2.0）
repo = "Qwen/Qwen3-TTS-12Hz-" + ("0.6B-Base" if args.ref else "1.7B-VoiceDesign" if args.voice else "0.6B-CustomVoice")
gpu = torch.cuda.is_available()
model = Qwen3TTSModel.from_pretrained(repo, device_map="cuda:0" if gpu else "cpu", dtype=torch.bfloat16 if gpu else torch.float32)

common = {"text": args.text, "language": "Japanese", "max_new_tokens": 1024}  # 上限は、止まらなくなったときの保険
if args.ref:
    wavs, rate = model.generate_voice_clone(ref_audio=args.ref, ref_text=args.ref_text, **common)
elif args.voice:
    wavs, rate = model.generate_voice_design(instruct=args.voice, **common)
else:
    wavs, rate = model.generate_custom_voice(speaker="Ono_Anna", **common)
sf.write("output.wav", wavs[0], rate)
print("output.wav に保存しました")
