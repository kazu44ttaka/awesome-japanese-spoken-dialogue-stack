"""VOICEVOX か AivisSpeech のエンジンで文を 1 つ読み上げ、WAV に保存する（HTTP API が同じなので 1 つの例で両方使える）。

先にアプリ（またはエンジン）を起動しておく。Python の標準ライブラリだけで動く。

    python voicevox_api.py "こんにちは。今日はいい天気ですね。"            # VOICEVOX（四国めたん）
    python voicevox_api.py "こんにちは。" --aivis                          # AivisSpeech（最初の声）
    python voicevox_api.py "こんにちは。" --speaker 3                      # 声の番号を選ぶ
    python voicevox_api.py --list                                          # 声の番号の一覧
"""

import argparse
import json
import urllib.parse
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("text", nargs="?", default="こんにちは。")
ap.add_argument("--aivis", action="store_true")
ap.add_argument("--speaker", type=int, default=None)
ap.add_argument("--list", action="store_true")
args = ap.parse_args()
base = "http://127.0.0.1:10101" if args.aivis else "http://127.0.0.1:50021"


def call(path: str, params: dict | None = None, body: bytes | None = None) -> bytes:
    url = f"{base}{path}" + (f"?{urllib.parse.urlencode(params)}" if params else "")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return r.read()


styles = [(st["id"], f"{sp['name']}（{st['name']}）") for sp in json.loads(call("/speakers")) for st in sp["styles"]]
if args.list:
    for i, name in styles:
        print(i, name)
    raise SystemExit

# 2 は VOICEVOX の四国めたん（ノーマル）。声の利用規約はキャラクター・モデルごとに違う
speaker = args.speaker if args.speaker is not None else styles[0][0] if args.aivis else 2
query = call("/audio_query", {"text": args.text, "speaker": speaker}, b"")  # 読みと抑揚。JSON を直せば調整できる
wav = call("/synthesis", {"speaker": speaker}, query)
with open("output.wav", "wb") as f:
    f.write(wav)
print(f"{dict(styles)[speaker]} で output.wav に保存しました")
