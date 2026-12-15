# TTS の最小の推論例

文を 1 つ渡すと `output.wav` に保存するだけの、モデルごとのスクリプトです。それぞれ単独で動きます（コピーして使ってください）。声やモデルを聞き比べるなら [apps/tts_demo.py](../../apps/tts_demo.py) を使います。

| ファイル | モデル | 必要なもの | メモ |
|---|---|---|---|
| [pocket_tts_ja.py](pocket_tts_ja.py) | Pocket TTS ja | `pocket-tts` `soundfile` | CPU だけで動く。ストリーミングの例。CC BY 4.0（作者の表示が要る） |
| [supertonic_ja.py](supertonic_ja.py) | Supertonic 3 | `supertonic` `soundfile` | CPU（ONNX）。PyTorch 不要 |
| [voicevox_api.py](voicevox_api.py) | VOICEVOX / AivisSpeech | なし（アプリを起動しておく） | HTTP API。声の規約はキャラクター・モデルごと |
| [qwen3_tts.py](qwen3_tts.py) | Qwen3-TTS | `qwen-tts` `soundfile` | GPU 推奨。付属の声・声の真似・文章での声の指定。公式の PyTorch は遅い |

必要なパッケージの版がぶつかることがあるので、モデルごとに別の仮想環境に入れるのが安全です。モデルは初回に自動でダウンロードします（VOICEVOX / AivisSpeech を除く）。

速さと読みの正確さの比較は [benchmarks/tts/](../../benchmarks/tts/)、もっと速い実行系は [docs/runtimes.md](../../docs/runtimes.md) を見てください。
