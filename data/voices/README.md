# 声のクローンに使う参照音声

## default（アプリと例の既定）

- `default.wav`（16 kHz）・`default_24k.wav`・`default_48k.wav`（元のファイル）と書き起こし `default.txt`。8.7 秒
- [MaAI-SDS](https://github.com/MaAI-Kyoto/MaAI-SDS) の Irodori の既定の声（`assets/voices/irodori_default_voice.wav`）と同じもの。Aratako/Irodori-TTS-600M-v3-VoiceDesign（MIT）で、参照音声なしに声の説明文から作った合成音声。実在の人の声ではない

## bench（測定用）

- `bench.wav`（16 kHz）・`bench_24k.wav`・`bench_48k.wav`（同じ音声のサンプリング周波数を変えたもの）と書き起こし `bench.txt`。8.1 秒。音量だけをそろえてある
- Common Voice 8.0 日本語の 1 発話（このリポジトリの評価で使う `cv8-ja --subset 1000` の `04125`）。Common Voice の音声は CC0（パブリックドメイン）
- 選びかた：Common Voice と FLEURS の約 1,650 発話を UTMOS で採点し、音割れと雑音が無く 4.5〜10 秒のものから、声の違う 6 人分を 4 モデル（Irodori v5 MF・Qwen3-TTS 0.6B・GPT-SoVITS・Higgs Audio）に真似させた。真似た声の UTMOS が平均 3.88 と高く、高音がきつくないこの声にした
- default の声は UTMOS が 2.31 と低く付き、真似たモデルの値もそろって低くなって比べにくいので、測定には使わない
- `benchmarks/tts/scripts` はこの声を使う（環境変数 `TTSKIT_REF_VOICE` で替えられる）

2026-12-17 より前の測定に使っていた `ref_ja` は、音が割れていたので消した（git の履歴に残っている）。
