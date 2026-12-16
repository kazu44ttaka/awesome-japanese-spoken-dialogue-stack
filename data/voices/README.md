# 声のクローンに使う参照音声

## default（アプリと例の既定）

- `default.wav`（16 kHz）・`default_24k.wav`・`default_48k.wav`（元のファイル）と書き起こし `default.txt`。8.7 秒
- [MaAI-SDS](https://github.com/MaAI-Kyoto/MaAI-SDS) の Irodori の既定の声（`assets/voices/irodori_default_voice.wav`）と同じもの。Aratako/Irodori-TTS-600M-v3-VoiceDesign（MIT）で、参照音声なしに声の説明文から作った合成音声。実在の人の声ではない

## ref_ja（2026-12-17 までの測定に使った録音）

**録音の音量が振り切れていて、音が割れている。** 真似た声も濁るので、アプリでは使わない。公開している値と同じ条件で測るために残していて、`benchmarks/tts/scripts` はこちらを使う（環境変数 `TTSKIT_REF_VOICE=ref_ja`）。

- `ref_ja.wav`（16 kHz・モノラル・5.5 秒）と書き起こし `ref_ja.txt`
- `ref_ja_24k.wav`：同じ音声を 24 kHz にしたもの（16 kHz を受け付けない Qwen3-TTS の Base 用）

出典は Common Voice 8.0 日本語の 1 発話（このリポジトリの評価で使う `cv8-ja --subset 1000` の `00530`）。
Common Voice の音声は CC0（パブリックドメイン）。
