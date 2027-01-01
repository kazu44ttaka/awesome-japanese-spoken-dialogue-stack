# 同じモデルを実行系ごとに比べる

同じモデルでも、動かす実行系（推論のライブラリ）で速さ・精度・メモリが変わる。日本語の ASR と TTS を、元の実装と
[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)・[faster-whisper](https://github.com/SYSTRAN/faster-whisper)・[CrispASR](https://github.com/CrispStrobe/CrispASR)・[audio.cpp](https://github.com/0xShug0/audio.cpp)・[speech.cpp](https://github.com/nyosegawa/speech.cpp) で、同じ PC・同じ入力で測った。

**[ASR](#asr)** ・ **[TTS](#tts)** ・ **[ストリーミング](#ストリーミング)** ・ **[LLM](#llm)** ・ [測り方](#測り方)

## どれを選ぶか

- **GPU で LLM 型のモデル（Qwen3-ASR・Qwen3-TTS など）**：ggml の実行系。元の実装の数倍〜十数倍速い
- **CPU だけ**：まず sherpa-onnx（int8）
- **GPU メモリを減らしたい**：speech.cpp。Haas-ja なら 0.8 GB（元の実装は 3.7 GB）
- **話している途中から文字を出したい**：速いモデルの疑似ストリーミング。真のストリーミングより早く文字が出る
- **TTS の最初の声を早く出したい**：Qwen3-TTS などを audio.cpp か speech.cpp でストリーミング。速いものは 100 ms 以下
- **LLM**：どの実行系でもほぼ同じ。公式の llama.cpp は、たまに最初の文字まで数秒かかる

気をつけること

- **CrispASR の ReazonSpeech NeMo v2・Parakeet TDT-CTC は精度が落ちる。** 発話の前後の小さな別の声まで書き起こすことがある。Haas-ja は 0.8.60 から直り、元の実装と同じ精度になった
- **自然さの推定値（UTMOS）は、同じモデルなら実行系でほとんど変わらない**
- GPU の速さは [クロックを固定して](README.md#gpu-のクロックの固定) 測った。固定しない普段の使い方では、これより速いことがある
- 1 回の測定なので、数 % の差は気にしない。ほかの注意は [比べるときの注意](README.md#比べるときの注意)

## ASR

最初の表は、精度が落ちない中で最も速い実行系。その下にモデルごとの表がある。「—」は測っていないか、動かなかったもの。

<!-- asr-tables:start -->
| モデル | GPU で最速 | CPU で最速 |
|---|---|---|
| Haas-ja v1.0 | haas-asr（44 ms） | speech.cpp（310 ms） |
| Haas-ja v1.5 | haas-asr（46 ms） | onnxruntime（115 ms） |
| Haas-ja v1.0 対話版（DeNA） | haas-asr（44 ms） | speech.cpp（309 ms） |
| ReazonSpeech NeMo v2 | speech.cpp（111 ms） | speech.cpp（496 ms） |
| ReazonSpeech k2-v2 | sherpa-onnx（64 ms） | sherpa-onnx（80 ms） |
| Parakeet TDT-CTC 0.6B ja | speech.cpp（47 ms） | sherpa-onnx（164 ms） |
| parakeet-ctc-0.6b-ja-far-field（SONATSUKI） | — | sherpa-onnx（169 ms） |
| Parakeet TDT-CTC 0.6B ja 対話版（DeNA） | speech.cpp（46 ms） | speech.cpp（302 ms） |
| Parakeet CTC 1.1B ja | NeMo（74 ms） | NeMo（519 ms） |
| Qwen3-ASR 0.6B | speech.cpp（120 ms） | speech.cpp（810 ms） |
| Qwen3-ASR 1.7B | speech.cpp（195 ms） | speech.cpp（1.8 秒） |
| Qwen3-ASR 1.7B ja-anime | CrispASR（269 ms） | CrispASR（2.2 秒） |
| Fun-ASR-Nano-2512 | CrispASR（137 ms） | CrispASR（701 ms） |
| Fun-ASR-MLT-Nano-2512 | funasr（662 ms） | funasr（1.7 秒） |
| SenseVoiceSmall | sherpa-onnx（36 ms） | sherpa-onnx（85 ms） |
| Cohere Transcribe | audio.cpp（123 ms） | sherpa-onnx（674 ms） |
| Cohere Transcribe 2 | CrispASR（186 ms） | CrispASR（734 ms） |
| Cohere Transcribe 2 Nano | CrispASR（113 ms） | CrispASR（210 ms） |
| hKomi Transcribe Nano ja | transformers（224 ms） | transformers（402 ms） |
| Cohere ASR ja v0.1 | CrispASR（177 ms） | CrispASR（1.3 秒） |
| Granite Speech 5.0 470M TurboCTC | transformers（16 ms） | transformers（234 ms） |
| Granite 4.0 1B Speech | transformers（1.2 秒） | transformers（5.1 秒） |
| Granite 4.1 2B Speech | CrispASR（494 ms） | CrispASR（2.5 秒） |
| Voxtral Mini 4B Realtime | CrispASR（1.4 秒） | — |
| Nemotron 3.5 ASR streaming 0.6B | NeMo（460 ms） | NeMo（1.5 秒） |
| Nemotron 3.5 ASR streaming 0.6B ja 対話版（DeNA） | speech.cpp（181 ms） | speech.cpp（619 ms） |
| Nemotron 3.5 ASR streaming ja v0.1（Parakeet） | sherpa-onnx（1.4 秒） | sherpa-onnx（772 ms） |
| Kanaria v1.0（Parakeet） | sherpa-onnx（54 ms） | sherpa-onnx（72 ms） |
| KLab-ASR v1.0 | NeMo（41 ms） | speech.cpp（262 ms） |
| parakeet-ja-fazon | NeMo（51 ms） | NeMo（325 ms） |
| Whisper large-v3-turbo | CrispASR（223 ms） | transformers（5.6 秒） |
| Kotoba-Whisper v2.0 | transformers（239 ms） | transformers（4.5 秒） |
| Kotoba-Whisper v2.2 | faster-whisper（217 ms） | faster-whisper（3.3 秒） |
| LFM2.5-Audio-1.5B-JP | audio.cpp（155 ms） | audio.cpp（1.3 秒） |
| TinyASR ja | — | tinyasr（131 ms） |
| chibi-asr-v2（Simulacra） | speech.cpp（59 ms） | PyTorch（158 ms） |
| chibi-asr（Simulacra） | chibi-asr（268 ms） | chibi-asr（396 ms） |
| Moonshine tiny-ja | transformers（238 ms） | transformers（175 ms） |
| Moonshine base-ja | transformers（323 ms） | transformers（303 ms） |
| Moonshine Streaming small-ja | transformers（167 ms） | transformers（253 ms） |
| Moonshine Streaming tiny-ja | transformers（118 ms） | transformers（102 ms） |
| anime-whisper | faster-whisper（212 ms） | faster-whisper（3.2 秒） |

### Haas-ja v1.0

**精度が落ちない中で最も速いのは、GPU は haas-asr（44 ms）、CPU は speech.cpp（310 ms）。** 元の実装・speech.cpp・audio.cpp の GPU は同じ速さ。メモリは speech.cpp が最も少ない。非公式の三値圧縮版は、ファイルが小さいだけで精度が落ち、速くもならない。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| haas-asr（PyTorch・NeMo） | 44 | — | 0.015 | 15.2 | 3.7 | 3.4 |  |
| speech.cpp（Vulkan） | 46 | 310 | 0.015 | 0.5 | 0.8 | 0.2 |  |
| audio.cpp v0.9.9 | 58 | 534 | 0.015 | 2.7 | 2.0 | 2.2 |  |
| CrispASR v0.8.61 | 128 | 494 | 0.016 | 1.0 | 1.2 | 0.8 |  |
| 三値圧縮版（PyTorch） | 68 | 274 | 0.046 | 3.3 | 1.5 | 2.7 | 非公式。ファイルは 167 MB だが、読み込むと元の大きさに展開される |

### Haas-ja v1.5

**精度が落ちない中で最も速いのは、GPU は haas-asr（46 ms）、CPU は onnxruntime（115 ms）。** GPU の速さは v1.0 と同じで、会話の精度がはっきり上がった。CPU では、公式の ONNX 版（int8）が PyTorch の約 3 倍速く、精度も同じ。非公式の 4bit 圧縮版は、精度がほぼ同じで GPU メモリが半分以下。三値圧縮版は、会話で何も出さないことが多い。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| haas-asr（PyTorch・NeMo） | 46 | 327 | 0.048 | 16.1 | 3.9 | 3.5 |  |
| speech.cpp v0.20.0（Vulkan） | 47 | 296 | 0.048 | 2.6 | 1.5 | 0.3 |  |
| onnxruntime（公式の ONNX・int8・CPU 8 スレッド） | — | 115 | 0.051 | 0.3 | 0.0 | 1.4 |  |
| 4bit 圧縮版（PyTorch） | 71 | 276 | 0.047 | 3.8 | 1.5 | 2.6 | 非公式。ファイルは 339 MB |
| 三値圧縮版（PyTorch） | 70 | 274 | 0.055 | 3.8 | 1.5 | 2.7 | 非公式。ファイルは 176 MB |

### Haas-ja v1.0 対話版（DeNA）

**精度が落ちない中で最も速いのは、GPU は haas-asr（44 ms）、CPU は speech.cpp（309 ms）。** 速さは元の版と同じ。会話では短い相づちを落とすことが増え、元の版より少し悪い。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| haas-asr（PyTorch・NeMo） | 44 | — | 0.020 | 25.1 | 4.9 | 3.5 |  |
| speech.cpp v0.14.0（Vulkan） | 46 | 309 | 0.019 | 0.5 | 0.8 | 0.2 |  |

### ReazonSpeech NeMo v2

**精度が落ちない中で最も速いのは、GPU・CPU とも speech.cpp（111 ms・496 ms）。** speech.cpp にすると、精度は同じまま NeMo の約 3 倍速い。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| NeMo | 308 | 578 | 0.021 | 15.8 | 4.9 | 3.3 |  |
| speech.cpp（Vulkan） | 111 | 496 | 0.021 | 0.5 | 0.8 | 0.2 |  |
| CrispASR v0.8.61 | 133 | 816 | 0.055 | 1.0 | 1.0 | 0.9 | 前後の小さな別の声まで書き起こすことがある |

### ReazonSpeech k2-v2

**精度が落ちない中で最も速いのは、GPU・CPU とも sherpa-onnx（64 ms・80 ms）。**

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| sherpa-onnx（CPU は int8・GPU は fp32） | 64 | 80 | 0.018 | 2.7 | 1.2 | 1.1 |  |
| sherpa-onnx（同・先頭に 0.5 秒の無音） | — | 84 | 0.015 | 1.0 | 0.0 | 1.0 | MaAI-SDS の設定 |

### Parakeet TDT-CTC 0.6B ja

**精度が落ちない中で最も速いのは、GPU は speech.cpp（47 ms）、CPU は sherpa-onnx（164 ms）。** 話している途中の文字が早く出る（疑似ストリーミング）。DeNA の対話版はさらに早い。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| NeMo | 50 | 331 | 0.033 | 19.1 | 5.1 | 3.4 |  |
| sherpa-onnx（int8） | — | 164 | 0.034 | 2.4 | 0.7 | 1.4 |  |
| speech.cpp（Vulkan） | 47 | 312 | 0.034 | 0.5 | 0.7 | 0.2 |  |
| CrispASR v0.8.61 | 77 | 657 | 0.070 | 1.0 | 1.0 | 0.9 | 前後の小さな別の声まで書き起こすことがある |

### parakeet-ctc-0.6b-ja-far-field（SONATSUKI）

**CPU は sherpa-onnx（169 ms）。**

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| sherpa-onnx v2.0.4（int8） | — | 169 | 0.036 | 3.6 | 0.7 | 1.4 | CTC だけの配布 |

### Parakeet TDT-CTC 0.6B ja 対話版（DeNA）

**精度が落ちない中で最も速いのは、GPU・CPU とも speech.cpp（46 ms・302 ms）。** 速さは元の版と同じ。会話では短い相づちを落とすことが増え、元の版より少し悪い。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| NeMo | 49 | 324 | 0.026 | 30.8 | 5.1 | 3.4 |  |
| speech.cpp v0.14.0（Vulkan） | 46 | 302 | 0.026 | 0.5 | 0.8 | 0.2 |  |

### Parakeet CTC 1.1B ja

**精度が落ちない中で最も速いのは、GPU・CPU とも NeMo（74 ms・519 ms）。** CrispASR 向けに配布されている GGUF は別の版からの変換とみられ、精度が大きく悪い。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| NeMo | 74 | 519 | 0.054 | 26.5 | 8.3 | 4.9 |  |
| CrispASR v0.8.61 | 69 | 695 | 0.182 | 1.0 | 1.7 | 1.3 | ギャルゲーの音声の版から変換された GGUF とみられる |

### Qwen3-ASR 0.6B

**精度が落ちない中で最も速いのは、GPU・CPU とも speech.cpp（120 ms・810 ms）。** LLM 型なので、ggml の実行系で大きく速くなる。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| qwen-asr（PyTorch） | 725 | 1588 | 0.098 | 12.8 | 2.0 | 2.5 |  |
| sherpa-onnx（int8） | — | 835 | 0.116 | 3.7 | 3.3 | 2.4 |  |
| speech.cpp（Vulkan） | 120 | 810 | 0.100 | 1.0 | 1.4 | 0.3 |  |
| audio.cpp v0.9.9 | 237 | 1190 | 0.102 | 1.2 | 2.3 | 0.9 |  |
| CrispASR v0.8.61 | 214 | 1079 | 0.098 | 1.0 | 2.5 | 1.0 |  |

### Qwen3-ASR 1.7B

**精度が落ちない中で最も速いのは、GPU・CPU とも speech.cpp（195 ms・1.8 秒）。** LLM 型なので、ggml の実行系で大きく速くなる。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| qwen-asr（PyTorch） | 763 | 3566 | 0.086 | 14.0 | 4.6 | 4.1 |  |
| speech.cpp（Vulkan） | 195 | 1774 | 0.083 | 1.5 | 2.6 | 0.2 |  |
| audio.cpp v0.9.9 | 321 | 2384 | 0.081 | 2.7 | 3.5 | 1.9 |  |
| CrispASR v0.8.61 | 266 | 2191 | 0.085 | 2.5 | 4.2 | 2.5 |  |

### Qwen3-ASR 1.7B ja-anime

**GPU・CPU とも CrispASR（269 ms・2.2 秒）。**

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| CrispASR v0.8.61 | 269 | 2198 | 0.093 | 2.5 | 4.2 | 2.5 |  |

### Fun-ASR-Nano-2512

**精度が落ちない中で最も速いのは、GPU・CPU とも CrispASR（137 ms・701 ms）。** audio.cpp と sherpa-onnx は、元の実装より精度が落ちる。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| funasr（PyTorch） | 643 | 1460 | 0.056 | 38.9 | 3.4 | 4.3 |  |
| sherpa-onnx | 859 | 775 | 0.070 | 7.1 | 6.4 | 1.6 |  |
| audio.cpp v0.9.9 | 304 | 1263 | 0.074 | 3.7 | 2.1 | 2.1 |  |
| CrispASR v0.8.61 | 137 | 701 | 0.056 | 1.0 | 1.7 | 1.0 |  |

### Fun-ASR-MLT-Nano-2512

**精度が落ちない中で最も速いのは、GPU・CPU とも funasr（662 ms・1.7 秒）。** CrispASR は GPU で 4 倍速いが、100 発話中 5 発話で文の途中が「。。」に化ける（CPU では起きない）。会話の精度も落ちる。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| funasr（PyTorch） | 662 | 1748 | 0.026 | 39.0 | 3.5 | 4.3 |  |
| CrispASR v0.8.61 | 156 | 1191 | 0.069 | 2.5 | 1.9 | 1.4 | GPU では文の途中が「。。」に化けることがある（100 発話中 5） |

### SenseVoiceSmall

**精度が落ちない中で最も速いのは、GPU・CPU とも sherpa-onnx（36 ms・85 ms）。**

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| sherpa-onnx | 36 | 85 | 0.084 | 1.7 | 2.2 | 1.3 |  |
| audio.cpp v0.9.9 | 96 | 193 | 0.094 | 0.7 | 0.5 | 0.7 |  |
| CrispASR v0.8.61 | 59 | 244 | 0.085 | 0.5 | 0.5 | 0.6 |  |

### Cohere Transcribe

**精度が落ちない中で最も速いのは、GPU は audio.cpp（123 ms）、CPU は sherpa-onnx（674 ms）。**

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| sherpa-onnx（int8） | — | 674 | 0.018 | 6.7 | 2.7 | 3.0 |  |
| audio.cpp v0.9.9 | 123 | 1471 | 0.018 | 2.7 | 3.6 | 3.1 |  |
| CrispASR v0.8.61 | 169 | 783 | 0.018 | 1.0 | 1.8 | 1.2 | Q4_K |

### Cohere Transcribe 2

**精度が落ちない中で最も速いのは、GPU・CPU とも CrispASR（186 ms・734 ms）。** CrispASR は約 2 倍速い。精度は PyTorch と同じで、0.8.60 からは同じ句を繰り返す暴走も減った。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| transformers（PyTorch） | 410 | 1194 | 0.014 | 11.1 | 4.6 | 4.7 |  |
| CrispASR v0.8.61 | 186 | 734 | 0.015 | 1.5 | 2.7 | 1.8 |  |

### Cohere Transcribe 2 Nano

**精度が落ちない中で最も速いのは、GPU・CPU とも CrispASR（113 ms・210 ms）。** CrispASR は約 2 倍速く、CPU でも使える速さ。精度は PyTorch と同じで、0.8.60 からは同じ句を繰り返す暴走も減った。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| transformers（PyTorch） | 228 | 401 | 0.020 | 9.3 | 1.2 | 2.1 |  |
| CrispASR v0.8.61 | 113 | 210 | 0.017 | 0.5 | 1.0 | 0.8 |  |

### hKomi Transcribe Nano ja

**GPU・CPU とも transformers（224 ms・402 ms）。** Cohere Transcribe 2 Nano を日本語で追加学習したもの。速さは元のモデルの PyTorch 版と同じ。1 発話の暴走を除くと会話は 0.101 → 0.092 と良く、放送の話し言葉は 0.055 → 0.076 と悪い。GGUF は transcribe.cpp 用だけで、ここで測った実行系では動かない。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| transformers（PyTorch） | 224 | 402 | 0.038 | 7.7 | 1.2 | 2.0 |  |

### Cohere ASR ja v0.1

**GPU・CPU とも CrispASR（177 ms・1.3 秒）。**

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| CrispASR v0.8.61 | 177 | 1295 | 0.051 | 1.6 | 2.8 | 2.6 |  |

### Granite Speech 5.0 470M TurboCTC

**GPU・CPU とも transformers（16 ms・234 ms）。**

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| transformers | 16 | 234 | 0.036 | 6.7 | 1.1 | 1.8 |  |

### Granite 4.0 1B Speech

**精度が落ちない中で最も速いのは、GPU・CPU とも transformers（1.2 秒・5.1 秒）。**

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| transformers | 1198 | 5106 | 0.038 | 9.6 | 4.6 | 4.8 |  |
| CrispASR v0.8.61 | 489 | 2446 | 0.053 | 2.5 | 3.3 | 2.6 | Q4_K |

### Granite 4.1 2B Speech

**精度が落ちない中で最も速いのは、GPU・CPU とも CrispASR（494 ms・2.5 秒）。** Plus 版は 2B と同じくらい。NAR 版は日本語に対応していない。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| CrispASR v0.8.61 | 508 | 2539 | 0.171 | 2.5 | 3.3 | 2.7 | Q4_K。同じ句をくり返すことがある |
| CrispASR v0.8.61 | 494 | 2531 | 0.066 | 2.5 | 3.3 | 2.3 | Plus 版 |
| CrispASR v0.8.61 | 345 | 2239 | 0.973 | 2.5 | 3.5 | 2.7 | NAR 版。日本語に非対応（ローマ字の断片を出す） |

### Voxtral Mini 4B Realtime

**精度が落ちない中で最も速いのは、GPU は CrispASR（1.4 秒）。** PyTorch は遅すぎて対話に使えないが、ggml の実行系なら 1.3〜1.4 秒ほど。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| transformers | 5494 | — | 0.134 | 12.2 | 9.0 | 8.7 |  |
| audio.cpp v0.9.9 | 1305 | — | 0.119 | 3.2 | 5.3 | 4.2 |  |
| CrispASR v0.8.61 | 1358 | — | 0.122 | 3.0 | 5.6 | 4.2 |  |

### Nemotron 3.5 ASR streaming 0.6B

**精度が落ちない中で最も速いのは、GPU・CPU とも NeMo（460 ms・1.5 秒）。** audio.cpp が飛び抜けて速いが、精度は NeMo より落ちる。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| NeMo | 460 | 1472 | 0.101 | 49.8 | 2.7 | 5.9 |  |
| sherpa-onnx（int8・560 ms） | — | 672 | 0.119 | 2.0 | 0.3 | 1.4 |  |
| sherpa-onnx（int8・80 ms） | — | 3442 | 0.131 | 1.7 | 0.0 | 1.3 |  |
| audio.cpp v0.9.9 | 65 | 449 | 0.133 | 1.7 | 1.3 | 1.1 |  |
| CrispASR v0.8.61 | 310 | 1216 | 0.125 | 1.0 | 1.8 | 1.3 | F16 |

### Nemotron 3.5 ASR streaming 0.6B ja 対話版（DeNA）

**精度が落ちない中で最も速いのは、GPU・CPU とも speech.cpp（181 ms・619 ms）。** 短い相づちをほとんど落とさなくなり、会話が元の版より大きくよい。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| NeMo | 471 | 1499 | 0.093 | 31.7 | 2.7 | 5.9 |  |
| speech.cpp v0.14.0（Vulkan） | 181 | 619 | 0.093 | 0.5 | 0.7 | 0.2 |  |

### Nemotron 3.5 ASR streaming ja v0.1（Parakeet）

**GPU・CPU とも sherpa-onnx（1.4 秒・772 ms）。** 会話の精度は、真のストリーミングのモデルで Haas-ja v1.5 と並んで上位。配布が CPU 向けの q8 だけなので、GPU ではかえって遅い。配布の ONNX は [このスクリプト](asr/scripts/make_parakeet_nemotron_ja_sherpa.py) で sherpa-onnx 用に写す。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| sherpa-onnx（q8・320 ms） | 1423 | 772 | 0.076 | 3.5 | 0.4 | 2.2 | 配布の ONNX を sherpa-onnx 用に写した |

### Kanaria v1.0（Parakeet）

**精度が落ちない中で最も速いのは、GPU・CPU とも sherpa-onnx（54 ms・72 ms）。** CPU でも GPU とあまり変わらない速さ。GPU メモリを減らすなら speech.cpp（0.4 GB）だが、CPU では sherpa-onnx の 3 分の 1 の速さ。公式と sherpa-onnx では、q8 のとき 100 発話中 13 で文字が変わる（ONNX Runtime の版による計算の差。fp32 なら同じ）。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| 公式の onnxruntime（CPU は q8・GPU は fp32） | 90 | 110 | 0.051 | 1.9 | 2.3 | 1.5 |  |
| sherpa-onnx（CPU は q8・GPU は fp32） | 54 | 72 | 0.051 | 1.9 | 2.3 | 1.4 | ONNX Runtime 1.28 |
| speech.cpp v0.18.1（Vulkan） | 64 | 222 | 0.054 | 0.5 | 0.4 | 0.3 |  |

### KLab-ASR v1.0

**精度が落ちない中で最も速いのは、GPU は NeMo（41 ms）、CPU は speech.cpp（262 ms）。** Haas-ja と同じくらい速く、会話ではずっと正確。speech.cpp は精度が NeMo と同じで、GPU メモリは 5.1 → 0.8 GB。非商用。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| NeMo | 41 | 289 | 0.022 | 14.8 | 4.9 | 3.4 |  |
| speech.cpp v0.18.1（Vulkan） | 43 | 262 | 0.022 | 0.5 | 0.7 | 0.2 |  |

### parakeet-ja-fazon

**GPU・CPU とも NeMo（51 ms・325 ms）。** 短い発話に聞こえない文を足すことがあり、どの評価データでも元のモデルより悪い。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| NeMo | 51 | 325 | 0.138 | 20.2 | 5.1 | 3.5 | Parakeet TDT-CTC 0.6B ja を配信の雑談で追加学習 |

### Whisper large-v3-turbo

**精度が落ちない中で最も速いのは、GPU は CrispASR（223 ms）、CPU は transformers（5.6 秒）。** faster-whisper は CPU で約 1.7 倍速い（3.3 秒）が、CER が少し悪い。GPU では CrispASR と同じくらい。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| transformers | 364 | 5644 | 0.036 | 6.1 | 2.2 | 2.3 |  |
| faster-whisper（CTranslate2） | 232 | 3278 | 0.055 | 1.8 | 2.3 | 1.0 |  |
| CrispASR v0.8.61 | 223 | 6881 | 0.045 | 1.5 | 2.0 | 0.6 | whisper.cpp の ggml |

### Kotoba-Whisper v2.0

**GPU・CPU とも transformers（239 ms・4.5 秒）。**

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| transformers | 239 | 4471 | 0.051 | 6.1 | 2.0 | 3.3 |  |

### Kotoba-Whisper v2.2

**GPU・CPU とも faster-whisper（217 ms・3.3 秒）。**

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| faster-whisper（int8・beam 5・先頭に 0.5 秒の無音） | 217 | 3278 | 0.053 | 3.0 | 1.3 | 2.5 | MaAI-SDS の設定 |

### LFM2.5-Audio-1.5B-JP

**精度が落ちない中で最も速いのは、GPU・CPU とも audio.cpp（155 ms・1.3 秒）。** CrispASR は同じ句をくり返すので、使うなら audio.cpp。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| CrispASR v0.8.61 | 227 | — | 0.506 | 1.5 | 2.3 | 1.4 | Q5_K。同じ句をくり返すことがある |
| audio.cpp v0.9.9 | 155 | 1303 | 0.076 | 1.2 | 1.7 | 0.6 | Q8_0。CrispASR のような繰り返しは出ない |

### TinyASR ja

**CPU は tinyasr（131 ms）。** CPU だけで動く小さなモデル。真のストリーミングでも、音素を話し終えてから 約 90 ms で文字が出る。会話の精度は大きいモデルに届かない。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| tinyasr（公式・int4・CPU 8 スレッド） | — | 131 | 0.040 | 0.1 | 0.0 | 0.6 | ビーム幅 4（公式の既定） |

### chibi-asr-v2（Simulacra）

**精度が落ちない中で最も速いのは、GPU は speech.cpp（59 ms）、CPU は PyTorch（158 ms）。** 前の chibi-asr より会話がずっと正確（CER 0.207 → 0.097）。公式の PyTorch 版は、GPU より CPU のほうが速い。speech.cpp は逆で、精度は同じ。声の無い音には「あっ」などと書くことがあるので、VAD と組み合わせて使う（公式の README）。ブラウザ用の chibi-runtime 0.7.0 以降でも動くが、測っていない。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| PyTorch（公式） | 385 | 158 | 0.064 | 2.2 | 0.6 | 1.6 | ビーム幅 8（公式の既定） |
| speech.cpp v0.21.0（Vulkan） | 59 | 288 | 0.065 | 0.5 | 0.2 | 0.3 | 同・Q8_0 |

### chibi-asr（Simulacra）

**精度が落ちない中で最も速いのは、GPU・CPU とも chibi-asr（268 ms・396 ms）。** 公式の標準の使い方では、時間の 9 割近くが仕上げのビームサーチ（GPU で 260 ms のうち 229 ms）。公式の PyTorch 版は 1 文字ごとにそれまでの文字を計算し直すので、作り次第で縮む余地がある。公式の chibi-runtime（ブラウザ用の WebAssembly・1 スレッド）は計算し直しを省いていて、精度は PyTorch と同じ。公式の値は Apple M5 の Chrome で実時間の 29.7 倍、この PC では同じ数え方で 15.8 倍（JSUT）。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| chibi-asr（PyTorch） | 268 | 396 | 0.052 | 2.5 | 0.4 | 1.6 | ビームサーチ込み（公式の標準） |
| chibi-runtime（公式・int8・CPU 1 スレッド） | — | 433 | 0.053 | 0.2 | 0.0 | 0.7 | ブラウザ用の WebAssembly を Node.js で動かした |

### Moonshine tiny-ja

**精度が落ちない中で最も速いのは、GPU・CPU とも transformers（238 ms・175 ms）。** CrispASR は GPU で約 3 倍速いが、放送の話し言葉の精度が落ちる。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| transformers | 238 | 175 | 0.056 | 6.6 | 0.3 | 1.6 |  |
| CrispASR v0.8.61 | 64 | 89 | 0.065 | 0.5 | 0.2 | 0.6 | F16・言語は auto で渡す |

### Moonshine base-ja

**精度が落ちない中で最も速いのは、GPU・CPU とも transformers（323 ms・303 ms）。** CrispASR は GPU で 2 倍以上速いが、放送の話し言葉の精度が落ちる。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| transformers | 323 | 303 | 0.065 | 6.6 | 0.3 | 1.6 |  |
| CrispASR v0.8.61 | 116 | 161 | 0.051 | 0.5 | 0.3 | 0.7 | F16・言語は auto で渡す |

### Moonshine Streaming small-ja

**精度が落ちない中で最も速いのは、GPU・CPU とも transformers（167 ms・253 ms）。** 公式の moonshine-voice は、途中の文字を約 0.56 秒ごとにしか出さない。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| transformers | 167 | 253 | 0.083 | 6.6 | 0.7 | 1.7 |  |
| moonshine-voice（公式・量子化 ONNX・CPU） | — | 208 | 0.108 | 0.6 | 0.0 | 0.5 | 中の VAD で区切る |

### Moonshine Streaming tiny-ja

**精度が落ちない中で最も速いのは、GPU・CPU とも transformers（118 ms・102 ms）。**

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| transformers | 118 | 102 | 0.151 | 5.6 | 0.3 | 1.7 |  |
| moonshine-voice（公式・量子化 ONNX・CPU） | — | 107 | 0.129 | 0.4 | 0.0 | 0.3 | 中の VAD で区切る |

### anime-whisper

**精度が落ちない中で最も速いのは、GPU・CPU とも faster-whisper（212 ms・3.2 秒）。** CrispASR 向けの変換版は精度が大きく落ちる。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| transformers | 258 | 4570 | 0.074 | 8.3 | 2.0 | 3.3 |  |
| faster-whisper（有志の CTranslate2 変換） | 212 | 3152 | 0.083 | 2.5 | 2.2 | 1.1 |  |
| CrispASR v0.8.61 | 147 | 3456 | 0.154 | 1.0 | 1.2 | 0.6 | 有志の whisper.cpp 変換 |

<!-- asr-tables:end -->

## TTS

見方は ASR と同じ。クローンするモデルは、同じ参照音声を使った（[比べるときの注意](README.md#比べるときの注意)）。最初の声の ＊ は、ストリーミングを測っていない構成で、1 文を作り終えたときに届く時間（1 文の時間の中央値）。

<!-- tts-tables:start -->
| モデル | GPU で最速 | CPU で最速 |
|---|---|---|
| VOICEVOX（四国めたん） | voicevox_core 0.17.0（51 ms） | — |
| Supertonic 3 | audio.cpp（79 ms） | audio.cpp（588 ms） |
| Irodori-TTS v4 Small | audio.cpp（463 ms） | audio.cpp（13.5 秒） |
| Irodori-TTS v4.1 Small | Irodori-TTS（1.3 秒） | — |
| Irodori-TTS v5 Small | speech.cpp（833 ms） | — |
| Irodori-TTS v5 Small MF（クローン） | speech.cpp（224 ms） | irodori-cpu + Fast Decoder（121 ms） |
| Irodori-TTS v5 Small PDD（DeNA・クローン） | speech.cpp 2-step + w384（93 ms） | irodori-cpu 2-step + Fast Decoder（82 ms） |
| Irodori-TTS v4.1 Small MF | audio.cpp（222 ms） | audio.cpp（4.6 秒） |
| Irodori-TTS v4.1 Anime | audio.cpp（462 ms） | — |
| Irodori-TTS Large | speech.cpp（1.7 秒） | — |
| Irodori-TTS 500M v3 | audio.cpp（409 ms） | — |
| Irodori-TTS 600M v3 VoiceDesign | audio.cpp（423 ms） | — |
| Qwen3-TTS 0.6B Base（クローン） | audio.cpp（625 ms） | CrispASR（2.5 秒） |
| Qwen3-TTS 0.6B CustomVoice（Ono_Anna） | speech.cpp（672 ms） | CrispASR（3.5 秒） |
| Qwen3-TTS 1.7B Base（クローン） | audio.cpp（656 ms） | — |
| Qwen3-TTS 1.7B CustomVoice（Ono_Anna） | speech.cpp（707 ms） | — |
| OmniVoice | audio.cpp（435 ms） | — |
| CosyVoice3 0.5B（クローン・カタカナで入力） | CrispASR（555 ms） | — |
| MOSS-TTS-Nano（クローン） | audio.cpp（204 ms） | audio.cpp（519 ms） |
| MOSS-TTS-Local v1.5（クローン） | CrispASR（1.5 秒） | — |
| VoxCPM2（クローン） | CrispASR（1.7 秒） | — |
| MioTTS | audio.cpp（974 ms） | — |
| Confucius4-TTS（クローン） | audio.cpp（2.6 秒） | — |
| Fish Audio S2 Pro（クローン） | audio.cpp（1.7 秒） | — |
| Higgs Audio TTS 3 4B（クローン） | audio.cpp（917 ms） | — |
| OuteTTS 1.0 1B（クローン） | audio.cpp（24.6 秒） | — |
| Style-Bert-VITS2 JP-Extra | Style-Bert-VITS2（112 ms） | Style-Bert-VITS2（710 ms） |
| GPT-SoVITS v2ProPlus（クローン） | GPT-SoVITS（983 ms） | GPT-SoVITS（2.7 秒） |
| Qwen3-TTS 1.7B VoiceDesign（声を文章で指定） | CrispASR（945 ms） | — |
| Kitten TTS 2 | audio.cpp（1.0 秒） | kittenml（9.7 秒） |
| Kitten TTS 2 Mini（付属の声 Yuki） | kittenml（71 ms） | kittenml（436 ms） |
| Pokka 1.0（付属の声 ja-f） | pokka-tts（297 ms） | pokka-tts（563 ms） |
| Pokka Mini（付属の声 ja-f） | pokka-tts（141 ms） | pokka-tts（160 ms） |
| Pokka（クローン） | pokka-tts（122 ms） | — |
| Hojo-TTS-Light-V2-ja（クローン） | 公式の PyTorch・拡散 1 回（240 ms） | — |
| LFM2.5-Audio-1.5B-JP（TTS） | audio.cpp（371 ms） | — |
| ZONOS3-Mini | audio.cpp（247 ms） | — |
| Ming-3.0-tts 0.5B（クローン） | Ming-3.0-tts（3.1 秒） | — |
| Sarashina2.2-TTS（クローン） | llama.cpp b13375 + PyTorch（676 ms） | — |
| Phonon 40M ja（付属の声） | — | ptts（260 ms） |
| Koyori-TTS 2.0（付属の声） | — | koyori-tts（20 ms） |
| chibi-tts（付属の声） | — | chibi-tts（23 ms） |
| mame-tts（付属の声） | — | 公式の JavaScript（74 ms） |
| kome-tts（付属の声 mio） | — | 辞書内蔵版（37 ms） |
| KotoLite（JVNV の F1 の声） | — | onnxruntime（430 ms） |
| Pocket TTS ja（CC BY 版・声 female_03） | — | pocket-tts（606 ms） |

### VOICEVOX（四国めたん）

**精度が落ちない中で最も速いのは、GPU は voicevox_core 0.17.0（51 ms）。** 0.17.1 からストリーミングできるが、1 文がもともと約 50 ms なので短い文ではほとんど早まらない。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| voicevox_core 0.17.0（v1 の VVM） | 51 | — | 46 ＊ | 0.008 | 2.76 | 0.015 | 2.5 | 0.7 | 1.3 |  |
| voicevox_core 0.17.1（v2 の VVM） | 66 | — | 45 | 0.007 | 2.76 | 0.020 | 1.4 | 0.7 | 1.0 | ストリーミング対応（0.17.1 から） |

### Supertonic 3

**精度が落ちない中で最も速いのは、GPU・CPU とも audio.cpp（79 ms・588 ms）。**

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| supertonic（ONNX・CPU 4 スレッド） | — | 622 | 591 ＊ | 0.027 | 4.15 | — | 2.9 | 0.0 | 0.5 |  |
| audio.cpp v0.9.9 | 79 | 588 | 63 | 0.032 | 4.15 | 0.021 | 1.4 | 0.6 | 0.7 |  |
| CrispASR v0.8.61 | 188 | 663 | 161 | 0.035 | 4.11 | 0.049 | 0.8 | 0.5 | 0.7 |  |

### Irodori-TTS v4 Small

**精度が落ちない中で最も速いのは、GPU・CPU とも audio.cpp（463 ms・13.5 秒）。**

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| speech.cpp（Vulkan） | 791 | — | 618 | 0.016 | 3.43 | 0.187 | 1.8 | 2.2 | 0.2 |  |
| audio.cpp v0.9.9 | 463 | 13524 | 380 | 0.012 | 3.44 | 0.113 | 3.1 | 1.5 | 1.9 | CPU は 20 文で測定 |

### Irodori-TTS v4.1 Small

**GPU は Irodori-TTS（1.3 秒）。**

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Irodori-TTS（PyTorch） | 1271 | — | 1457 ＊ | 0.018 | 3.42 | 0.277 | 12.0 | 4.2 | 6.9 | キャプションで声を決める |

### Irodori-TTS v5 Small

**精度が落ちない中で最も速いのは、GPU は speech.cpp（833 ms）。** torchao の量子化版は GPU メモリが約半分になるが、速くはならない。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Irodori-TTS v5（PyTorch・BF16） | 983 | — | 972 ＊ | 0.006 | 3.29 | 0.257 | 14.4 | 5.2 | 9.7 | キャプションで声を決める |
| 同・torchao INT8（重みだけ） | 1177 | — | 1168 ＊ | 0.006 | 3.25 | 0.308 | 13.7 | 2.6 | 6.7 | Quantized 版 |
| 同・torchao INT8（重みと活性） | 8740 | — | 8741 ＊ | 0.000 | 3.31 | 2.145 | 20.8 | 2.6 | 6.7 | Quantized 版。20 文で測定 |
| 同・torchao INT4（重みだけ） | 1319 | — | 1279 ＊ | 0.009 | 2.75 | 0.343 | 11.8 | 2.5 | 6.4 | Quantized 版 |
| 同・torchao FP8（重みだけ） | 1353 | — | 1349 ＊ | 0.006 | 3.21 | 0.353 | 12.1 | 2.6 | 6.3 | Quantized 版 |
| 同・torchao FP8（重みと活性） | 3311 | — | 3298 ＊ | 0.000 | 3.42 | 0.811 | 15.9 | 2.7 | 6.8 | Quantized 版。20 文で測定 |
| speech.cpp v0.16.0（Vulkan） | 833 | — | 684 | 0.009 | 3.16 | 0.216 | 1.9 | 1.9 | 0.2 | 同じキャプション・40 ステップ |

### Irodori-TTS v5 Small MF（クローン）

**精度が落ちない中で最も速いのは、GPU は speech.cpp（224 ms）、CPU は irodori-cpu + Fast Decoder（121 ms）。** v5 を 4 ステップにしたもの。声は文章では指定できず、参照音声で決める。CPU では [irodori-cpu](../docs/runtimes.md#irodori-cpu) が speech.cpp の 10 倍以上速い。軽いデコーダー（Fast Decoder・24 kHz）を使うとさらに速い（208 → 121 ms）が、自然さの推定値は少し下がる。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | 話者の近さ | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Irodori-TTS v5（PyTorch・BF16） | 260 | 1708 | 251 ＊ | 0.010 | 3.74 | 0.95 | 0.072 | 12.5 | 5.3 | 9.8 | 4 ステップ |
| Irodori-TTS v5（PyTorch・FP32） | 228 | — | 225 ＊ | 0.010 | 3.74 | 0.95 | 0.064 | 11.6 | 6.8 | 9.8 | 公式の既定の精度 |
| speech.cpp v0.16.0（Vulkan） | 224 | 3534 | 90 | 0.007 | 3.78 | 0.95 | 0.063 | 1.6 | 1.9 | 0.2 | Q8_0。CPU は 20 文で測定 |
| irodori-cpu（Windows 用に自前でビルド・int8） | — | 208 | 200 ＊ | 0.009 | 3.77 | 0.95 | — | 0.7 | 0.0 | 0.9 | Q8_0 |
| irodori-cpu（Windows 用に自前でビルド・f32） | — | 585 | 559 ＊ | 0.006 | 3.80 | 0.95 | — | 0.8 | 0.0 | 1.5 | Q8_0 |
| irodori-cpu + Fast Decoder（同・int8） | — | 121 | 114 ＊ | 0.005 | 3.72 | 0.95 | — | 0.9 | 0.0 | 0.8 | Q8_0・24 kHz |
| irodori-cpu（WSL2・int8） | — | 306 | 305 ＊ | 0.004 | 3.87 | 0.96 | — | 0.2 | 0.0 | 0.0 | Q8_0・前の版（0.1.8）。CPU は 20 文で測定 |
| irodori-cpu（WSL2・f32） | — | 723 | 720 ＊ | 0.005 | 3.82 | 0.96 | — | 0.3 | 0.0 | 0.0 | Q8_0・前の版（0.1.8）。CPU は 20 文で測定 |

### Irodori-TTS v5 Small PDD（DeNA・クローン）

**精度が落ちない中で最も速いのは、GPU は speech.cpp 2-step + w384（93 ms）、CPU は irodori-cpu 2-step + Fast Decoder（82 ms）。** DeNA が v5 を 4・2 ステップに蒸留したもの。w768・w384 は、同時に公開された軽いデコーダー。speech.cpp の 4 ステップ + w768 は、MF より速く（224 → 146 ms）、自然さの推定値も少し高い（3.78 → 3.86）。w384 と 2 ステップはさらに速いが、w384 は自然さの推定値が下がる。CPU では irodori-cpu が 1 文 82〜201 ms と速い。自然さとの釣り合いがよいのは、4 ステップ + w768（140 ms・3.85）か Fast Decoder（116 ms・3.82）。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | 話者の近さ | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| PyTorch 4-step（BF16） | 250 | — | 239 ＊ | 0.009 | 3.83 | 0.95 | 0.069 | 11.8 | 5.3 | 9.6 |  |
| PyTorch 2-step（BF16） | 206 | 1488 | 199 ＊ | 0.010 | 3.72 | 0.95 | 0.057 | 11.8 | 5.3 | 9.4 |  |
| PyTorch 2-step + w768（BF16） | 194 | — | 188 ＊ | 0.009 | 3.68 | 0.95 | 0.054 | 12.2 | 4.9 | 9.4 |  |
| PyTorch 2-step + w384（BF16） | 201 | 564 | 194 ＊ | 0.009 | 3.56 | 0.94 | 0.056 | 14.9 | 4.9 | 9.7 |  |
| speech.cpp 4-step（v0.19.0・Vulkan） | 199 | 3579 | 87 | 0.007 | 3.89 | 0.96 | 0.056 | 2.6 | 2.0 | 0.2 | Q8_0。CPU は 20 文で測定 |
| speech.cpp 4-step + w768（v0.19.0・Vulkan） | 146 | — | 80 | 0.009 | 3.86 | 0.95 | 0.041 | 2.6 | 2.0 | 0.5 | Q8_0 |
| speech.cpp 4-step + w768・声を文章で指定（v0.19.0・Vulkan） | 149 | — | 81 | 0.009 | 3.06 | — | 0.038 | 1.7 | 2.0 | 0.2 | Q8_0・参照音声なし（声が違うので、UTMOS はほかの行と比べられない） |
| speech.cpp 4-step + w384（v0.19.0・Vulkan） | 124 | 976 | 78 | 0.007 | 3.73 | 0.95 | 0.035 | 2.6 | 2.0 | 0.5 | Q8_0 |
| speech.cpp 2-step（v0.19.0・Vulkan） | 171 | — | 59 | 0.008 | 3.81 | 0.95 | 0.048 | 2.6 | 2.0 | 0.4 | Q8_0 |
| speech.cpp 2-step + w384（v0.19.0・Vulkan） | 93 | 770 | 47 | 0.008 | 3.61 | 0.95 | 0.026 | 2.6 | 2.0 | 0.2 | Q8_0 |
| irodori-cpu 4-step（自前でビルド・int8） | — | 201 | 192 ＊ | 0.010 | 3.88 | 0.95 | — | 3.0 | 0.0 | 0.9 | Q8_0 |
| irodori-cpu 4-step + w768（同） | — | 140 | 134 ＊ | 0.008 | 3.85 | 0.95 | — | 1.1 | 0.0 | 0.9 | Q8_0 |
| irodori-cpu 4-step + w384（同） | — | 127 | 121 ＊ | 0.011 | 3.71 | 0.94 | — | 0.9 | 0.0 | 0.9 | Q8_0 |
| irodori-cpu 4-step + Fast Decoder（同） | — | 116 | 112 ＊ | 0.009 | 3.82 | 0.95 | — | 0.8 | 0.0 | 0.8 | Q8_0・24 kHz |
| irodori-cpu 2-step（同） | — | 164 | 158 ＊ | 0.013 | 3.79 | 0.95 | — | 2.9 | 0.0 | 0.9 | Q8_0 |
| irodori-cpu 2-step + w768（同） | — | 101 | 98 ＊ | 0.009 | 3.76 | 0.95 | — | 1.0 | 0.0 | 0.9 | Q8_0 |
| irodori-cpu 2-step + w384（同） | — | 83 | 78 ＊ | 0.008 | 3.61 | 0.94 | — | 0.8 | 0.0 | 0.9 | Q8_0 |
| irodori-cpu 2-step + Fast Decoder（同） | — | 82 | 80 ＊ | 0.007 | 3.71 | 0.95 | — | 0.7 | 0.0 | 0.8 | Q8_0・24 kHz |

### Irodori-TTS v4.1 Small MF

**精度が落ちない中で最も速いのは、GPU・CPU とも audio.cpp（222 ms・4.6 秒）。** CPU では 1 文 4 秒以上かかり、対話には向かない。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| speech.cpp（Vulkan） | 214 | 4576 | 110 | 0.016 | 3.08 | 0.051 | 1.6 | 2.1 | 0.2 | 最初の声の平均は、測るたびに 79〜113 ms とばらつく。CPU は 20 文で測定 |
| audio.cpp v0.9.9 | 222 | 4646 | 141 | 0.013 | 3.11 | 0.054 | 2.9 | 2.7 | 1.7 | CPU は 20 文で測定 |

### Irodori-TTS v4.1 Anime

**GPU は audio.cpp（462 ms）。**

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| audio.cpp v0.9.9 | 462 | — | 383 | 0.010 | 2.76 | 0.112 | 3.0 | 1.5 | 1.6 |  |

### Irodori-TTS Large

**GPU は speech.cpp（1.7 秒）。**

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| speech.cpp（Vulkan） | 1706 | — | 1501 | 0.023 | 3.38 | 0.407 | 3.3 | 4.0 | 0.2 |  |

### Irodori-TTS 500M v3

**精度が落ちない中で最も速いのは、GPU は audio.cpp（409 ms）。**

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| audio.cpp v0.9.9 | 409 | — | 326 | 0.009 | 3.52 | 0.101 | 3.0 | 2.4 | 1.5 |  |
| CrispASR v0.8.54 | 2255 | — | 2111 | 0.009 | 3.28 | 0.558 | 2.1 | 2.3 | 0.9 |  |

### Irodori-TTS 600M v3 VoiceDesign

**精度が落ちない中で最も速いのは、GPU は audio.cpp（423 ms）。**

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| audio.cpp v0.9.9 | 423 | — | 340 | 0.010 | 3.48 | 0.104 | 3.0 | 2.5 | 1.6 |  |
| CrispASR v0.8.54 | 2281 | — | 2136 | 0.011 | 3.27 | 0.559 | 2.2 | 2.5 | 1.0 | Q4_K |

### Qwen3-TTS 0.6B Base（クローン）

**精度が落ちない中で最も速いのは、GPU は audio.cpp（625 ms）、CPU は CrispASR（2.5 秒）。** 公式の PyTorch は 1 文 約 5 秒。ggml の実行系で 7 倍以上速くなる。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | 話者の近さ | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| qwen-tts（PyTorch） | 4856 | — | 4518 ＊ | 0.015 | 3.94 | 0.94 | 1.471 | 17.4 | 3.0 | 2.5 | flash-attn なし。20 文で測定 |
| audio.cpp v0.9.9 | 625 | 5456 | 184 | 0.024 | 4.02 | 0.94 | 0.180 | 4.1 | 2.8 | 3.9 | CPU は 20 文で測定 |
| CrispASR v0.8.61 | 684 | 2472 | 131 | 0.026 | 3.89 | 0.94 | 0.196 | 2.4 | 2.8 | 1.1 |  |

### Qwen3-TTS 0.6B CustomVoice（Ono_Anna）

**精度が落ちない中で最も速いのは、GPU は speech.cpp（672 ms）、CPU は CrispASR（3.5 秒）。**

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| qwen-tts（PyTorch） | 7429 | — | 7429 ＊ | 0.015 | 3.70 | 1.441 | 14.6 | 2.7 | 2.5 | flash-attn なし。20 文で測定 |
| speech.cpp（Vulkan） | 672 | 3875 | 95 | 0.036 | 3.49 | 0.141 | 1.8 | 1.3 | 0.2 | CPU は 20 文で測定 |
| CrispASR v0.8.61（GPU は v0.8.54） | 944 | 3545 | 125 | 0.043 | 3.48 | 0.194 | 2.2 | 2.1 | 1.1 | CPU は 20 文で測定 |

### Qwen3-TTS 1.7B Base（クローン）

**精度が落ちない中で最も速いのは、GPU は audio.cpp（656 ms）。** 公式の PyTorch は 1 文 約 5 秒。ggml の実行系で 7 倍以上速くなる。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | 話者の近さ | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| qwen-tts（PyTorch） | 4970 | — | 4257 ＊ | 0.005 | 4.05 | 0.95 | 1.493 | 16.4 | 5.0 | 4.0 | flash-attn なし。20 文で測定 |
| audio.cpp v0.9.9 | 656 | — | 120 | 0.008 | 3.99 | 0.94 | 0.218 | 4.0 | 3.6 | 4.6 |  |
| CrispASR v0.8.54 | 701 | — | 147 | 0.015 | 3.98 | 0.92 | 0.222 | 3.5 | 3.7 | 1.1 |  |

### Qwen3-TTS 1.7B CustomVoice（Ono_Anna）

**精度が落ちない中で最も速いのは、GPU は speech.cpp（707 ms）。** audio.cpp は、100 文中 1 文（「こんにちは。」）で音声が止まらず 20 秒続いた。読みの CER の悪さは、ほとんどこの 1 文のため。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| qwen-tts（PyTorch） | 6153 | — | 5930 ＊ | 0.004 | 3.36 | 1.481 | 16.2 | 4.3 | 3.8 | flash-attn なし。20 文で測定 |
| speech.cpp（Vulkan） | 707 | — | 40 | 0.028 | 3.31 | 0.169 | 2.7 | 2.3 | 0.2 |  |
| audio.cpp v0.9.9 | 754 | — | 85 | 0.045 | 3.31 | 0.182 | 3.4 | 2.8 | 4.0 |  |
| CrispASR v0.8.54 | 880 | — | 136 | 0.068 | 3.25 | 0.211 | 2.8 | 3.1 | 1.1 |  |

### OmniVoice

**精度が落ちない中で最も速いのは、GPU は audio.cpp（435 ms）。**

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| omnivoice（PyTorch） | 770 | — | 759 ＊ | 0.003 | 3.45 | 0.229 | 8.2 | 2.4 | 2.1 |  |
| audio.cpp v0.9.9 | 435 | — | 395 | 0.007 | 3.48 | 0.129 | 3.0 | 1.6 | 1.5 |  |
| CrispASR v0.8.54 | 611 | — | 556 | 0.006 | 3.42 | 0.179 | 1.5 | 1.6 | 0.7 |  |

### CosyVoice3 0.5B（クローン・カタカナで入力）

**精度が落ちない中で最も速いのは、GPU は CrispASR（555 ms）。** 日本語はカタカナで渡す。漢字のまま渡すと読みが崩れる（CrispASR で CER 0.44）。CrispASR の CER 0.047 の多くは、音声が崩れた 1 文（100 文中）による。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | 話者の近さ | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| CosyVoice（公式・PyTorch） | 3366 | — | 3130 | 0.100 | 3.74 | 0.95 | 0.792 | 20.9 | 4.0 | 6.1 | 20 文で測定 |
| CrispASR v0.8.54 | 555 | — | 485 | 0.047 | 3.87 | 0.95 | 0.145 | 6.3 | 1.8 | 0.8 | LLM は Q4_K |

### MOSS-TTS-Nano（クローン）

**精度が落ちない中で最も速いのは、GPU・CPU とも audio.cpp（204 ms・519 ms）。** audio.cpp は 10 倍速いが、漢字の読み間違いはどちらも多い。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | 話者の近さ | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| MOSS-TTS-Nano（PyTorch） | 2154 | 2025 | 1977 ＊ | 0.226 | 1.48 | 0.44 | 0.283 | — | — | — |  |
| audio.cpp v0.9.9 | 204 | 519 | 18 | 0.242 | 3.56 | 0.95 | 0.054 | 1.0 | 0.9 | 0.8 |  |

### MOSS-TTS-Local v1.5（クローン）

**精度が落ちない中で最も速いのは、GPU は CrispASR（1.5 秒）。** audio.cpp は GPU メモリを 12 GB 近く使い、1 文に約 9 秒かかる。使うなら CrispASR だが、声はあまり似ない。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | 話者の近さ | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| audio.cpp cfc30b04 | 9261 | — | 8479 ＊ | 0.052 | 4.01 | 0.95 | 2.397 | 312.6 | 11.6 | 10.7 | GPU メモリが 12 GB にほぼ届く。20 文で測定 |
| CrispASR v0.8.54 | 1462 | — | 1397 | 0.019 | 3.64 | 0.71 | 0.413 | 5.6 | 9.0 | 5.1 |  |

### VoxCPM2（クローン）

**精度が落ちない中で最も速いのは、GPU は CrispASR（1.7 秒）。** audio.cpp のほうが速く、最初の声も早い（56 ms）が、読みの CER が悪い。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | 話者の近さ | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| audio.cpp v0.9.9 | 588 | — | 56 | 0.064 | 3.53 | 0.94 | 0.188 | 3.3 | 3.4 | 3.4 |  |
| CrispASR v0.8.61 | 1749 | — | 1619 | 0.024 | 3.66 | 0.94 | 0.534 | 3.2 | 4.4 | 3.6 |  |

### MioTTS

**精度が落ちない中で最も速いのは、GPU は audio.cpp（974 ms）。** mio-tts-cpp は、100 文中 3 文で音声が止まらず 25 秒前後続いた。audio.cpp の 1.7B でも 1 文が 28 秒続いた。CrispASR の 0.6B は、温度を 0.8 にしないと止まらない文がある。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| mio-tts-cpp（0.1B） | 740 | 580 | 585 ＊ | 0.045 | 2.17 | 0.153 | 4.9 | 1.3 | 1.2 |  |
| CrispASR v0.8.54 | 1438 | — | 1286 | 0.035 | 1.25 | 0.326 | 1.6 | 1.5 | 0.9 | 0.6B・温度 0.8 |
| audio.cpp v0.9.9 | 974 | — | 839 ＊ | 0.029 | 3.30 | 0.222 | 3.4 | 4.0 | 1.8 | 1.7B・クローン |

### Confucius4-TTS（クローン）

**精度が落ちない中で最も速いのは、GPU は audio.cpp（2.6 秒）。** 日本語は読みが大きく崩れた。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | 話者の近さ | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| audio.cpp v0.9.9 | 2625 | — | 2421 | 0.411 | 3.67 | 0.95 | 0.851 | 10.0 | 7.2 | 3.9 |  |
| CrispASR v0.8.54 | 28247 | — | 26071 | 0.405 | 3.71 | 0.94 | 8.337 | 19.8 | 3.1 | 1.7 | 20 文で測定 |

### Fish Audio S2 Pro（クローン）

**GPU は audio.cpp（1.7 秒）。**

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | 話者の近さ | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| audio.cpp v0.9.9 | 1685 | — | 109 | 0.011 | 3.94 | 0.96 | 0.584 | 9.2 | 5.9 | 7.2 |  |

### Higgs Audio TTS 3 4B（クローン）

**GPU は audio.cpp（917 ms）。**

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | 話者の近さ | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| audio.cpp v0.9.9 | 917 | — | 260 | 0.009 | 4.06 | 0.95 | 0.275 | 6.8 | 5.1 | 5.5 |  |

### OuteTTS 1.0 1B（クローン）

**GPU は audio.cpp（24.6 秒）。** 新しい参照音声では音声の終わりが出ず止まらなくなったので、前の参照音声（音割れあり）での値。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | 話者の近さ | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| audio.cpp cfc30b04 | 24559 | — | 19354 ＊ | 0.107 | 3.55 | 0.96 | 3.468 | 7.7 | 6.6 | 2.6 | 20 文で測定 |

### Style-Bert-VITS2 JP-Extra

**精度が落ちない中で最も速いのは、GPU・CPU とも Style-Bert-VITS2（112 ms・710 ms）。** 声と自然さは学習したモデルで変わる。ここの値は例の声（JVNV）のもの。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Style-Bert-VITS2（PyTorch） | 112 | 710 | 106 ＊ | 0.015 | 2.56 | 0.033 | 8.4 | 1.9 | 2.0 | 声は jvnv-F1-jp |
| AivisSpeech（ONNX） | 364 | 1841 | 359 ＊ | 0.008 | 3.93 | 0.099 | 19.4 | 1.4 | 1.1 | 同じ系統。声は別のモデル（既定の声） |

### GPT-SoVITS v2ProPlus（クローン）

**GPU・CPU とも GPT-SoVITS（983 ms・2.7 秒）。** 学習なしで声を真似られる。1 文 約 1 秒かかるが、逐次に作れるので最初の声は 約 220 ms で出る。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | 話者の近さ | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| GPT-SoVITS（PyTorch） | 983 | 2704 | 219 | 0.027 | 3.62 | 0.95 | 0.266 | 11.0 | 2.2 | 3.6 |  |

### Qwen3-TTS 1.7B VoiceDesign（声を文章で指定）

**精度が落ちない中で最も速いのは、GPU は CrispASR（945 ms）。** audio.cpp は最初の声が出るのが特に早い（28 ms）が、100 文中 2 文で音声が止まらず 20〜40 秒続いた。CrispASR では起きなかった。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| audio.cpp v0.9.9 | 917 | — | 28 | 0.088 | 3.36 | 0.190 | 4.0 | 2.9 | 4.0 | 説明：落ち着いた若い女性の声 |
| CrispASR v0.8.54 | 945 | — | 892 ＊ | 0.028 | 3.36 | 0.215 | 3.0 | 3.8 | 2.2 | 同じ説明 |

### Kitten TTS 2

**精度が落ちない中で最も速いのは、GPU は audio.cpp（1.0 秒）、CPU は kittenml（9.7 秒）。** audio.cpp で 3 倍以上速くなり、読みの正確さは同じ。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| kittenml（PyTorch） | 3215 | 9719 | 3119 ＊ | 0.024 | 1.61 | 0.752 | 12.2 | 4.8 | 5.2 | JapaneseAnimeHeroine。20 文で測定 |
| audio.cpp v0.9.9 | 1017 | — | 978 ＊ | 0.027 | 1.59 | 0.252 | 5.7 | 3.3 | 1.3 | 同じ声。ストリーミングは非対応 |

### Kitten TTS 2 Mini（付属の声 Yuki）

**精度が落ちない中で最も速いのは、GPU・CPU とも kittenml（71 ms・436 ms）。** GPU では、自然さの推定値が 3.9 と高いわりに速い。元の Kitten TTS 2（1.6）より自然さの推定値がずっと高いのは、声の違いも大きい。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| kittenml（PyTorch） | 71 | — | 66 ＊ | 0.027 | 3.90 | 0.021 | 12.8 | 1.0 | 1.9 | FP32 |
| kittenml（ONNX int8・CPU 8 スレッド） | — | 436 | 414 ＊ | 0.027 | 3.91 | — | 2.5 | 0.0 | 0.4 |  |

### Pokka 1.0（付属の声 ja-f）

**精度が落ちない中で最も速いのは、GPU・CPU とも pokka-tts（297 ms・563 ms）。** Mini より自然さの推定値が少し高いが、CPU では 1 文 0.5 秒以上かかる。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| pokka-tts（Rust・WebGPU） | 297 | — | 89 | 0.029 | 3.38 | 0.083 | 2.4 | 0.8 | 1.6 | q8 |
| pokka-tts（Rust・CPU 8 スレッド） | — | 563 | 133 | 0.028 | 3.38 | — | 1.8 | 0.0 | 0.7 | q8 |

### Pokka Mini（付属の声 ja-f）

**精度が落ちない中で最も速いのは、GPU・CPU とも pokka-tts（141 ms・160 ms）。** CPU だけで、最初の声まで 約 30 ms。GPU（WebGPU）にしても、1 文の時間はあまり変わらない。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| pokka-tts（Rust・WebGPU） | 141 | — | 23 | 0.011 | 3.12 | 0.042 | 2.1 | 0.3 | 0.6 | q8 |
| pokka-tts（Rust・CPU 8 スレッド） | — | 160 | 31 | 0.011 | 3.12 | — | 1.1 | 0.0 | 0.4 | q8 |

### Pokka（クローン）

**精度が落ちない中で最も速いのは、GPU は pokka-tts（122 ms）。** Mini でも声はよく似る。参照音声を使うときの最初の声は、逐次では測っていない。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | 話者の近さ | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| pokka-tts（Rust・WebGPU） | 282 | — | 262 ＊ | 0.024 | 3.72 | 0.93 | 0.082 | — | — | — | Pokka 1.0・q8 |
| pokka-tts（Rust・WebGPU） | 122 | — | 116 ＊ | 0.016 | 3.46 | 0.92 | 0.039 | — | — | — | Pokka Mini・q8 |

### Hojo-TTS-Light-V2-ja（クローン）

**精度が落ちない中で最も速いのは、GPU は 公式の PyTorch・拡散 1 回（240 ms）。** 拡散の回数で音質が大きく変わる。既定の 1 回は声がぼやけて自然さの推定値が低いが、4 回にすると大きく上がり、読みも正確になる。GPU の最初の声は 4 回でも 7 ms しか遅くならない。CPU 用の ONNX は 1 回だけ。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | 話者の近さ | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 公式の PyTorch・拡散 4 回 | 376 | — | 61 | 0.011 | 3.52 | 0.95 | 0.106 | 32.5 | 2.2 | 2.4 |  |
| 公式の PyTorch・拡散 1 回（既定。CPU は ONNX） | 240 | 1745 | 54 | 0.019 | 1.32 | 0.87 | 0.069 | 44.5 | 2.3 | 2.4 | CPU での最初の声は 666 ms |

### LFM2.5-Audio-1.5B-JP（TTS）

**精度が落ちない中で最も速いのは、GPU は audio.cpp（371 ms）。** audio.cpp で約 6 倍速くなる。声は選べない。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| liquid-audio（PyTorch） | 2347 | — | 2266 ＊ | 0.012 | 3.57 | 0.693 | 8.3 | 6.1 | 3.4 |  |
| audio.cpp v0.9.9 | 371 | — | 69 | 0.013 | 3.62 | 0.109 | 1.5 | 1.7 | 0.6 |  |

### ZONOS3-Mini

**精度が落ちない中で最も速いのは、GPU は audio.cpp（247 ms）。**

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ZONOS3 の ggml サーバー | 294 | — | 283 ＊ | 0.018 | 3.37 | 0.073 | 5.2 | 2.0 | 0.8 |  |
| audio.cpp v0.9.9 | 247 | — | 98 | 0.030 | 3.35 | 0.061 | 2.5 | 1.4 | 0.7 |  |

### Ming-3.0-tts 0.5B（クローン）

**GPU は Ming-3.0-tts（3.1 秒）。** 読みとクローンは正確だが、作るのに音声の長さと同じくらいの時間がかかる。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | 話者の近さ | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Ming-3.0-tts（PyTorch・BF16） | 3079 | — | 2932 ＊ | 0.004 | 3.78 | 0.95 | 1.011 | 7.9 | 3.2 | 2.6 | 数字などの正規化なし。20 文で測定 |

### Sarashina2.2-TTS（クローン）

**精度が落ちない中で最も速いのは、GPU は llama.cpp b13375 + PyTorch（676 ms）。** 読みが正確で、声の近さも高い。公式の PyTorch は 1 文 3 秒以上かかるが、言語モデルだけを llama.cpp に替えると、質は同じまま 4 倍以上速くなる。残りの時間の多くは、音を作る部分（PyTorch）。非商用。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | 話者の近さ | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| sarashina-tts（PyTorch・transformers） | 3324 | — | 2938 ＊ | 0.007 | 4.08 | 0.95 | 0.829 | 17.2 | 4.0 | 5.3 | 透かしの処理を含む。20 文で測定 |
| llama.cpp b13375 + PyTorch（Q8_0） | 723 | — | 670 ＊ | 0.009 | 4.10 | 0.94 | 0.194 | 16.1 | 3.5 | 4.3 | 言語モデルだけ GGUF（有志の変換）。ほかは公式のまま |
| llama.cpp b13375 + PyTorch（Q4_K_M） | 676 | — | 637 ＊ | 0.008 | 4.06 | 0.94 | 0.183 | 16.0 | 3.3 | 4.1 | 言語モデルだけ GGUF（有志の変換）。ほかは公式のまま |

### Phonon 40M ja（付属の声）

**CPU は ptts（260 ms）。** CPU だけで、最初の声が出るのが全構成で最も早い部類。RAM も 0.3 GB と少ない。非商用で、声は付属の 1 つ。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ptts（Rust・CPU 8 スレッド） | — | 260 | 21 | 0.016 | 3.53 | — | 1.7 | 0.0 | 0.3 | q8 |

### Koyori-TTS 2.0（付属の声）

**精度が落ちない中で最も速いのは、CPU は koyori-tts（20 ms）。** CPU 1 スレッドだけで、1 文を作り終えるのが最も速い部類。読みは正確だが、自然さの推定値は低い。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| koyori-tts（公式・CPU 1 スレッド） | — | 23 | 22 ＊ | 0.007 | 2.18 | — | 1.7 | 0.0 | 0.3 | Large |
| koyori-tts（公式・CPU 1 スレッド） | — | 20 | 19 ＊ | 0.010 | 2.22 | — | 1.7 | 0.0 | 0.3 | Lite |

### chibi-tts（付属の声）

**精度が落ちない中で最も速いのは、CPU は chibi-tts（23 ms）。** CPU だけで、1 文を作り終えるのが Koyori-TTS と並んで最も速い。自然さの推定値は低めで、声 mio はさらに低い。公式の chibi-runtime はブラウザ用の WebAssembly で、1 スレッドだけで動き、RAM が最も少ない。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| chibi-tts（PyTorch・CPU 8 スレッド） | — | 23 | 21 ＊ | 0.006 | 2.75 | — | 2.0 | 0.0 | 0.6 | 声 yamato |
| chibi-tts（PyTorch・CPU 8 スレッド・声 mio） | — | 23 | 21 ＊ | 0.007 | 1.91 | — | 2.0 | 0.0 | 0.7 | 声 mio |
| chibi-runtime（公式・int4・CPU 1 スレッド） | — | 108 | 99 ＊ | 0.004 | 2.75 | — | 0.3 | 0.0 | 0.1 | 声 yamato。ブラウザ用の WebAssembly を Node.js で動かした |

### mame-tts（付属の声）

**精度が落ちない中で最も速いのは、CPU は 公式の JavaScript（74 ms）。** chibi-tts をもとにした非公式の派生。1 文を作り終えるのは chibi-tts より遅いが、逐次に作れるので、最初の声は全構成で最も早い。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 公式の JavaScript（Node.js・CPU 1 スレッド） | — | 74 | 7 | 0.006 | 2.45 | — | 0.3 | 0.0 | 0.1 | 声 yamato |
| 公式の JavaScript（Node.js・CPU 1 スレッド・声 mio） | — | 74 | 70 ＊ | 0.009 | 1.80 | — | 0.3 | 0.0 | 0.2 | 声 mio |

### kome-tts（付属の声 mio）

**精度が落ちない中で最も速いのは、CPU は 辞書内蔵版（37 ms）。** chibi-tts の声 mio をさらに小さくした非公式の派生。自然さの推定値は、元の chibi-tts の mio と同じくらい。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 辞書内蔵版（WebAssembly・Node.js・CPU 1 スレッド） | — | 41 | 40 ＊ | 0.012 | 1.87 | — | 0.2 | 0.0 | 0.1 | 声のモデル 59 KB |
| 辞書内蔵版（WebAssembly・Node.js・CPU 1 スレッド・最小版） | — | 37 | 36 ＊ | 0.018 | 1.61 | — | 0.2 | 0.0 | 0.1 | 声のモデル 16 KB |

### KotoLite（JVNV の F1 の声）

**CPU は onnxruntime（430 ms）。** BERT を使わない Style-Bert-VITS2 の軽量版。CPU では元の Style-Bert-VITS2 より速く、読みも正確。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| onnxruntime（公式・CPU 8 スレッド） | — | 430 | 408 ＊ | 0.009 | 2.88 | — | 3.0 | 0.0 | 0.5 | tiered（int8 と FP16） |

### Pocket TTS ja（CC BY 版・声 female_03）

**精度が落ちない中で最も速いのは、CPU は pocket-tts（606 ms）。** CPU だけで動き、最初の声が出るのが早い。24 層より 6 層のほうが速く、自然さの推定値も高い。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| pocket-tts（PyTorch・CPU 8 スレッド） | — | 606 | 40 | 0.009 | 3.37 | — | 7.3 | 0.0 | 1.1 | 6 層 |
| pocket-tts（PyTorch・CPU 8 スレッド） | — | 1554 | 106 | 0.008 | 2.97 | — | 9.0 | 0.0 | 2.1 | 24 層 |

<!-- tts-tables:end -->

## ストリーミング

- **話している途中の文字は、速いモデルの疑似ストリーミングが最も早い。** 音素を話してから文字が出るまで、Parakeet TDT-CTC は約 70 ms、真のストリーミングは多くが 0.5〜1 秒（TinyASR は約 90 ms）。ただし 1 回の認識が 250 ms 以内のモデルでしか成り立たない
- **認識の間隔を詰めると、さらに早くなる。** 0.25 秒ごとを 0.1 秒ごとにすると、Parakeet TDT-CTC（NeMo・GPU）は 81 → 4 ms、Kanaria（sherpa-onnx・CPU）は 125 → 53 ms（認識の回数は 2.5 倍）
- **最終的な文字は、話し終わりがすぐわかれば 15〜50 ms で出る。** 実際には VAD が話し終わりを判定するので、どれも約 0.3 秒になる
- **途中の文字を出さない「ストリーミング」がある。** CrispASR で途中経過が出るのは Nemotron だけ。Qwen3-ASR では、確定の文字が返らない発話もあった
- **TTS は、音を作りながら送るモデルなら最初の声まで 100 ms 以下。** 1 文を作り終えてから送るものは、ストリーミングにしても早まらない

### 測り方（ストリーミング）

音声対話では、ASR は **話し終えてから文字が確定するまで**、TTS は **要求してから最初の声が届くまで** が待ち時間になる。
ASR は `timing100` から 3 発話おきの 34 発話を 80 ms ずつ実時間で送り（[asr/scripts/stream_asr.py](asr/scripts/stream_asr.py)）、
TTS は上と同じ文をストリーミングで要求した（[tts/scripts/stream_tts.py](tts/scripts/stream_tts.py)）。実行系ごとの呼び方は
[runtimes/streaming.py](../runtimes/streaming.py)。

### ASR

**話し終わってから文字が出るまで**（`timing100` の 34 発話）。利用者から見た待ち時間は、どちらの使い方でも「話し終わってから
最終的な文字が出るまで」:
- 録音をまとめて渡す（ストリーミングなし）：話し終わってから、録音した発話全体を認識する。時間は上の表の GPU 平均 ms
- 話しながら送る（ストリーミング）：話している間に 80 ms ずつ送り、その間に途中の文字も出る。話し終わった時点ではほとんど
  認識が済んでいるので、残りの分だけで最終的な文字が出る。音声の終わりで「終わり」を送る（話し終わりがすぐわかる場合）
- 「話している途中に文字が出た割合」は、話し終わる前に途中の文字が 1 回でも届いた発話の割合（0% ならストリーミングになっていない）

<!-- stream-asr-tables:start -->
| モデル | 実行系 | 話し終わってから文字が出るまで ms：話しながら送る（中央値 / p95） | 話している途中に文字が出た割合 | 読みの CER | 比べる：録音をまとめて渡す ms | 注 |
|---|---|---:|---:|---:|---:|---|
| Nemotron 3.5 ASR streaming 0.6B | sherpa-onnx（int8・80 ms・CPU） | 165 / 189 | 91% | 0.100 | — | 真のストリーミング |
| Nemotron 3.5 ASR streaming 0.6B | sherpa-onnx（int8・560 ms・CPU） | 59 / 121 | 91% | 0.093 | — | 真のストリーミング |
| Nemotron 3.5 ASR streaming 0.6B | NeMo（560 ms・GPU） | 32 / 38 | 91% | 0.069 | 460 | 真のストリーミング |
| Nemotron 3.5 ASR streaming 0.6B | audio.cpp cfc30b04 | 21 / 27 | 91% | 0.102 | 65 | 真のストリーミング |
| Nemotron 3.5 ASR streaming 0.6B | CrispASR v0.8.54 | 76 / 128 | 91% | 0.164 | 310 | 真のストリーミング |
| Nemotron 3.5 ASR streaming 0.6B ja 対話版（DeNA） | NeMo（560 ms・GPU） | 33 / 37 | 91% | 0.060 | 471 | 真のストリーミング |
| Nemotron 3.5 ASR streaming 0.6B ja 対話版（DeNA） | speech.cpp v0.14.0（Vulkan） | 163 / 438 | 97% | 0.060 | 181 | 真のストリーミング |
| Moonshine Streaming ja | moonshine-voice（small・CPU） | 10 / 52 | 91% | 0.065 | — | 真のストリーミング。約 0.56 秒ごとに途中の文字 |
| Moonshine Streaming ja | moonshine-voice（tiny・CPU） | 8 / 24 | 94% | 0.085 | — | 真のストリーミング。約 0.56 秒ごとに途中の文字 |
| Nemotron 3.5 ASR streaming ja v0.1（Parakeet） | sherpa-onnx（q8・320 ms・CPU） | 58 / 63 | 97% | 0.063 | — | 真のストリーミング |
| Voxtral Mini 4B Realtime | audio.cpp cfc30b04 | 17 / 34 | 88% | 0.184 | 1305 | 80 ms ずつ |
| Haas-ja v1.0 | audio.cpp cfc30b04 | 55 / 72 | 71% | 0.014 | 58 | 2 秒の窓で認識し直す（右に 2 秒待つ） |
| Haas-ja v1.0 | speech.cpp（Vulkan） | 38 / 66 | 97% | 0.012 | 46 | 0.2 秒ごとに頭から認識し直す |
| Haas-ja v1.0 | CrispASR v0.8.60 | 114 / 260 | 0% | 0.034 | 128 | 途中経過なし（終わりを送ってから 1 回認識） |
| Haas-ja v1.5 | haas-asr（160 ms・GPU） | 48 / 99 | 91% | 0.080 | 46 | 真のストリーミング。右に 0.64 秒待つ |
| ReazonSpeech NeMo v2 | speech.cpp（Vulkan） | 80 / 184 | 94% | 0.021 | 111 | 0.2 秒ごとに頭から |
| Parakeet TDT-CTC 0.6B ja | speech.cpp（Vulkan） | 38 / 61 | 97% | 0.032 | 47 | 0.2 秒ごとに頭から |
| DeNA 対話版 | speech.cpp v0.14.0（Vulkan） | 39 / 70 | 94% | 0.021 | 46 | 0.2 秒ごとに頭から |
| DeNA 対話版 | speech.cpp v0.14.0（Vulkan） | 53 / 76 | 94% | 0.024 | 46 | 0.2 秒ごとに頭から |
| Qwen3-ASR 0.6B | audio.cpp cfc30b04 | 227 / 384 | 0% | 0.067 | 237 | 既定の 30 秒の窓 |
| Qwen3-ASR 0.6B | speech.cpp（Vulkan） | 65 / 150 | 94% | 0.071 | 120 | 0.2 秒ごとに頭から |
| Qwen3-ASR 0.6B | CrispASR v0.8.60 | 145 / 352 | 0% | 0.443 | 214 | 途中経過なし（終わりを送ってから 1 回認識）。34 発話中 16 発話で確定した文字が返らなかった（CER は参考） |
| SenseVoiceSmall | audio.cpp cfc30b04 | 49 / 78 | 0% | 0.051 | 96 | 窓ごと |
| SenseVoiceSmall | CrispASR v0.8.54 | 38 / 53 | 0% | 0.053 | 59 | 途中経過なし（終わりを送ってから 1 回認識） |

<!-- stream-asr-tables:end -->

**音素を話し終えてから文字が出るまで**（JSUT basic5000。ストリーミングは 30 か 60 発話、疑似ストリーミングは 30 発話）
- 音素ごとの時刻は [jsut-lab](https://github.com/r9y9/jsut-lab)（Julius による強制アラインメント）。途中の文字を pyopenjtalk で
  音素に直して正解の音素の頭と対応づけ、その音素を話し終えてから対応する文字が初めて出るまで
  （[asr/scripts/emission_latency.py](asr/scripts/emission_latency.py)）。「書き換わらなくなるまで」は、出たあと確定まで
  消えなくなった時点まで。認識を誤った音素は数えない（「対応がついた音素」の割合）
- 「話し終わってから文字が出るまで」は、最後の音素の終わりから最終的な文字が届くまで（音声は最後の音素の 0.3 秒あとで切る）
- **アプリの疑似ストリーミング**：デモアプリ（[apps/asr_core.py](../apps/asr_core.py)。MaAI-SDS の ASR と同じしくみと既定値）を
  そのまま動かした。Silero VAD で区切り（始まりは確率 0.7 超えが 0.1 秒、終わりは 0.3 未満が 0.1 秒）、プリロール 0.5 秒（※）、
  音声 0.25 秒ごとに区間の頭から認識し直して途中経過にし、間に合わない途中経過の依頼は捨てる。実行系の構成は、認識するモデル
  だけを差し替えた。発話の前に 0.5 秒・後ろに 1.5 秒の無音を実時間で送る。疑似ストリーミングで測ったのは、`timing100` の
  1 発話（平均 8.5 秒）を 1 回で 250 ms 以内に認識できる構成（途中経過の間隔の 0.25 秒に追いつけるもの）と、比べるための Fun-ASR-MLT-Nano（追いつかない）。もともと
  ストリーミングのモデル（Nemotron・Voxtral Realtime）は、ストリーミングとして測った
- ※ アプリと MaAI-SDS の既定のプリロールは 0.2 秒だが、VAD が始まりと判定するのは話し始めの 0.15 秒ほどあとなので、
  区間の頭に残る無音は 50 ms ほどしかなく、ReazonSpeech k2 は最初の語を落とした（MaAI-SDS は ReazonSpeech k2 にだけ
  先頭 0.5 秒の無音を足して防いでいる。`sherpa-reazonspeech-k2-sds`）。モデルによる差が出ないように、すべて 0.5 秒にそろえた

<!-- jsut-asr-tables:start -->
| 構成 | 実行系 | 方式 | 音素から文字が出るまで ms（中央値 / p90） | 書き換わらなくなるまで ms（中央値 / p90） | 話し終わってから文字が出るまで ms（中央値 / p90） | 読みの CER | 対応がついた音素 |
|---|---|---|---:|---:|---:|---:|---:|
| speechcpp-parakeet-tdt-ctc-0.6b-ja-dialogue | speech.cpp v0.14.0（Vulkan） | アプリの疑似ストリーミング | 42 / 256 | 56 / 262 | 283 / 316 | 0.015 | 100% |
| parakeet-tdt-ctc-0.6b-ja-dialogue | parakeet-tdt-ctc-0.6b-ja-dialogue | アプリの疑似ストリーミング | 54 / 262 | 68 / 268 | 289 / 335 | 0.015 | 100% |
| speechcpp-parakeet-tdt-ctc-0.6b-ja | speech.cpp（Vulkan） | アプリの疑似ストリーミング | 69 / 235 | 79 / 243 | 279 / 312 | 0.013 | 100% |
| tinyasr-ja | tinyasr（公式・int4・CPU） | アプリの疑似ストリーミング | 71 / 229 | 76 / 238 | 327 / 374 | 0.025 | 99% |
| crispasr-parakeet-tdt-ctc-0.6b-ja | CrispASR v0.8.60 | アプリの疑似ストリーミング | 81 / 249 | 88 / 254 | 290 / 339 | 0.013 | 100% |
| parakeet-tdt-ctc-0.6b-ja | parakeet-tdt-ctc-0.6b-ja | アプリの疑似ストリーミング | 81 / 243 | 85 / 247 | 292 / 328 | 0.013 | 100% |
| sherpa-reazonspeech-k2-sds | sherpa-reazonspeech-k2-sds | アプリの疑似ストリーミング | 85 / 251 | 87 / 255 | 298 / 335 | 0.012 | 100% |
| tinyasr-ja-stream | tinyasr（公式・int4・CPU） | ストリーミング：真のストリーミング | 87 / 264 | 91 / 273 | 502 / 569 | 0.024 | 99% |
| speechcpp-haas-ja-dialogue | speech.cpp v0.14.0（Vulkan） | アプリの疑似ストリーミング | 91 / 312 | 98 / 322 | 281 / 320 | 0.005 | 100% |
| haas-ja-dialogue | haas-ja-dialogue | アプリの疑似ストリーミング | 93 / 291 | 98 / 303 | 286 / 328 | 0.005 | 100% |
| speechcpp-haas-ja | speech.cpp（Vulkan） | アプリの疑似ストリーミング | 102 / 265 | 103 / 268 | 283 / 319 | 0.011 | 100% |
| granite | granite | アプリの疑似ストリーミング | 104 / 304 | 105 / 334 | 259 / 304 | 0.018 | 100% |
| haas-ja | haas-ja | アプリの疑似ストリーミング | 105 / 264 | 107 / 268 | 292 / 328 | 0.011 | 100% |
| haas-ja-ternary | 三値圧縮版（PyTorch） | アプリの疑似ストリーミング | 106 / 275 | 110 / 284 | 301 / 338 | 0.028 | 100% |
| sherpa-parakeet-ctc | sherpa-parakeet-ctc | アプリの疑似ストリーミング | 107 / 272 | 115 / 292 | 349 / 404 | 0.018 | 100% |
| sherpa-parakeet-ctc-far-field | sherpa-parakeet-ctc-far-field | アプリの疑似ストリーミング | 110 / 276 | 116 / 289 | 346 / 415 | 0.020 | 100% |
| audiocpp-haas-ja | audio.cpp cfc30b04 | アプリの疑似ストリーミング | 112 / 276 | 114 / 280 | 290 / 335 | 0.011 | 100% |
| crispasr-anime-whisper | CrispASR v0.8.54 | アプリの疑似ストリーミング | 119 / 328 | 177 / 383 | 393 / 458 | 0.157 | 99% |
| speechcpp-kanaria | speech.cpp（Vulkan） | アプリの疑似ストリーミング | 121 / 268 | 122 / 270 | 293 / 336 | 0.015 | 100% |
| sherpa-kanaria | sherpa-onnx（q8・CPU） | アプリの疑似ストリーミング | 125 / 280 | 127 / 282 | 288 / 327 | 0.016 | 100% |
| parakeet-ja-fazon | parakeet-ja-fazon | アプリの疑似ストリーミング | 133 / 317 | 136 / 337 | 288 / 332 | 0.020 | 99% |
| crispasr-haas-ja | CrispASR v0.8.60 | アプリの疑似ストリーミング | 134 / 297 | 135 / 302 | 340 / 388 | 0.011 | 100% |
| crispasr-cohere-transcribe-2-nano | CrispASR v0.8.60 | アプリの疑似ストリーミング | 135 / 288 | 139 / 295 | 344 / 393 | 0.017 | 100% |
| speechcpp-chibi-asr-v2 | speech.cpp v0.21.0（Vulkan） | アプリの疑似ストリーミング | 135 / 307 | 135 / 310 | 296 / 328 | 0.024 | 100% |
| kanaria | 公式の onnxruntime（q8・CPU） | アプリの疑似ストリーミング | 139 / 295 | 141 / 298 | 317 / 356 | 0.015 | 100% |
| kanaria-gpu | 公式の onnxruntime（fp32・GPU） | アプリの疑似ストリーミング | 145 / 299 | 147 / 301 | 311 / 351 | 0.018 | 100% |
| audiocpp-cohere-transcribe | audio.cpp cfc30b04 | アプリの疑似ストリーミング | 147 / 339 | 156 / 434 | 324 / 380 | 0.032 | 100% |
| sherpa-kanaria-gpu | sherpa-onnx（fp32・GPU） | アプリの疑似ストリーミング | 148 / 303 | 149 / 306 | 336 / 386 | 0.018 | 100% |
| speechcpp-reazonspeech-nemo-v2 | speech.cpp（Vulkan） | アプリの疑似ストリーミング | 148 / 357 | 159 / 430 | 320 / 354 | 0.046 | 99% |
| sherpa-reazonspeech-k2 | sherpa-reazonspeech-k2 | アプリの疑似ストリーミング | 150 / 417 | 170 / 600 | 294 / 332 | 0.021 | 100% |
| haas-ja-v1.5 | haas-asr | アプリの疑似ストリーミング | 151 / 376 | 154 / 381 | 298 / 341 | 0.011 | 100% |
| klab-asr | NeMo | アプリの疑似ストリーミング | 151 / 359 | 152 / 361 | 287 / 328 | 0.025 | 100% |
| crispasr-reazonspeech-nemo-v2 | CrispASR v0.8.60 | アプリの疑似ストリーミング | 152 / 368 | 168 / 517 | 314 / 354 | 0.045 | 100% |
| chibi-asr-v2-cpu | PyTorch（公式・CPU） | アプリの疑似ストリーミング | 153 / 324 | 154 / 330 | 338 / 380 | 0.024 | 100% |
| speechcpp-klab-asr | speech.cpp（Vulkan） | アプリの疑似ストリーミング | 154 / 367 | 156 / 374 | 284 / 316 | 0.025 | 100% |
| crispasr-cohere-transcribe-2 | CrispASR v0.8.60 | アプリの疑似ストリーミング | 163 / 319 | 168 / 327 | 418 / 496 | 0.011 | 100% |
| speechcpp-qwen3-asr-0.6b | speech.cpp（Vulkan） | アプリの疑似ストリーミング | 166 / 342 | 169 / 349 | 339 / 393 | 0.047 | 99% |
| sherpa-sensevoice | sherpa-sensevoice | アプリの疑似ストリーミング | 167 / 313 | 170 / 329 | 295 / 332 | 0.042 | 99% |
| parakeet-ctc-1.1b-ja | parakeet-ctc-1.1b-ja | アプリの疑似ストリーミング | 173 / 338 | 181 / 376 | 316 / 368 | 0.039 | 99% |
| crispasr-cohere-transcribe | CrispASR v0.8.60 | アプリの疑似ストリーミング | 174 / 389 | 186 / 478 | 398 / 482 | 0.036 | 100% |
| speechcpp-haas-ja-v1.5 | speech.cpp v0.20.0（Vulkan） | アプリの疑似ストリーミング | 174 / 413 | 176 / 415 | 284 / 319 | 0.011 | 100% |
| crispasr-cohere-asr-ja-v0.1 | CrispASR v0.8.60 | アプリの疑似ストリーミング | 178 / 350 | 179 / 362 | 402 / 509 | 0.015 | 100% |
| crispasr-sensevoice | CrispASR v0.8.54 | アプリの疑似ストリーミング | 178 / 320 | 180 / 324 | 296 / 340 | 0.045 | 99% |
| speechcpp-qwen3-asr-1.7b | speech.cpp（Vulkan） | アプリの疑似ストリーミング | 180 / 361 | 184 / 374 | 400 / 513 | 0.032 | 100% |
| moonshine-streaming-tiny-ja | moonshine-streaming-tiny-ja | アプリの疑似ストリーミング | 185 / 336 | 196 / 341 | 345 / 413 | 0.033 | 99% |
| moonshine-streaming-small-ja | moonshine-streaming-small-ja | アプリの疑似ストリーミング | 189 / 349 | 191 / 354 | 398 / 500 | 0.037 | 99% |
| audiocpp-sensevoice | audio.cpp cfc30b04 | アプリの疑似ストリーミング | 191 / 334 | 193 / 340 | 324 / 364 | 0.045 | 99% |
| haas-ja-v1.5-onnx | onnxruntime（公式・int8・CPU） | アプリの疑似ストリーミング | 192 / 418 | 194 / 421 | 324 / 367 | 0.010 | 100% |
| haas-ja-v1.5-ternary | 三値圧縮版（PyTorch） | アプリの疑似ストリーミング | 198 / 414 | 200 / 420 | 303 / 340 | 0.023 | 99% |
| cohere-transcribe-2-nano | cohere-transcribe-2-nano | アプリの疑似ストリーミング | 199 / 373 | 202 / 389 | 489 / 599 | 0.019 | 100% |
| crispasr-parakeet-ctc-1.1b-ja | CrispASR v0.8.54 | アプリの疑似ストリーミング | 204 / 378 | 211 / 427 | 300 / 356 | 0.063 | 99% |
| hkomi-nano-ja | transformers（PyTorch） | アプリの疑似ストリーミング | 209 / 399 | 211 / 410 | 487 / 659 | 0.014 | 100% |
| crispasr-qwen3-asr-0.6b | CrispASR v0.8.60 | アプリの疑似ストリーミング | 219 / 428 | 224 / 443 | 424 / 574 | 0.049 | 99% |
| haas-ja-v1.5-q4 | 4bit 圧縮版（PyTorch） | アプリの疑似ストリーミング | 219 / 442 | 220 / 446 | 303 / 338 | 0.011 | 100% |
| audiocpp-qwen3-asr-0.6b | audio.cpp cfc30b04 | アプリの疑似ストリーミング | 221 / 406 | 225 / 424 | 433 / 548 | 0.049 | 99% |
| chibi-asr-v2 | PyTorch（公式・GPU） | アプリの疑似ストリーミング | 225 / 421 | 226 / 426 | 490 / 672 | 0.024 | 100% |
| kotoba-whisper-v2.0 | kotoba-whisper-v2.0 | アプリの疑似ストリーミング | 228 / 414 | 232 / 431 | 497 / 633 | 0.026 | 99% |
| anime-whisper | anime-whisper | アプリの疑似ストリーミング | 231 / 401 | 236 / 414 | 492 / 635 | 0.022 | 100% |
| faster-whisper | faster-whisper | アプリの疑似ストリーミング | 240 / 478 | 269 / 524 | 510 / 618 | 0.028 | 100% |
| crispasr-whisper-large-v3-turbo | CrispASR v0.8.54 | アプリの疑似ストリーミング | 251 / 461 | 261 / 487 | 521 / 629 | 0.025 | 100% |
| anime-whisper-faster | anime-whisper-faster | アプリの疑似ストリーミング | 263 / 406 | 268 / 412 | 484 / 583 | 0.022 | 100% |
| faster-whisper-sds | faster-whisper-sds | アプリの疑似ストリーミング | 264 / 420 | 264 / 424 | 503 / 607 | 0.031 | 100% |
| crispasr-lfm2.5-audio-jp | CrispASR v0.8.54 | アプリの疑似ストリーミング | 272 / 1130 | 321 / 2752 | 426 / 531 | 0.864 | 96% |
| moonshine-tiny-ja | moonshine-tiny-ja | アプリの疑似ストリーミング | 325 / 849 | 389 / 1132 | 493 / 755 | 0.064 | 97% |
| chibi-asr-v2-stream-greedy | PyTorch（公式・CPU） | ストリーミング：真のストリーミング（320 ms ずつ・貪欲法） | 457 / 636 | 458 / 637 | 351 / 383 | 0.022 | 99% |
| chibi-asr-v2-stream | PyTorch（公式・CPU） | ストリーミング：真のストリーミング（320 ms ずつ・ビーム幅 8） | 462 / 640 | 462 / 640 | 361 / 393 | 0.018 | 99% |
| speechcpp-parakeet-tdt-ctc-0.6b-ja-dialogue | speech.cpp v0.14.0（Vulkan） | ストリーミング：0.2 秒ごとに頭から | 462 / 2164 | 463 / 2172 | 324 / 354 | 0.017 | 99% |
| nemotron-80ms | sherpa-onnx（int8・80 ms・CPU） | ストリーミング：真のストリーミング | 477 / 619 | 477 / 617 | 476 / 497 | 0.067 | 96% |
| speechcpp-haas-ja | speech.cpp（Vulkan） | ストリーミング：0.2 秒ごとに頭から認識し直す | 492 / 1874 | 492 / 1875 | 324 / 357 | 0.013 | 99% |
| audiocpp-nemotron-streaming | audio.cpp cfc30b04 | ストリーミング：真のストリーミング | 506 / 679 | 506 / 685 | 320 / 353 | 0.053 | 97% |
| fun-asr-mlt-nano | funasr（PyTorch） | アプリの疑似ストリーミング | 512 / 1044 | 524 / 1080 | 1394 / 1808 | 0.011 | 100% |
| speechcpp-haas-ja-dialogue | speech.cpp v0.14.0（Vulkan） | ストリーミング：0.2 秒ごとに頭から | 520 / 2010 | 520 / 2016 | 324 / 357 | 0.011 | 100% |
| speechcpp-parakeet-tdt-ctc-0.6b-ja | speech.cpp（Vulkan） | ストリーミング：0.2 秒ごとに頭から | 522 / 2769 | 521 / 2776 | 324 / 353 | 0.018 | 99% |
| speechcpp-qwen3-asr-0.6b | speech.cpp（Vulkan） | ストリーミング：0.2 秒ごとに頭から | 540 / 1854 | 542 / 1856 | 348 / 388 | 0.046 | 98% |
| parakeet-nemotron-ja | sherpa-onnx（q8・320 ms・CPU） | ストリーミング：真のストリーミング | 566 / 737 | 567 / 739 | 353 / 385 | 0.027 | 98% |
| moonshine-voice-tiny-ja | moonshine-voice（tiny・CPU） | ストリーミング：真のストリーミング。約 0.56 秒ごとに途中の文字 | 581 / 842 | 588 / 847 | 320 / 350 | 0.044 | 98% |
| nemotron-560ms | sherpa-onnx（int8・560 ms・CPU） | ストリーミング：真のストリーミング | 630 / 900 | 630 / 901 | 380 / 434 | 0.070 | 96% |
| nemotron-nemo | NeMo（560 ms・GPU） | ストリーミング：真のストリーミング | 639 / 880 | 639 / 880 | 334 / 369 | 0.048 | 97% |
| nemotron-nemo-dialogue | NeMo（560 ms・GPU） | ストリーミング：真のストリーミング | 640 / 882 | 640 / 888 | 334 / 369 | 0.055 | 97% |
| speechcpp-nemotron-streaming-ja-dialogue | speech.cpp v0.14.0（Vulkan） | ストリーミング：真のストリーミング | 671 / 1001 | 672 / 1003 | 389 / 444 | 0.051 | 97% |
| moonshine-voice-small-ja | moonshine-voice（small・CPU） | ストリーミング：真のストリーミング。約 0.56 秒ごとに途中の文字 | 694 / 960 | 695 / 960 | 344 / 373 | 0.030 | 99% |
| speechcpp-reazonspeech-nemo-v2 | speech.cpp（Vulkan） | ストリーミング：0.2 秒ごとに頭から | 708 / 2992 | 708 / 2995 | 352 / 402 | 0.029 | 98% |
| audiocpp-voxtral-realtime | audio.cpp cfc30b04 | ストリーミング：80 ms ずつ | 764 / 895 | 764 / 900 | 320 / 355 | 0.121 | 89% |
| crispasr-nemotron-streaming | CrispASR v0.8.54 | ストリーミング：真のストリーミング | 843 / 1026 | 843 / 1026 | 369 / 401 | 0.057 | 97% |
| speechcpp-haas-ja-v1.5-chunk80 | speech.cpp v0.20.0（Vulkan） | ストリーミング：真のストリーミング（80 ms ずつ） | 918 / 1049 | 918 / 1049 | 332 / 369 | 0.015 | 99% |
| speechcpp-haas-ja-v1.5-chunk160 | speech.cpp v0.20.0（Vulkan） | ストリーミング：真のストリーミング（160 ms ずつ） | 958 / 1108 | 958 / 1109 | 320 / 370 | 0.015 | 99% |
| haas-ja-v1.5-stream | haas-asr（160 ms・GPU） | ストリーミング：真のストリーミング。右に 0.64 秒待つ | 987 / 1134 | 990 / 1134 | 364 / 413 | 0.020 | 99% |
| haas-ja-v1.5-onnx-stream | onnxruntime（公式・int8・CPU） | ストリーミング：真のストリーミング。右に 0.64 秒待つ | 995 / 1140 | 995 / 1142 | 380 / 446 | 0.013 | 99% |
| audiocpp-haas-ja | audio.cpp cfc30b04 | ストリーミング：2 秒の窓で認識し直す（右に 2 秒待つ） | 2118 / 3331 | 2118 / 3331 | 347 / 378 | 0.011 | 100% |
| crispasr-qwen3-asr-0.6b | CrispASR v0.8.60 | ストリーミング：途中経過なし（終わりを送ってから 1 回認識） | 2173 / 4402 | 2171 / 4402 | 463 / 511 | 0.366 | 97% |
| crispasr-sensevoice | CrispASR v0.8.54 | ストリーミング：途中経過なし（終わりを送ってから 1 回認識） | 2302 / 5282 | 2302 / 5282 | 331 / 362 | 0.032 | 98% |
| audiocpp-sensevoice | audio.cpp cfc30b04 | ストリーミング：窓ごと | 2316 / 5286 | 2316 / 5286 | 341 / 372 | 0.034 | 98% |
| crispasr-haas-ja | CrispASR v0.8.60 | ストリーミング：途中経過なし（終わりを送ってから 1 回認識） | 2339 / 5306 | 2339 / 5306 | 378 / 420 | 0.020 | 98% |
| audiocpp-qwen3-asr-0.6b | audio.cpp cfc30b04 | ストリーミング：既定の 30 秒の窓 | 2428 / 5458 | 2428 / 5458 | 455 / 542 | 0.043 | 97% |

<!-- jsut-asr-tables:end -->


### TTS

<!-- stream-tts-tables:start -->
| モデル | 実行系 | 最初の音 ms（中央値） | 最初の声 ms（中央値 / 平均） | 全部届くまで ms（平均） | 比べる：ストリーミングなし ms | 注 |
|---|---|---:|---:|---:|---:|---|
| VOICEVOX（四国めたん） | voicevox_core 0.17.1（v2 の VVM） | 45 | 45 / 46 | 141 | 66 | 逐次に届く・ストリーミング対応（0.17.1 から） |
| Supertonic 3 | audio.cpp v0.9.9 | 63 | 63 / 65 | 65 | 79 | ほぼまとめて届く |
| Supertonic 3 | CrispASR v0.8.61 | 161 | 161 / 167 | 167 | 188 | ほぼまとめて届く |
| Irodori-TTS v4 Small | speech.cpp（Vulkan） | 618 | 618 / 622 | 770 | 791 | ほぼまとめて届く |
| Irodori-TTS v4 Small | audio.cpp v0.9.9 | 380 | 380 / 385 | 732 | 463 | ほぼまとめて届く |
| Irodori-TTS v5 Small | speech.cpp v0.16.0（Vulkan） | 684 | 684 / 663 | 783 | 833 | ほぼまとめて届く・同じキャプション・40 ステップ |
| Irodori-TTS v5 Small MF（クローン） | speech.cpp v0.16.0（Vulkan） | 90 | 90 / 89 | 180 | 224 | 逐次に届く・Q8_0 |
| Irodori-TTS v5 Small PDD（DeNA・クローン） | speech.cpp 4-step（v0.19.0・Vulkan） | 87 | 87 / 88 | 180 | 199 | 逐次に届く・Q8_0 |
| Irodori-TTS v5 Small PDD（DeNA・クローン） | speech.cpp 4-step + w768（v0.19.0・Vulkan） | 80 | 80 / 81 | 128 | 146 | ほぼまとめて届く・Q8_0 |
| Irodori-TTS v5 Small PDD（DeNA・クローン） | speech.cpp 4-step + w768・声を文章で指定（v0.19.0・Vulkan） | 81 | 81 / 81 | 129 | 149 | ほぼまとめて届く・Q8_0・参照音声なし（声が違うので、UTMOS はほかの行と比べられない） |
| Irodori-TTS v5 Small PDD（DeNA・クローン） | speech.cpp 4-step + w384（v0.19.0・Vulkan） | 78 | 78 / 79 | 108 | 124 | ほぼまとめて届く・Q8_0 |
| Irodori-TTS v5 Small PDD（DeNA・クローン） | speech.cpp 2-step（v0.19.0・Vulkan） | 59 | 59 / 61 | 154 | 171 | 逐次に届く・Q8_0 |
| Irodori-TTS v5 Small PDD（DeNA・クローン） | speech.cpp 2-step + w384（v0.19.0・Vulkan） | 47 | 47 / 49 | 77 | 93 | ほぼまとめて届く・Q8_0 |
| Irodori-TTS v4.1 Small MF | speech.cpp（Vulkan） | 109 | 110 / 100 | 209 | 214 | 逐次に届く・最初の声の平均は、測るたびに 79〜113 ms とばらつく |
| Irodori-TTS v4.1 Small MF | audio.cpp v0.9.9 | 141 | 141 / 143 | 490 | 222 | 逐次に届く |
| Irodori-TTS v4.1 Anime | audio.cpp v0.9.9 | 383 | 383 / 385 | 736 | 462 | ほぼまとめて届く |
| Irodori-TTS Large | speech.cpp（Vulkan） | 1501 | 1501 / 1573 | 1754 | 1706 | ほぼまとめて届く |
| Irodori-TTS 500M v3 | audio.cpp v0.9.9 | 326 | 326 / 336 | 678 | 409 | 逐次に届く |
| Irodori-TTS 500M v3 | CrispASR v0.8.54 | 2111 | 2111 / 2216 | 2217 | 2255 | ほぼまとめて届く |
| Irodori-TTS 600M v3 VoiceDesign | audio.cpp v0.9.9 | 340 | 340 / 350 | 696 | 423 | ほぼまとめて届く |
| Irodori-TTS 600M v3 VoiceDesign | CrispASR v0.8.54 | 2136 | 2136 / 2245 | 2247 | 2281 | ほぼまとめて届く・Q4_K |
| Qwen3-TTS 0.6B Base（クローン） | audio.cpp v0.9.9 | 54 | 184 / 159 | 694 | 625 | 逐次に届く |
| Qwen3-TTS 0.6B Base（クローン） | CrispASR v0.8.61 | 131 | 131 / 136 | 822 | 684 | 逐次に届く |
| Qwen3-TTS 0.6B CustomVoice（Ono_Anna） | speech.cpp（Vulkan） | 17 | 95 / 112 | 657 | 672 | 逐次に届く |
| Qwen3-TTS 0.6B CustomVoice（Ono_Anna） | CrispASR v0.8.54 | 125 | 125 / 149 | 1223 | 944 | 逐次に届く |
| Qwen3-TTS 1.7B Base（クローン） | audio.cpp v0.9.9 | 59 | 120 / 135 | 711 | 656 | 逐次に届く |
| Qwen3-TTS 1.7B Base（クローン） | CrispASR v0.8.54 | 147 | 147 / 155 | 812 | 701 | 逐次に届く |
| Qwen3-TTS 1.7B CustomVoice（Ono_Anna） | speech.cpp（Vulkan） | 25 | 40 / 40 | 673 | 707 | 逐次に届く |
| Qwen3-TTS 1.7B CustomVoice（Ono_Anna） | audio.cpp v0.9.9 | 26 | 85 / 86 | 858 | 754 | 逐次に届く |
| Qwen3-TTS 1.7B CustomVoice（Ono_Anna） | CrispASR v0.8.54 | 136 | 136 / 136 | 1084 | 880 | 逐次に届く |
| OmniVoice | audio.cpp v0.9.9 | 395 | 395 / 416 | 418 | 435 | ほぼまとめて届く |
| OmniVoice | CrispASR v0.8.54 | 556 | 556 / 586 | 587 | 611 | ほぼまとめて届く |
| CosyVoice3 0.5B（クローン・カタカナで入力） | CosyVoice（公式・PyTorch） | 3130 | 3130 / 3349 | 3420 | 3366 | ほぼまとめて届く。20 文で測定 |
| CosyVoice3 0.5B（クローン・カタカナで入力） | CrispASR v0.8.54 | 485 | 485 / 526 | 526 | 555 | ほぼまとめて届く・LLM は Q4_K |
| MOSS-TTS-Nano（クローン） | audio.cpp v0.9.9 | 16 | 18 / 19 | 296 | 204 | 逐次に届く |
| MOSS-TTS-Local v1.5（クローン） | CrispASR v0.8.54 | 1397 | 1397 / 1435 | 1436 | 1462 | ほぼまとめて届く |
| VoxCPM2（クローン） | audio.cpp v0.9.9 | 56 | 56 / 81 | 614 | 588 | 逐次に届く |
| VoxCPM2（クローン） | CrispASR v0.8.61 | 1619 | 1619 / 1661 | 1662 | 1749 | ほぼまとめて届く |
| MioTTS | CrispASR v0.8.54 | 1286 | 1286 / 1412 | 1413 | 1438 | ほぼまとめて届く・0.6B・温度 0.8 |
| Confucius4-TTS（クローン） | audio.cpp v0.9.9 | 2421 | 2421 / 2611 | 2616 | 2625 | ほぼまとめて届く |
| Confucius4-TTS（クローン） | CrispASR v0.8.54 | 26071 | 26071 / 28186 | 28187 | 28247 | ほぼまとめて届く。20 文で測定 |
| Fish Audio S2 Pro（クローン） | audio.cpp v0.9.9 | 109 | 109 / 109 | 1873 | 1685 | 逐次に届く |
| Higgs Audio TTS 3 4B（クローン） | audio.cpp v0.9.9 | 193 | 260 / 241 | 936 | 917 | 逐次に届く |
| GPT-SoVITS v2ProPlus（クローン） | GPT-SoVITS（PyTorch） | 219 | 219 / 279 | 844 | 983 | 逐次に届く |
| Qwen3-TTS 1.7B VoiceDesign（声を文章で指定） | audio.cpp v0.9.9 | 27 | 28 / 57 | 1065 | 917 | 逐次に届く・説明：落ち着いた若い女性の声 |
| Pokka 1.0（付属の声 ja-f） | pokka-tts（Rust・WebGPU） | 89 | 89 / 89 | 294 | 297 | 逐次に届く・q8 |
| Pokka 1.0（付属の声 ja-f） | pokka-tts（Rust・CPU 8 スレッド） | 133 | 133 / 134 | 513 | 563 | 逐次に届く・q8 |
| Pokka Mini（付属の声 ja-f） | pokka-tts（Rust・WebGPU） | 23 | 23 / 23 | 132 | 141 | 逐次に届く・q8 |
| Pokka Mini（付属の声 ja-f） | pokka-tts（Rust・CPU 8 スレッド） | 31 | 31 / 32 | 148 | 160 | 逐次に届く・q8 |
| Hojo-TTS-Light-V2-ja（クローン） | 公式の PyTorch・拡散 4 回 | 53 | 61 / 61 | 373 | 376 | 逐次に届く |
| Hojo-TTS-Light-V2-ja（クローン） | 公式の PyTorch・拡散 1 回（既定。CPU は ONNX） | 50 | 54 / 54 | 236 | 240 | 逐次に届く・CPU での最初の声は 666 ms |
| LFM2.5-Audio-1.5B-JP（TTS） | audio.cpp v0.9.9 | 25 | 69 / 71 | 386 | 371 | 逐次に届く |
| ZONOS3-Mini | audio.cpp v0.9.9 | 65 | 98 / 109 | 270 | 247 | 逐次に届く |
| Phonon 40M ja（付属の声） | ptts（Rust・CPU 8 スレッド） | 21 | 21 / 22 | 247 | 260 | 逐次に届く・q8 |
| mame-tts（付属の声） | 公式の JavaScript（Node.js・CPU 1 スレッド） | 7 | 7 / 8 | 73 | 74 | 逐次に届く・声 yamato |
| Pocket TTS ja（CC BY 版・声 female_03） | pocket-tts（PyTorch・CPU 8 スレッド） | 40 | 40 / 40 | 589 | 606 | 逐次に届く・6 層 |
| Pocket TTS ja（CC BY 版・声 female_03） | pocket-tts（PyTorch・CPU 8 スレッド） | 106 | 106 / 107 | 1597 | 1554 | 逐次に届く・24 層 |

<!-- stream-tts-tables:end -->

## LLM

同じ GGUF を LM Studio（中の llama.cpp）と公式の llama.cpp（`llama-server`、CUDA 版と Vulkan 版）で動かした
（[llm/scripts/bench_runtimes.py](llm/scripts/bench_runtimes.py)。測り方は [LLM のページ](llm/2026-11-lmstudio.md) と同じ）。

<!-- llm-tables:start -->
| モデル | 実行系 | TTFT 中央値 / 最悪 ms | tok/s 短い返事 | tok/s 長めの返事 |
|---|---|---:|---:|---:|
| elyza-shortcut-1.0-qwen-7b | LM Studio | 29 / 54 | 104 | 101 |
| elyza-shortcut-1.0-qwen-7b | llama.cpp（CUDA） | 36 / 2348 | 102 | 96 |
| elyza-shortcut-1.0-qwen-7b | llama.cpp（Vulkan） | 44 / 783 | 110 | 116 |
| gemma-4-26b-a4b-it-japanese-64e | LM Studio | 67 / 106 | 126 | 133 |
| gemma-4-26b-a4b-it-japanese-64e | llama.cpp（CUDA） | 80 / 5844 | 124 | 133 |
| gemma-4-26b-a4b-it-japanese-64e | llama.cpp（Vulkan） | 78 / 607 | 120 | 122 |
| lfm2.5-1.2b-jp-202606 | LM Studio | 38 / 39 | 367 | 318 |
| lfm2.5-1.2b-jp-202606 | llama.cpp（CUDA） | 30 / 36 | 371 | 326 |
| lfm2.5-1.2b-jp-202606 | llama.cpp（Vulkan） | 30 / 36 | 378 | 381 |
| llm-jp-4-8b-instruct | LM Studio | 66 / 78 | 128 | 93 |
| llm-jp-4-8b-instruct | llama.cpp（CUDA） | 66 / 73 | 119 | 94 |
| llm-jp-4-8b-instruct | llama.cpp（Vulkan） | 74 / 294 | 124 | 102 |
| llm-jp-4.1-8b-thinking | llama.cpp（CUDA） | 505 / 555 | 75 | 76 |
| llm-jp-4.1-8b-thinking | llama.cpp の llm-jp fork（CUDA・考える強さ low） | 504 / 524 | 74 | 73 |
| qwen3.5-9b | LM Studio | 82 / 98 | 84 | 80 |
| qwen3.5-9b | llama.cpp（CUDA） | 78 / 86 | 82 | 82 |
| qwen3.5-9b | llama.cpp（Vulkan） | 90 / 102 | 79 | 79 |

<!-- llm-tables:end -->

## 測らなかったもの

- IndexTTS2 / 2.5：日本語に対応していない
- Kokoro・ZONOS v0.1：CrispASR と audio.cpp では日本語を読めない
- Qwen3-TTS のクローン（speech.cpp）：クローンできる Base 版が配布されていない
- VibeVoice-ASR：長い録音向けで、短い発話では英語の文などを出す
- Granite Speech 5.0 TurboCTC（audio.cpp）：日本語に対応する前の重みしかない

## 測り方

- PC：[benchmarks/README.md](README.md) のもの（RTX 5070 Ti Laptop・Core Ultra 9 275HX）。AC 電源・電源プラン「高パフォーマンス」
- 測定日：速さ（GPU・CPU）、ストリーミング、TTS の読みの CER と UTMOS は 2026-12-24〜27（GPU は [クロックを固定](README.md#gpu-のクロックの固定)。WSL2 の irodori-cpu だけは前の値）。4 つの評価データでの ASR の精度・メモリ・読み込み時間は 2026-11-17〜22 と、モデルを足した日。日付は [CHANGELOG](../CHANGELOG.md)
- 実行系の入れ方：[docs/runtimes.md](../docs/runtimes.md)。モデルの名前と立ち上げ方：[runtimes/catalog.py](../runtimes/catalog.py)
- 表と、各モデルの「最も速いのは」の文は、結果の JSON から [make_runtime_page.py](make_runtime_page.py) で作る。「精度が落ちない」は、この 100 発話と 4 つの評価データ（測ったものだけ）のどれでも、CER が表の先頭の構成の +0.015 以内。TTS は、最も正確な構成の +0.015 以内（CER が大きいモデルは 1 割以内）。20 文だけで測った構成があるモデルでは、同じ 20 文どうしでも比べる

**ASR**（[asr/scripts/eval_asr.py](asr/scripts/eval_asr.py)）
- 速さ：`timing100`（ReazonSpeech 40・Common Voice 30・FLEURS 30 発話、平均 8.5 秒。[ASR の速さのページ](asr/2026-11-timing.md) と同じ）を 1 発話ずつ
  認識し、認識し終えるまでの平均。GPU と CPU（8 スレッド）。speech.cpp は新しい長さの音声で GPU のシェーダーを作り直すので、
  100 発話をすべて 1 回通してから測った（ほかは 3 発話でウォームアップ）
- 精度：同じ 100 発話の、読み（カナ）で比べた CER。もっと多い発話での精度は [ASR の精度のページ](asr/2026-11-3sets.md)
- メモリ：`timing100` の最長 10 発話（18〜24 秒）を認識したときの最大。GPU は読み込む前からの増え方（nvidia-smi の GPU 全体の使用量）、
  RAM は測定の処理とサーバーなどの子プロセスの合計。読み込み時間はモデルを取ってきたあとの 2 回目の読み込み

**TTS**（[tts/scripts/bench_tts.py](tts/scripts/bench_tts.py)・[tts/scripts/score_tts.py](tts/scripts/score_tts.py)）
- 速さ：1 文ずつ合成し、作り終えるまでの平均（ストリーミングは使わない）。GPU・CPU（8 スレッド）とも [100 文](tts/sentences_ja_100.tsv)。「20 文で測定」の行は、時間がかかるので先頭の 20 文だけ（[TTS のページ](tts/2026-11-tts.md) と同じ文）
- 精度：速さを測ったときの音声を 3 つの ASR で書き起こした読みの CER の中央値（同じページの方法）。声の自然さの評価ではない
- 声：声を選べるモデルは同じ声（Qwen3-TTS CustomVoice は Ono_Anna、Supertonic 3 は F1）。参照音声で声をクローンするモデルは、
  すべて同じ参照音声（Common Voice の 1 発話・5.5 秒、[data/voices](../data/voices/README.md)）
- メモリと読み込み時間：3 文（最短・中間・最長）を合成したときの最大
- 最初の声：速さと同じ文をストリーミングで要求し、振幅が 1% を超える音が届くまでの中央値（先頭の無音を除く。[ストリーミング](#ストリーミング)）
- UTMOS：自然さの推定（UTMOS22 strong、1〜5）の、同じ音声での平均（[tts/scripts/quality_tts.py](tts/scripts/quality_tts.py)）。
  英語の読み上げで学習した推定器なので、日本語では値そのものより比べ合いに使う
- 話者の近さ：参照音声との話者ベクトル（microsoft/wavlm-base-plus-sv）のコサイン類似度。参照音声でクローンするモデルだけ
