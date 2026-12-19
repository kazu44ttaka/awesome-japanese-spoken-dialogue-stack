# 同じモデルを実行系ごとに比べる

同じモデルでも、動かす実行系（推論のライブラリ）で速さ・精度・メモリが変わる。日本語の ASR と TTS を、元の実装と
[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)・[faster-whisper](https://github.com/SYSTRAN/faster-whisper)・[CrispASR](https://github.com/CrispStrobe/CrispASR)・[audio.cpp](https://github.com/0xShug0/audio.cpp)・[speech.cpp](https://github.com/nyosegawa/speech.cpp) で、同じ PC・同じ入力で測った。

**[ASR](#asr)** ・ **[TTS](#tts)** ・ **[ストリーミング](#ストリーミング)** ・ **[LLM](#llm)** ・ [測り方](#測り方)

## どれを選ぶか

- **GPU で LLM 型のモデル（Qwen3-ASR・Qwen3-TTS など）**：ggml の実行系。元の実装の数倍〜十数倍速い
- **CPU だけ**：まず sherpa-onnx（int8）
- **GPU メモリを減らしたい**：speech.cpp。Haas-ja なら 0.8 GB（元の実装は 3.7 GB）
- **話している途中から文字を出したい**：速いモデルの疑似ストリーミング。真のストリーミングより早く文字が出る
- **TTS の最初の声を早く出したい**：Qwen3-TTS などを audio.cpp か speech.cpp でストリーミング。100 ms 以下
- **LLM**：どの実行系でもほぼ同じ。公式の llama.cpp は、たまに最初の文字まで数秒かかる

気をつけること

- **CrispASR の ReazonSpeech NeMo v2・Parakeet TDT-CTC は精度が落ちる。** 発話の前後の小さな別の声まで書き起こすことがある。Haas-ja は 0.8.60 で直り、元の実装と同じ精度になった
- **自然さの推定値（UTMOS）は、同じモデルなら実行系でほとんど変わらない**
- 1 回の測定なので、数 % の差は気にしない。ほかの注意は [比べるときの注意](README.md#比べるときの注意)

## ASR

最初の表は、精度が落ちない中で最も速い実行系。その下にモデルごとの表がある。「—」は測っていないか、動かなかったもの。

<!-- asr-tables:start -->
| モデル | GPU で最速 | CPU で最速 |
|---|---|---|
| Haas-ja v1.0 | haas-asr（42 ms） | speech.cpp（314 ms） |
| Haas-ja v1.5 | haas-asr（45 ms） | 4bit 圧縮版（288 ms） |
| Haas-ja v1.0 対話版（DeNA） | speech.cpp（45 ms） | speech.cpp（332 ms） |
| ReazonSpeech NeMo v2 | speech.cpp（98 ms） | speech.cpp（506 ms） |
| Parakeet TDT-CTC 0.6B ja | speech.cpp（42 ms） | sherpa-onnx（180 ms） |
| Parakeet TDT-CTC 0.6B ja 対話版（DeNA） | speech.cpp（43 ms） | speech.cpp（333 ms） |
| Parakeet CTC 1.1B ja | NeMo（68 ms） | NeMo（533 ms） |
| Qwen3-ASR 0.6B | speech.cpp（95 ms） | speech.cpp（826 ms） |
| Qwen3-ASR 1.7B | speech.cpp（165 ms） | speech.cpp（2.3 秒） |
| Qwen3-ASR 1.7B ja-anime | CrispASR（239 ms） | CrispASR（2.3 秒） |
| Fun-ASR-Nano-2512 | CrispASR（122 ms） | CrispASR（741 ms） |
| Fun-ASR-MLT-Nano-2512 | funasr（639 ms） | funasr（1.8 秒） |
| SenseVoiceSmall | sherpa-onnx（41 ms） | sherpa-onnx（89 ms） |
| Cohere Transcribe | audio.cpp（102 ms） | sherpa-onnx（780 ms） |
| Cohere Transcribe 2 | CrispASR（176 ms） | CrispASR（767 ms） |
| Cohere Transcribe 2 Nano | CrispASR（109 ms） | CrispASR（231 ms） |
| Cohere ASR ja v0.1 | CrispASR（162 ms） | CrispASR（1.4 秒） |
| Granite 4.0 1B Speech | transformers（1.2 秒） | transformers（5.2 秒） |
| Granite 4.1 2B Speech | CrispASR（450 ms） | CrispASR（2.5 秒） |
| Voxtral Mini 4B Realtime | CrispASR（1.3 秒） | — |
| Nemotron 3.5 ASR streaming 0.6B | NeMo（475 ms） | NeMo（2.0 秒） |
| Nemotron 3.5 ASR streaming 0.6B ja 対話版（DeNA） | speech.cpp（150 ms） | speech.cpp（656 ms） |
| Nemotron 3.5 ASR streaming ja v0.1（Parakeet） | sherpa-onnx（1.4 秒） | sherpa-onnx（846 ms） |
| Kanaria v1.0（Parakeet） | sherpa-onnx（53 ms） | sherpa-onnx（85 ms） |
| KLab-ASR v1.0 | NeMo（38 ms） | speech.cpp（286 ms） |
| parakeet-ja-fazon | NeMo（46 ms） | NeMo（348 ms） |
| Whisper large-v3-turbo | CrispASR（195 ms） | transformers（6.5 秒） |
| LFM2.5-Audio-1.5B-JP | audio.cpp（143 ms） | audio.cpp（1.3 秒） |
| chibi-asr（Simulacra） | chibi-asr（263 ms） | chibi-asr（425 ms） |
| Moonshine tiny-ja | transformers（235 ms） | transformers（187 ms） |
| Moonshine base-ja | transformers（321 ms） | transformers（330 ms） |
| Moonshine Streaming small-ja | transformers（164 ms） | transformers（353 ms） |
| Moonshine Streaming tiny-ja | transformers（125 ms） | transformers（100 ms） |
| anime-whisper | faster-whisper（159 ms） | faster-whisper（3.4 秒） |

### Haas-ja v1.0

**精度が落ちない中で最も速いのは、GPU は haas-asr（42 ms）、CPU は speech.cpp（314 ms）。** 元の実装・speech.cpp・audio.cpp の GPU は同じ速さ。メモリは speech.cpp が最も少ない。非公式の三値圧縮版は、ファイルが小さいだけで精度が落ち、速くもならない。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| haas-asr（PyTorch・NeMo） | 42 | — | 0.015 | 15.2 | 3.7 | 3.4 |  |
| speech.cpp（Vulkan） | 43 | 314 | 0.015 | 0.5 | 0.8 | 0.2 |  |
| audio.cpp | 42 | 552 | 0.015 | 2.7 | 2.0 | 2.2 |  |
| CrispASR v0.8.60 | 132 | 523 | 0.016 | 1.0 | 1.2 | 0.8 |  |
| 三値圧縮版（PyTorch） | 70 | 309 | 0.046 | 3.3 | 1.5 | 2.7 | 非公式。ファイルは 167 MB だが、読み込むと元の大きさに展開される |

### Haas-ja v1.5

**精度が落ちない中で最も速いのは、GPU は haas-asr（45 ms）、CPU は 4bit 圧縮版（288 ms）。** GPU の速さは v1.0 と同じで、会話の精度がはっきり上がった。非公式の 4bit 圧縮版は、精度がほぼ同じで GPU メモリが半分以下。三値圧縮版は、会話で何も出さないことが多い。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| haas-asr（PyTorch・NeMo） | 45 | 348 | 0.048 | 16.1 | 3.9 | 3.5 |  |
| 4bit 圧縮版（PyTorch） | 72 | 288 | 0.047 | 3.8 | 1.5 | 2.6 | 非公式。ファイルは 339 MB |
| 三値圧縮版（PyTorch） | 69 | 284 | 0.055 | 3.8 | 1.5 | 2.7 | 非公式。ファイルは 176 MB |

### Haas-ja v1.0 対話版（DeNA）

**精度が落ちない中で最も速いのは、GPU・CPU とも speech.cpp（45 ms・332 ms）。** 速さは元の版と同じ。会話では短い相づちを落とすことが増え、元の版より少し悪い。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| haas-asr（PyTorch・NeMo） | 45 | — | 0.020 | 25.1 | 4.9 | 3.5 |  |
| speech.cpp v0.14.0（Vulkan） | 45 | 332 | 0.019 | 0.5 | 0.8 | 0.2 |  |

### ReazonSpeech NeMo v2

**精度が落ちない中で最も速いのは、GPU・CPU とも speech.cpp（98 ms・506 ms）。** speech.cpp にすると、精度は同じまま NeMo の 3 倍以上速い。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| NeMo | 300 | 618 | 0.021 | 15.8 | 4.9 | 3.3 |  |
| speech.cpp（Vulkan） | 98 | 506 | 0.021 | 0.5 | 0.8 | 0.2 |  |
| CrispASR v0.8.60 | 129 | 855 | 0.055 | 1.0 | 1.0 | 0.9 | 前後の小さな別の声まで書き起こすことがある |

### Parakeet TDT-CTC 0.6B ja

**精度が落ちない中で最も速いのは、GPU は speech.cpp（42 ms）、CPU は sherpa-onnx（180 ms）。** 話している途中の文字が最も早く出る（疑似ストリーミング）。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| NeMo | 45 | 346 | 0.033 | 19.1 | 5.1 | 3.4 |  |
| sherpa-onnx（int8） | — | 180 | 0.034 | 2.4 | 0.7 | 1.4 |  |
| speech.cpp（Vulkan） | 42 | 310 | 0.034 | 0.5 | 0.7 | 0.2 |  |
| CrispASR v0.8.60 | 78 | 702 | 0.070 | 1.0 | 1.0 | 0.9 | 前後の小さな別の声まで書き起こすことがある |

### Parakeet TDT-CTC 0.6B ja 対話版（DeNA）

**精度が落ちない中で最も速いのは、GPU・CPU とも speech.cpp（43 ms・333 ms）。** 速さは元の版と同じ。会話では短い相づちを落とすことが増え、元の版より少し悪い。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| NeMo | 45 | 348 | 0.026 | 30.8 | 5.1 | 3.4 |  |
| speech.cpp v0.14.0（Vulkan） | 43 | 333 | 0.026 | 0.5 | 0.8 | 0.2 |  |

### Parakeet CTC 1.1B ja

**精度が落ちない中で最も速いのは、GPU・CPU とも NeMo（68 ms・533 ms）。** CrispASR 向けに配布されている GGUF は別の版からの変換とみられ、精度が大きく悪い。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| NeMo | 68 | 533 | 0.054 | 26.5 | 8.3 | 4.9 |  |
| CrispASR | 67 | 539 | 0.182 | 1.0 | 1.7 | 1.3 | ギャルゲーの音声の版から変換された GGUF とみられる |

### Qwen3-ASR 0.6B

**精度が落ちない中で最も速いのは、GPU・CPU とも speech.cpp（95 ms・826 ms）。** LLM 型なので、ggml の実行系で大きく速くなる。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| qwen-asr（PyTorch） | 716 | 1600 | 0.098 | 12.8 | 2.0 | 2.5 |  |
| sherpa-onnx（int8） | — | 916 | 0.116 | 3.7 | 3.3 | 2.4 |  |
| speech.cpp（Vulkan） | 95 | 826 | 0.100 | 1.0 | 1.4 | 0.3 |  |
| audio.cpp | 210 | 1228 | 0.102 | 1.2 | 2.3 | 0.9 |  |
| CrispASR v0.8.60 | 213 | 1169 | 0.098 | 1.0 | 2.5 | 1.0 |  |

### Qwen3-ASR 1.7B

**精度が落ちない中で最も速いのは、GPU・CPU とも speech.cpp（165 ms・2.3 秒）。** LLM 型なので、ggml の実行系で大きく速くなる。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| qwen-asr（PyTorch） | 933 | 4869 | 0.086 | 14.0 | 4.6 | 4.1 |  |
| speech.cpp（Vulkan） | 165 | 2321 | 0.082 | 1.5 | 2.6 | 0.2 |  |
| audio.cpp | 280 | 2876 | 0.081 | 2.7 | 3.5 | 1.9 |  |
| CrispASR | 274 | 2759 | 0.085 | 2.5 | 4.2 | 2.5 |  |

### Qwen3-ASR 1.7B ja-anime

**GPU・CPU とも CrispASR（239 ms・2.3 秒）。**

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| CrispASR v0.8.60 | 239 | 2267 | 0.093 | 2.5 | 4.2 | 2.5 |  |

### Fun-ASR-Nano-2512

**精度が落ちない中で最も速いのは、GPU・CPU とも CrispASR（122 ms・741 ms）。** audio.cpp と sherpa-onnx は、元の実装より精度が落ちる。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| funasr（PyTorch） | 640 | 1727 | 0.056 | 38.9 | 3.4 | 4.3 |  |
| sherpa-onnx | 902 | 851 | 0.070 | 7.1 | 6.4 | 1.6 |  |
| audio.cpp | 267 | 1286 | 0.074 | 3.7 | 2.1 | 2.1 |  |
| CrispASR v0.8.60 | 122 | 741 | 0.056 | 1.0 | 1.7 | 1.0 |  |

### Fun-ASR-MLT-Nano-2512

**精度が落ちない中で最も速いのは、GPU・CPU とも funasr（639 ms・1.8 秒）。** CrispASR は GPU で 4 倍速いが、途中で落ちることがあり、会話の精度も落ちる。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| funasr（PyTorch） | 639 | 1755 | 0.026 | 39.0 | 3.5 | 4.3 |  |
| CrispASR v0.8.54 | 159 | 1277 | 0.038 | 2.5 | — | — | GPU では途中で落ちることがある（v0.8.60 でも） |

### SenseVoiceSmall

**精度が落ちない中で最も速いのは、GPU・CPU とも sherpa-onnx（41 ms・89 ms）。**

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| sherpa-onnx | 41 | 89 | 0.084 | 1.7 | 2.2 | 1.3 |  |
| audio.cpp | 99 | 178 | 0.102 | 0.7 | 0.5 | 0.7 |  |
| CrispASR | 59 | 232 | 0.085 | 0.5 | 0.5 | 0.6 |  |

### Cohere Transcribe

**精度が落ちない中で最も速いのは、GPU は audio.cpp（102 ms）、CPU は sherpa-onnx（780 ms）。**

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| sherpa-onnx（int8） | — | 780 | 0.018 | 6.7 | 2.7 | 3.0 |  |
| audio.cpp | 102 | 1472 | 0.018 | 2.7 | 3.6 | 3.1 |  |
| CrispASR v0.8.60 | 161 | 815 | 0.018 | 1.0 | 1.8 | 1.2 | Q4_K |

### Cohere Transcribe 2

**精度が落ちない中で最も速いのは、GPU・CPU とも CrispASR（176 ms・767 ms）。** CrispASR は約 2 倍速い。精度は PyTorch と同じで、0.8.60 からは同じ句を繰り返す暴走も減った。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| transformers（PyTorch） | 407 | 1297 | 0.014 | 11.1 | 4.6 | 4.7 |  |
| CrispASR v0.8.60 | 176 | 767 | 0.015 | 1.5 | 2.7 | 1.8 |  |

### Cohere Transcribe 2 Nano

**精度が落ちない中で最も速いのは、GPU・CPU とも CrispASR（109 ms・231 ms）。** CrispASR は約 2 倍速く、CPU でも使える速さ。精度は PyTorch と同じで、0.8.60 からは同じ句を繰り返す暴走も減った。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| transformers（PyTorch） | 228 | 418 | 0.020 | 9.3 | 1.2 | 2.1 |  |
| CrispASR v0.8.60 | 109 | 231 | 0.017 | 0.5 | 1.0 | 0.8 |  |

### Cohere ASR ja v0.1

**GPU・CPU とも CrispASR（162 ms・1.4 秒）。**

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| CrispASR v0.8.60 | 162 | 1405 | 0.051 | 1.6 | 2.8 | 2.6 |  |

### Granite 4.0 1B Speech

**精度が落ちない中で最も速いのは、GPU・CPU とも transformers（1.2 秒・5.2 秒）。**

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| transformers | 1166 | 5156 | 0.038 | 9.6 | 4.6 | 4.8 |  |
| CrispASR | 460 | 2657 | 0.052 | 2.5 | 3.3 | 2.6 | Q4_K |

### Granite 4.1 2B Speech

**精度が落ちない中で最も速いのは、GPU・CPU とも CrispASR（450 ms・2.5 秒）。** Plus 版は 2B と同じくらい。NAR 版は日本語に対応していない。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| CrispASR | 480 | 2785 | 0.167 | 2.5 | 3.3 | 2.7 | Q4_K。同じ句をくり返すことがある |
| CrispASR | 450 | 2529 | 0.065 | 2.5 | 3.3 | 2.3 | Plus 版 |
| CrispASR | 333 | 2272 | 0.973 | 2.5 | 3.5 | 2.7 | NAR 版。日本語に非対応（ローマ字の断片を出す） |

### Voxtral Mini 4B Realtime

**精度が落ちない中で最も速いのは、GPU は CrispASR（1.3 秒）。** PyTorch は遅すぎて対話に使えないが、ggml の実行系なら 1.3 秒ほど。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| transformers | 5181 | — | 0.134 | 12.2 | 9.0 | 8.7 |  |
| audio.cpp | 1331 | — | 0.119 | 3.2 | 5.3 | 4.2 |  |
| CrispASR | 1349 | — | 0.119 | 3.0 | 5.6 | 4.2 |  |

### Nemotron 3.5 ASR streaming 0.6B

**精度が落ちない中で最も速いのは、GPU・CPU とも NeMo（475 ms・2.0 秒）。** audio.cpp が飛び抜けて速いが、精度は NeMo より落ちる。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| NeMo | 475 | 1986 | 0.101 | 49.8 | 2.7 | 5.9 |  |
| sherpa-onnx（int8・560 ms） | — | 760 | 0.119 | 2.0 | 0.3 | 1.4 |  |
| sherpa-onnx（int8・80 ms） | — | 4065 | 0.122 | — | — | — |  |
| audio.cpp | 55 | 975 | 0.133 | 1.7 | 1.3 | 1.1 |  |
| CrispASR | 342 | 2360 | 0.125 | 1.0 | 1.8 | 1.3 | F16 |

### Nemotron 3.5 ASR streaming 0.6B ja 対話版（DeNA）

**精度が落ちない中で最も速いのは、GPU・CPU とも speech.cpp（150 ms・656 ms）。** 短い相づちをほとんど落とさなくなり、会話が元の版より大きくよい。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| NeMo | 490 | 1446 | 0.093 | 31.7 | 2.7 | 5.9 |  |
| speech.cpp v0.14.0（Vulkan） | 150 | 656 | 0.093 | 0.5 | 0.7 | 0.2 |  |

### Nemotron 3.5 ASR streaming ja v0.1（Parakeet）

**GPU・CPU とも sherpa-onnx（1.4 秒・846 ms）。** 会話の精度は、真のストリーミングのモデルで最もよい。配布が CPU 向けの q8 だけなので、GPU ではかえって遅い。配布の ONNX は [このスクリプト](asr/scripts/make_parakeet_nemotron_ja_sherpa.py) で sherpa-onnx 用に写す。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| sherpa-onnx（q8・320 ms） | 1431 | 846 | 0.082 | 3.5 | 0.4 | 1.6 | 配布の ONNX を sherpa-onnx 用に写した |

### Kanaria v1.0（Parakeet）

**精度が落ちない中で最も速いのは、GPU・CPU とも sherpa-onnx（53 ms・85 ms）。** CPU でも GPU とあまり変わらない速さ。GPU メモリを減らすなら speech.cpp（0.4 GB）だが、CPU では sherpa-onnx の 3 分の 1 の速さ。公式と sherpa-onnx では、q8 のとき 100 発話中 13 で文字が変わる（ONNX Runtime の版による計算の差。fp32 なら同じ）。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| 公式の onnxruntime（CPU は q8・GPU は fp32） | 92 | 111 | 0.051 | 1.9 | 2.3 | 1.5 |  |
| sherpa-onnx（CPU は q8・GPU は fp32） | 53 | 85 | 0.057 | 1.9 | 2.3 | 1.4 | ONNX Runtime 1.28 |
| speech.cpp v0.18.1（Vulkan） | 60 | 257 | 0.054 | 0.5 | 0.4 | 0.3 |  |

### KLab-ASR v1.0

**精度が落ちない中で最も速いのは、GPU は NeMo（38 ms）、CPU は speech.cpp（286 ms）。** Haas-ja と同じくらい速く、会話ではずっと正確。speech.cpp は精度が NeMo と同じで、GPU メモリは 5.1 → 0.8 GB。非商用。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| NeMo | 38 | 310 | 0.022 | 14.8 | 4.9 | 3.4 |  |
| speech.cpp v0.18.1（Vulkan） | 40 | 286 | 0.022 | 0.5 | 0.7 | 0.2 |  |

### parakeet-ja-fazon

**GPU・CPU とも NeMo（46 ms・348 ms）。** 短い発話に聞こえない文を足すことがあり、どの評価データでも元のモデルより悪い。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| NeMo | 46 | 348 | 0.138 | 20.2 | 5.1 | 3.5 | Parakeet TDT-CTC 0.6B ja を配信の雑談で追加学習 |

### Whisper large-v3-turbo

**精度が落ちない中で最も速いのは、GPU は CrispASR（195 ms）、CPU は transformers（6.5 秒）。** faster-whisper はさらに速い（GPU 180 ms・CPU 3.5 秒）が、CER が少し悪い。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| transformers | 334 | 6513 | 0.036 | 6.1 | 2.2 | 2.3 |  |
| faster-whisper（CTranslate2） | 180 | 3470 | 0.055 | 1.8 | 2.3 | 1.0 |  |
| CrispASR | 195 | 10514 | 0.049 | 1.5 | 2.0 | 0.6 | whisper.cpp の ggml |

### LFM2.5-Audio-1.5B-JP

**精度が落ちない中で最も速いのは、GPU・CPU とも audio.cpp（143 ms・1.3 秒）。** CrispASR は同じ句をくり返すので、使うなら audio.cpp。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| CrispASR | 196 | — | 0.329 | 1.5 | 2.3 | 1.4 | Q5_K。同じ句をくり返すことがある |
| audio.cpp | 143 | 1273 | 0.076 | 1.2 | 1.7 | 0.6 | Q8_0。CrispASR のような繰り返しは出ない |

### chibi-asr（Simulacra）

**精度が落ちない中で最も速いのは、GPU・CPU とも chibi-asr（263 ms・425 ms）。** 公式の標準の使い方では、時間の 9 割近くが仕上げのビームサーチ（GPU で 260 ms のうち 229 ms）。公式の PyTorch 版は 1 文字ごとにそれまでの文字を計算し直すので、作り次第で縮む余地がある。公式の chibi-runtime（ブラウザ用の WebAssembly・1 スレッド）は計算し直しを省いていて、精度は PyTorch と同じ。公式の値は Apple M5 の Chrome で実時間の 29.7 倍、この PC では同じ数え方で 15.8 倍（JSUT）。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| chibi-asr（PyTorch） | 263 | 425 | 0.052 | 2.5 | 0.4 | 1.6 | ビームサーチ込み（公式の標準） |
| chibi-runtime（公式・int8・CPU 1 スレッド） | — | 452 | 0.053 | — | — | — | ブラウザ用の WebAssembly を Node.js で動かした |

### Moonshine tiny-ja

**精度が落ちない中で最も速いのは、GPU・CPU とも transformers（235 ms・187 ms）。** CrispASR は GPU で約 3 倍速いが、放送の話し言葉の精度が落ちる。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| transformers | 235 | 187 | 0.056 | 6.6 | 0.3 | 1.6 |  |
| CrispASR | 70 | 100 | 0.065 | 0.5 | 0.2 | 0.6 | F16・言語は auto で渡す |

### Moonshine base-ja

**精度が落ちない中で最も速いのは、GPU・CPU とも transformers（321 ms・330 ms）。** CrispASR は GPU で 2 倍以上速いが、放送の話し言葉の精度が落ちる。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| transformers | 321 | 330 | 0.065 | 6.6 | 0.3 | 1.6 |  |
| CrispASR | 128 | 195 | 0.051 | 0.5 | 0.3 | 0.7 | F16・言語は auto で渡す |

### Moonshine Streaming small-ja

**精度が落ちない中で最も速いのは、GPU・CPU とも transformers（164 ms・353 ms）。** 公式の moonshine-voice は、途中の文字を約 0.56 秒ごとにしか出さない。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| transformers | 164 | 353 | 0.083 | 6.6 | 0.7 | 1.7 |  |
| moonshine-voice（公式・量子化 ONNX・CPU） | — | 225 | 0.108 | — | — | — | 中の VAD で区切る |

### Moonshine Streaming tiny-ja

**精度が落ちない中で最も速いのは、GPU・CPU とも transformers（125 ms・100 ms）。**

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| transformers | 125 | 100 | 0.151 | 5.6 | 0.3 | 1.7 |  |
| moonshine-voice（公式・量子化 ONNX・CPU） | — | 111 | 0.129 | — | — | — | 中の VAD で区切る |

### anime-whisper

**精度が落ちない中で最も速いのは、GPU・CPU とも faster-whisper（159 ms・3.4 秒）。** CrispASR 向けの変換版は精度が大きく落ちる。

| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---|
| transformers | 225 | 4718 | 0.077 | 8.3 | 2.0 | 3.3 |  |
| faster-whisper（有志の CTranslate2 変換） | 159 | 3394 | 0.083 | 2.5 | 2.2 | 1.1 |  |
| CrispASR | 155 | 4628 | 0.161 | 1.0 | 1.2 | 0.6 | 有志の whisper.cpp 変換 |

<!-- asr-tables:end -->

## TTS

見方は ASR と同じ。クローンするモデルは、同じ参照音声を使った（[比べるときの注意](README.md#比べるときの注意)）。最初の声の ＊ は、ストリーミングを測っていない構成で、1 文を作り終えたときに届く時間（1 文の時間の中央値）。

<!-- tts-tables:start -->
| モデル | GPU で最速 | CPU で最速 |
|---|---|---|
| VOICEVOX（四国めたん） | voicevox_core 0.17.0（53 ms） | — |
| Supertonic 3 | audio.cpp（91 ms） | audio.cpp（662 ms） |
| Irodori-TTS v4 Small | audio.cpp（394 ms） | audio.cpp（14.9 秒） |
| Irodori-TTS v4.1 Small | Irodori-TTS（1.3 秒） | — |
| Irodori-TTS v5 Small | speech.cpp（632 ms） | — |
| Irodori-TTS v5 Small MF（クローン） | speech.cpp（169 ms） | irodori-cpu（306 ms） |
| Irodori-TTS v5 Small PDD（DeNA・クローン） | speech.cpp 2-step + w384（75 ms） | PyTorch 2-step + w384（609 ms） |
| Irodori-TTS v4.1 Small MF | audio.cpp（207 ms） | speech.cpp（4.4 秒） |
| Irodori-TTS v4.1 Anime | audio.cpp（390 ms） | — |
| Irodori-TTS Large | speech.cpp（1.3 秒） | — |
| Irodori-TTS 500M v3 | audio.cpp（351 ms） | — |
| Irodori-TTS 600M v3 VoiceDesign | audio.cpp（366 ms） | — |
| Qwen3-TTS 0.6B Base（クローン） | audio.cpp（584 ms） | CrispASR（3.0 秒） |
| Qwen3-TTS 0.6B CustomVoice（Ono_Anna） | speech.cpp（604 ms） | speech.cpp（3.7 秒） |
| Qwen3-TTS 1.7B Base（クローン） | audio.cpp（680 ms） | — |
| Qwen3-TTS 1.7B CustomVoice（Ono_Anna） | audio.cpp（635 ms） | — |
| OmniVoice | audio.cpp（363 ms） | — |
| CosyVoice3 0.5B（クローン・カタカナで入力） | CrispASR（570 ms） | — |
| MOSS-TTS-Nano（クローン） | MOSS-TTS-Nano（2.5 秒） | — |
| MOSS-TTS-Local v1.5（クローン） | CrispASR（1.5 秒） | — |
| VoxCPM2（クローン） | CrispASR（1.9 秒） | — |
| MioTTS | audio.cpp（775 ms） | — |
| Confucius4-TTS（クローン） | audio.cpp（2.9 秒） | — |
| Fish Audio S2 Pro（クローン） | audio.cpp（2.4 秒） | — |
| Higgs Audio TTS 3 4B（クローン） | audio.cpp（965 ms） | — |
| OuteTTS 1.0 1B（クローン） | audio.cpp（23.1 秒） | — |
| Style-Bert-VITS2 JP-Extra | Style-Bert-VITS2（115 ms） | Style-Bert-VITS2（1.3 秒） |
| GPT-SoVITS v2ProPlus（クローン） | GPT-SoVITS（1.3 秒） | GPT-SoVITS（3.0 秒） |
| Qwen3-TTS 1.7B VoiceDesign（声を文章で指定） | audio.cpp（710 ms） | — |
| Kitten TTS 2 | audio.cpp（910 ms） | kittenml（12.2 秒） |
| LFM2.5-Audio-1.5B-JP（TTS） | audio.cpp（328 ms） | — |
| ZONOS3-Mini | audio.cpp（225 ms） | — |
| Ming-3.0-tts 0.5B（クローン） | Ming-3.0-tts（4.2 秒） | — |
| Sarashina2.2-TTS（クローン） | llama.cpp b13375 + PyTorch（701 ms） | — |
| Phonon 40M ja（付属の声） | — | ptts（280 ms） |
| chibi-tts（付属の声） | — | chibi-tts（25 ms） |
| Pocket TTS ja（CC BY 版・声 female_03） | — | pocket-tts（754 ms） |

### VOICEVOX（四国めたん）

**精度が落ちない中で最も速いのは、GPU は voicevox_core 0.17.0（53 ms）。** 0.17.1 からストリーミングできるが、1 文がもともと約 50 ms なので短い文ではほとんど早まらない。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| voicevox_core 0.17.0（v1 の VVM） | 53 | — | 54 ＊ | 0.000 | 2.74 | 0.015 | 2.5 | 0.7 | 1.3 |  |
| voicevox_core 0.17.1（v2 の VVM） | 53 | — | 50 | 0.000 | 2.73 | 0.015 | 1.4 | 0.7 | 1.0 | ストリーミング対応（0.17.1 から） |

### Supertonic 3

**精度が落ちない中で最も速いのは、GPU・CPU とも audio.cpp（91 ms・662 ms）。**

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| supertonic（ONNX・CPU 4 スレッド） | — | 864 | 839 ＊ | 0.017 | 4.18 | — | 2.9 | 0.0 | 0.5 |  |
| audio.cpp | 91 | 662 | 69 | 0.022 | 4.18 | 0.023 | 1.4 | 0.6 | 0.7 |  |
| CrispASR | 191 | 877 | 157 | 0.017 | 4.09 | 0.047 | 0.8 | 0.5 | 0.7 |  |

### Irodori-TTS v4 Small

**精度が落ちない中で最も速いのは、GPU・CPU とも audio.cpp（394 ms・14.9 秒）。**

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| speech.cpp（Vulkan） | 571 | — | 439 | 0.028 | 3.36 | 0.127 | 1.8 | 2.2 | 0.2 |  |
| audio.cpp | 394 | 14887 | 302 | 0.005 | 3.52 | 0.092 | 3.1 | 1.5 | 1.9 |  |

### Irodori-TTS v4.1 Small

**GPU は Irodori-TTS（1.3 秒）。**

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Irodori-TTS（PyTorch） | 1334 | — | 1474 ＊ | 0.000 | 3.45 | 0.289 | 12.0 | 4.2 | 6.9 | キャプションで声を決める |

### Irodori-TTS v5 Small

**精度が落ちない中で最も速いのは、GPU は speech.cpp（632 ms）。** torchao の量子化版は GPU メモリが約半分になるが、速くはならない。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Irodori-TTS v5（PyTorch・BF16） | 1028 | — | 1027 ＊ | 0.000 | 3.45 | 0.252 | 14.4 | 5.2 | 9.7 | キャプションで声を決める |
| 同・torchao INT8（重みだけ） | 1273 | — | 1241 ＊ | 0.000 | 3.41 | 0.312 | 13.7 | 2.6 | 6.7 | Quantized 版 |
| 同・torchao INT8（重みと活性） | 9420 | — | 9321 ＊ | 0.000 | 3.31 | 2.312 | 20.8 | 2.6 | 6.7 | Quantized 版 |
| 同・torchao INT4（重みだけ） | 1303 | — | 1263 ＊ | 0.004 | 2.99 | 0.318 | 11.8 | 2.5 | 6.4 | Quantized 版 |
| 同・torchao FP8（重みだけ） | 1396 | — | 1367 ＊ | 0.000 | 3.30 | 0.342 | 12.1 | 2.6 | 6.3 | Quantized 版 |
| 同・torchao FP8（重みと活性） | 5544 | — | 5525 ＊ | 0.000 | 3.42 | 1.357 | 15.9 | 2.7 | 6.8 | Quantized 版 |
| speech.cpp v0.16.0（Vulkan） | 632 | — | 531 | 0.005 | 3.29 | 0.154 | 1.9 | 1.9 | 0.2 | 同じキャプション・40 ステップ |

### Irodori-TTS v5 Small MF（クローン）

**精度が落ちない中で最も速いのは、GPU は speech.cpp（169 ms）、CPU は irodori-cpu（306 ms）。** v5 を 4 ステップにしたもの。声は文章では指定できず、参照音声で決める。CPU では [irodori-cpu](../docs/runtimes.md#irodori-cpu) が speech.cpp の 10 倍以上速い。Windows 用のビルドの int8 はさらに速い（248 ms）が、自動の比較からは外れている（声は正しく読めているのに、採点用の ASR が 1 文の片方を聞き落として CER が 0.020 になったため）。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | 話者の近さ | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Irodori-TTS v5（PyTorch・BF16） | 276 | 1854 | 279 ＊ | 0.004 | 3.78 | 0.96 | 0.066 | 12.5 | 5.3 | 9.8 | 4 ステップ |
| Irodori-TTS v5（PyTorch・FP32） | 231 | — | 230 ＊ | 0.004 | 3.81 | 0.96 | 0.058 | 11.6 | 6.8 | 9.8 | 公式の既定の精度 |
| speech.cpp v0.16.0（Vulkan） | 169 | 3820 | 71 | 0.000 | 3.79 | 0.95 | 0.042 | 1.6 | 1.9 | 0.2 | Q8_0 |
| irodori-cpu（Windows 用に自前でビルド・int8） | — | 248 | 233 ＊ | 0.020 | 3.81 | 0.96 | — | 0.7 | 0.0 | 0.9 | Q8_0 |
| irodori-cpu（Windows 用に自前でビルド・f32） | — | 712 | 676 ＊ | 0.000 | 3.85 | 0.96 | — | 0.8 | 0.0 | 1.5 | Q8_0 |
| irodori-cpu（WSL2・int8） | — | 306 | 305 ＊ | 0.004 | 3.87 | 0.96 | — | — | — | — | Q8_0 |
| irodori-cpu（WSL2・f32） | — | 723 | 720 ＊ | 0.005 | 3.82 | 0.96 | — | — | — | — | Q8_0 |

### Irodori-TTS v5 Small PDD（DeNA・クローン）

**精度が落ちない中で最も速いのは、GPU は speech.cpp 2-step + w384（75 ms）、CPU は PyTorch 2-step + w384（609 ms）。** DeNA が v5 を 4・2 ステップに蒸留したもの。w768・w384 は、同時に公開された軽いデコーダー。speech.cpp の 4 ステップ + w768 は、MF より速く（169 → 119 ms）、自然さの推定値も少し高い（3.79 → 3.90）。w384 と 2 ステップはさらに速いが、w384 は自然さの推定値が下がる。CPU ではデコーダーが重いので、軽いデコーダーが特に効く。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | 話者の近さ | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| PyTorch 4-step（BF16） | 262 | — | 257 ＊ | 0.004 | 3.92 | 0.96 | 0.063 | 11.8 | 5.3 | 9.6 |  |
| PyTorch 2-step（BF16） | 226 | 1644 | 223 ＊ | 0.004 | 3.79 | 0.95 | 0.054 | 11.8 | 5.3 | 9.4 |  |
| PyTorch 2-step + w768（BF16） | 220 | — | 212 ＊ | 0.000 | 3.73 | 0.95 | 0.053 | 12.2 | 4.9 | 9.4 |  |
| PyTorch 2-step + w384（BF16） | 215 | 609 | 203 ＊ | 0.000 | 3.63 | 0.95 | 0.052 | 14.9 | 4.9 | 9.7 |  |
| speech.cpp 4-step（v0.19.0・Vulkan） | 165 | 3895 | 73 | 0.002 | 3.95 | 0.96 | 0.041 | 2.6 | 2.0 | 0.2 | Q8_0 |
| speech.cpp 4-step + w768（v0.19.0・Vulkan） | 119 | — | 66 | 0.002 | 3.90 | 0.96 | 0.029 | 2.6 | 2.0 | 0.5 | Q8_0 |
| speech.cpp 4-step + w384（v0.19.0・Vulkan） | 99 | 1132 | 64 | 0.002 | 3.80 | 0.95 | 0.024 | 2.6 | 2.0 | 0.5 | Q8_0 |
| speech.cpp 2-step（v0.19.0・Vulkan） | 145 | — | 47 | 0.002 | 3.85 | 0.96 | 0.036 | 2.6 | 2.0 | 0.4 | Q8_0 |
| speech.cpp 2-step + w384（v0.19.0・Vulkan） | 75 | 889 | 39 | 0.002 | 3.64 | 0.95 | 0.019 | 2.6 | 2.0 | 0.2 | Q8_0 |

### Irodori-TTS v4.1 Small MF

**精度が落ちない中で最も速いのは、GPU は audio.cpp（207 ms）、CPU は speech.cpp（4.4 秒）。** CPU では 1 文 4 秒以上かかり、対話には向かない。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| speech.cpp（Vulkan） | 165 | 4381 | 57 | 0.035 | 3.26 | 0.037 | 1.6 | 2.1 | 0.2 |  |
| audio.cpp | 207 | 4547 | 125 | 0.007 | 3.13 | 0.048 | 2.9 | 2.7 | 1.7 |  |

### Irodori-TTS v4.1 Anime

**GPU は audio.cpp（390 ms）。**

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| audio.cpp | 390 | — | 305 | 0.002 | 2.90 | 0.092 | 3.0 | 1.5 | 1.6 |  |

### Irodori-TTS Large

**GPU は speech.cpp（1.3 秒）。**

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| speech.cpp（Vulkan） | 1304 | — | 1054 | 0.022 | 3.53 | 0.295 | 3.3 | 4.0 | 0.2 |  |

### Irodori-TTS 500M v3

**精度が落ちない中で最も速いのは、GPU は audio.cpp（351 ms）。**

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| audio.cpp | 351 | — | 263 | 0.004 | 3.52 | 0.084 | 3.0 | 2.4 | 1.5 |  |
| CrispASR | 1800 | — | 1718 | 0.015 | 3.32 | 0.434 | 2.1 | 2.3 | 0.9 |  |

### Irodori-TTS 600M v3 VoiceDesign

**精度が落ちない中で最も速いのは、GPU は audio.cpp（366 ms）。**

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| audio.cpp | 366 | — | 280 | 0.004 | 3.51 | 0.085 | 3.0 | 2.5 | 1.6 |  |
| CrispASR | 1887 | — | 1769 | 0.009 | 3.35 | 0.447 | 2.2 | 2.5 | 1.0 | Q4_K |

### Qwen3-TTS 0.6B Base（クローン）

**精度が落ちない中で最も速いのは、GPU は audio.cpp（584 ms）、CPU は CrispASR（3.0 秒）。** 公式の PyTorch は 1 文 6〜8 秒。ggml の実行系で 9 倍以上速くなる。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | 話者の近さ | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| qwen-tts（PyTorch） | 8007 | — | 6108 ＊ | 0.009 | 4.07 | 0.94 | 1.495 | 17.4 | 3.0 | 2.5 | flash-attn なし |
| audio.cpp | 584 | 6263 | 144 | 0.017 | 4.01 | 0.94 | 0.138 | 4.1 | 2.8 | 3.9 |  |
| CrispASR | 721 | 3023 | 117 | 0.009 | 3.94 | 0.94 | 0.176 | 2.4 | 2.8 | 1.1 |  |

### Qwen3-TTS 0.6B CustomVoice（Ono_Anna）

**精度が落ちない中で最も速いのは、GPU・CPU とも speech.cpp（604 ms・3.7 秒）。**

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| qwen-tts（PyTorch） | 9070 | — | 8770 ＊ | 0.009 | 3.67 | 1.869 | 14.6 | 2.7 | 2.5 | flash-attn なし |
| speech.cpp（Vulkan） | 604 | 3683 | 81 | 0.018 | 3.54 | 0.115 | 1.8 | 1.3 | 0.2 |  |
| CrispASR | 869 | 3893 | 114 | 0.026 | 3.56 | 0.172 | 2.2 | 2.1 | 1.1 |  |

### Qwen3-TTS 1.7B Base（クローン）

**精度が落ちない中で最も速いのは、GPU は audio.cpp（680 ms）。** 公式の PyTorch は 1 文 6〜8 秒。ggml の実行系で 9 倍以上速くなる。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | 話者の近さ | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| qwen-tts（PyTorch） | 6264 | — | 6028 ＊ | 0.004 | 4.10 | 0.95 | 1.515 | 16.4 | 5.0 | 4.0 | flash-attn なし |
| audio.cpp | 680 | — | 161 | 0.011 | 4.04 | 0.94 | 0.165 | 4.0 | 3.6 | 4.6 |  |
| CrispASR | 824 | — | 128 | 0.005 | 4.00 | 0.92 | 0.194 | 3.5 | 3.7 | 1.1 |  |

### Qwen3-TTS 1.7B CustomVoice（Ono_Anna）

**精度が落ちない中で最も速いのは、GPU は audio.cpp（635 ms）。**

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| qwen-tts（PyTorch） | 8589 | — | 7475 ＊ | 0.050 | 3.25 | 1.870 | 16.2 | 4.3 | 3.8 | flash-attn なし |
| speech.cpp（Vulkan） | 620 | — | 32 | 0.043 | 3.27 | 0.141 | 2.7 | 2.3 | 0.2 |  |
| audio.cpp | 635 | — | 71 | 0.018 | 3.27 | 0.147 | 3.4 | 2.8 | 4.0 |  |
| CrispASR | 820 | — | 118 | 0.087 | 3.31 | 0.182 | 2.8 | 3.1 | 1.1 |  |

### OmniVoice

**精度が落ちない中で最も速いのは、GPU は audio.cpp（363 ms）。**

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| omnivoice（PyTorch） | 998 | — | 1000 ＊ | 0.009 | 3.45 | 0.264 | 8.2 | 2.4 | 2.1 |  |
| audio.cpp | 363 | — | 306 | 0.000 | 3.46 | 0.098 | 3.0 | 1.6 | 1.5 |  |
| CrispASR | 508 | — | 445 | 0.005 | 3.56 | 0.135 | 1.5 | 1.6 | 0.7 |  |

### CosyVoice3 0.5B（クローン・カタカナで入力）

**精度が落ちない中で最も速いのは、GPU は CrispASR（570 ms）。** 日本語はカタカナで渡す。漢字のまま渡すと読みが崩れる（CrispASR で CER 0.44）。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | 話者の近さ | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| CosyVoice（公式・PyTorch） | 3473 | — | 3427 | 0.057 | 3.80 | 0.92 | 0.790 | 20.9 | 4.0 | 6.1 |  |
| CrispASR | 570 | — | 522 | 0.013 | 3.90 | 0.96 | 0.108 | 6.3 | 1.8 | 0.8 | LLM は Q4_K |

### MOSS-TTS-Nano（クローン）

**精度が落ちない中で最も速いのは、GPU は MOSS-TTS-Nano（2.5 秒）。** audio.cpp は 10 倍速いが、もともと多い漢字の読み間違いがさらに増える。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | 話者の近さ | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| MOSS-TTS-Nano（PyTorch） | 2499 | 2472 | 2303 ＊ | 0.136 | 1.50 | 0.43 | 0.306 | — | — | — |  |
| audio.cpp | 190 | 685 | 19 | 0.167 | 3.59 | 0.96 | 0.046 | 1.0 | 0.9 | 0.8 |  |

### MOSS-TTS-Local v1.5（クローン）

**精度が落ちない中で最も速いのは、GPU は CrispASR（1.5 秒）。** audio.cpp は GPU メモリを 12 GB 近く使い、1 文に約 10 秒かかる。使うなら CrispASR だが、声はあまり似ない。audio.cpp の行は、前の参照音声（音割れあり）での値（メモリが足りず測り直していない）。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | 話者の近さ | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| audio.cpp | 9766 | — | 8121 ＊ | 0.029 | 3.80 | 0.95 | 2.432 | 312.6 | 11.6 | 10.7 | GPU メモリが 12 GB にほぼ届く |
| CrispASR | 1461 | — | 1246 | 0.005 | 3.67 | 0.67 | 0.368 | 5.6 | 9.0 | 5.1 |  |

### VoxCPM2（クローン）

**精度が落ちない中で最も速いのは、GPU は CrispASR（1.9 秒）。** audio.cpp のほうが速く、最初の声も早い（62 ms）が、読みの CER が少し悪い。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | 話者の近さ | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| audio.cpp | 686 | — | 62 | 0.035 | 3.60 | 0.94 | 0.174 | 3.3 | 3.4 | 3.4 |  |
| CrispASR | 1934 | — | 1888 | 0.013 | 3.75 | 0.94 | 0.389 | 3.2 | 4.4 | 3.6 |  |

### MioTTS

**精度が落ちない中で最も速いのは、GPU は audio.cpp（775 ms）。** CrispASR の 0.6B は、温度を 0.8 にしないと止まらない文がある。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| mio-tts-cpp（0.1B） | 797 | 736 | 833 ＊ | 0.017 | 2.23 | 0.186 | 4.9 | 1.3 | 1.2 |  |
| CrispASR | 1637 | — | 1342 | 0.065 | 1.24 | 0.325 | 1.6 | 1.5 | 0.9 | 0.6B・温度 0.8 |
| audio.cpp | 775 | — | 744 ＊ | 0.007 | 3.30 | 0.189 | 3.4 | 4.0 | 1.8 | 1.7B・クローン |

### Confucius4-TTS（クローン）

**精度が落ちない中で最も速いのは、GPU は audio.cpp（2.9 秒）。** 日本語は読みが大きく崩れた。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | 話者の近さ | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| audio.cpp | 2852 | — | 2834 | 0.429 | 3.66 | 0.95 | 0.728 | 10.0 | 7.2 | 3.9 |  |
| CrispASR | 31792 | — | 29847 | 0.409 | 3.71 | 0.94 | 8.462 | 19.8 | 3.1 | 1.7 |  |

### Fish Audio S2 Pro（クローン）

**GPU は audio.cpp（2.4 秒）。**

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | 話者の近さ | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| audio.cpp | 2419 | — | 112 | 0.000 | 3.93 | 0.96 | 0.670 | 9.2 | 5.9 | 7.2 |  |

### Higgs Audio TTS 3 4B（クローン）

**GPU は audio.cpp（965 ms）。**

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | 話者の近さ | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| audio.cpp | 965 | — | 207 | 0.004 | 4.10 | 0.95 | 0.259 | 6.8 | 5.1 | 5.5 |  |

### OuteTTS 1.0 1B（クローン）

**GPU は audio.cpp（23.1 秒）。** 新しい参照音声では音声の終わりが出ず止まらなくなったので、前の参照音声（音割れあり）での値。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | 話者の近さ | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| audio.cpp | 23056 | — | 18154 ＊ | 0.107 | 3.55 | 0.96 | 3.255 | 7.7 | 6.6 | 2.6 |  |

### Style-Bert-VITS2 JP-Extra

**精度が落ちない中で最も速いのは、GPU・CPU とも Style-Bert-VITS2（115 ms・1.3 秒）。** 声と自然さは学習したモデルで変わる。ここの値は例の声（JVNV）のもの。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Style-Bert-VITS2（PyTorch） | 115 | 1263 | 99 ＊ | 0.002 | 2.61 | 0.032 | 8.4 | 1.9 | 2.0 | 声は jvnv-F1-jp |
| AivisSpeech（ONNX） | 409 | 1839 | 398 ＊ | 0.004 | 3.85 | 0.106 | 19.4 | 1.4 | 1.1 | 同じ系統。声は別のモデル（既定の声） |

### GPT-SoVITS v2ProPlus（クローン）

**GPU・CPU とも GPT-SoVITS（1.3 秒・3.0 秒）。** 学習なしで声を真似られる。1 文 1.3 秒ほどかかるが、逐次に作れるので最初の声は 309 ms で出る。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | 話者の近さ | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| GPT-SoVITS（PyTorch） | 1327 | 3022 | 309 | 0.008 | 3.65 | 0.96 | 0.309 | 11.0 | 2.2 | 3.6 |  |

### Qwen3-TTS 1.7B VoiceDesign（声を文章で指定）

**精度が落ちない中で最も速いのは、GPU は audio.cpp（710 ms）。** 最初の声が出るのが特に早い。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| audio.cpp | 710 | — | 25 | 0.004 | 3.54 | 0.146 | 4.0 | 2.9 | 4.0 | 説明：落ち着いた若い女性の声 |
| CrispASR | 811 | — | 772 ＊ | 0.024 | 3.40 | 0.182 | 3.0 | 3.8 | 2.2 | 同じ説明 |

### Kitten TTS 2

**精度が落ちない中で最も速いのは、GPU は audio.cpp（910 ms）、CPU は kittenml（12.2 秒）。** audio.cpp で 3 倍以上速くなり、読みの正確さは同じ。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| kittenml（PyTorch） | 3065 | 12185 | 2938 ＊ | 0.013 | 1.60 | 0.722 | 12.2 | 4.8 | 5.2 | JapaneseAnimeHeroine |
| audio.cpp | 910 | — | 905 ＊ | 0.011 | 1.60 | 0.212 | 5.7 | 3.3 | 1.3 | 同じ声。ストリーミングは非対応 |

### LFM2.5-Audio-1.5B-JP（TTS）

**精度が落ちない中で最も速いのは、GPU は audio.cpp（328 ms）。** audio.cpp で約 8 倍速くなる。声は選べない。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| liquid-audio（PyTorch） | 2535 | — | 2327 ＊ | 0.005 | 3.72 | 0.707 | 8.3 | 6.1 | 3.4 |  |
| audio.cpp | 328 | — | 51 | 0.007 | 3.63 | 0.092 | 1.5 | 1.7 | 0.6 |  |

### ZONOS3-Mini

**精度が落ちない中で最も速いのは、GPU は audio.cpp（225 ms）。**

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ZONOS3 の ggml サーバー | 270 | — | 258 ＊ | 0.017 | 3.26 | 0.064 | 5.2 | 2.0 | 0.8 |  |
| audio.cpp | 225 | — | 88 | 0.020 | 3.38 | 0.053 | 2.5 | 1.4 | 0.7 |  |

### Ming-3.0-tts 0.5B（クローン）

**GPU は Ming-3.0-tts（4.2 秒）。** 読みとクローンは正確だが、実時間より遅い。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | 話者の近さ | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Ming-3.0-tts（PyTorch・BF16） | 4227 | — | 3932 ＊ | 0.004 | 3.71 | 0.94 | 1.041 | 7.9 | 3.2 | 2.6 | 数字などの正規化なし |

### Sarashina2.2-TTS（クローン）

**精度が落ちない中で最も速いのは、GPU は llama.cpp b13375 + PyTorch（701 ms）。** 読みが正確で、声の近さも高い。公式の PyTorch は 1 文 3 秒以上かかるが、言語モデルだけを llama.cpp に替えると、質は同じまま 4 倍以上速くなる。残りの時間の多くは、音を作る部分（PyTorch）。非商用。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | 話者の近さ | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| sarashina-tts（PyTorch・transformers） | 3519 | — | 3370 ＊ | 0.007 | 4.08 | 0.95 | 0.697 | 17.2 | 4.0 | 5.3 | 透かしの処理を含む |
| llama.cpp b13375 + PyTorch（Q8_0） | 758 | — | 720 ＊ | 0.004 | 4.13 | 0.94 | 0.167 | 16.1 | 3.5 | 4.3 | 言語モデルだけ GGUF（有志の変換）。ほかは公式のまま |
| llama.cpp b13375 + PyTorch（Q4_K_M） | 701 | — | 683 ＊ | 0.004 | 4.09 | 0.95 | 0.157 | 16.0 | 3.3 | 4.1 | 言語モデルだけ GGUF（有志の変換）。ほかは公式のまま |

### Phonon 40M ja（付属の声）

**CPU は ptts（280 ms）。** CPU だけで、最初の声が出るのが全構成で最も早い部類。RAM も 0.3 GB と少ない。非商用で、声は付属の 1 つ。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ptts（Rust・CPU 8 スレッド） | — | 280 | 24 | 0.004 | 3.46 | — | 1.7 | 0.0 | 0.3 | q8 |

### chibi-tts（付属の声）

**精度が落ちない中で最も速いのは、CPU は chibi-tts（25 ms）。** CPU だけで、1 文を作り終えるのが全構成で最も速い。自然さの推定値は低めで、声 mio はさらに低い。公式の chibi-runtime はブラウザ用の WebAssembly で、1 スレッドだけで動き、RAM が最も少ない。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| chibi-tts（PyTorch・CPU 8 スレッド） | — | 25 | 24 ＊ | 0.004 | 2.75 | — | 2.0 | 0.0 | 0.6 | 声 yamato |
| chibi-tts（PyTorch・CPU 8 スレッド・声 mio） | — | 25 | 24 ＊ | 0.000 | 1.91 | — | — | — | — | 声 mio |
| chibi-runtime（公式・int4・CPU 1 スレッド） | — | 122 | 110 ＊ | 0.004 | 2.75 | — | 0.3 | 0.0 | 0.1 | 声 yamato。ブラウザ用の WebAssembly を Node.js で動かした |

### Pocket TTS ja（CC BY 版・声 female_03）

**精度が落ちない中で最も速いのは、CPU は pocket-tts（754 ms）。** CPU だけで動き、最初の声が出るのが早い。24 層より 6 層のほうが速く、自然さの推定値も高い。

| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS | RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| pocket-tts（PyTorch・CPU 8 スレッド） | — | 754 | 47 | 0.004 | 3.24 | — | 7.3 | 0.0 | 1.1 | 6 層 |
| pocket-tts（PyTorch・CPU 8 スレッド） | — | 1876 | 123 | 0.004 | 2.85 | — | 9.0 | 0.0 | 2.1 | 24 層 |

<!-- tts-tables:end -->

## ストリーミング

- **話している途中の文字は、速いモデルの疑似ストリーミングが最も早い。** 音素を話してから文字が出るまで、Parakeet TDT-CTC は約 70 ms、真のストリーミングは 0.5〜0.8 秒。ただし 1 回の認識が 250 ms 以内のモデルでしか成り立たない
- **認識の間隔を詰めると、さらに早くなる。** 0.25 秒ごとを 0.1 秒ごとにすると、Parakeet TDT-CTC（NeMo・GPU）は 73 → 6 ms、Kanaria（sherpa-onnx・CPU）は 126 → 54 ms（認識の回数は 2.5 倍）
- **最終的な文字は、話し終わりがすぐわかれば 15〜50 ms で出る。** 実際には VAD が話し終わりを判定するので、どれも約 0.3 秒になる
- **途中の文字を出さない「ストリーミング」がある。** CrispASR で途中経過が出るのは Nemotron だけ。Qwen3-ASR では、確定の文字が返らない発話もあった
- **TTS は、音を作りながら送るモデルなら最初の声まで 100 ms 以下。** 1 文を作り終えてから送るものは、ストリーミングにしても早まらない

### 測り方（ストリーミング）

音声対話では、ASR は **話し終えてから文字が確定するまで**、TTS は **要求してから最初の声が届くまで** が待ち時間になる。
ASR は `timing100` から 3 発話おきの 34 発話を 80 ms ずつ実時間で送り（[asr/scripts/stream_asr.py](asr/scripts/stream_asr.py)）、
TTS は上と同じ 20 文をストリーミングで要求した（[tts/scripts/stream_tts.py](tts/scripts/stream_tts.py)）。実行系ごとの呼び方は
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
| Nemotron 3.5 ASR streaming 0.6B | NeMo（560 ms・GPU） | 34 / 44 | 91% | 0.069 | 475 | 真のストリーミング |
| Nemotron 3.5 ASR streaming 0.6B | audio.cpp | 18 / 23 | 91% | 0.102 | 55 | 真のストリーミング |
| Nemotron 3.5 ASR streaming 0.6B | CrispASR | 66 / 94 | 91% | 0.164 | 342 | 真のストリーミング |
| Nemotron 3.5 ASR streaming 0.6B ja 対話版（DeNA） | NeMo（560 ms・GPU） | 34 / 40 | 91% | 0.060 | 490 | 真のストリーミング |
| Nemotron 3.5 ASR streaming 0.6B ja 対話版（DeNA） | speech.cpp v0.14.0（Vulkan） | 141 / 443 | 97% | 0.060 | 150 | 真のストリーミング |
| Moonshine Streaming ja | moonshine-voice（small・CPU） | 10 / 52 | 91% | 0.065 | — | 真のストリーミング。約 0.56 秒ごとに途中の文字 |
| Moonshine Streaming ja | moonshine-voice（tiny・CPU） | 8 / 24 | 94% | 0.085 | — | 真のストリーミング。約 0.56 秒ごとに途中の文字 |
| Nemotron 3.5 ASR streaming ja v0.1（Parakeet） | sherpa-onnx（q8・320 ms・CPU） | 58 / 63 | 97% | 0.063 | — | 真のストリーミング |
| Voxtral Mini 4B Realtime | audio.cpp | 15 / 30 | 88% | 0.184 | 1331 | 80 ms ずつ |
| Haas-ja v1.0 | audio.cpp | 48 / 62 | 71% | 0.014 | 42 | 2 秒の窓で認識し直す（右に 2 秒待つ） |
| Haas-ja v1.0 | speech.cpp（Vulkan） | 35 / 57 | 97% | 0.012 | 43 | 0.2 秒ごとに頭から認識し直す |
| Haas-ja v1.0 | CrispASR | 110 / 252 | 0% | 0.034 | 132 | 途中経過なし（終わりを送ってから 1 回認識） |
| Haas-ja v1.5 | haas-asr（160 ms・GPU） | 98 / 112 | 91% | 0.080 | 45 | 真のストリーミング。右に 0.64 秒待つ |
| ReazonSpeech NeMo v2 | speech.cpp（Vulkan） | 76 / 170 | 94% | 0.021 | 98 | 0.2 秒ごとに頭から |
| Parakeet TDT-CTC 0.6B ja | speech.cpp（Vulkan） | 33 / 52 | 97% | 0.032 | 42 | 0.2 秒ごとに頭から |
| Qwen3-ASR 0.6B | audio.cpp | 195 / 311 | 0% | 0.067 | 210 | 既定の 30 秒の窓 |
| Qwen3-ASR 0.6B | speech.cpp（Vulkan） | 50 / 140 | 94% | 0.073 | 95 | 0.2 秒ごとに頭から |
| Qwen3-ASR 0.6B | CrispASR | 128 / 343 | 0% | 0.443 | 213 | 途中経過なし（終わりを送ってから 1 回認識）。34 発話中 16 発話で確定した文字が返らなかった（CER は参考） |
| SenseVoiceSmall | audio.cpp | 46 / 70 | 0% | 0.051 | 99 | 窓ごと |
| SenseVoiceSmall | CrispASR | 33 / 46 | 0% | 0.053 | 59 | 途中経過なし（終わりを送ってから 1 回認識） |

<!-- stream-asr-tables:end -->

**音素を話し終えてから文字が出るまで**（JSUT basic5000。ストリーミングは 60 発話、疑似ストリーミングは 30 発話）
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
| parakeet-tdt-ctc-0.6b-ja-dialogue | parakeet-tdt-ctc-0.6b-ja-dialogue | アプリの疑似ストリーミング | 56 / 264 | 70 / 270 | 292 / 329 | 0.015 | 100% |
| speechcpp-parakeet-tdt-ctc-0.6b-ja | speech.cpp（Vulkan） | アプリの疑似ストリーミング | 62 / 225 | 70 / 233 | 287 / 324 | 0.012 | 100% |
| speechcpp-parakeet-tdt-ctc-0.6b-ja-dialogue | speech.cpp v0.14.0（Vulkan） | アプリの疑似ストリーミング | 62 / 282 | 75 / 288 | 293 / 369 | 0.015 | 100% |
| parakeet-tdt-ctc-0.6b-ja | parakeet-tdt-ctc-0.6b-ja | アプリの疑似ストリーミング | 73 / 233 | 77 / 242 | 292 / 332 | 0.012 | 100% |
| sherpa-reazonspeech-k2-sds | sherpa-reazonspeech-k2-sds | アプリの疑似ストリーミング | 87 / 250 | 91 / 256 | 312 / 343 | 0.010 | 100% |
| speechcpp-haas-ja | speech.cpp（Vulkan） | アプリの疑似ストリーミング | 94 / 261 | 96 / 264 | 284 / 319 | 0.011 | 100% |
| crispasr-anime-whisper | CrispASR | アプリの疑似ストリーミング | 98 / 311 | 159 / 373 | 373 / 454 | 0.134 | 98% |
| haas-ja | haas-ja | アプリの疑似ストリーミング | 102 / 262 | 102 / 264 | 291 / 330 | 0.011 | 100% |
| haas-ja-dialogue | haas-ja-dialogue | アプリの疑似ストリーミング | 103 / 308 | 110 / 320 | 292 / 344 | 0.005 | 100% |
| granite | granite | アプリの疑似ストリーミング | 104 / 304 | 105 / 324 | 262 / 304 | 0.018 | 100% |
| audiocpp-haas-ja | audio.cpp | アプリの疑似ストリーミング | 107 / 274 | 108 / 277 | 296 / 340 | 0.011 | 100% |
| sherpa-parakeet-ctc | sherpa-parakeet-ctc | アプリの疑似ストリーミング | 107 / 272 | 110 / 288 | 356 / 438 | 0.017 | 100% |
| speechcpp-haas-ja-dialogue | speech.cpp v0.14.0（Vulkan） | アプリの疑似ストリーミング | 108 / 330 | 117 / 344 | 298 / 352 | 0.005 | 100% |
| crispasr-parakeet-tdt-ctc-0.6b-ja | CrispASR | アプリの疑似ストリーミング | 115 / 280 | 124 / 287 | 321 / 391 | 0.013 | 100% |
| haas-ja-ternary | 三値圧縮版（PyTorch） | アプリの疑似ストリーミング | 125 / 296 | 127 / 307 | 311 / 346 | 0.028 | 100% |
| sherpa-kanaria | sherpa-onnx（q8・CPU） | アプリの疑似ストリーミング | 126 / 281 | 127 / 284 | 292 / 328 | 0.016 | 100% |
| parakeet-ja-fazon | parakeet-ja-fazon | アプリの疑似ストリーミング | 135 / 318 | 139 / 340 | 288 / 338 | 0.020 | 99% |
| audiocpp-cohere-transcribe | audio.cpp | アプリの疑似ストリーミング | 141 / 345 | 151 / 458 | 322 / 367 | 0.033 | 99% |
| kanaria | 公式の onnxruntime（q8・CPU） | アプリの疑似ストリーミング | 141 / 297 | 143 / 300 | 317 / 359 | 0.015 | 100% |
| speechcpp-reazonspeech-nemo-v2 | speech.cpp（Vulkan） | アプリの疑似ストリーミング | 142 / 354 | 151 / 442 | 322 / 359 | 0.052 | 99% |
| sherpa-reazonspeech-k2 | sherpa-reazonspeech-k2 | アプリの疑似ストリーミング | 147 / 428 | 163 / 531 | 306 / 339 | 0.022 | 100% |
| sherpa-kanaria-gpu | sherpa-onnx（fp32・GPU） | アプリの疑似ストリーミング | 149 / 304 | 149 / 307 | 286 / 332 | 0.018 | 100% |
| speechcpp-qwen3-asr-0.6b | speech.cpp（Vulkan） | アプリの疑似ストリーミング | 151 / 314 | 155 / 323 | 320 / 369 | 0.047 | 99% |
| crispasr-cohere-transcribe-2-nano | CrispASR | アプリの疑似ストリーミング | 155 / 310 | 157 / 316 | 354 / 438 | 0.017 | 100% |
| klab-asr | NeMo | アプリの疑似ストリーミング | 156 / 360 | 159 / 364 | 284 / 336 | 0.025 | 100% |
| kanaria-gpu | 公式の onnxruntime（fp32・GPU） | アプリの疑似ストリーミング | 158 / 310 | 159 / 312 | 317 / 369 | 0.018 | 100% |
| parakeet-ctc-1.1b-ja | parakeet-ctc-1.1b-ja | アプリの疑似ストリーミング | 163 / 327 | 171 / 372 | 309 / 356 | 0.044 | 99% |
| speechcpp-kanaria | speech.cpp（Vulkan） | アプリの疑似ストリーミング | 163 / 312 | 163 / 316 | 341 / 407 | 0.015 | 100% |
| crispasr-cohere-transcribe-2 | CrispASR | アプリの疑似ストリーミング | 166 / 320 | 169 / 325 | 417 / 538 | 0.011 | 100% |
| sherpa-sensevoice | sherpa-sensevoice | アプリの疑似ストリーミング | 166 / 310 | 168 / 324 | 304 / 341 | 0.036 | 99% |
| haas-ja-v1.5 | haas-asr | アプリの疑似ストリーミング | 167 / 402 | 169 / 404 | 295 / 335 | 0.011 | 100% |
| speechcpp-qwen3-asr-1.7b | speech.cpp（Vulkan） | アプリの疑似ストリーミング | 167 / 341 | 170 / 348 | 378 / 454 | 0.038 | 99% |
| crispasr-haas-ja | CrispASR | アプリの疑似ストリーミング | 169 / 335 | 171 / 340 | 386 / 486 | 0.011 | 100% |
| crispasr-cohere-asr-ja-v0.1 | CrispASR | アプリの疑似ストリーミング | 176 / 349 | 180 / 360 | 397 / 508 | 0.015 | 100% |
| crispasr-sensevoice | CrispASR | アプリの疑似ストリーミング | 180 / 321 | 181 / 326 | 308 / 348 | 0.047 | 99% |
| crispasr-cohere-transcribe | CrispASR | アプリの疑似ストリーミング | 181 / 397 | 191 / 476 | 393 / 480 | 0.036 | 100% |
| speechcpp-klab-asr | speech.cpp（Vulkan） | アプリの疑似ストリーミング | 186 / 404 | 189 / 410 | 313 / 364 | 0.025 | 100% |
| audiocpp-sensevoice | audio.cpp | アプリの疑似ストリーミング | 188 / 327 | 192 / 336 | 328 / 356 | 0.047 | 99% |
| crispasr-reazonspeech-nemo-v2 | CrispASR | アプリの疑似ストリーミング | 189 / 404 | 205 / 549 | 350 / 452 | 0.045 | 100% |
| faster-whisper | faster-whisper | アプリの疑似ストリーミング | 194 / 397 | 219 / 421 | 457 / 532 | 0.026 | 100% |
| cohere-transcribe-2-nano | cohere-transcribe-2-nano | アプリの疑似ストリーミング | 195 / 369 | 199 / 384 | 457 / 584 | 0.019 | 100% |
| moonshine-streaming-small-ja | moonshine-streaming-small-ja | アプリの疑似ストリーミング | 198 / 354 | 200 / 359 | 399 / 490 | 0.037 | 99% |
| moonshine-streaming-tiny-ja | moonshine-streaming-tiny-ja | アプリの疑似ストリーミング | 198 / 353 | 210 / 360 | 362 / 436 | 0.033 | 99% |
| crispasr-parakeet-ctc-1.1b-ja | CrispASR | アプリの疑似ストリーミング | 202 / 381 | 207 / 437 | 304 / 354 | 0.066 | 99% |
| crispasr-whisper-large-v3-turbo | CrispASR | アプリの疑似ストリーミング | 206 / 412 | 220 / 429 | 488 / 558 | 0.026 | 99% |
| anime-whisper | anime-whisper | アプリの疑似ストリーミング | 208 / 371 | 213 / 381 | 501 / 604 | 0.026 | 100% |
| kotoba-whisper-v2.0 | kotoba-whisper-v2.0 | アプリの疑似ストリーミング | 213 / 388 | 216 / 403 | 503 / 593 | 0.026 | 99% |
| audiocpp-qwen3-asr-0.6b | audio.cpp | アプリの疑似ストリーミング | 214 / 393 | 221 / 411 | 444 / 534 | 0.048 | 99% |
| haas-ja-v1.5-ternary | 三値圧縮版（PyTorch） | アプリの疑似ストリーミング | 219 / 446 | 221 / 450 | 316 / 341 | 0.023 | 99% |
| faster-whisper-sds | faster-whisper-sds | アプリの疑似ストリーミング | 225 / 379 | 228 / 387 | 449 / 532 | 0.028 | 100% |
| anime-whisper-faster | anime-whisper-faster | アプリの疑似ストリーミング | 226 / 366 | 231 / 373 | 433 / 506 | 0.029 | 100% |
| crispasr-qwen3-asr-0.6b | CrispASR | アプリの疑似ストリーミング | 226 / 434 | 231 / 450 | 457 / 599 | 0.049 | 99% |
| haas-ja-v1.5-q4 | 4bit 圧縮版（PyTorch） | アプリの疑似ストリーミング | 236 / 469 | 238 / 473 | 316 / 346 | 0.011 | 100% |
| crispasr-lfm2.5-audio-jp | CrispASR | アプリの疑似ストリーミング | 258 / 1449 | 310 / 2250 | 425 / 1224 | 1.801 | 96% |
| moonshine-tiny-ja | moonshine-tiny-ja | アプリの疑似ストリーミング | 325 / 892 | 390 / 1174 | 525 / 811 | 0.065 | 96% |
| nemotron-80ms | sherpa-onnx（int8・80 ms・CPU） | ストリーミング：真のストリーミング | 477 / 619 | 477 / 617 | 476 / 497 | 0.067 | 96% |
| speechcpp-haas-ja | speech.cpp（Vulkan） | ストリーミング：0.2 秒ごとに頭から認識し直す | 490 / 1870 | 491 / 1874 | 324 / 354 | 0.013 | 99% |
| speechcpp-parakeet-tdt-ctc-0.6b-ja-dialogue | speech.cpp v0.14.0（Vulkan） | ストリーミング：0.2 秒ごとに頭から | 491 / 2206 | 492 / 2206 | 344 / 406 | 0.017 | 99% |
| audiocpp-nemotron-streaming | audio.cpp | ストリーミング：真のストリーミング | 505 / 676 | 505 / 684 | 316 / 346 | 0.053 | 97% |
| speechcpp-parakeet-tdt-ctc-0.6b-ja | speech.cpp（Vulkan） | ストリーミング：0.2 秒ごとに頭から | 520 / 2766 | 519 / 2774 | 323 / 353 | 0.018 | 99% |
| fun-asr-mlt-nano | funasr（PyTorch） | アプリの疑似ストリーミング | 538 / 1048 | 543 / 1081 | 1327 / 1763 | 0.011 | 100% |
| speechcpp-qwen3-asr-0.6b | speech.cpp（Vulkan） | ストリーミング：0.2 秒ごとに頭から | 539 / 1825 | 542 / 1850 | 340 / 375 | 0.050 | 98% |
| speechcpp-haas-ja-dialogue | speech.cpp v0.14.0（Vulkan） | ストリーミング：0.2 秒ごとに頭から | 540 / 2028 | 538 / 2030 | 344 / 404 | 0.011 | 100% |
| parakeet-nemotron-ja | sherpa-onnx（q8・320 ms・CPU） | ストリーミング：真のストリーミング | 566 / 737 | 567 / 739 | 353 / 385 | 0.027 | 98% |
| moonshine-voice-tiny-ja | moonshine-voice（tiny・CPU） | ストリーミング：真のストリーミング。約 0.56 秒ごとに途中の文字 | 585 / 845 | 595 / 849 | 319 / 353 | 0.033 | 99% |
| nemotron-560ms | sherpa-onnx（int8・560 ms・CPU） | ストリーミング：真のストリーミング | 630 / 900 | 630 / 901 | 380 / 434 | 0.070 | 96% |
| nemotron-nemo | NeMo（560 ms・GPU） | ストリーミング：真のストリーミング | 639 / 880 | 639 / 880 | 335 / 370 | 0.048 | 97% |
| nemotron-nemo-dialogue | NeMo（560 ms・GPU） | ストリーミング：真のストリーミング | 641 / 889 | 641 / 890 | 340 / 373 | 0.055 | 97% |
| speechcpp-nemotron-streaming-ja-dialogue | speech.cpp v0.14.0（Vulkan） | ストリーミング：真のストリーミング | 664 / 994 | 665 / 994 | 377 / 432 | 0.051 | 97% |
| moonshine-voice-small-ja | moonshine-voice（small・CPU） | ストリーミング：真のストリーミング。約 0.56 秒ごとに途中の文字 | 697 / 954 | 697 / 954 | 344 / 379 | 0.028 | 99% |
| speechcpp-reazonspeech-nemo-v2 | speech.cpp（Vulkan） | ストリーミング：0.2 秒ごとに頭から | 705 / 2988 | 705 / 2988 | 351 / 397 | 0.029 | 98% |
| audiocpp-voxtral-realtime | audio.cpp | ストリーミング：80 ms ずつ | 763 / 894 | 763 / 894 | 314 / 353 | 0.128 | 89% |
| crispasr-nemotron-streaming | CrispASR | ストリーミング：真のストリーミング | 839 / 1024 | 838 / 1024 | 365 / 396 | 0.057 | 97% |
| haas-ja-v1.5-stream | haas-asr（160 ms・GPU） | ストリーミング：真のストリーミング。右に 0.64 秒待つ | 1025 / 1174 | 1025 / 1174 | 453 / 514 | 0.019 | 99% |
| audiocpp-haas-ja | audio.cpp | ストリーミング：2 秒の窓で認識し直す（右に 2 秒待つ） | 2117 / 3330 | 2117 / 3330 | 345 / 375 | 0.011 | 100% |
| crispasr-qwen3-asr-0.6b | CrispASR | ストリーミング：途中経過なし（終わりを送ってから 1 回認識） | 2168 / 4388 | 2166 / 4388 | 456 / 510 | 0.368 | 97% |
| crispasr-sensevoice | CrispASR | ストリーミング：途中経過なし（終わりを送ってから 1 回認識） | 2300 / 5280 | 2300 / 5280 | 328 / 361 | 0.032 | 98% |
| audiocpp-sensevoice | audio.cpp | ストリーミング：窓ごと | 2314 / 5280 | 2314 / 5280 | 338 / 369 | 0.034 | 98% |
| crispasr-haas-ja | CrispASR | ストリーミング：途中経過なし（終わりを送ってから 1 回認識） | 2340 / 5308 | 2340 / 5308 | 381 / 420 | 0.020 | 98% |
| audiocpp-qwen3-asr-0.6b | audio.cpp | ストリーミング：既定の 30 秒の窓 | 2407 / 5412 | 2407 / 5412 | 436 / 502 | 0.043 | 97% |

<!-- jsut-asr-tables:end -->


### TTS

<!-- stream-tts-tables:start -->
| モデル | 実行系 | 最初の音 ms（中央値） | 最初の声 ms（中央値 / 平均） | 全部届くまで ms（平均） | 比べる：ストリーミングなし ms | 注 |
|---|---|---:|---:|---:|---:|---|
| VOICEVOX（四国めたん） | voicevox_core 0.17.1（v2 の VVM） | 50 | 50 / 50 | 143 | 53 | 逐次に届く・ストリーミング対応（0.17.1 から） |
| Supertonic 3 | audio.cpp | 69 | 69 / 67 | 67 | 91 | ほぼまとめて届く |
| Supertonic 3 | CrispASR | 157 | 157 / 163 | 164 | 191 | ほぼまとめて届く |
| Irodori-TTS v4 Small | speech.cpp（Vulkan） | 439 | 439 / 431 | 535 | 571 | ほぼまとめて届く |
| Irodori-TTS v4 Small | audio.cpp | 302 | 302 / 306 | 604 | 394 | ほぼまとめて届く |
| Irodori-TTS v5 Small | speech.cpp v0.16.0（Vulkan） | 531 | 531 / 523 | 613 | 632 | ほぼまとめて届く・同じキャプション・40 ステップ |
| Irodori-TTS v5 Small MF（クローン） | speech.cpp v0.16.0（Vulkan） | 71 | 71 / 68 | 147 | 169 | 逐次に届く・Q8_0 |
| Irodori-TTS v5 Small PDD（DeNA・クローン） | speech.cpp 4-step（v0.19.0・Vulkan） | 73 | 73 / 69 | 148 | 165 | 逐次に届く・Q8_0 |
| Irodori-TTS v5 Small PDD（DeNA・クローン） | speech.cpp 4-step + w768（v0.19.0・Vulkan） | 66 | 66 / 62 | 105 | 119 | ほぼまとめて届く・Q8_0 |
| Irodori-TTS v5 Small PDD（DeNA・クローン） | speech.cpp 4-step + w384（v0.19.0・Vulkan） | 64 | 64 / 60 | 84 | 99 | ほぼまとめて届く・Q8_0 |
| Irodori-TTS v5 Small PDD（DeNA・クローン） | speech.cpp 2-step（v0.19.0・Vulkan） | 47 | 47 / 46 | 125 | 145 | 逐次に届く・Q8_0 |
| Irodori-TTS v5 Small PDD（DeNA・クローン） | speech.cpp 2-step + w384（v0.19.0・Vulkan） | 39 | 39 / 37 | 59 | 75 | ほぼまとめて届く・Q8_0 |
| Irodori-TTS v4.1 Small MF | speech.cpp（Vulkan） | 57 | 57 / 57 | 146 | 165 | 逐次に届く |
| Irodori-TTS v4.1 Small MF | audio.cpp | 125 | 125 / 125 | 420 | 207 | 逐次に届く |
| Irodori-TTS v4.1 Anime | audio.cpp | 305 | 305 / 304 | 597 | 390 | ほぼまとめて届く |
| Irodori-TTS Large | speech.cpp（Vulkan） | 1054 | 1054 / 1105 | 1234 | 1304 | ほぼまとめて届く |
| Irodori-TTS 500M v3 | audio.cpp | 263 | 263 / 270 | 551 | 351 | 逐次に届く |
| Irodori-TTS 500M v3 | CrispASR | 1718 | 1718 / 1783 | 1784 | 1800 | ほぼまとめて届く |
| Irodori-TTS 600M v3 VoiceDesign | audio.cpp | 280 | 280 / 280 | 576 | 366 | 逐次に届く |
| Irodori-TTS 600M v3 VoiceDesign | CrispASR | 1769 | 1769 / 1848 | 1850 | 1887 | ほぼまとめて届く・Q4_K |
| Qwen3-TTS 0.6B Base（クローン） | audio.cpp | 43 | 144 / 159 | 620 | 584 | 逐次に届く |
| Qwen3-TTS 0.6B Base（クローン） | CrispASR | 116 | 117 / 128 | 881 | 721 | 逐次に届く |
| Qwen3-TTS 0.6B CustomVoice（Ono_Anna） | speech.cpp（Vulkan） | 14 | 81 / 89 | 546 | 604 | 逐次に届く |
| Qwen3-TTS 0.6B CustomVoice（Ono_Anna） | CrispASR | 112 | 114 / 153 | 1132 | 869 | 逐次に届く |
| Qwen3-TTS 1.7B Base（クローン） | audio.cpp | 48 | 161 / 189 | 731 | 680 | 逐次に届く |
| Qwen3-TTS 1.7B Base（クローン） | CrispASR | 128 | 128 / 141 | 996 | 824 | 逐次に届く |
| Qwen3-TTS 1.7B CustomVoice（Ono_Anna） | speech.cpp（Vulkan） | 19 | 32 / 32 | 577 | 620 | 逐次に届く |
| Qwen3-TTS 1.7B CustomVoice（Ono_Anna） | audio.cpp | 23 | 71 / 70 | 719 | 635 | 逐次に届く |
| Qwen3-TTS 1.7B CustomVoice（Ono_Anna） | CrispASR | 118 | 118 / 120 | 1030 | 820 | 逐次に届く |
| OmniVoice | audio.cpp | 306 | 306 / 319 | 321 | 363 | ほぼまとめて届く |
| OmniVoice | CrispASR | 445 | 445 / 459 | 459 | 508 | ほぼまとめて届く |
| CosyVoice3 0.5B（クローン・カタカナで入力） | CosyVoice（公式・PyTorch） | 3427 | 3427 / 3476 | 3518 | 3473 | ほぼまとめて届く |
| CosyVoice3 0.5B（クローン・カタカナで入力） | CrispASR | 522 | 522 / 544 | 544 | 570 | ほぼまとめて届く・LLM は Q4_K |
| MOSS-TTS-Nano（クローン） | audio.cpp | 17 | 19 / 20 | 274 | 190 | 逐次に届く |
| MOSS-TTS-Local v1.5（クローン） | CrispASR | 1246 | 1246 / 1349 | 1349 | 1461 | ほぼまとめて届く |
| VoxCPM2（クローン） | audio.cpp | 62 | 62 / 62 | 697 | 686 | 逐次に届く |
| VoxCPM2（クローン） | CrispASR | 1888 | 1888 / 1892 | 1892 | 1934 | ほぼまとめて届く |
| MioTTS | CrispASR | 1342 | 1342 / 1578 | 1579 | 1637 | ほぼまとめて届く・0.6B・温度 0.8 |
| Confucius4-TTS（クローン） | audio.cpp | 2834 | 2834 / 2858 | 2859 | 2852 | ほぼまとめて届く |
| Confucius4-TTS（クローン） | CrispASR | 29847 | 29847 / 31619 | 31620 | 31792 | ほぼまとめて届く |
| Fish Audio S2 Pro（クローン） | audio.cpp | 112 | 112 / 136 | 2586 | 2419 | 逐次に届く |
| Higgs Audio TTS 3 4B（クローン） | audio.cpp | 185 | 207 / 200 | 997 | 965 | 逐次に届く |
| GPT-SoVITS v2ProPlus（クローン） | GPT-SoVITS（PyTorch） | 309 | 309 / 465 | 1008 | 1327 | 逐次に届く |
| Qwen3-TTS 1.7B VoiceDesign（声を文章で指定） | audio.cpp | 24 | 25 / 40 | 753 | 710 | 逐次に届く・説明：落ち着いた若い女性の声 |
| LFM2.5-Audio-1.5B-JP（TTS） | audio.cpp | 22 | 51 / 54 | 331 | 328 | 逐次に届く |
| ZONOS3-Mini | audio.cpp | 61 | 88 / 97 | 240 | 225 | 逐次に届く |
| Phonon 40M ja（付属の声） | ptts（Rust・CPU 8 スレッド） | 24 | 24 / 25 | 277 | 280 | 逐次に届く・q8 |
| Pocket TTS ja（CC BY 版・声 female_03） | pocket-tts（PyTorch・CPU 8 スレッド） | 47 | 47 / 48 | 732 | 754 | 逐次に届く・6 層 |
| Pocket TTS ja（CC BY 版・声 female_03） | pocket-tts（PyTorch・CPU 8 スレッド） | 123 | 123 / 126 | 1817 | 1876 | 逐次に届く・24 層 |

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
- 測定日：2026-11-17〜22。あとから足したモデルの日付は [CHANGELOG](../CHANGELOG.md)
- 実行系の入れ方：[docs/runtimes.md](../docs/runtimes.md)。モデルの名前と立ち上げ方：[runtimes/catalog.py](../runtimes/catalog.py)
- 表と、各モデルの「最も速いのは」の文は、結果の JSON から [make_runtime_page.py](make_runtime_page.py) で作る。「精度が落ちない」は、この 100 発話と 4 つの評価データ（測ったものだけ）のどれでも、CER が表の先頭の構成の +0.015 以内。TTS は、最も正確な構成の +0.015 以内

**ASR**（[asr/scripts/eval_asr.py](asr/scripts/eval_asr.py)）
- 速さ：`timing100`（ReazonSpeech 40・Common Voice 30・FLEURS 30 発話、平均 8.5 秒。[ASR の速さのページ](asr/2026-11-timing.md) と同じ）を 1 発話ずつ
  認識し、認識し終えるまでの平均。GPU と CPU（8 スレッド）。speech.cpp は新しい長さの音声で GPU のシェーダーを作り直すので、
  100 発話をすべて 1 回通してから測った（ほかは 3 発話でウォームアップ）
- 精度：同じ 100 発話の、読み（カナ）で比べた CER。もっと多い発話での精度は [ASR の精度のページ](asr/2026-11-3sets.md)
- メモリ：`timing100` の最長 10 発話（18〜24 秒）を認識したときの最大。GPU は読み込む前からの増え方（nvidia-smi の GPU 全体の使用量）、
  RAM は測定の処理とサーバーなどの子プロセスの合計。読み込み時間はモデルを取ってきたあとの 2 回目の読み込み

**TTS**（[tts/scripts/bench_tts.py](tts/scripts/bench_tts.py)・[tts/scripts/score_tts.py](tts/scripts/score_tts.py)）
- 速さ：[TTS のページ](tts/2026-11-tts.md) と同じ 20 文を 1 文ずつ合成し、作り終えるまでの平均（ストリーミングは使わない）
- 精度：合成した音声を 3 つの ASR で書き起こした読みの CER の中央値（同じページの方法）。声の自然さの評価ではない
- 声：声を選べるモデルは同じ声（Qwen3-TTS CustomVoice は Ono_Anna、Supertonic 3 は F1）。参照音声で声をクローンするモデルは、
  すべて同じ参照音声（Common Voice の 1 発話・5.5 秒、[data/voices](../data/voices/README.md)）
- メモリと読み込み時間：3 文（最短・中間・最長）を合成したときの最大
- CPU：小さいモデルだけ、同じ 20 文を CPU（8 スレッド）で合成した平均
- 最初の声：同じ 20 文をストリーミングで要求し、振幅が 1% を超える音が届くまでの中央値（先頭の無音を除く。[ストリーミング](#ストリーミング)）
- UTMOS：自然さの推定（UTMOS22 strong、1〜5）の 20 文の平均（[tts/scripts/quality_tts.py](tts/scripts/quality_tts.py)）。
  英語の読み上げで学習した推定器なので、日本語では値そのものより比べ合いに使う
- 話者の近さ：参照音声との話者ベクトル（microsoft/wavlm-base-plus-sv）のコサイン類似度。参照音声でクローンするモデルだけ
