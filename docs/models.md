<!-- このファイルは scripts/build_readme.py が data/models.toml から作る。直接編集しない。 -->
# モデルの詳細

一覧に載せている全モデルの、測った値・開発元・大きさ・ライセンス・メモです。data/models.toml から scripts/build_readme.py で作るので、直接は編集しません。

ASR は会話の CER、TTS は 1 文の時間の短い順です。**†** はその評価データで学習していて有利なもの、太字は † を除いた最良。ストリーミングの ○ は真のストリーミング、△ は短く区切って認識し直す疑似ストリーミングで測ったもの、— は測っていないもの。速さ（GPU・CPU の ms）は、どの評価データでも CER の差が元の構成の +0.015 以内の実行系の中で最も速い値です。音素→文字は、音素を話し終えてから対応する文字が初めて出るまでの時間で、ストリーミングの列の方式で測りました（選び方は速さと同じ）。最初の声の ＊ は、ストリーミングせず 1 文を作り終えたときに届く時間（1 文の時間の中央値）です。

商用の「条件つき」は年商などの条件を満たせば使えるもの、「不明」はライセンスの記載が無いもの。ライセンスは 2026-11-21 に公式ページで確かめました。使う前に公式ページを見てください。

[README に戻る](../README.md)

## ASR（音声認識）

| モデル | FLEURS | ReazonSpeech | CV | 会話 | GPU ms | CPU ms | 音素→文字 ms（中央値 / p90） | ストリーミング | 値を測った構成 |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) | **0.011** | 0.047 | **0.012** | **0.086** | 186 | 734 | 163 / 319 | △ | [CrispASR（速さ：GPU CrispASR・CPU CrispASR）（音素→文字：CrispASR）](../benchmarks/2026-11-runtimes.md) |
| [Qwen3-ASR (1.7B / 0.6B)](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) | 0.027 | 0.180 | 0.035 | 0.087 | 195 | 1774 | 180 / 361 | △ | [speech.cpp・1.7B（速さ：GPU speech.cpp・CPU speech.cpp）（音素→文字：speech.cpp）](../benchmarks/2026-11-runtimes.md) |
| [Kanaria v1.0](https://huggingface.co/Parakeet-Inc/kanaria) | 0.024 | 0.129† | 0.026† | 0.087 | 54 | 72 | 121 / 268 | △ | [公式の onnxruntime・CPU・q8（速さ：GPU sherpa-onnx・CPU sherpa-onnx）（音素→文字：speech.cpp）](../benchmarks/asr/2026-11-3sets.md) |
| [Haas-ja v1.5 4bit 圧縮版](https://huggingface.co/StudioYebisu-ship-it/Haas-ja-v1.5-Ternary-4bit) | 0.017 | 0.130† | 0.010† | 0.087 | 71 | 276 | 219 / 442 | △ | [付属の PyTorch（速さ：GPU PyTorch・CPU PyTorch）（音素→文字：PyTorch）](../benchmarks/asr/2026-11-3sets.md) |
| [Haas-ja v1.5](https://huggingface.co/third-intelligence/Haas-ja-v1.5) | 0.017 | 0.126† | 0.010† | 0.088 | 46 | 115 | 151 / 376 | △ | [haas-asr（速さ：GPU haas-asr・CPU ONNX（公式・int8））（音素→文字：haas-asr）](../benchmarks/asr/2026-11-3sets.md) |
| [KLab-ASR v1.0](https://huggingface.co/TUT-SLP-lab/KLab-ASR-v1.0) | 0.017 | 0.089† | 0.018 | 0.091 | 41 | 262 | 151 / 359 | △ | [NeMo（速さ：GPU NeMo・CPU speech.cpp）（音素→文字：NeMo）](../benchmarks/asr/2026-11-3sets.md) |
| [Fun-ASR-MLT-Nano-2512](https://huggingface.co/FunAudioLLM/Fun-ASR-MLT-Nano-2512) | 0.012 | 0.058 | 0.020 | 0.095 | 662 | 1748 | 512 / 1044 | △ | [funasr（速さ：GPU funasr・CPU funasr）（音素→文字：funasr）](../benchmarks/asr/2026-11-3sets.md) |
| [chibi-asr-v2](https://huggingface.co/simulacra-inc/chibi-asr-v2) | 0.032 | 0.138† | 0.035 | 0.096 | 59 | 158 | 135 / 307 | ○ | [speech.cpp 0.21.0・Q8_0・ビーム幅 8（速さ：GPU speech.cpp・CPU PyTorch）（音素→文字：speech.cpp）](../benchmarks/asr/2026-11-3sets.md) |
| [Nemotron 3.5 ASR Streaming Japanese v0.1 (Parakeet)](https://huggingface.co/Parakeet-Inc/nemotron-3.5-asr-streaming-japanese) | 0.047 | 0.144† | 0.043† | 0.097 | 1423 | 772 | 566 / 737 | ○ | [sherpa-onnx・CPU・320 ms（速さ：GPU sherpa-onnx・CPU sherpa-onnx）（音素→文字：sherpa-onnx）](../benchmarks/asr/2026-11-3sets.md) |
| [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) | 0.017 | 0.054 | 0.022 | 0.102 | 113 | 210 | 135 / 288 | △ | [CrispASR（速さ：GPU CrispASR・CPU CrispASR）（音素→文字：CrispASR）](../benchmarks/2026-11-runtimes.md) |
| [hKomi Transcribe Nano ja](https://huggingface.co/hKomi/hkomi-transcribe-nano-ja) | 0.015† | 0.076 | 0.015† | 0.110 | 224 | 402 | 209 / 399 | △ | [Transformers・verbatim（速さ：GPU Transformers・CPU Transformers）（音素→文字：Transformers）](../benchmarks/asr/2026-11-3sets.md) |
| [Parakeet TDT-CTC 0.6B ja](https://huggingface.co/nvidia/parakeet-tdt_ctc-0.6b-ja) | 0.032 | 0.090† | 0.021 | 0.116 | 47 | 164 | 69 / 235 | △ | [NeMo（速さ：GPU speech.cpp・CPU sherpa-onnx）（音素→文字：speech.cpp）](../benchmarks/asr/2026-11-3sets.md) |
| [parakeet-ctc-0.6b-ja-far-field](https://huggingface.co/SONATSUKI/parakeet-ctc-0.6b-ja-far-field) | 0.024† | 0.092† | 0.029† | 0.118 | — | 169 | 110 / 276 | △ | [sherpa-onnx・int8（速さ：CPU sherpa-onnx）（音素→文字：sherpa-onnx・CPU）](../benchmarks/asr/2026-11-3sets.md) |
| [Cohere ASR ja v0.1](https://huggingface.co/efwkjn/cohere-asr-ja-v0.1) | 0.022 | 0.092 | 0.016 | 0.121 | 177 | 1295 | 178 / 350 | △ | [CrispASR（速さ：GPU CrispASR・CPU CrispASR）（音素→文字：CrispASR）](../benchmarks/2026-11-runtimes.md) |
| [Haas-ja v1.0](https://huggingface.co/third-intelligence/Haas-ja-v1.0) | 0.019 | 0.036† | 0.006† | 0.123 | 44 | 310 | 102 / 265 | △ | [haas-asr（速さ：GPU haas-asr・CPU speech.cpp）（音素→文字：speech.cpp）](../benchmarks/asr/2026-11-3sets.md) |
| [SenseVoiceSmall](https://github.com/QwenAudio/SenseVoice) | 0.049 | 0.181 | 0.042 | 0.126 | 36 | 85 | 167 / 313 | △ | [sherpa-onnx（速さ：GPU sherpa-onnx・CPU sherpa-onnx）（音素→文字：sherpa-onnx）](../benchmarks/asr/2026-11-3sets.md) |
| [Parakeet TDT-CTC 0.6B ja 対話版](https://huggingface.co/dena-ai/parakeet-tdt_ctc-0.6b-ja-dialogue) | 0.016† | 0.090† | 0.019† | 0.126 | 46 | 302 | 42 / 256 | △ | [NeMo（速さ：GPU speech.cpp・CPU speech.cpp）（音素→文字：speech.cpp）](../benchmarks/2026-11-runtimes.md) |
| [Nemotron Speech ASR 0.6B ja 対話版 (streaming)](https://huggingface.co/dena-ai/nemotron-3.5-asr-streaming-0.6b-ja-dialogue) | 0.053† | 0.191 | 0.048† | 0.126 | 181 | 619 | 640 / 882 | ○ | [NeMo（GPU）（速さ：GPU speech.cpp・CPU speech.cpp）（音素→文字：NeMo）](../benchmarks/2026-11-runtimes.md) |
| [Cohere Transcribe (03-2026)](https://huggingface.co/CohereLabs/cohere-transcribe-03-2026) | 0.021 | 0.048 | 0.016 | 0.135 | 123 | 674 | 147 / 339 | △ | [sherpa-onnx（速さ：GPU audio.cpp・CPU sherpa-onnx）（音素→文字：audio.cpp）](../benchmarks/asr/2026-11-3sets.md) |
| [Whisper large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) | 0.021 | 0.072 | 0.026 | 0.141 | 223 | 5644 | 251 / 461 | △ | [Transformers（速さ：GPU CrispASR・CPU Transformers）（音素→文字：CrispASR）](../benchmarks/asr/2026-11-3sets.md) |
| [ReazonSpeech k2-v2](https://huggingface.co/reazon-research/reazonspeech-k2-v2) | 0.033 | 0.026† | 0.022 | 0.142 | 64 | 80 | 150 / 417 | △ | [sherpa-onnx（速さ：GPU sherpa-onnx・CPU sherpa-onnx）（音素→文字：sherpa-onnx）](../benchmarks/asr/2026-11-3sets.md) |
| [anime-whisper](https://huggingface.co/litagin/anime-whisper) | 0.039 | 0.189† | 0.034 | 0.142 | 212 | 3152 | 231 / 401 | △ | [Transformers（速さ：GPU faster-whisper・CPU faster-whisper）（音素→文字：Transformers）](../benchmarks/asr/2026-11-3sets.md) |
| [Kotoba-Whisper v2.2](https://huggingface.co/kotoba-tech/kotoba-whisper-v2.2) | 0.036 | 0.110† | 0.031 | 0.145 | 217 | 3278 | 264 / 420 | △ | [faster-whisper・int8・beam 5（ほかは beam 1）・先頭に 0.5 秒の無音（速さ：GPU faster-whisper・CPU faster-whisper）（音素→文字：faster-whisper）](../benchmarks/asr/2026-08-jsut20.md) |
| [Haas-ja v1.0 対話版](https://huggingface.co/dena-ai/Haas-ja-v1.0-dialogue) | 0.019† | 0.047† | 0.009† | 0.148 | 44 | 309 | 91 / 312 | △ | [haas-asr（速さ：GPU haas-asr・CPU speech.cpp）（音素→文字：speech.cpp）](../benchmarks/2026-11-runtimes.md) |
| [ReazonSpeech NeMo v2](https://huggingface.co/reazon-research/reazonspeech-nemo-v2) | 0.032 | 0.037† | 0.031 | 0.154 | 111 | 496 | 148 / 357 | △ | [NeMo（速さ：GPU speech.cpp・CPU speech.cpp）（音素→文字：speech.cpp）](../benchmarks/2026-11-runtimes.md) |
| [Haas-ja v1.0 三値圧縮版](https://huggingface.co/StudioYebisu-ship-it/Haas-ja-v1.0-Ternary) | 0.029 | 0.083† | 0.022† | 0.161 | 68 | 274 | 106 / 275 | △ | [付属の PyTorch（速さ：GPU PyTorch・CPU PyTorch）（音素→文字：PyTorch）](../benchmarks/asr/2026-11-3sets.md) |
| [Parakeet CTC 1.1B ja](https://huggingface.co/grider-transwithai/parakeet-ctc-1.1b-ja) | 0.049 | 0.083 | 0.038 | 0.163 | 74 | 519 | 173 / 338 | △ | [NeMo（速さ：GPU NeMo・CPU NeMo）（音素→文字：NeMo）](../benchmarks/asr/2026-11-3sets.md) |
| [Moonshine Streaming ja（small / tiny）](https://huggingface.co/moonshine-ai/moonshine-streaming-small-ja) | 0.040 | 0.199 | 0.050 | 0.169 | 167 | 253 | 694 / 960 | ○ | [Transformers・small（速さ：GPU Transformers・CPU Transformers）（音素→文字：moonshine-voice）](../benchmarks/asr/2026-11-3sets.md) |
| [TinyASR ja](https://github.com/dkaraush/tinyasr) | 0.035 | 0.088 | 0.033 | 0.170 | — | 131 | 87 / 264 | ○ | [tinyasr・CPU 8 スレッド・ビーム幅 4（速さ：CPU tinyasr）（音素→文字：tinyasr・CPU）](../benchmarks/asr/2026-11-3sets.md) |
| [Moonshine tiny-ja](https://huggingface.co/UsefulSensors/moonshine-tiny-ja) | 0.076 | 0.071 | 0.045 | 0.171 | 238 | 175 | 325 / 849 | △ | [Transformers（速さ：GPU Transformers・CPU Transformers）（音素→文字：Transformers）](../benchmarks/asr/2026-11-3sets.md) |
| [Fun-ASR-Nano-2512](https://github.com/QwenAudio/Fun-ASR) | 0.028 | 0.123 | 0.032 | 0.172 | 137 | 701 | — | — | [funasr（速さ：GPU CrispASR・CPU CrispASR）](../benchmarks/asr/2026-11-3sets.md) |
| [Nemotron Speech ASR 0.6B (streaming)](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) | 0.062 | 0.200 | 0.098 | 0.180 | 460 | 1472 | 639 / 880 | ○ | [NeMo（GPU）（速さ：GPU NeMo・CPU NeMo）（音素→文字：NeMo）](../benchmarks/asr/2026-11-3sets.md) |
| [Granite Speech 5.0 470M TurboCTC](https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc) | 0.025 | 0.071† | 0.013† | 0.181 | 16 | 234 | 104 / 304 | △ | [Transformers（速さ：GPU Transformers・CPU Transformers）（音素→文字：Transformers）](../benchmarks/asr/2026-11-3sets.md) |
| [LFM2.5-Audio-1.5B-JP](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP) | 0.033 | 0.246 | 0.034 | 0.182 | 155 | 1303 | — | — | [audio.cpp（速さ：GPU audio.cpp・CPU audio.cpp）](../benchmarks/2026-11-runtimes.md) |
| [parakeet-ja-fazon](https://huggingface.co/FazonNexus/parakeet-ja-fazon) | 0.065 | 0.216† | 0.104 | 0.184 | 51 | 325 | 133 / 317 | △ | [NeMo（速さ：GPU NeMo・CPU NeMo）（音素→文字：NeMo）](../benchmarks/asr/2026-11-3sets.md) |
| [Granite Speech 4.1 2B](https://huggingface.co/ibm-granite/granite-speech-4.1-2b) | 0.056 | 0.083† | 0.061† | 0.189 | 494 | 2531 | — | — | [CrispASR・Q4_K（ほかは Q8_0 か元の精度）（速さ：GPU CrispASR・CPU CrispASR）](../benchmarks/2026-11-runtimes.md) |
| [chibi-asr](https://huggingface.co/simulacra-inc/chibi-asr) | 0.049 | 0.085† | 0.039† | 0.207 | 268 | 396 | — | — | [PyTorch・ビームサーチ（速さ：GPU PyTorch・CPU PyTorch）](../benchmarks/asr/2026-11-3sets.md) |
| [Moonshine base-ja](https://huggingface.co/UsefulSensors/moonshine-base-ja) | 0.067 | **0.044** | 0.033 | 0.216 | 323 | 303 | — | — | [Transformers（速さ：GPU Transformers・CPU Transformers）](../benchmarks/asr/2026-11-3sets.md) |
| [Granite 4.0 1B Speech](https://huggingface.co/ibm-granite/granite-4.0-1b-speech) | 0.029 | 0.092† | 0.014† | 0.223 | 1198 | 5106 | — | — | [Transformers（速さ：GPU Transformers・CPU Transformers）](../benchmarks/asr/2026-11-3sets.md) |
| [Voxtral Mini 4B Realtime](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602) | 0.060 | 0.183 | 0.061 | 0.226 | 1358 | — | 764 / 895 | ○ | [Transformers（会話は CrispASR）（速さ：GPU CrispASR）（音素→文字：audio.cpp）](../benchmarks/asr/2026-11-3sets.md) |
| [VibeVoice-ASR](https://huggingface.co/microsoft/VibeVoice-ASR) | — | — | — | — | — | — | — | — | — |

### 開発元・大きさ・ライセンス（ASR）

| モデル | 開発元 | 日本語 | 動かし方 | 大きさ | ライセンス | 商用 |
|---|---|---|---|---|---|---|
| [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) | Cohere | 多言語 | PyTorch（transformers の開発版）, CrispASR (GGUF) | 2B（BF16 約 4.1 GB、Q8_0 約 2.3 GB） | Apache-2.0 | 可 |
| [Qwen3-ASR (1.7B / 0.6B)](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) | Alibaba (Qwen) | 多言語 | PyTorch, sherpa-onnx, speech.cpp, audio.cpp, CrispASR | 1.7B / 0.6B | Apache-2.0 | 可 |
| [Kanaria v1.0](https://huggingface.co/Parakeet-Inc/kanaria) | Parakeet | 専用 | ONNX（公式の onnxruntime）, sherpa-onnx, speech.cpp 0.18.0 以降（GGUF） | 262M | Apache-2.0 | 可 |
| [Haas-ja v1.5 4bit 圧縮版](https://huggingface.co/StudioYebisu-ship-it/Haas-ja-v1.5-Ternary-4bit) | StudioYebisu（Haas-ja の非公式の圧縮版） | 専用 | PyTorch（付属のスクリプト） | 重み 339 MB（読み込むと元の大きさに展開） | Apache-2.0 | 可 |
| [Haas-ja v1.5](https://huggingface.co/third-intelligence/Haas-ja-v1.5) | Third Intelligence | 専用 | haas-asr (PyTorch), speech.cpp, ONNX, Core ML | 629M（重み 約 1.3 GB） | Apache-2.0 | 可 |
| [KLab-ASR v1.0](https://huggingface.co/TUT-SLP-lab/KLab-ASR-v1.0) | 豊橋技術科学大学 | 専用 | NeMo, speech.cpp | 0.6B（q8 約 0.65 GB） | CC-BY-NC-4.0 | 不可 |
| [Fun-ASR-MLT-Nano-2512](https://huggingface.co/FunAudioLLM/Fun-ASR-MLT-Nano-2512) | Alibaba (FunAudioLLM) | 多言語 | funasr (PyTorch), CrispASR | 約 0.8B | Apache-2.0 | 可 |
| [chibi-asr-v2](https://huggingface.co/simulacra-inc/chibi-asr-v2) | Simulacra | 専用 | PyTorch, speech.cpp 0.21.0 以降（GGUF）, chibi-runtime 0.7.0 以降（WebAssembly・ブラウザ。未測定） | 25.0M（speech.cpp の Q8_0 29 MB） | Apache-2.0 | 可 |
| [Nemotron 3.5 ASR Streaming Japanese v0.1 (Parakeet)](https://huggingface.co/Parakeet-Inc/nemotron-3.5-asr-streaming-japanese) | Parakeet | 専用 | ONNX（Parapper。sherpa-onnx で読める形に写して測った） | 0.6B（q8 の encoder 620 MB） | OpenMDW-1.1 | 可 |
| [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) | Cohere | 多言語 | PyTorch（transformers の開発版）, CrispASR (GGUF) | 450M（BF16 約 0.9 GB、Q8_0 約 0.5 GB） | Apache-2.0 | 可 |
| [hKomi Transcribe Nano ja](https://huggingface.co/hKomi/hkomi-transcribe-nano-ja) | hKomi | 専用 | PyTorch（transformers 5.27 以降）, transcribe.cpp（GGUF・未測定） | 456M（BF16 約 0.9 GB） | Apache-2.0 | 可 |
| [Parakeet TDT-CTC 0.6B ja](https://huggingface.co/nvidia/parakeet-tdt_ctc-0.6b-ja) | NVIDIA | 専用 | NeMo, sherpa-onnx, speech.cpp, CrispASR | 0.6B | CC-BY-4.0 | 可 |
| [parakeet-ctc-0.6b-ja-far-field](https://huggingface.co/SONATSUKI/parakeet-ctc-0.6b-ja-far-field) | SONATSUKI | 専用 | NeMo, sherpa-onnx | 0.6B | CC-BY-4.0 | 可 |
| [Cohere ASR ja v0.1](https://huggingface.co/efwkjn/cohere-asr-ja-v0.1) | efwkjn（Cohere Transcribe の日本語版） | 専用 | CrispASR (GGUF) | 2B（Q8_0 約 2.4 GB） | 記載なし（元の Cohere Transcribe は Apache-2.0） | 不明 |
| [Haas-ja v1.0](https://huggingface.co/third-intelligence/Haas-ja-v1.0) | Third Intelligence | 専用 | haas-asr (PyTorch), speech.cpp, audio.cpp, CrispASR | 重み 約 1.2 GB | Apache-2.0 | 可 |
| [SenseVoiceSmall](https://github.com/QwenAudio/SenseVoice) | Alibaba (FunAudioLLM) | 多言語 | FunASR, ONNX, sherpa-onnx, CrispASR, audio.cpp | 約 234M | コード MIT・モデル FunASR Model License v1.1（出典の表示が必要） | 可 |
| [Parakeet TDT-CTC 0.6B ja 対話版](https://huggingface.co/dena-ai/parakeet-tdt_ctc-0.6b-ja-dialogue) | DeNA | 専用 | NeMo, speech.cpp（v0.14.0） | 0.6B | CC-BY-4.0 | 可 |
| [Nemotron Speech ASR 0.6B ja 対話版 (streaming)](https://huggingface.co/dena-ai/nemotron-3.5-asr-streaming-0.6b-ja-dialogue) | DeNA | 専用 | NeMo, speech.cpp（v0.14.0） | 0.6B | OpenMDW-1.1 | 可 |
| [Cohere Transcribe (03-2026)](https://huggingface.co/CohereLabs/cohere-transcribe-03-2026) | Cohere | 多言語 | PyTorch, sherpa-onnx, audio.cpp, CrispASR | Q4_K 約 1.5 GB 〜 Q8_0 約 2.4 GB | Apache-2.0（取得に同意が必要） | 可 |
| [Whisper large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) | OpenAI | 多言語 | faster-whisper, whisper.cpp, CrispASR, Transformers | 809M | MIT | 可 |
| [ReazonSpeech k2-v2](https://huggingface.co/reazon-research/reazonspeech-k2-v2) | Reazon Holdings | 専用 | sherpa-onnx | 159M | Apache-2.0 | 可 |
| [anime-whisper](https://huggingface.co/litagin/anime-whisper) | litagin | 専用 | Transformers, faster-whisper, CrispASR（whisper.cpp） | 約 756M（Kotoba-Whisper v2.0 ベース） | MIT | 可 |
| [Kotoba-Whisper v2.2](https://huggingface.co/kotoba-tech/kotoba-whisper-v2.2) | Kotoba Technologies | 専用 | Transformers, faster-whisper, whisper.cpp | 約 756M | Apache-2.0 | 可 |
| [Haas-ja v1.0 対話版](https://huggingface.co/dena-ai/Haas-ja-v1.0-dialogue) | DeNA | 専用 | haas-asr (PyTorch), speech.cpp（v0.14.0） | 重み 約 1.2 GB | Apache-2.0 | 可 |
| [ReazonSpeech NeMo v2](https://huggingface.co/reazon-research/reazonspeech-nemo-v2) | Reazon Holdings | 専用 | NVIDIA NeMo, speech.cpp, CrispASR | 619M | Apache-2.0 | 可 |
| [Haas-ja v1.0 三値圧縮版](https://huggingface.co/StudioYebisu-ship-it/Haas-ja-v1.0-Ternary) | StudioYebisu（Haas-ja の非公式の圧縮版） | 専用 | PyTorch（付属のスクリプト） | 重み 167 MB（読み込むと元の大きさに展開） | Apache-2.0 | 可 |
| [Parakeet CTC 1.1B ja](https://huggingface.co/grider-transwithai/parakeet-ctc-1.1b-ja) | grider-transwithai（NVIDIA Parakeet の日本語版） | 専用 | NVIDIA NeMo | 1.1B | Apache-2.0（元の Parakeet は CC-BY-4.0） | 可 |
| [Moonshine Streaming ja（small / tiny）](https://huggingface.co/moonshine-ai/moonshine-streaming-small-ja) | Moonshine AI | 専用 | Transformers, moonshine-voice（公式・量子化 ONNX・CPU） | 113M / 27M | MIT | 可 |
| [TinyASR ja](https://github.com/dkaraush/tinyasr) | dkaraush | 専用 | tinyasr（公式・Rust・int4・CPU・ブラウザ） | 約 39 MB（int4・日本語） | GPL-3.0 | 条件つき |
| [Moonshine tiny-ja](https://huggingface.co/UsefulSensors/moonshine-tiny-ja) | Moonshine AI (Useful Sensors) | 専用 | Transformers, ONNX, CrispASR | 27M | Moonshine AI Community License（年商 100 万ドル未満なら商用可） | 条件つき |
| [Fun-ASR-Nano-2512](https://github.com/QwenAudio/Fun-ASR) | Alibaba (FunAudioLLM) | 多言語 | PyTorch, sherpa-onnx, CrispASR, audio.cpp | 約 0.8B（音声エンコーダ + Qwen3-0.6B デコーダ） | Apache-2.0 | 可 |
| [Nemotron Speech ASR 0.6B (streaming)](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) | NVIDIA | 多言語 | NeMo, sherpa-onnx, audio.cpp, CrispASR | 0.6B | OpenMDW-1.1 | 可 |
| [Granite Speech 5.0 470M TurboCTC](https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc) | IBM | 多言語 | Transformers (>=5.16), transcribe.cpp (GGUF) | 470M（エンコーダのみ・CTC） | Apache-2.0 | 可 |
| [LFM2.5-Audio-1.5B-JP](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP) | Liquid AI | 専用 | audio.cpp, CrispASR | 1.5B（重み 約 3.5 GB） | LFM Open License v1.0（年商 1000 万ドル未満は商用可） | 条件つき |
| [parakeet-ja-fazon](https://huggingface.co/FazonNexus/parakeet-ja-fazon) | FazonNexus | 専用 | NeMo, ONNX（ブラウザの WebGPU） | 0.6B | CC-BY-4.0 | 可 |
| [Granite Speech 4.1 2B](https://huggingface.co/ibm-granite/granite-speech-4.1-2b) | IBM | 多言語 | Transformers, CrispASR | 2B | Apache-2.0 | 可 |
| [chibi-asr](https://huggingface.co/simulacra-inc/chibi-asr) | Simulacra | 専用 | PyTorch, chibi-runtime（WebAssembly・ブラウザ・Node.js） | 27.7M | Apache-2.0 | 可 |
| [Moonshine base-ja](https://huggingface.co/UsefulSensors/moonshine-base-ja) | Moonshine AI (Useful Sensors) | 専用 | Transformers, ONNX, CrispASR | 重み 約 240 MB | Moonshine AI Community License（年商 100 万ドル未満なら商用可） | 条件つき |
| [Granite 4.0 1B Speech](https://huggingface.co/ibm-granite/granite-4.0-1b-speech) | IBM | 多言語 | Transformers, CrispASR | 1B（重み 約 4.4 GB） | Apache-2.0 | 可 |
| [Voxtral Mini 4B Realtime](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602) | Mistral AI | 多言語 | Transformers, vLLM, audio.cpp, CrispASR | 4B（重み 約 8.3 GB） | Apache-2.0 | 可 |
| [VibeVoice-ASR](https://huggingface.co/microsoft/VibeVoice-ASR) | Microsoft | 多言語 | PyTorch | 約 8B | MIT | 可 |

### メモ（ASR）

- **Cohere Transcribe 2**：2026-12-07 公開。FLEURS・CV・会話で最上位級（学習データは非公開で、FLEURS・CV を含む可能性はある）。同じ句を繰り返す暴走が、PyTorch では ReazonSpeech の 1000 発話中 1 件あり（CER 0.063）、CrispASR では止まる（0.047）。GPU は CrispASR で 約 185 ms
- **Qwen3-ASR (1.7B / 0.6B)**：会話で最もよいが、放送の話し言葉で崩れる。speech.cpp（GPU）で 1.7B が 約 195 ms（PyTorch の約 4 倍速い）。0.6B は会話 0.098。アニメ調の声向けの ja-anime 版（CrispASR）は会話 0.108 で、元の 1.7B より悪い。sherpa-onnx では言語の指定が必要
- **Kanaria v1.0**：2026-12-09 公開。ReazonSpeech k2-v2 から追加学習。CPU で 1 発話 約 70 ms（sherpa-onnx。公式の onnxruntime は 約 110 ms）、会話 0.087 は全構成で上位。ReazonSpeech の値は、正解の区切りの外の声まで書き起こすため悪く出る
- **Haas-ja v1.5 4bit 圧縮版**：2026-12-18 公開。精度は v1.5 とほぼ同じで、GPU メモリは 3.9 → 1.5 GB。GPU では元より遅く、CPU では少し速い。同時に公開された三値版（176 MB）は会話 0.137 と悪く、1000 発話中 124 で何も出さない
- **Haas-ja v1.5**：2026-12-18 公開。v1.0 の後継で、会話が 0.123 → 0.088 とはっきり良くなり、GPU の速さは同じ。ReazonSpeech が悪いのは、主に正解の区切りの前後の声まで書き起こすため。真のストリーミング（公式の既定の遅れ 0.8 秒）もでき、会話 0.106、音素から文字まで 約 1 秒。言いよどみを省く書き方と、特定の話者だけを追う機能がある（省く書き方は会話 0.107。話者を追う機能は未測定）。公式の ONNX 版（int8）は CPU だけで 1 発話 115 ms（元の PyTorch の約 3 分の 1）、精度は同じ。CPU でも真のストリーミングができ、その会話の値は 0.090
- **KLab-ASR v1.0**：2026-12-11 公開。日本語専用で、ReazonSpeech・J-CHAT・YODAS の約 5.8 万時間で学習。会話 0.091 は Haas-ja（0.123）よりはっきりよく、GPU の速さは同じくらい。句読点を出さず、フィラーや冒頭の感動詞を落とすことがある。非商用
- **Fun-ASR-MLT-Nano-2512**：どの評価データでも上位（FLEURS は学習との重なりの疑い）。CrispASR は GPU で 約 155 ms だが、文の途中が「。。」に化けることがある（CPU では正しく動く）。1 回の認識が 0.25 秒の間隔に追いつかないので、話している途中の文字は約 510 ms 遅れ、話し終わってから確定まで約 1.4 秒かかる
- **chibi-asr-v2**：2026-12-31 公開。2,500 万パラメータで、会話 0.096 と、10 倍以上大きいモデルに近い（前の chibi-asr は 0.207）。同じ重みで、発話全体でも 320 ms ずつの真のストリーミングでも使える。ストリーミングでは会話 0.113、CPU で音素から文字まで 約 460 ms。ただし「うん。」のような短い相づちに何も出さないことが増える（1000 発話中 1 → 37）。放送の話し言葉は、正解の区切りの外の声まで書き起こすことが多く 0.138。声の無い音には「あっ」などと書くことがあるので、VAD が要る
- **Nemotron 3.5 ASR Streaming Japanese v0.1 (Parakeet)**：2026-12-08 公開。Nemotron を日本語 約 4.4 万時間で追加学習。会話 0.097 は真のストリーミングで上位（Haas-ja v1.5 の ONNX 版は 0.090、DeNA の対話版は 0.126）。CPU で 1 発話 約 770 ms、音素から文字まで 約 570 ms。配布は CPU 向けの q8 の ONNX だけなので、GPU では約 1420 ms とかえって遅い
- **Cohere Transcribe 2 Nano**：Transcribe 2 の小型版。前の版（2B）とほぼ同じ精度で、CrispASR なら GPU 約 115 ms・CPU 約 210 ms。会話の CER は、PyTorch では 1000 発話中 1 件の暴走で 0.128、CrispASR では 0.102
- **hKomi Transcribe Nano ja**：2026-12-15 公開。Cohere Transcribe 2 Nano を、商用で使えるデータ（CC0・CC BY）だけの日本語で追加学習したもの。PyTorch どうしでは元のモデルと同じ速さ。会話 0.110 は 1000 発話中 1 件の暴走を含み、除くと 0.092（元は 0.101）。放送の話し言葉は 0.076 と、元（0.055）より悪い。元のモデルは CrispASR で約 2 倍速く動くが、こちらは対応する配布が無い。281M の小さい Pico もある（未測定）
- **Parakeet TDT-CTC 0.6B ja**：GPU 約 45〜50 ms・CPU 約 165 ms。疑似ストリーミングで文字が出るまで 約 70 ms と速い
- **parakeet-ctc-0.6b-ja-far-field**：2026-12-22 公開。Parakeet TDT-CTC 0.6B ja を、離れたマイクの音（残響と雑音）で追加学習したもの。CPU の速さは元と同じ（169 ms）で、この測定の近い音声では、会話の CER も元とほぼ同じ。遠い音声での精度は測っていない（モデルカードでは、残響と雑音で元より良く、テレビの音では悪い）。声のない雑音にも文字を出すことがあるので、VAD と組み合わせる
- **Cohere ASR ja v0.1**：Cohere Transcribe の日本語の追加学習版。放送の話し言葉では元より悪い。GPU 約 175 ms
- **Haas-ja v1.0**：3 つの評価データの平均順位で 1 位・GPU 約 45 ms。ReazonSpeech と Common Voice で学習しているので、その 2 つは有利
- **SenseVoiceSmall**：CPU 約 85 ms・GPU 約 40 ms と速いが、放送の話し言葉で崩れる。sherpa-onnx は 2024-07-17 版を使う
- **Parakeet TDT-CTC 0.6B ja 対話版**：2026-11-25 公開。Parakeet を相づち・雑音・数字に強くなるよう追加学習（FLEURS・CV の学習データを含む）。手元の会話では、短い相づちに何も出さないことが増えて元の版より少し悪い（0.116→0.126）。speech.cpp で GPU 約 45 ms
- **Nemotron Speech ASR 0.6B ja 対話版 (streaming)**：2026-11-25 公開。Nemotron を日本語の対話向けに追加学習（FLEURS・CV の学習データを含む）。短い相づちを落とさなくなり、会話の CER が元の版の 0.180 から 0.126 に下がった。文字が出るまでの遅れは元と同じ 約 0.64 秒。speech.cpp なら GPU 約 180 ms
- **Cohere Transcribe (03-2026)**：どの評価データでも上位。CPU 約 0.7 秒・GPU（audio.cpp）約 120 ms。14 言語
- **Whisper large-v3-turbo**：比較の基準。温度を上げて出し直す設定で測った。faster-whisper（GPU）でも 約 230 ms
- **ReazonSpeech k2-v2**：CPU で 約 80 ms と速い。ReazonSpeech で 1 位（同じコーパスで学習）。音声がいきなり始まると最初の語を落とすので、先頭に無音を足す。音素→文字は、MaAI-SDS の設定（先頭に 0.5 秒の無音を足す）なら 85 ms
- **anime-whisper**：アニメ・ゲームの台詞で追加学習した Kotoba-Whisper。会話では元と同じくらい、放送の話し言葉では悪い。CrispASR の変換版は大きく悪い
- **Kotoba-Whisper v2.2**：日本語特化の蒸留 Whisper。MaAI-SDS の設定（先頭に 0.5 秒の無音）。GPU 約 220 ms・CPU 約 3.3 秒
- **Haas-ja v1.0 対話版**：2026-11-25 公開。Haas-ja を相づち・雑音・数字に強くなるよう追加学習（FLEURS・CV の学習データを含む）。手元の会話では、短い相づちに何も出さないことが増えて元の版より悪い（0.123→0.148）。ReazonSpeech も悪い。speech.cpp で GPU 約 45 ms
- **ReazonSpeech NeMo v2**：放送の話し言葉に強い。speech.cpp で 1 発話 約 110 ms（NeMo は 約 300 ms）
- **Haas-ja v1.0 三値圧縮版**：2026-12-15 公開。Haas-ja の重みを三値に圧縮し、ファイルを 1.2 GB から 167 MB にしたもの。精度ははっきり落ち（会話 0.123 → 0.161）、メモリも減らず、速くもならない。配布の大きさを抑えたいとき向け
- **Parakeet CTC 1.1B ja**：GPU 約 75 ms・CPU 約 520 ms。一般向けの parakeet-ja.nemo を使う（-gal はギャルゲーの音声の版。CrispASR 向けの GGUF はこちらから変換されている）
- **Moonshine Streaming ja（small / tiny）**：2026-08 の日本語のストリーミング版。CPU で 1 発話 約 100〜250 ms と軽いが、放送の話し言葉に弱い。公式の moonshine-voice は中の VAD で短い相づちを捨て（会話 1000 区間中 66）、途中の文字は約 0.56 秒ごと
- **TinyASR ja**：75 言語を言語ごとの小さなモデルで認識する。CPU だけで動き、音素から文字までの中央値は、疑似ストリーミングで 71 ms、真のストリーミングで 87 ms と短い。話し終わりの判定も付いている。chibi-asr より会話に強いが、大きいモデルには届かず、言いよどみを落としやすい。GPL-3.0 なので、組み込んで配布するソフトもソースを公開する必要がある
- **Moonshine tiny-ja**：27M と極小。CPU で 約 175 ms。CrispASR（GGUF）は GPU で 約 65 ms と速いが、放送の話し言葉で悪い（0.109）
- **Fun-ASR-Nano-2512**：CrispASR（GPU）で 1 発話 約 135 ms と PyTorch の 5 倍速い。会話の値は相づち 3 区間の繰り返しの暴走を含む（除くと 0.090）。sherpa-onnx 版は話し言葉で崩れる
- **Nemotron Speech ASR 0.6B (streaming)**：真のストリーミング（80 / 560 ms チャンク）。精度は低めで、短い発話を落とすことがある。文字が出るまで 0.5〜0.8 秒
- **Granite Speech 5.0 470M TurboCTC**：GPU で 1 発話 16 ms と最も速い。CPU は float32 で 約 235 ms（bfloat16 のままだと 約 6 秒）。読点をほぼ出さない
- **LFM2.5-Audio-1.5B-JP**：音声対話モデルの書き起こし機能（TTS の一覧にも載せている）。audio.cpp なら GPU で 約 155 ms だが、放送の話し言葉と会話に弱い。CrispASR では同じ句をくり返して使えない（会話 0.698）
- **parakeet-ja-fazon**：Parakeet TDT-CTC 0.6B ja を配信の雑談（関西弁が多め）で追加学習。どの評価データでも元より悪く、短い発話に聞こえない文を足すことがある
- **Granite Speech 4.1 2B**：1 発話 約 495〜510 ms。同じ句をくり返すことがある。Plus 版も同じくらい（会話 0.152）。NAR 版は日本語に非対応
- **chibi-asr**：2026-12-19 公開。2,770 万パラメータの小型モデルで、ブラウザでも動く。時間はビームサーチ込みで、その 9 割近くを占める（公式の PyTorch 版は、1 文字ごとにそれまでの文字を計算し直す）。ブラウザ用の公式の実行系（CPU 1 スレッド）は 433 ms で、精度は同じ（公式の値は Apple M5 で実時間の 29.7 倍、この PC では JSUT で 15.8 倍）。くだけた会話は苦手
- **Moonshine base-ja**：放送の話し言葉に強い。CPU 約 300 ms。CrispASR（GGUF）は GPU で 約 115 ms と速いが、放送の話し言葉で悪い（0.086）。20 秒を超えると最後に繰り返すことがある
- **Granite 4.0 1B Speech**：LLM 型で GPU でも 約 1.2 秒（CrispASR の Q4_K で 約 490 ms）。Common Voice で学習
- **Voxtral Mini 4B Realtime**：何も出さない発話がある。言語を指定できない。audio.cpp・CrispASR で 約 1.3〜1.4 秒
- **VibeVoice-ASR**：60 分級の長い音声を話者・時刻つきで書き起こす。未測定

## 未評価の候補

| モデル | メモ |
|---|---|
| [Parakeet 1.1B RNNT Multilingual](https://build.nvidia.com/nvidia/parakeet-1_1b-rnnt-multilingual-asr) | 日本語を含む多言語版。NVIDIA NIM / NGC での配布（Hugging Face の英語版とは別物） |

## TTS（音声合成）

| モデル | 1 文 ms | 読みの CER | UTMOS | 最初の声 ms | 値を測った構成 |
|---|---:|---:|---:|---:|---|
| [Koyori-TTS 2.0](https://huggingface.co/yossy79/Koyori-TTS-Large) | **23** | 0.007 | 2.18 | 22 ＊ | [koyori-tts・Large・CPU 1 スレッド](../benchmarks/2026-11-runtimes.md) |
| [chibi-tts](https://huggingface.co/simulacra-inc/chibi-tts) | **23** | 0.006 | 2.75 | 21 ＊ | [PyTorch・CPU 8 スレッド・声 yamato](../benchmarks/2026-11-runtimes.md) |
| [kome-tts](https://github.com/satoru-net/kome-tts) | 41 | 0.012 | 1.87 | 40 ＊ | [Node.js・CPU 1 スレッド・声 59 KB](../benchmarks/2026-11-runtimes.md) |
| [VOICEVOX](https://github.com/VOICEVOX/voicevox_engine) | 51 | 0.008 | 2.76 | 46 ＊ | [voicevox_core](../benchmarks/tts/2026-11-tts.md) |
| [Kitten TTS 2 Mini](https://huggingface.co/KittenML/kitten-tts-2-mini) | 71 | 0.027 | 3.90 | 66 ＊ | [kittenml（PyTorch）・声 Yuki](../benchmarks/2026-11-runtimes.md) |
| [mame-tts](https://github.com/shunmoridev/mame-tts) | 74 | 0.006 | 2.45 | **7** | [Node.js・CPU 1 スレッド・声 yamato](../benchmarks/2026-11-runtimes.md) |
| [Supertonic3](https://github.com/supertone-inc/supertonic) | 79 | 0.032 | **4.15** | 63 | [audio.cpp](../benchmarks/tts/2026-11-tts.md) |
| [Style-Bert-VITS2](https://github.com/litagin02/Style-Bert-VITS2) | 112 | 0.015 | 2.56 | 106 ＊ | [PyTorch・JVNV の声](../benchmarks/2026-11-runtimes.md) |
| [Pokka 1.0 / Pokka Mini](https://huggingface.co/bgub/pokka-mini) | 141 | 0.011 | 3.12 | 23 | [pokka-tts・Mini・WebGPU・声 ja-f](../benchmarks/2026-11-runtimes.md) |
| [Irodori-TTS v5 Small PDD（4-step / 2-step）](https://huggingface.co/dena-ai/Irodori-TTS-v5-Small-PDD-4step) | 146 | 0.009 | 3.86 | 80 | [speech.cpp 0.19.0・Q8_0・4-step・デコーダー w768・クローン](../benchmarks/2026-11-runtimes.md) |
| [MOSS-TTS-Nano](https://github.com/OpenMOSS/MOSS-TTS-Nano) | 204 | 0.242 | 3.56 | 18 | [audio.cpp・クローン](../benchmarks/tts/2026-11-tts.md) |
| [Irodori-TTS v5 Small MF](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF) | 224 | 0.007 | 3.78 | 90 | [speech.cpp 0.16.0・Q8_0・クローン](../benchmarks/2026-11-runtimes.md) |
| [ZONOS3-Mini](https://github.com/Zyphra/ZONOS3-Mini) | 247 | 0.030 | 3.35 | 98 | [audio.cpp](../benchmarks/tts/2026-11-tts.md) |
| [Phonon 40M ja](https://huggingface.co/gradium/phonon-40m-ja) | 260 | 0.016 | 3.53 | 21 | [ptts・CPU 8 スレッド・q8](../benchmarks/2026-11-runtimes.md) |
| [AivisSpeech](https://github.com/Aivis-Project/AivisSpeech-Engine) | 364 | 0.008 | 3.93 | 359 ＊ | [エンジン](../benchmarks/tts/2026-11-tts.md) |
| [LFM2.5-Audio-1.5B-JP](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP) | 371 | 0.013 | 3.63 | 69 | [audio.cpp](../benchmarks/tts/2026-11-tts.md) |
| [Hojo-TTS-Light-V2-ja](https://huggingface.co/ayousanz/Hojo-TTS-Light-V2-ja) | 376 | 0.011 | 3.52 | 61 | [PyTorch・拡散 4 回・クローン](../benchmarks/2026-11-runtimes.md) |
| [KotoLite](https://github.com/Untitled-Story/KotoLite) | 430 | 0.010 | 2.88 | 408 ＊ | [onnxruntime・CPU 8 スレッド・声 F1](../benchmarks/2026-11-runtimes.md) |
| [OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) | 435 | 0.007 | 3.48 | 395 | [audio.cpp・声は自動](../benchmarks/2026-11-runtimes.md) |
| [CosyVoice3 0.5B](https://github.com/FunAudioLLM/CosyVoice) | 555 | 0.047 | 3.87 | 485 | [CrispASR・カタカナ](../benchmarks/2026-11-runtimes.md) |
| [Pocket TTS ja](https://huggingface.co/takuma104/pocket-tts-ja-cc) | 606 | 0.009 | 3.37 | 40 | [CPU 8 スレッド・6 層・CC BY 版](../benchmarks/2026-11-runtimes.md) |
| [Qwen3-TTS (0.6B / 1.7B)](https://github.com/QwenLM/Qwen3-TTS) | 656 | 0.008 | 3.99 | 120 | [audio.cpp・1.7B Base・クローン](../benchmarks/2026-11-runtimes.md) |
| [Sarashina2.2-TTS](https://huggingface.co/sbintuitions/sarashina2.2-tts) | 676 | 0.008 | 4.06 | 637 ＊ | [llama.cpp（Q4_K_M）+ PyTorch・クローン](../benchmarks/2026-11-runtimes.md) |
| [mio-tts-cpp](https://github.com/mmnga/mio-tts-cpp) | 740 | 0.045 | 2.17 | 585 ＊ | [C++ サーバー](../benchmarks/tts/2026-11-tts.md) |
| [Irodori-TTS v5 Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small) | 833 | 0.009 | 3.16 | 684 | [speech.cpp 0.16.0・40 ステップ](../benchmarks/2026-11-runtimes.md) |
| [Higgs Audio TTS 3 4B](https://huggingface.co/bosonai/higgs-tts-3-4b) | 917 | 0.009 | 4.06 | 260 | [audio.cpp・クローン](../benchmarks/2026-11-runtimes.md) |
| [MioTTS (0.6B / 1.7B)](https://huggingface.co/Aratako/MioTTS-1.7B) | 974 | 0.029 | 3.30 | 839 ＊ | [audio.cpp・1.7B・クローン](../benchmarks/2026-11-runtimes.md) |
| [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) | 983 | 0.027 | 3.62 | 219 | [PyTorch・クローン](../benchmarks/2026-11-runtimes.md) |
| [Kitten TTS 2](https://huggingface.co/KittenML/kitten-tts-2) | 1017 | 0.027 | 1.59 | 978 ＊ | [audio.cpp](../benchmarks/tts/2026-11-tts.md) |
| [Irodori-TTS v4.1 Small](https://github.com/Aratako/Irodori-TTS) | 1271 | 0.018 | 3.42 | 1457 ＊ | [PyTorch・40 ステップ](../benchmarks/tts/2026-11-tts.md) |
| [MOSS-TTS-Local v1.5](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5) | 1462 | 0.019 | 3.64 | 1397 | [CrispASR・クローン](../benchmarks/2026-11-runtimes.md) |
| [Fish Audio S2 Pro](https://github.com/fishaudio/fish-speech) | 1685 | 0.011 | 3.94 | 109 | [audio.cpp・クローン](../benchmarks/2026-11-runtimes.md) |
| [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) | 1749 | 0.024 | 3.66 | 1619 | [CrispASR・クローン](../benchmarks/2026-11-runtimes.md) |
| [Confucius4-TTS](https://huggingface.co/netease-youdao/Confucius4-TTS) | 2625 | 0.411 | 3.67 | 2421 | [audio.cpp・クローン](../benchmarks/2026-11-runtimes.md) |
| [Ming-3.0-tts 0.5B](https://huggingface.co/inclusionAI/Ming-3.0-tts-0.5B) | 3079 | **0.004** | 3.78 | 2932 ＊ | [PyTorch・BF16・クローン](../benchmarks/2026-11-runtimes.md) |
| [OuteTTS 1.0 1B](https://huggingface.co/OuteAI/Llama-OuteTTS-1.0-1B) | 24559 | 0.107 | 3.55 | 19354 ＊ | [audio.cpp・クローン](../benchmarks/2026-11-runtimes.md) |
| [Tsukasa Speech](https://github.com/Respaired/Tsukasa-Speech) | — | — | — | — | [—](../benchmarks/tts/2026-08-19.md) |
| [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) | — | — | — | — | [—](../benchmarks/tts/2026-08-19.md) |

### 開発元・大きさ・ライセンス（TTS）

| モデル | 開発元 | 日本語 | 動かし方 | 大きさ | ライセンス | 商用 |
|---|---|---|---|---|---|---|
| [Koyori-TTS 2.0](https://huggingface.co/yossy79/Koyori-TTS-Large) | yossy79 | 専用 | koyori-tts（公式・onnxruntime・CPU）, ブラウザ | Large 約 7.8 MB・Lite 約 3.0 MB（ONNX） | Koyori Model License 2.0（商用可。声を素材として配るのは不可） | 条件つき |
| [chibi-tts](https://huggingface.co/simulacra-inc/chibi-tts) | Simulacra | 専用 | PyTorch, chibi-runtime（WebAssembly・ブラウザ・Node.js） | 4.5M + 読みの chibi-yomi 10.3M | Apache-2.0 | 可 |
| [kome-tts](https://github.com/satoru-net/kome-tts) | satoru-net | 専用 | WebAssembly（公式・Node.js・ブラウザ）, ネイティブ | 声 16〜59 KB（読みの部品と合わせて 0.23〜0.27 MB） | Apache-2.0 | 可 |
| [VOICEVOX](https://github.com/VOICEVOX/voicevox_engine) | VOICEVOX | 専用 | 独立エンジン + HTTP API, voicevox_core（C API / Python） | — | エンジン LGPL-3.0 / 声はキャラクターごとの規約 | 声・モデルごと |
| [Kitten TTS 2 Mini](https://huggingface.co/KittenML/kitten-tts-2-mini) | KittenML (Stellon Labs) | 多言語 | kittenml（PyTorch, ONNX）, audio.cpp | 82M（ONNX int8 83 MB） | Apache-2.0 | 可 |
| [mame-tts](https://github.com/shunmoridev/mame-tts) | shunmoridev | 専用 | JavaScript（公式・Node.js・ブラウザ） | 約 0.63 MB | Apache-2.0 | 可 |
| [Supertonic3](https://github.com/supertone-inc/supertonic) | Supertone | 多言語 | ONNX（C++ / C# / Go / Rust / Node など）, audio.cpp, CrispASR | 99M | コード MIT・モデル OpenRAIL-M | 可 |
| [Style-Bert-VITS2](https://github.com/litagin02/Style-Bert-VITS2) | litagin02 | 専用 | PyTorch, ONNX（AivisSpeech） | モデルごと（JP-Extra 約 250 MB + BERT） | コード AGPL-3.0 / 声はモデルごと（例の JVNV の声は CC-BY-SA-4.0） | 声・モデルごと |
| [Pokka 1.0 / Pokka Mini](https://huggingface.co/bgub/pokka-mini) | bgub | 多言語 | pokka-tts（公式・Rust・CPU・WebGPU・ブラウザ） | 421M（q8 497 MB）/ 120M（q8 162 MB） | Apache-2.0（付属の声は CC-BY-4.0） | 可 |
| [Irodori-TTS v5 Small PDD（4-step / 2-step）](https://huggingface.co/dena-ai/Irodori-TTS-v5-Small-PDD-4step) | DeNA | 専用 | speech.cpp 0.19.0 以降（GGUF）, PyTorch（v5 のコード）, irodori-cpu（CPU） | 1.19B（speech.cpp の Q8_0 1.76 GB） | MIT（なりすましなどの禁止事項つき） | 可 |
| [MOSS-TTS-Nano](https://github.com/OpenMOSS/MOSS-TTS-Nano) | OpenMOSS | 多言語 | PyTorch, ONNX, audio.cpp | 0.1B | Apache-2.0 | 可 |
| [Irodori-TTS v5 Small MF](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF) | Aratako | 専用 | PyTorch（v5 のコード）, speech.cpp 0.16.0（GGUF）, irodori-cpu（CPU） | 1.19B（speech.cpp の Q8_0 1.65 GB） | MIT（なりすましなどの禁止事項つき） | 可 |
| [ZONOS3-Mini](https://github.com/Zyphra/ZONOS3-Mini) | Zyphra | 多言語 | ggml（C++ サーバー）, audio.cpp, PyTorch | GGUF 一式 約 1.2 GB | コード MIT・重み Apache-2.0 | 可 |
| [Phonon 40M ja](https://huggingface.co/gradium/phonon-40m-ja) | Gradium | 専用 | ptts（Rust・Python・ブラウザ）, PyTorch（transformers） | 40M（q8 75 MB） | CC-BY-NC-4.0（Hugging Face で利用条件への同意が要る） | 不可 |
| [AivisSpeech](https://github.com/Aivis-Project/AivisSpeech-Engine) | Aivis Project | 専用 | 独立エンジン + HTTP API（Python 不要） | AIVMX モデルごと | エンジン LGPL-3.0 / 声はモデルごと | 声・モデルごと |
| [LFM2.5-Audio-1.5B-JP](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP) | Liquid AI | 専用 | liquid-audio (PyTorch), audio.cpp, CrispASR | 1.5B（重み 約 3.5 GB） | LFM Open License v1.0（年商 1000 万ドル未満は商用可） | 条件つき |
| [Hojo-TTS-Light-V2-ja](https://huggingface.co/ayousanz/Hojo-TTS-Light-V2-ja) | ayousanz | 専用 | PyTorch, ONNX | 重み 約 2.5 GB | Apache-2.0 | 可 |
| [KotoLite](https://github.com/Untitled-Story/KotoLite) | Untitled-Story | 専用 | onnxruntime（公式・CPU） | 73 MB（ONNX） | コード AGPL-3.0 / 声 F1 は CC-BY-SA-4.0 | 条件つき |
| [OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) | k2-fsa | 多言語 | PyTorch, audio.cpp, CrispASR | 約 0.6B（Qwen3-0.6B ベース） | コード Apache-2.0・モデル CC-BY-NC | 不可 |
| [CosyVoice3 0.5B](https://github.com/FunAudioLLM/CosyVoice) | Alibaba (FunAudioLLM) | 多言語 | PyTorch, ONNX, CrispASR | 0.5B（配布一式 約 9 GB） | Apache-2.0 | 可 |
| [Pocket TTS ja](https://huggingface.co/takuma104/pocket-tts-ja-cc) | takuma104（Kyutai の Pocket TTS を追加学習） | 専用 | PyTorch（pocket-tts）・CPU | 110M（6 層）/ 336M（24 層） | CC-BY-4.0（-cc 版）/ CC-BY-NC-4.0（無印） | 可 |
| [Qwen3-TTS (0.6B / 1.7B)](https://github.com/QwenLM/Qwen3-TTS) | Alibaba (Qwen) | 多言語 | PyTorch, audio.cpp, speech.cpp, CrispASR | 0.6B / 1.7B | Apache-2.0 | 可 |
| [Sarashina2.2-TTS](https://huggingface.co/sbintuitions/sarashina2.2-tts) | SB Intuitions | 専用 | PyTorch（transformers / vLLM）, llama.cpp（言語モデルだけ。有志の GGUF） | 0.5B の LLM ほか（重み 3.8 GB） | Sarashina Model NonCommercial License | 不可 |
| [mio-tts-cpp](https://github.com/mmnga/mio-tts-cpp) | mmnga | 専用 | C++ / GGML（Python 不要） | 約 489 MB（0.1B Q8 + コーデック） | MIT（コード。モデルは MioTTS の Apache-2.0） | 可 |
| [Irodori-TTS v5 Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small) | Aratako | 専用 | PyTorch（v5 のコード）, speech.cpp 0.15.0 以降（GGUF） | 1.19B（FP32 約 4.5 GB、torchao の量子化版 約 1.2〜1.4 GB） | MIT（なりすましなどの禁止事項つき） | 可 |
| [Higgs Audio TTS 3 4B](https://huggingface.co/bosonai/higgs-tts-3-4b) | Boson AI | 多言語 | PyTorch, audio.cpp | 4B | 研究・非商用のライセンス | 不可 |
| [MioTTS (0.6B / 1.7B)](https://huggingface.co/Aratako/MioTTS-1.7B) | Aratako | 専用 | audio.cpp, CrispASR | 0.6B / 1.7B（+ MioCodec） | Apache-2.0（MioCodec は MIT） | 可 |
| [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) | RVC-Boss | 多言語 | PyTorch | v2ProPlus（約 1.4 GB の重み一式） | MIT | 可 |
| [Kitten TTS 2](https://huggingface.co/KittenML/kitten-tts-2) | KittenML (Stellon Labs) | 多言語 | kittenml（PyTorch, vLLM）, audio.cpp | 重み 約 1 GB | Stellon Labs Community License（商用は登録が必要・年商と調達額が 100 万ドル未満・表示義務あり） | 条件つき |
| [Irodori-TTS v4.1 Small](https://github.com/Aratako/Irodori-TTS) | Aratako | 専用 | PyTorch, audio.cpp, speech.cpp | 約 2.9 GB（実行時 VRAM 3.6 GB） | MIT（コード・モデル） | 可 |
| [MOSS-TTS-Local v1.5](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5) | OpenMOSS | 多言語 | PyTorch, CrispASR, audio.cpp | — | Apache-2.0 | 可 |
| [Fish Audio S2 Pro](https://github.com/fishaudio/fish-speech) | Fish Audio | 多言語 | PyTorch, audio.cpp | 4B（重み 約 11 GB・VRAM 24 GB 以上） | モデル Fish Audio Research License（非商用。商用は別契約）・コード Fish Audio Community License（年商 50 万ドル未満なら商用可） | 不可 |
| [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) | OpenBMB | 多言語 | PyTorch, audio.cpp, CrispASR | — | Apache-2.0 | 可 |
| [Confucius4-TTS](https://huggingface.co/netease-youdao/Confucius4-TTS) | NetEase Youdao | 多言語 | PyTorch, audio.cpp, CrispASR | — | Apache-2.0 | 可 |
| [Ming-3.0-tts 0.5B](https://huggingface.co/inclusionAI/Ming-3.0-tts-0.5B) | inclusionAI (Ant Group) | 多言語 | PyTorch | 0.5B（Qwen2.5-0.5B ベース） | MIT | 可 |
| [OuteTTS 1.0 1B](https://huggingface.co/OuteAI/Llama-OuteTTS-1.0-1B) | OuteAI | 多言語 | PyTorch, llama.cpp, audio.cpp | 1B | CC-BY-NC-SA-4.0 | 不可 |
| [Tsukasa Speech](https://github.com/Respaired/Tsukasa-Speech) | Respair | 専用 | PyTorch | 重み 約 4.7 GB | CC-BY-NC-4.0 | 不可 |
| [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) | hexgrad | 多言語 | PyTorch, ONNX | 82M | Apache-2.0 | 可 |

### メモ（TTS）

- **Koyori-TTS 2.0**：2026-12-22 公開。CPU 1 スレッドだけで 1 文 23 ms（Lite は 20 ms）、RAM 約 0.3 GB。読みはほぼ正確（Lite は 0.010）。自然さの推定値は低め（Lite は 2.22）。声は付属の 1 つで、話す速さは変えられない
- **chibi-tts**：2026-12-19 公開。Irodori-TTS v4.1 Small の音声をまねて学習した極小のモデル。CPU だけで 1 文 23 ms。ブラウザ用の公式の実行系（1 スレッド）は 1 文 108 ms・RAM 0.15 GB。測定の 100 文の読みはほぼ正確だが、「人気（ひとけ）のない」のように文脈で読みが変わる語は間違えることがある。声は yamato と mio（UTMOS 1.91）の 2 つで、録音から足すには追加の学習が要る
- **kome-tts**：2026-12-27 公開。chibi-tts の声 mio をさらに小さくした非公式の派生。CPU 1 スレッドで 1 文 41 ms、RAM 約 0.13 GB。最小版の声（16 KB）は 37 ms・UTMOS 1.61。声は 1 つ
- **VOICEVOX**：日本語の定番で、GPU で最も速く、読みもほぼ正確。CPU（8 スレッド）でも 約 460 ms。voicevox_core 0.17.1 からストリーミング合成ができる（新形式の VVM が要る）が、1 文が 約 50 ms で終わるので最初の声は早まらない。声ごとに利用規約が違う
- **Kitten TTS 2 Mini**：16 言語。日本語の声は 5 つで、登録なしで商用に使える。GPU で 1 文 71 ms、CPU（ONNX int8）で 436 ms。声を真似ることと、ストリーミングはできない
- **mame-tts**：2026-12-26 公開。chibi-tts をもとにした非公式の派生で、日本語と英語を合わせて 約 0.63 MB。CPU 1 スレッドで最初の声まで 7 ms・1 文 74 ms、RAM 約 0.15 GB。声は日本語 2 つ・英語 2 つ（日本語のもう 1 つの声 mio は UTMOS 1.80）。Kizuna Intelligence の「MameTTS」とは別のもの
- **Supertonic3**：UTMOS が最も高い。Python の ONNX 版（CPU）はスレッドを 4〜8 にする。開発は 2026-07 に終了
- **Style-Bert-VITS2**：速く読みも正確（CPU でも 1 文 約 0.7 秒）。声と UTMOS は学習したモデルごと。AivisSpeech も同じ系統
- **Pokka 1.0 / Pokka Mini**：2026-12-11 公開。Mini は、CPU だけで最初の声まで 31 ms・1 文 160 ms、GPU で 23 ms・141 ms。声を真似ることもでき、そのときは UTMOS 3.46・話者の近さ 0.92（GPU で 1 文 122 ms）。大きい Pokka 1.0 は自然さが少し高い（付属の声 3.38・クローン 3.72）が、1 文は GPU 297 ms・CPU 563 ms
- **Irodori-TTS v5 Small PDD（4-step / 2-step）**：2026-12-16 公開。v5 Small を DeNA が 4・2 ステップに蒸留したもの。参照音声に加えて、声を文章でも指定できる（MF はできない）。同時に公開された軽いデコーダー（w768・w384）を選べる。speech.cpp で、4-step + w768 は 1 文 146 ms と MF（224 ms）より速く、UTMOS も少し高い（3.86 と 3.78）。最速は 2-step + w384 の 93 ms・最初の声 47 ms（UTMOS 3.61）。声を文章で指定しても速さは同じで、1 文 149 ms・最初の声 81 ms（UTMOS 3.06。声が違うので、真似たときの値とは比べられない）。CPU だけでも、irodori-cpu なら 4-step + w768 で 1 文 140 ms、最速の 2-step + Fast Decoder で 82 ms。GPU メモリ 2.0 GB
- **MOSS-TTS-Nano**：CPU で動く 0.1B。漢字の読み間違いが多い。GPU では audio.cpp にすると 1 文 約 0.2 秒と、PyTorch の 10 倍速い
- **Irodori-TTS v5 Small MF**：2026-12-10 公開。v5 を MeanFlow で 4 ステップにしたもの。声は参照音声で決め、文章では指定できない。PyTorch は 1 文 260 ms（GPU メモリ 5.3 GB）、speech.cpp は 224 ms・1.9 GB。CPU だけでも、irodori-cpu なら 1 文 208 ms（speech.cpp の CPU は 3.5 秒）
- **ZONOS3-Mini**：速いが、数字の前処理が無く「2026年」などを読み違える。audio.cpp では 1 文 約 250 ms・最初の声 98 ms
- **Phonon 40M ja**：2026-12-09 公開。Pocket TTS と Mimi を基にした小型モデル。CPU だけで最初の声まで 21 ms、RAM 約 0.3 GB、読みもほぼ正確。時間は CPU の値。声は付属の 1 つ。非商用
- **AivisSpeech**：導入が楽で読みが正確。文の長さによる時間の差が小さい。CPU では 1 文 約 1.8 秒
- **LFM2.5-Audio-1.5B-JP**：音声対話モデルの TTS 機能で、声は選べない。audio.cpp なら 1 文 約 0.37 秒・最初の声 69 ms。ASR としても audio.cpp なら使える（CER 0.033〜0.246）が、CrispASR では同じ句をくり返す
- **Hojo-TTS-Light-V2-ja**：2026-12-18 公開。HojoAI の Hojo-TTS-Light-V2 を、有志が日本語で追加学習したもの。声を真似る TTS で、拡散の回数で音質が大きく変わる。4 回なら最初の声まで 61 ms・話者の近さ 0.95。公式の既定（1 回）は 1 文 240 ms と速いが、声がぼやける（UTMOS 1.32）。CPU 用の ONNX は 1 回だけで、1 文 約 1.7 秒
- **KotoLite**：2026-12-25 公開。BERT を使わない Style-Bert-VITS2 の軽量版（44.1 kHz）。CPU だけで 1 文 430 ms、RAM 約 0.5 GB。元の Style-Bert-VITS2 の CPU 版（約 0.7 秒）より速く、読みも正確
- **OmniVoice**：多言語のクローン。PyTorch では 1 文 約 0.8 秒
- **CosyVoice3 0.5B**：日本語はカタカナで渡す（漢字のままだと CER 0.44）。100 文中 1 文は音声が崩れた。公式の PyTorch は 1 文 約 3.4 秒
- **Pocket TTS ja**：CPU だけで最初の声まで 40 ms、読みもほぼ正確。1 文の時間は CPU の値。24 層は遅く UTMOS も低い
- **Qwen3-TTS (0.6B / 1.7B)**：声の指示・設計・クローン。公式の PyTorch は 1 文 5〜7 秒。speech.cpp では最初の声まで 40〜95 ms。VoiceDesign（声を文章で指定）も audio.cpp で 1 文 0.92 秒・最初の声 28 ms（100 文中 2 文は止まらず 20〜40 秒続いた）
- **Sarashina2.2-TTS**：2026-04-28 公開。日本語中心で、数秒の録音から声を真似る。読みは正確で、声の近さも高い（0.95）。公式の PyTorch は 1 文 3.3 秒だが、言語モデルだけを llama.cpp（有志の GGUF）に替えると 0.68 秒。聞こえない透かしが入る。後継の Sarashina3.2 TTS は API だけで、重みは公開されていない
- **mio-tts-cpp**：C++ だけで動き省メモリ。CPU でも 1 文 約 0.6 秒。数字は前処理で読みに直す。文末に余計な言葉が付いたり、止まらなくなったり（100 文中 3 文）する
- **Irodori-TTS v5 Small**：2026-12-07 公開。声と話し方を別のキャプションで指定し、タグで細かく制御できる。続きの生成にも対応。v4.1 より少し速く読みも正確。量子化版は GPU メモリが半分だが速くはならない。speech.cpp 0.16.0 なら 1 文 833 ms・GPU メモリ 2.0 GB
- **Higgs Audio TTS 3 4B**：クローンの読みが正確。非商用
- **MioTTS (0.6B / 1.7B)**：mio-tts-cpp の大きい版。CrispASR の 0.6B は温度を 0.8 にする（既定の 0 では止まらない）。1.7B（audio.cpp）でも 100 文中 1 文が 28 秒続いた
- **GPT-SoVITS**：5 秒ほどの参照音声で、学習なしにクローン（話者の近さ 0.95）
- **Kitten TTS 2**：日本語の声が 4 つ。読みは正確。torch では遅いが、audio.cpp なら 1 文 約 1 秒
- **Irodori-TTS v4.1 Small**：声を文章で指定（キャプション）でき、クローンもできる。公式の高速化の設定（6 ステップ・sway）で 約 0.8 秒。audio.cpp なら v4 Small が 約 0.5 秒、v4.1 Small MF が 約 0.2 秒。ほかの版（v4.1 Anime・Large・500M v3・600M v3 VoiceDesign）の値は[実行系の比較](../benchmarks/2026-11-runtimes.md#tts)に
- **MOSS-TTS-Local v1.5**：GPU メモリ 9 GB。audio.cpp では 11.6 GB まで増え、1 文 約 9 秒と遅い。CrispASR では、参照音声を渡しても声はあまり似ない（話者の近さ 0.71）
- **Fish Audio S2 Pro**：PyTorch 版は 12 GB GPU に載らないが、audio.cpp（Q8_0）なら動く
- **VoxCPM2**：30 言語のクローン。audio.cpp は 約 0.6 秒と速いが CER 0.064
- **Confucius4-TTS**：日本語は読みが大きく崩れた（CrispASR でも同じ）
- **Ming-3.0-tts 0.5B**：読みは正確でクローンもよく似る（話者の近さ 0.95）が、1 文 約 3.1 秒（RTF 1.01）と実時間とほぼ同じ
- **OuteTTS 1.0 1B**：audio.cpp では 1 文 約 25 秒と遅い。新しい参照音声では途中で止まらなくなったので、前の参照音声（音割れあり）での値
- **Tsukasa Speech**：とても速い（RTF 0.015）・アニメ調。非商用。導入が難しい
- **Kokoro-82M**：2026-08 の測定では、日本語の音素化が崩れて実用にならなかった。2026-11 に別の環境（RealtimeTTS）で試すと正しく読めたので、環境の問題だった可能性がある。測り直してはいない

## LLM

| モデル | 開発元 | 日本語 | 動かし方 | 大きさ | ライセンス | 商用 |
|---|---|---|---|---|---|---|
| [LFM2.5 1.2B JP](https://huggingface.co/LiquidAI/LFM2.5-1.2B-JP-202606) | Liquid AI | 多言語 | LM Studio, llama.cpp (GGUF) | 1.2B | LFM Open License v1.0（年商 1000 万ドル未満は商用可） | 条件つき |
| [ELYZA-Shortcut-1.0-Qwen-7B](https://huggingface.co/elyza/ELYZA-Shortcut-1.0-Qwen-7B) | ELYZA | 多言語 | LM Studio, llama.cpp (GGUF) | 7B | Apache-2.0 | 可 |
| [Qwen3.5（0.8B / 4B / 9B）](https://huggingface.co/Qwen/Qwen3.5-9B) | Alibaba (Qwen) | 多言語 | LM Studio, llama.cpp (GGUF) | 0.8B / 4B / 9B | Apache-2.0 | 可 |
| [Gemma 4（E2B / E4B / 12B / 26B-A4B）](https://huggingface.co/google/gemma-4-26B-A4B-it) | Google | 多言語 | LM Studio, llama.cpp (GGUF) | 2B〜26B（26B は MoE・活性 4B） | Apache-2.0 | 可 |
| [LLM-jp-4 8B Instruct](https://huggingface.co/llm-jp/llm-jp-4-8b-instruct) | 国立情報学研究所 LLM-jp | 多言語 | LM Studio, llama.cpp (GGUF) | 8B | Apache-2.0 | 可 |
| [LLM-jp-4.1 8B Thinking](https://huggingface.co/llm-jp/llm-jp-4.1-8b-thinking-gguf) | 国立情報学研究所 LLM-jp | 多言語 | llama.cpp (GGUF) | 8B（Q4_K_M 5.5 GB） | Apache-2.0 | 可 |
| [Nemotron Nano 9B v2 Japanese](https://huggingface.co/nvidia/NVIDIA-Nemotron-Nano-9B-v2-Japanese) | NVIDIA | 多言語 | LM Studio, llama.cpp (GGUF) | 9B | NVIDIA Nemotron Open Model License（商用可） | 可 |

### メモ（LLM）

- **LFM2.5 1.2B JP**：測った中で最も速い（TTFT 38 ms・318 tok/s、Q8_0）
- **ELYZA-Shortcut-1.0-Qwen-7B**：ELYZA の日本語モデル（Qwen ベース）。7B なのに TTFT 29 ms
- **Qwen3.5（0.8B / 4B / 9B）**：thinking を切る必要あり（reasoning_effort none）。9B で TTFT 82 ms・80 tok/s
- **Gemma 4（E2B / E4B / 12B / 26B-A4B）**：MoE の 26B-A4B は 12B より速い（TTFT 67 ms・133 tok/s）。12B QAT は thinking を切る必要あり
- **LLM-jp-4 8B Instruct**：日本語中心の国産モデル。TTFT 66 ms・93 tok/s
- **LLM-jp-4.1 8B Thinking**：考える専用で切れない。考える強さ low で返事の最初の文字まで 約 0.5 秒（うち考える部分 約 0.4 秒）・76 tok/s。本家の llama.cpp（build 12567）でも動いた
- **Nemotron Nano 9B v2 Japanese**：API から thinking を切れず、/no_think でも返事まで約 1.5 秒

## 音声対話の周辺

| モデル | 開発元 | 日本語 | 動かし方 | 大きさ | ライセンス | 商用 |
|---|---|---|---|---|---|---|
| [Silero VAD](https://github.com/snakers4/silero-vad) | Silero | 多言語 | PyTorch, ONNX | 約 2 MB | MIT | 可 |
| [MaAI](https://github.com/MaAI-Kyoto/MaAI) | 京都大学 | 専用 | PyTorch | — | MIT | 可 |
| [Smart Turn](https://github.com/pipecat-ai/smart-turn) | Pipecat | 多言語 | PyTorch, ONNX | — | BSD-2-Clause | 可 |
| [Euphon VAD-R](https://huggingface.co/tetiai/euphon-vad-r) | tetiai | 多言語 | ONNX, GGUF | 6.5M（int8 で約 10 MB） | Apache-2.0 | 可 |

### メモ（DIALOG）

- **Silero VAD**：定番の発話区間検出
- **MaAI**：VAP によるターンテイキング・相槌・頷きの予測
- **Smart Turn**：発話の終わり（ターンの終わり）を音声から判定
- **Euphon VAD-R**：ユーザーとエージェントの両方の音声を聞き、発話・話し終わり・割り込みと相槌の区別・相槌を打つ所を 20 ms ごとに出す。この PC の CPU 1 スレッドで 1 回 約 3 ms（int8 の ONNX）。公開値は、日本語の発話検出の AUC が雑音なしで 0.994、雑音ありで 0.987。ここでは精度を測っていない
