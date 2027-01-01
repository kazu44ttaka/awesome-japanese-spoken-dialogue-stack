# Awesome Japanese Spoken Dialogue Stack

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

日本語の音声対話システムに使える ASR・TTS・LLM を、同じ PC で測って比べた一覧です。[English](README.en.md)

- 同じモデルを実行系ごとに測った [速さ・精度・メモリ](benchmarks/2026-11-runtimes.md)
- 話し終わってから文字が出るまでなど、対話で効く遅延
- 測った構成をその場で試せる [アプリ](apps/README.md)

[おすすめ](#目的別のおすすめ) ・ [更新](#更新) ・ [ASR](#asr音声認識) ・ [TTS](#tts音声合成) ・ [LLM](#llm) ・ [対話の周辺](#音声対話の周辺) ・ [実行系](#実行系) ・ [試す](#動かして試す) ・ [ベンチマーク](#ベンチマーク)

## 目的別のおすすめ

左上にあるほど、速くて良いモデルです。

<!-- plot:asr-gpu -->

<!-- plot:asr-cpu -->

<!-- plot:tts-gpu -->

<!-- plot:tts-cpu -->

**TTS の自然さ（UTMOS）は参考程度に見てください。** 英語で学習した推定器の値で、音割れを見抜けないことがあります。声を真似るモデルの値は、真似る声によって大きく変わります（[詳しく](benchmarks/README.md#比べるときの注意)）。読みの CER が 0.05 を超える TTS は、図から除いています。

| やりたいこと | モデル（実行系）と目安 |
|---|---|
| GPU で速く正確に認識 | KLab-ASR v1.0（speech.cpp・非商用）：1 発話 43 ms、会話にも強い<br>Haas-ja v1.5（haas-asr）：46 ms、会話にも強い<br>Parakeet TDT-CTC 0.6B ja（speech.cpp）：47 ms |
| CPU だけで認識 | Kanaria v1.0（sherpa-onnx）：1 発話 72 ms<br>ReazonSpeech k2-v2（sherpa-onnx）：80 ms<br>Haas-ja v1.5（公式の ONNX）：115 ms |
| くだけた会話を認識 | Cohere Transcribe 2（CrispASR）：会話の CER 0.086<br>Kanaria v1.0（sherpa-onnx）：0.087<br>Qwen3-ASR 1.7B（speech.cpp）：0.087 |
| 話している途中から文字を出す | Parakeet TDT-CTC 0.6B ja（speech.cpp・疑似ストリーミング）：音素から文字まで 69 ms（DeNA の対話版は 42 ms）<br>Haas-ja v1.0（speech.cpp・疑似ストリーミング）：102 ms<br>TinyASR ja（tinyasr・CPU だけ・GPL-3.0）：真のストリーミングで 87 ms、会話は苦手 |
| 真のストリーミングで正確に認識 | Haas-ja v1.5（公式の ONNX・CPU）：会話の CER 0.090、音素から文字まで 約 1 秒<br>Nemotron 3.5 ASR Streaming Japanese・Parakeet（sherpa-onnx）：0.097、約 0.6 秒 |
| GPU で速く読み上げ | VOICEVOX（voicevox_core）：1 文 51 ms<br>Kitten TTS 2 Mini（kittenml）：71 ms<br>Supertonic 3（audio.cpp）：79 ms<br>Style-Bert-VITS2：112 ms |
| GPU で自然な声で読み上げ | Supertonic 3（audio.cpp）：自然さの推定値 4.15、1 文 79 ms<br>Qwen3-TTS 1.7B（audio.cpp・ストリーミング）：3.99、最初の声まで 120 ms<br>Kitten TTS 2 Mini（kittenml）：3.90、1 文 71 ms<br>Irodori-TTS v5 Small PDD 4-step（speech.cpp・デコーダー w768）：3.86、1 文 146 ms |
| CPU だけで読み上げ | Koyori-TTS 2.0（koyori-tts・1 スレッド）：1 文 23 ms、自然さの推定値は低め<br>chibi-tts（PyTorch）：1 文 23 ms、自然さの推定値はやや低め<br>mame-tts（Node.js・1 スレッド）：最初の声まで 7 ms、自然さの推定値はやや低め<br>Phonon 40M ja（ptts・非商用）：最初の声まで 21 ms<br>Pokka Mini（pokka-tts）：最初の声まで 31 ms、声も真似られる<br>Pocket TTS ja（pocket-tts）：最初の声まで 40 ms<br>Irodori-TTS v5 Small PDD 4-step（irodori-cpu・デコーダー w768）：1 文 140 ms、自然で、声を真似られる<br>VOICEVOX（voicevox_core）：1 文 約 460 ms |
| 声を真似て読み上げ | Irodori-TTS v5 Small PDD 4-step（speech.cpp・デコーダー w768）：最初の声まで 80 ms、1 文 146 ms。CPU だけでも irodori-cpu で 140 ms<br>Qwen3-TTS 1.7B（audio.cpp）：最初の声まで 120 ms<br>Pokka Mini（pokka-tts・WebGPU）：1 文 122 ms |
| 声を文章で指定 | Qwen3-TTS 1.7B VoiceDesign（audio.cpp）：最初の声まで 28 ms（まれに音声が止まらなくなる）<br>Irodori-TTS v5 Small PDD 4-step（speech.cpp・デコーダー w768）：最初の声まで 81 ms、1 文 149 ms |
| LLM の返事を速く始める | ELYZA-Shortcut 7B（LM Studio）：最初の文字まで 29 ms<br>LFM2.5 1.2B JP（LM Studio）：38 ms |

## 更新

**2027-01-01**
- ASR：chibi-asr-v2（Simulacra）を追加。2,500 万パラメータで、会話の CER は 0.096（前の版は 0.207）
- ASR：hKomi Transcribe Nano ja を追加（Cohere Transcribe 2 Nano の日本語版）
- TTS：Irodori-TTS v5 Small PDD を、声を文章で指定して測定（1 文 149 ms）。おすすめの Irodori-TTS v5 Small（833 ms）と入れ替え

**2026-12-28**
- TTS：Kitten TTS 2 Mini・Pokka 1.0 / Mini・Hojo-TTS-Light-V2-ja・mame-tts・kome-tts・KotoLite を追加
- ASR：parakeet-ctc-0.6b-ja-far-field（SONATSUKI・離れたマイク向け）を追加
- 実行系：audio.cpp 0.9.9 と CrispASR 0.8.61 に上げて測り直し。audio.cpp は Supertonic 3 が 103 → 79 ms、Fish Audio S2 Pro が 2.1 → 1.7 秒。CrispASR は CPU の Whisper large-v3-turbo が 10.5 → 6.9 秒
- 結果の表に、測ったときの実行系の版を付けた
- 一覧の書き漏れを補った：LFM2.5-Audio の ASR、Kanaria と Irodori PDD の実行系、ReazonSpeech k2-v2 などのメモリと読み込み時間

**2026-12-27**
- 全部の速さ（GPU・CPU・ストリーミング）を同じ条件で測り直し。GPU はクロックを固定したので、重いモデルは前より 1〜4 割遅い値になった
- TTS は 20 文 → 100 文に増やし、読みの CER と自然さも採点し直し
- TTS：Irodori-TTS v5 Small PDD を CPU だけで動く irodori-cpu でも測定（1 文 82〜201 ms）
- ASR：TinyASR ja と、Haas-ja v1.5 の公式の ONNX 版（CPU で 1 発話 115 ms）を追加
- TTS：Koyori-TTS 2.0 を追加（CPU 1 スレッドで 1 文 23 ms）
- 対話：Euphon VAD-R を追加

**2026-12-19**
- ASR：chibi-asr（Simulacra）を追加
- TTS：chibi-tts（Simulacra）を追加
- ASR：Haas-ja v1.5 と、その非公式の 4bit・三値圧縮版を追加
- ASR：専用の環境で動くモデルの速さを測り直し（Kanaria の GPU は 57 → 53 ms など）

**2026-12-17**
- TTS：声を真似るモデルを、音割れのない参照音声で測り直し
- 速さと質の釣り合いの図を追加
- TTS：DeNA の Irodori-TTS v5 Small PDD と軽いデコーダーを追加（PyTorch・speech.cpp 0.19.0）。Irodori v5 MF を CPU 専用の irodori-cpu でも測定
- TTS：Sarashina2.2-TTS を追加
- ASR：Haas-ja v1.0 の三値圧縮版を追加

**2026-12-16**
- ASR：KLab-ASR v1.0 を追加。Kanaria v1.0 を speech.cpp でも測定
- TTS：Phonon 40M ja を追加
- 実行系：CrispASR を 0.8.60 で測り直し。Haas-ja の精度が直り、Cohere・Qwen3-ASR が GPU で約 15% 速くなった

**2026-12-15**
- README とモデルの詳細を読みやすく作り直し
- ASR：Kanaria v1.0 を GPU と疑似ストリーミングでも測定。Parakeet CTC 1.1B ja（CrispASR）の CPU の値を訂正
- ASR：音素から文字が出るまでの時間を表に追加。Fun-ASR-MLT-Nano も測定
- TTS：代表の値を、ASR と同じ決め方（精度が落ちない中で最も速い実行系）にそろえ、最初の声の空欄を埋めた
- 例：TTS の最小の例を追加。ASR の例に Kanaria v1.0 を追加

**2026-12-12**
- ASR：Kanaria v1.0、Nemotron 3.5 ASR Streaming Japanese（Parakeet）、parakeet-ja-fazon を追加
- TTS：Irodori-TTS v5 Small MF を追加。v5 Small を speech.cpp でも測定

**2026-12-08**
- ASR：Cohere Transcribe 2・Nano、DeNA の対話向け 3 種、Moonshine Streaming ja を追加
- TTS：Irodori-TTS v5 Small、Pocket TTS ja、Ming-3.0-tts を追加。VOICEVOX のストリーミングを測定
- LLM：LLM-jp-4.1 8B Thinking を追加
- 採点：英字も読みに直して全結果を採点し直し

**2026-11-23**
- README を短くし、全部の列の表をモデルの詳細に移動

**2026-11-22**
- CPU での速さ・会話の精度・TTS のメモリなど、表の空きを測定
- 実行系：Moonshine と Granite 4.1 Plus（CrispASR）、LFM2.5-Audio・Kitten TTS 2・ZONOS3-Mini（audio.cpp）などの構成を追加

**2026-11-21**
- 2 人の自由会話での ASR の比較、ストリーミングの遅れ、TTS の自然さを追加
- anime-whisper、Style-Bert-VITS2、GPT-SoVITS を追加
- 評価データで学習しているモデルに † を付けた
- 採点：算用数字も読みに直して全結果を採点し直し
- アプリで、測った構成を全部選べるようにした
- 全モデルのライセンスを確認。リポジトリの名前を変え、MIT にした

**2026-11-18**
- 実行系の比較のページを追加

**2026-11-17**
- CrispASR・audio.cpp・speech.cpp を追加し、ASR の処理時間を GPU と CPU に分けて測定
- 設定の誤りがあった構成を測り直し。アプリのブラウザ版を追加

**2026-11-16**
- ASR を 3 つの公開評価データで比較。LLM の返事の速さを測定
- マイクで試す ASR アプリ、TTS アプリ、最小の例を追加

**2026-11-15**
- 公開

値の変化などの詳しい内容は [CHANGELOG](CHANGELOG.md) に。

## ASR（音声認識）

主なモデル。会話の CER が小さい順です。**[全モデルと 4 つの評価データの値 →](docs/models.md#asr音声認識)**

<!-- table:asr -->

- **CER**：読みに直した文字誤り率。小さいほどよい。「会話」は 2 人の自由会話、「読み上げ」は FLEURS
- **ms**：1 発話（平均 8.5 秒）を認識し終えるまで。精度が落ちない実行系の中で最も速い値。GPU はクロックを固定して測ったので、固定しない普段の使い方ではこれより速いことがある（[詳しく](benchmarks/README.md#gpu-のクロックの固定)）
- **音素→文字**：話している途中で、音素を話し終えてから文字が出るまでの中央値。右の列の方式で測定（疑似は 0.25 秒ごとに認識）。— は測っていないもの（[測り方](benchmarks/2026-11-runtimes.md#ストリーミング)）
- **ストリーミング**：○ は真のストリーミング、△ は短く区切って認識し直す疑似ストリーミング、— は測っていないもの。Haas-ja v1.5 は真のストリーミングもできる（表の値は疑似）
- **太字** は全モデルで最もよい値。差が小さいときは順位とみなさないでください（[比べるときの注意](benchmarks/README.md#比べるときの注意)）

## TTS（音声合成）

主なモデル。1 文の時間が短い順です。**[全モデル →](docs/models.md#tts音声合成)**

<!-- table:tts -->

- **1 文**：作り終えるまでの平均（100 文。1 文に約 3 秒以上かかるものは 20 文）。GPU は ASR と同じくクロックを固定して測定。**最初の声**：声が出始めるまでの中央値。＊ はストリーミングせず、1 文を作り終えたときに届く時間
- **読みの CER**：合成した音声を ASR で書き起こした誤り。**UTMOS**：自然さの推定値（1〜5。英語で学習した推定器なので参考程度。[注意](benchmarks/README.md#比べるときの注意)）

## LLM

日本語の賢さは [Nejumi](https://wandb.ai/llm-leaderboard/nejumi-leaderboard4/reports/Nejumi-LLM-Leaderboaed-4--VmlldzoxNDQyMzkxMA) と [Swallow](https://swallow-llm.github.io/swallow-leaderboard-v2.en.html) のリーダーボードへ。ここでは返事の速さだけを測っています。**[詳しいメモ →](docs/models.md#llm)**

<!-- table:llm -->

## 音声対話の周辺

<!-- table:dialog -->

## 実行系

| 実行系 | 特徴 | 対象 |
|---|---|---|
| [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) | CPU で速い（ONNX・int8） | ASR・TTS・VAD |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper) | Whisper 系を速く（CTranslate2） | ASR |
| [CrispASR](https://github.com/CrispStrobe/CrispASR) | 対応モデルが多い（C++・ggml） | ASR・TTS |
| [audio.cpp](https://github.com/0xShug0/audio.cpp) | CUDA・ストリーミング対応（C++・ggml） | ASR・TTS |
| [speech.cpp](https://github.com/nyosegawa/speech.cpp) | Windows では Vulkan で GPU（C++・ggml） | ASR・TTS |
| [irodori-cpu](https://github.com/nyosegawa/irodori-cpu) | Irodori-TTS v5 を CPU だけで速く（C++。Windows は自分でビルド） | TTS |
| [llama.cpp](https://github.com/ggml-org/llama.cpp)・[LM Studio](https://lmstudio.ai) | GGUF の LLM | LLM |

入れ方は [docs/runtimes.md](docs/runtimes.md)。

## 動かして試す

- [apps/](apps/README.md)：マイクで試す ASR アプリと、読み上げる TTS アプリ（デスクトップ・ブラウザ）
- 最小の例：[ASR](examples/asr/README.md)（WAV を 1 つ書き起こす）・[TTS](examples/tts/README.md)（文を 1 つ読み上げて WAV に保存）

## ベンチマーク

- [実行系の比較](benchmarks/2026-11-runtimes.md)
- ASR：[精度](benchmarks/asr/2026-11-3sets.md) ・ [処理時間](benchmarks/asr/2026-11-timing.md)
- TTS：[速さと読みの正確さ](benchmarks/tts/2026-11-tts.md)
- LLM：[返事の速さ](benchmarks/llm/2026-11-lmstudio.md)
- [測り方・測定環境と、比べるときの注意](benchmarks/README.md)

## 追加・修正・ライセンス

- 追加や修正は [CONTRIBUTING.md](CONTRIBUTING.md) へ。表は `data/models.toml` から作るので、README は直接編集しません
- このリポジトリは [MIT](LICENSE)。載せたモデルとデータは、それぞれのライセンスに従います
- 商用の欄は公式ページで確かめた目安で、法的な判断ではありません

関連：[MaAI-SDS](https://github.com/MaAI-Kyoto/MaAI-SDS)（ここのモデルの多くを組み込んだ音声対話システム）
