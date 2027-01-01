# ベンチマーク

同じ PC で測った値だけを載せています。測定日・環境・版は各ページに書いています。条件をそろえきれていない点は [比べるときの注意](#比べるときの注意) にまとめました。

## ページ

| 内容 | ページ |
|---|---|
| 同じモデルを実行系ごとに比べた速さ・精度・メモリ、ストリーミングの遅れ、TTS の自然さ、LLM の実行系 | [2026-11-runtimes.md](2026-11-runtimes.md) |
| ASR の精度（FLEURS・ReazonSpeech・Common Voice・2 人の自由会話） | [asr/2026-11-3sets.md](asr/2026-11-3sets.md) |
| ASR の処理時間（同じ 100 発話を GPU と CPU で・2026-11 時点） | [asr/2026-11-timing.md](asr/2026-11-timing.md) |
| TTS の合成時間と読みの正確さ（20 文・2026-11-17 時点） | [tts/2026-11-tts.md](tts/2026-11-tts.md) |
| LLM の応答の速さ（LM Studio） | [llm/2026-11-lmstudio.md](llm/2026-11-lmstudio.md) |

前の結果（JSUT 20 発話での比較など。今の採点とは違う）：[asr/2026-08-jsut20.md](asr/2026-08-jsut20.md)・[asr/2026-11-jsut20.md](asr/2026-11-jsut20.md)・[tts/2026-08-19.md](tts/2026-08-19.md)

## 測定環境

| 項目 | 内容 |
|---|---|
| OS | Windows 11 |
| CPU | Intel Core Ultra 9 275HX（24 コア。うち 16 が E コア） |
| メモリ | 32 GB |
| GPU | NVIDIA GeForce RTX 5070 Ti Laptop（12 GB） |

### 実行系の版

版は、結果の表の実行系の名前に付けている。2026-12-27〜28 に、audio.cpp を 0.9.9、CrispASR を 0.8.61 に上げた。

| 実行系 | いまの版 | 前の版の値が残っているもの |
|---|---|---|
| audio.cpp | v0.9.9 | MOSS-TTS-Local・OuteTTS、ASR のストリーミングと「音素→文字」（`cfc30b04`） |
| CrispASR | v0.8.61 | GPU で動かす TTS のうち、VoxCPM2・Supertonic 3・Qwen3-TTS 0.6B Base 以外と、ASR のストリーミングと「音素→文字」（v0.8.54・v0.8.60） |
| speech.cpp | v0.11.0〜0.21.0 | モデルごとに違う。[各モデルの表](2026-11-runtimes.md) に、v0.11.0 以外は版を書いている |
| sherpa-onnx | 2.0.1 | 2.0.4 で数モデルを測り、速さも文字起こしも変わらないことを確かめたので、2.0.1 の値のまま |

- **版を上げるたびに全部は測り直さない。** 変更履歴に出てくるモデルと、見本の数モデルを測り、見本が変わっていたらその実行系を全部測り直す。CrispASR 0.8.61 は、CPU の Whisper・Nemotron・Moonshine が 2〜4 割速くなっていたので、ASR を全部測り直した
- 文字起こしが変わった構成は、4 つの評価データの精度も測り直した。その表の時間は、前の版で測った値のまま
- メモリと読み込み時間は、前の版で測った値のまま（新しく足したモデルを除く）

### GPU のクロックの固定

2026-12-24〜28 に、GPU の速さを測り直した。どのモデルも同じ条件で比べられるように、GPU のクロックを固定した（コア 1995 MHz・メモリ 11001 MHz。12/24 の分はメモリの表示が 11301 MHz）。2027-01-01 に足した分も同じ条件。

- **固定した理由**：固定しないと、処理の合間にクロックが下がり、測った時期や負荷のかけ方で値が変わる
- **普段の使い方では、これより速いことがある**：固定しなければ、GPU は一時的に 2,700 MHz ほどまで上がる。Irodori-TTS v4 Small（speech.cpp）は、固定して 791 ms、固定せずに 575 ms だった
- **固定前の値が残っているもの**：メモリと読み込み時間だけ
- **途中で速さが変わるもの**：speech.cpp の Irodori MF は、100 文の途中から最初の声が 75 → 110〜140 ms ほどに遅くなることがあった（原因は不明）。3 回測って、平均が真ん中の回を載せた

## 指標

| 指標 | 意味 |
|---|---|
| 読みの CER | 正解文と結果をカタカナの読みに直してから比べた文字誤り率。句読点・表記・算用数字と漢数字の違いを数えず、英字も読みに直す（e2k）。小さいほどよい（[asr/scripts/scoring.py](asr/scripts/scoring.py)） |
| 処理時間 | 1 発話（ASR）・1 文（TTS）あたりの時間。最初の 1 回はウォームアップとして除く |
| RTF | 処理時間 ÷ 音声の長さ。1 より小さければ実時間より速い |
| ストリーミングの遅れ | 話し終わってから最終的な文字が出るまで、音素を話してから対応する文字が出るまで、TTS で最初の声が出るまで |
| TTS の読みの CER | 合成した音声を 3 つの ASR で書き起こした読みの CER の中央値。読み間違い・欠落の検出用 |
| UTMOS・話者の近さ | 自然さの推定値（UTMOS22）と、参照音声との声の近さ（WavLM の話者ベクトルのコサイン類似度）。どちらも目安 |

## 比べるときの注意

そろえている条件

- ASR はどの構成も同じ音声・同じ正解文・同じ採点。速さは同じ 100 発話で、CPU はどれも 8 スレッド
- GPU のクロック（[上](#gpu-のクロックの固定)）
- TTS は、速さ・読みの CER・UTMOS とも、同じ音声で測った 100 文の値（1 文に約 3 秒以上かかるものは 20 文）
- 一覧に載せる速さは、精度（CER）の差が +0.015 以内の実行系の中で最も速いもの

そろえきれていない条件

- **小さな差は順位とみなさない。** ほとんどの値は 1 回の測定。日を変えて測り直すと、速さは多くが 1 割以内、最大 12% ずれた。会話の CER の 95% 区間は ±0.008 ほどで、0.086 と 0.087 に差があるとは言えない
- **学習データが公開されていないモデルがある。** † はモデルカードで確かめられた重なりだけ。印の無いモデルが評価データで学習していない保証はない
- **量子化の重さが違う。** PyTorch は FP16・BF16・FP32、ggml の実行系は主に Q8_0（一部は Q4_K）、sherpa-onnx は int8 か FP32
- **設定がそろっていないモデルがある。** Kotoba-Whisper v2.2 は MaAI-SDS の設定（beam 5・先頭に 0.5 秒の無音）で、ほかは beam 1。Whisper large-v3-turbo には繰り返しを止める設定を入れている
- **会話は、前後に 0.5 秒の無音を足した音声。** 無音が無いと落ちるモデル（ReazonSpeech k2 など）には有利で、無い方がよいモデル（SenseVoice など）には不利
- **ReazonSpeech は、正解文が音声の一部しか書いていない発話がある。** 聞こえた声を全部書き起こすモデルほど悪く出る
- **CPU は、続けて処理すると遅くなる実行系がある。** 載せているのは 100 発話（文）を休まず続けて処理したときの平均。間に 2 秒の休みを入れると、CrispASR の Parakeet CTC 1.1B は 723 → 478 ms、Supertonic 3（ONNX・24 スレッド）は 2,398 → 1,608 ms と速くなった。対話での使い方に近いのは、休みを入れたほう
- **ウォームアップの量が違う。** speech.cpp は 100 発話を 1 回通してから、ほかは 3 発話のあとに測った。speech.cpp は、初めての長さの音声ではこの値より遅い
- **TTS は 100 文だけで、声もモデルごとに違う。** 遅いもの（注に「20 文で測定」とある）は、100 文のうち先頭の 20 文だけなので、ほかと文がそろっていない。 UTMOS は英語で学習した推定器で、声の違いにも左右される。聞き比べの評価ではない
- **声を真似る TTS の自然さ（UTMOS）は、参照音声で決まる部分が大きい。** 同じモデルでも、UTMOS が 2.31 の声を真似ると平均 2.4、3.92 の声なら平均 3.9 になった（4 モデル）。付属の声を使うモデルとの差は、目安にとどめてほしい。声を真似るモデルどうしは、同じ参照音声なので比べられる
- **参照音声は、UTMOS が高く出るものを選んだ。** Common Voice（CC0）と FLEURS の約 1,650 発話を採点し、音割れと雑音が無いものから 6 人分を 4 モデルで試して決めた（[data/voices](../data/voices/README.md)）
- **声を真似る TTS は、どれも測定用の声（bench）を真似た。** メモリと読み込み時間だけは、アプリと同じ声（default）での値。OuteTTS は、この声では音声が止まらなくなるので、音の割れた前の録音で測った
- **1 発話の暴走で CER が大きく動くことがある。** 同じ句を約 500 文字繰り返す発話が 1000 発話に 1 つあると、全体の CER が 0.02 ほど悪くなる（[例](asr/2026-11-3sets.md#会話magichub-の自由会話)）
- **LLM は、ページによって測定日と条件が違う。** README の値は [実行系の比較](2026-11-runtimes.md#llm) のもの

## 評価データ

音声と書き起こしはライセンス上このリポジトリに入れていません。各ページに取得のしかたを書いています。

| データ | 使いかた |
|---|---|
| [FLEURS](https://huggingface.co/datasets/google/fleurs) 日本語 test | CC-BY-4.0。650 発話全部 |
| [ReazonSpeech](https://huggingface.co/datasets/japanese-asr/ja_asr.reazonspeech_test) test | 著作権法 30 条の 4 の範囲でだけ使う。集計した値だけを載せる |
| [Common Voice 8.0](https://huggingface.co/datasets/japanese-asr/ja_asr.common_voice_8_0) 日本語 test | CC0 |
| [MagicHub](https://huggingface.co/datasets/MagicHub/Japanese_Spontaneous_Conversation_Training_Dataset) の自由会話 | 再配布できないので評価にだけ使う |
| [JSUT](https://sites.google.com/site/shinnosuketakamichi/publication/jsut) と [jsut-lab](https://github.com/r9y9/jsut-lab) | 音素ごとの時刻を使って、ストリーミングの遅れを測る |

## 測定スクリプト

| スクリプト | すること |
|---|---|
| [asr/scripts/eval_asr.py](asr/scripts/eval_asr.py) | ASR の CER と処理時間。`--dataset` で評価データを取得する |
| [asr/scripts/time_asr.py](asr/scripts/time_asr.py) | ASR の速さだけを、続けて認識したときと 2 秒おきのときで測る |
| [asr/scripts/stream_asr.py](asr/scripts/stream_asr.py) | ストリーミング・疑似ストリーミングで、話し終わってから文字が出るまでを測る |
| [asr/scripts/emission_latency.py](asr/scripts/emission_latency.py) | JSUT の音素の時刻から、音素ごとの遅れを出す |
| [asr/scripts/make_table.py](asr/scripts/make_table.py) | 結果を採点し直して表にする（`--summary` で評価データを横に並べる） |
| [asr/scripts/rescore.py](asr/scripts/rescore.py) | 採点の決まりを変えたあと、結果のファイルを採点し直す |
| [asr/scripts/make_timing_set.py](asr/scripts/make_timing_set.py)・[make_extra_sets.py](asr/scripts/make_extra_sets.py)・[make_jsut_align.py](asr/scripts/make_jsut_align.py) | 処理時間用の 100 発話、会話の評価データ、JSUT の音素の時刻つきのデータを作る |
| [tts/scripts/bench_tts.py](tts/scripts/bench_tts.py)・[score_tts.py](tts/scripts/score_tts.py) | TTS で文を合成して時間を測り（GPU は [100 文](tts/sentences_ja_100.tsv)）、3 つの ASR で読みの CER を付ける |
| [tts/scripts/stream_tts.py](tts/scripts/stream_tts.py)・[quality_tts.py](tts/scripts/quality_tts.py) | TTS の最初の声までの時間、UTMOS と話者の近さ |
| [llm/scripts/bench_llm.py](llm/scripts/bench_llm.py)・[bench_runtimes.py](llm/scripts/bench_runtimes.py) | LLM の最初の文字までの時間と速さ（LM Studio・llama.cpp） |
| [make_runtime_page.py](make_runtime_page.py) | 実行系の比較のページの表を作る |

実行系（CrispASR・audio.cpp・speech.cpp）の入れ方は [docs/runtimes.md](../docs/runtimes.md) にあります。
