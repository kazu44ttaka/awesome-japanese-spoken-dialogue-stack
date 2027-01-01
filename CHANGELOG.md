# 更新履歴

新しい順。測った値が変わった更新には、どの値が変わったかを書いています。

## 2027-01-01

- ASR に 2 つのモデルを追加
  - chibi-asr-v2（Simulacra・2026-12-31 公開・2,500 万パラメータ）：GPU 59 ms（speech.cpp 0.21.0）・CPU 158 ms（PyTorch）、会話の CER 0.096。前の chibi-asr は 268 ms・396 ms、0.207
  - chibi-asr-v2 の真のストリーミング（320 ms ずつ・CPU）：会話の CER 0.113、音素から文字まで 462 ms。貪欲法では 0.118、457 ms
  - hKomi Transcribe Nano ja（2026-12-15 公開・Cohere Transcribe 2 Nano の追加学習）：GPU 224 ms・CPU 402 ms、会話の CER 0.110（1 発話の暴走を除くと 0.092）
- TTS：Irodori-TTS v5 Small PDD 4-step + w768 を、声を文章で指定して測った。1 文 149 ms・最初の声まで 81 ms で、参照音声を使うとき（146 ms・80 ms）と同じ速さ。読みの CER 0.009、UTMOS 3.06
- おすすめの「声を文章で指定」の Irodori-TTS v5 Small（最初の声まで 684 ms・1 文 833 ms）を、この構成に替えた
- speech.cpp 0.21.0 は、0.20.0 からの変更が chibi-asr-v2 の追加だけなので、ほかのモデルは測り直していない

## 2026-12-28

- TTS に 6 つのモデルを追加
  - Kitten TTS 2 Mini：GPU で 1 文 71 ms、CPU で 436 ms、読みの CER 0.027、UTMOS 3.90
  - Pokka 1.0 / Mini：Mini は CPU で最初の声まで 31 ms・1 文 160 ms、CER 0.011、UTMOS 3.12（声を真似ると 3.46）
  - Hojo-TTS-Light-V2-ja：拡散を 4 回にすると GPU で最初の声まで 61 ms・1 文 376 ms、CER 0.011、UTMOS 3.52。公式の既定（1 回）は 1 文 240 ms だが、声がぼやけて UTMOS 1.32
  - mame-tts：CPU 1 スレッドで最初の声まで 7 ms・1 文 74 ms、CER 0.006、UTMOS 2.45
  - kome-tts：CPU 1 スレッドで 1 文 41 ms、CER 0.012、UTMOS 1.87
  - KotoLite：CPU で 1 文 430 ms、CER 0.010、UTMOS 2.88
- ASR に parakeet-ctc-0.6b-ja-far-field（SONATSUKI）を追加。CPU で 1 発話 169 ms、会話の CER 0.118（元の Parakeet と同じ）。離れたマイクの音での精度は測っていない
- **audio.cpp を 0.9.9、CrispASR を 0.8.61 に上げて測り直した**（[版ごとの値](benchmarks/README.md#実行系の版)）
  - audio.cpp で速くなったもの：Supertonic 3 が 103 → 79 ms、Fish Audio S2 Pro 2136 → 1685 ms、VoxCPM2 703 → 588 ms。遅い値になったもの：Qwen3-TTS 0.6B Base 591 → 625 ms、MioTTS 1.7B 916 → 974 ms
  - audio.cpp の Haas-ja は 46 → 58 ms、Nemotron は 61 → 65 ms。前の版でも測るたびに同じくらいばらついたので、版による差ではない
  - CrispASR で速くなったもの：CPU の Whisper large-v3-turbo 10.5 → 6.9 秒、anime-whisper 6.0 → 3.5 秒、Nemotron 1.5 → 1.2 秒。GPU の Moonshine tiny-ja 74 → 64 ms、anime-whisper 174 → 147 ms
  - CrispASR で少し遅い値になったもの（5% ほど）：GPU の Cohere Transcribe 2 177 → 186 ms、Fun-ASR-Nano 131 → 137 ms
  - CrispASR の Fun-ASR-MLT-Nano（GPU）は途中で落ちなくなったが、100 発話中 5 発話で文の途中が「。。」に化ける
  - CrispASR の Fun-ASR-Nano は GPU で続けて使っても落ちなくなったので、アプリでも GPU で動かせるようにした
  - 文字起こしが変わった 8 構成は、4 つの評価データの精度も測り直した。ほとんどは差が 0.005 以内。CrispASR の anime-whisper は会話の CER が 0.322 → 0.278 と良くなり、LFM2.5-Audio は 0.644 → 0.698 と悪くなった（どちらも元の実装より悪く、おすすめしていない）
- TTS の読みの CER と UTMOS は、新しい版の音声で採点し直した。audio.cpp の Qwen3-TTS は、CustomVoice で 1 文、VoiceDesign で 2 文（100 文中）の音声が止まらず 20〜40 秒続いた
- 結果の表に、測ったときの実行系の版を付けた。MOSS-TTS-Nano の一覧の値を、PyTorch から audio.cpp に替えた（1 文 2154 → 204 ms。読みの CER はどちらも 0.23〜0.24）
- sherpa-onnx 2.0.4 は、数モデルで 2.0.1 と速さも文字起こしも同じだったので、2.0.1 の値のまま
- 一覧と文書の書き漏れ・古い値を直した（新しい測定はしていない）
  - ASR の一覧に LFM2.5-Audio-1.5B-JP を追加。Kanaria v1.0 の実行系に speech.cpp、Irodori-TTS v5 Small PDD に irodori-cpu を追加
  - 実行系の比較に、測ってあった ReazonSpeech k2-v2・Granite Speech 5.0 TurboCTC・Kotoba-Whisper の表を追加
  - LLM の説明文の値を、表と同じ測定の値に直した。ASR の精度のページの説明文に残っていた、英字の採点を直す前の値を直した
  - Kokoro の「日本語が実用にならない」は、別の環境では正しく読めたので、測り直しが要ると書き直した
  - speech.cpp v0.20.0（Haas-ja v1.5 用）の入れ方と、アプリの表に無かったエンジンの入れ方の場所を書いた

## 2026-12-27

- **GPU の速さを、クロックを固定して測り直した**（コア 1995 MHz・メモリ 11001 MHz。[条件](benchmarks/README.md#gpu-のクロックの固定)）。前は固定していなかったので、測った時期や負荷のかけ方で値が変わっていた。TTS は 20 文 → 100 文に増やした（重いモデルは 20 文のまま）
  - 重いモデルは前より 1〜4 割遅い値になった。モデルや実行系が遅くなったのではなく、GPU が一時的にクロックを上げなくなったため。固定せずに測ると前の値に戻ることを、speech.cpp の Irodori-TTS v4 Small と Large で確かめた（v4 Small：固定前 571 ms、固定 791 ms、固定なし 575 ms）
  - 例：Irodori v5 Small PDD 4-step + w768 は 119 → 146 ms、v5 MF 169 → 224 ms、v5 Small 632 → 833 ms、Supertonic 3 は 91 → 103 ms、Qwen3-ASR 1.7B（speech.cpp）165 → 195 ms、faster-whisper 180 → 232 ms
  - ほとんど変わらないもの：Haas-ja v1.5 は 45 → 46 ms、Cohere Transcribe 2（CrispASR）176 → 177 ms、VOICEVOX 53 → 51 ms
  - 速くなったもの：GPT-SoVITS 1327 → 983 ms、Ming-3.0-tts 4227 → 3079 ms、Qwen3-TTS 0.6B Base（PyTorch）8007 → 4856 ms、Qwen3-ASR 1.7B（PyTorch）932 → 763 ms
  - 音素→文字も、全構成を測り直した。Parakeet TDT-CTC 0.6B ja（speech.cpp）62 → 69 ms、DeNA の対話版（speech.cpp）62 → 42 ms など
  - 前の値のまま残したもの：メモリと読み込み時間、4 つの評価データでの ASR の精度、WSL2 の irodori-cpu
- **CPU の速さも全部測り直した**。TTS は 20 文 → 100 文（1 文に約 3 秒以上かかるものは 20 文）。前より速い値になったものが多い（中央値で約 7%）：Kanaria v1.0 85 → 72 ms、ReazonSpeech k2-v2 94 → 80 ms、SenseVoiceSmall 89 → 85 ms、Cohere Transcribe 2 767 → 721 ms、Pocket TTS ja の最初の声 47 → 40 ms、Style-Bert-VITS2 の最初の声 1204 → 682 ms
  - 遅い値になったもの：CrispASR の Parakeet CTC 1.1B ja 539 → 723 ms と anime-whisper 4628 → 5998 ms、audio.cpp の SenseVoiceSmall 178 → 203 ms。もう一度測っても同じだった。休まず続けて処理すると遅くなる分が大きい（[注意](benchmarks/README.md#比べるときの注意)）
- **TTS の読みの CER と UTMOS を、速さと同じ 100 文で採点し直した**
  - 文が難しくなったので、CER は多くのモデルで 0.005〜0.01 ほど上がった（VOICEVOX 0.000 → 0.008、Irodori v5 MF 0.000 → 0.007）。「うん、」のような短い出だしを採点用の ASR が落とす分も入っている
  - 100 文のうち数文で音声が崩れたり止まらなくなったりする構成が見つかった：mio-tts-cpp（3 文。CER 0.017 → 0.045）、CosyVoice3（CrispASR。1 文。0.013 → 0.047）、Qwen3-TTS VoiceDesign（audio.cpp。1 文。0.004 → 0.068）。MOSS-TTS-Nano（PyTorch）は漢字の読み間違いで 0.136 → 0.226
  - 声を真似るモデルは、速さも採点と同じ測定用の声で測った。MOSS-TTS-Local（audio.cpp）も測り直せたので、前の録音での値は OuteTTS だけになった
  - 実行系の比較のページの「最も速い」は、20 文だけの構成があるモデルでは、同じ 20 文どうしでも CER を比べて選ぶようにした
- Irodori-TTS v5 Small MF・PDD を、irodori-cpu 0.2.1（Windows 用に自前でビルド）で測った。MF は 1 文 208 ms。PDD は 4-step + w768 が 140 ms・UTMOS 3.85、2-step + Fast Decoder が 82 ms・3.71
- **値の訂正**
  - mio-tts-cpp の CPU の時間（736 ms）は、止めたはずの GPU を一部使っていた可能性がある。GPU を使えないようにして測ると 580 ms
  - Nemotron（audio.cpp）の CPU の時間は 975 → 470 ms。前の測定では、書き起こしにエラーの文が混ざっていた
- ストリーミングの測定で、終わりの処理が重なって結果を取りこぼすことがある不具合を直した
- ASR に Haas-ja v1.5 の公式の ONNX 版（int8）を追加。CPU で 1 発話 115 ms（PyTorch は 348 ms）、精度は同じ。真のストリーミングの会話の CER は 0.090
- ASR に TinyASR ja（CPU だけ・GPL-3.0）を追加。1 発話 131 ms、会話の CER 0.170、真のストリーミングで音素から文字まで 87 ms
- TTS に Koyori-TTS 2.0 を追加。CPU 1 スレッドで 1 文 23 ms（Lite は 20 ms）、読みの CER 0.007、UTMOS 2.18
- 対話の周辺に Euphon VAD-R を追加（20 ms ごとの処理に CPU 1 スレッドで 約 3 ms。精度は公開値だけを載せた）
- ASR の速さを測るスクリプト（[time_asr.py](benchmarks/asr/scripts/time_asr.py)）を追加

## 2026-12-19

- TTS に chibi-tts（Simulacra、2026-12-19 公開、Apache-2.0）を追加。450 万パラメータで、CPU だけで 1 文 25 ms と、測った中で最も速い。読みの CER 0.004、UTMOS 2.75（声 yamato。mio は 1.91）。公式のブラウザ用の実行系 chibi-runtime（Node.js・1 スレッド）では 122 ms、RAM 0.15 GB
- ASR に chibi-asr（同、2,770 万パラメータ）を追加。公式の標準の使い方（ビームサーチ込み）で GPU 263 ms・CPU 425 ms、会話の CER 0.207。chibi-runtime では 452 ms で、精度は同じ
- ASR に Haas-ja v1.5（Third Intelligence、2026-12-18 公開、Apache-2.0）を追加。v1.0 と同じ速さ（GPU 45 ms）で、会話の CER が 0.123 → 0.088 に下がった。FLEURS は同じくらい（0.019 → 0.017）。ReazonSpeech は大きく悪い（0.036 → 0.126。主に正解の区切りの前後の声まで書き起こすため）
- Haas-ja v1.5 の真のストリーミング（遅れ 0.8 秒の設定）も測った。会話 0.106、音素を話し終えてから文字が出るまでの中央値は 1025 ms
- Haas-ja v1.5 の非公式の圧縮版（StudioYebisu）を追加。4bit 版は精度がほぼ同じで、GPU メモリは 3.9 → 1.5 GB。三値版は会話 0.137 と悪い
- **速さの測り直し**：専用の環境で動くモデルの時間に、子プロセスとの受け渡しの分が入っていた（GPU の NeMo で約 10 ms）。その環境で直接動かして測り直した。認識した文字は同じ
  - GPU：Kanaria v1.0（sherpa-onnx）57 → 53 ms、KLab-ASR v1.0（NeMo）48 → 38 ms、parakeet-ja-fazon 55 → 46 ms、Parakeet TDT-CTC 0.6B ja（NeMo）54 → 45 ms、ReazonSpeech NeMo v2（NeMo）348 → 300 ms など
  - CPU：Parakeet CTC 1.1B ja 593 → 533 ms、parakeet-ja-fazon 380 → 348 ms、Cohere Transcribe 2（PyTorch）1448 → 1297 ms など
  - [ASR の精度](benchmarks/asr/2026-11-3sets.md) のページの時間と、疑似ストリーミングの「音素から文字まで」は測り直していないので、専用の環境で動くモデルの値には受け渡しの分が残っている

## 2026-12-17

- **参照音声の訂正**：声を真似る TTS の測定に使っていた録音は、音が割れていた。アプリと例の声を、MaAI-SDS の既定の声と同じ合成音声（音割れなし）に替えた
- **声を真似る TTS の測り直し**：49 構成の値を差し替えた。読みの CER・UTMOS・話者の近さは、新しく選んだ測定用の声（[data/voices](data/voices/README.md)）で、速さ・最初の声・メモリはアプリの声で測った
  - UTMOS は多くのモデルで上がった。Irodori v5 MF 3.11 → 3.79、PDD 4-step + w768 3.46 → 3.90、CosyVoice3 3.39 → 3.90、Sarashina2.2-TTS 3.74 → 4.09、Ming 2.96 → 3.71。GPT-SoVITS は 3.88 → 3.65、MOSS-TTS-Local（CrispASR）は 3.85 → 3.67 に下がった
  - 速さも変わったものがある。実行系の版と声の両方を変えたので、原因は分けていない。GPT-SoVITS 2084 → 1327 ms、Higgs Audio 1292 → 965 ms、CosyVoice3（CrispASR）450 → 570 ms、VoxCPM2（CrispASR）1368 → 1934 ms。Qwen3-TTS 1.7B（audio.cpp）の最初の声は 92 → 161 ms
  - MOSS-TTS-Local（audio.cpp）はメモリが足りず、OuteTTS は新しい声だと生成が止まらなくなるので、前の録音での値のまま
- **値の訂正**：実行系の比較のページで、Irodori-TTS v4.1 Small の CPU の時間（319 ms）は、irodori-cpu で測った v5 MF の値だった。未測定に直した
- **表示の訂正**：OmniVoice は「クローン」としていたが、参照音声を渡さずに測っていた。MOSS-TTS-Local（CrispASR）は、参照音声を渡しても声があまり似ない（話者の近さ 0.67）
- 実行系の実行ファイルが無いときに、分かる言葉で知らせるようにした
- README の目的別のおすすめの先頭に、速さと質の釣り合いの図を足した（ASR と TTS の、GPU と CPU）。表と同じ `data/models.toml` から作る
- TTS に DeNA の Irodori-TTS v5 Small PDD（4・2 ステップ）を追加。PyTorch と speech.cpp 0.19.0 で、同時に公開された軽いデコーダー（w768・w384）も測った。speech.cpp の 4-step + w768 は 1 文 121 ms・最初の声 64 ms・UTMOS 3.46 で、v5 MF（161 ms・68 ms・3.11）より速く自然さの推定値も高い
- Irodori-TTS v5 Small MF を、CPU 専用の [irodori-cpu](docs/runtimes.md#irodori-cpu) で測った。1 文 241 ms（speech.cpp の CPU は 4059 ms）。公式は Windows に対応しない方針なので、非公式の直しを当てて Windows 用にビルドした（WSL2 では 319 ms）
- TTS アプリから、irodori-cpu（Windows 用のビルド。サーバーは自動で立ち上げる）と Sarashina2.2-TTS の llama.cpp 版を選べるようにした
- TTS に Sarashina2.2-TTS（SB Intuitions、非商用）を追加。公式の PyTorch で 1 文 3219 ms、読みの CER 0.002、UTMOS 3.71。言語モデルだけを llama.cpp（有志の GGUF・Q8_0）に替えると 692 ms で、質は同じくらい（0.000・3.74）
- ASR に Haas-ja v1.0 の三値圧縮版（非公式）を追加。ファイルは 167 MB だが、精度が落ち、速さとメモリは良くならない

## 2026-12-16

- ASR に KLab-ASR v1.0（豊橋技術科学大学。NeMo と speech.cpp 0.18.1）を追加。GPU 40 ms、会話の CER 0.091。非商用
- Kanaria v1.0 を speech.cpp 0.18.1 でも測定。精度は sherpa-onnx と同じで、GPU メモリは 2.3 → 0.4 GB、CPU は 257 ms と 3 倍遅い
- TTS に Phonon 40M ja（Gradium。公式の ptts・CPU）を追加。最初の声まで 24 ms、1 文 280 ms、読みの CER 0.004、UTMOS 3.46。非商用
- CrispASR 0.8.60 で ASR の 10 構成を測り直した（旧版の GPU の時間も同じ日に測って比べた）
  - Haas-ja：前後の別の声まで書き起こす問題が直り、元の実装と同じ精度になった（ReazonSpeech の CER 0.137 → 0.036）。GPU 179 → 132 ms
  - ReazonSpeech NeMo v2・Parakeet TDT-CTC：同じ問題が半分ほどまで減った（0.153 → 0.079、0.176 → 0.144）
  - Cohere Transcribe（初代）・Cohere ASR ja・Qwen3-ASR（0.6B・1.7B ja-anime）：GPU で 13〜15% 速い。精度は同じくらい
  - Cohere Transcribe 2・Nano：速さは同じ。1000 発話に 1 つあった同じ句の繰り返しが止まり、CER が下がった（ReazonSpeech 0.063 → 0.047、Nano の会話 0.129 → 0.102）。一覧の値も CrispASR 0.8.60 のものにした
  - Fun-ASR-MLT-Nano：GPU ではまだ落ちるので、0.8.54 の値のまま

## 2026-12-15

- README を作り直した。表は主な 10 モデルずつにし、会話の CER 順・速さの順に並べ、ASR に速さの列を足した。全モデルの値とメモは [モデルの詳細](docs/models.md) に移し、値・開発元とライセンス・メモに分けた
- [実行系の比較](benchmarks/2026-11-runtimes.md) を作り直した。日付順の記録をやめ、最も速い実行系の一覧と、モデルごとの結論を表の上に置いた。3 つの評価データの列は [ASR の精度](benchmarks/asr/2026-11-3sets.md) にあるので外した
- README の目的別のおすすめを、1 つの目的に 2〜3 モデルにした。ストリーミングの「—」が「測っていない」という意味だと書いた
- README とモデルの詳細の ASR の表に、音素を話し終えてから文字が出るまでの時間を足した
- TTS の「最初の声」の空欄を埋めた。ストリーミングしない構成は、1 文を作り終えたときに届く時間を ＊ 付きで載せた。CosyVoice3・VoxCPM2・MOSS-TTS-Local は測ってあった値の入れ忘れ
- Fun-ASR-MLT-Nano-2512 の疑似ストリーミングを測った（音素→文字 538 ms）。測定スクリプトが遅いモデルの確定を待たずに次の発話へ進んでいたのを直した（ほかに影響があったのは、一覧に載せていない CrispASR の LFM2.5-Audio JP だけ）
- [examples/tts/](examples/tts/README.md) を追加（Pocket TTS ja・Supertonic 3・VOICEVOX / AivisSpeech・Qwen3-TTS）。[examples/asr/](examples/asr/README.md) の sherpa-onnx の例に Kanaria v1.0 を足し、既定にした
- **値の訂正**：Parakeet CTC 1.1B ja（CrispASR）の CPU の時間を 67 ms から 539 ms に直した。CPU の指定（`-ng`）が効かず GPU で動いていた。CPU で測るときは GPU を見えなくし、GPU メモリが増えたら警告を出すようにした
- **説明の訂正**：Kanaria の公式の推論と sherpa-onnx で文字が変わる原因は、文脈の初めの埋め方ではなく、ONNX Runtime の版による量子化の計算の差だった
- TTS の一覧の値を、読みの CER の差が +0.015 以内の実行系の中で最も速いものにそろえた。LFM2.5-Audio JP 2535 → 328 ms、Kitten TTS 2 3065 → 910 ms、ZONOS3-Mini 270 → 225 ms（どれも audio.cpp）、Irodori-TTS v5 Small 1028 → 632 ms（speech.cpp）
- README の LLM の値を、実行系の比較のページの値（同じ条件で測ったもの）に変えた
- 採点の直しの前の古い値が残っていたメモを直した（DeNA の 3 種・Qwen3-ASR 0.6B など）
- [比べるときの注意](benchmarks/README.md#比べるときの注意) を追加。測定中のプロセスを Windows の省電力扱いにしないようにした
- Kanaria v1.0 の公式の推論の GPU と、疑似ストリーミング（sherpa-onnx・GPU）を測った
- Nemotron 3.5 ASR Streaming Japanese v0.1（Parakeet）の GPU の時間を測った（1431 ms。CPU は 846 ms）

## 2026-12-12

- Irodori-TTS v5 Small MF（2026-12-10 公開、MIT。v5 を MeanFlow で 4 ステップにしたもの）を、PyTorch（BF16・FP32）と speech.cpp 0.16.0 で測った。speech.cpp で 1 文 161 ms・最初の声まで 68 ms・GPU メモリ 1.9 GB、読みの CER 0.002。声は文章で指定できないので参照音声でクローンした。Irodori-TTS v5 Small も speech.cpp 0.16.0 で測った（632 ms。PyTorch は 1028 ms）
- Kanaria v1.0（Parakeet、2026-12-09 公開、Apache-2.0）を、公式の onnxruntime（CPU・q8）と sherpa-onnx で測った。CPU で 1 発話 約 110 ms、会話の CER 0.087 は全構成で上位。ReazonSpeech は、正解の区切りの外の声まで書き起こすので 0.129 と悪く出る
- Parakeet の Nemotron 3.5 ASR Streaming Japanese v0.1（2026-12-08 公開、OpenMDW）を、sherpa-onnx で読める形に写して測った（CPU・320 ms）。会話の CER 0.097 は真のストリーミングで最もよい（DeNA の対話版は 0.126）
- parakeet-ja-fazon（Parakeet TDT-CTC 0.6B ja を配信の雑談で追加学習、CC-BY-4.0）を測った。どの評価データでも元のモデルより悪かった
- speech.cpp の TTS でも、構成ごとに版を選べるようにした（v0.16.0 は v5 の 2 構成だけに使う。ほかの値は変わらない）

## 2026-12-08

- Cohere Transcribe 2（2B）と Nano（450M）を追加（2026-12-07 公開、Apache-2.0）。PyTorch（transformers の開発版）と CrispASR v0.8.57 で、4 つの評価データ・速さ・メモリを測った。2B は FLEURS 0.011・Common Voice 0.012、会話 0.086 と上位（学習データは非公開。値は下の英字の直しのあと）
- Irodori-TTS v5 Small（2026-12-07 公開、MIT）と、その torchao の量子化版 5 種を追加。v4.1 より少し速く、読みも正確。量子化版は GPU メモリが半分だが速くはならない
- DeNA の音声対話向けの ASR 3 種（Parakeet TDT-CTC・Haas-ja・Nemotron streaming の対話版。2026-11-25 公開）を、元の実装（NeMo・haas-asr）と speech.cpp v0.14.0 で測った。学習と重ならない会話では Nemotron 版だけが良くなった（0.180 → 0.126）。Parakeet 版・Haas 版は少し悪い
- VOICEVOX（voicevox_core 0.17.1）のストリーミング合成を測った。最初の声まで 50 ms で、ストリーミングしない合成（53 ms、0.17.0 と同じ）とほとんど変わらない
- VOICEVOX の行は、ストリーミングを ○ にして最初の声の値を足した。アプリでも voicevox_core 0.17.1 を選ぶと、文の途中から再生する
- Moonshine Streaming ja（small・tiny。2026-08 公開、MIT）を、transformers と公式の moonshine-voice（CPU・真のストリーミング）で測った。軽いが放送の話し言葉に弱く（small 0.199）、moonshine-voice は短い相づちを捨て、途中の文字も約 0.56 秒ごと
- Pocket TTS ja（CC BY 版、6 層・24 層）を追加。CPU だけで最初の声まで 47 ms、読みの CER 0.004。アプリでもストリーミングで再生する
- Ming-3.0-tts 0.5B（MIT）を追加。読みとクローンは正確だが、1 文 4.4 秒（RTF 1.3）と遅い
- LLM-jp-4.1 8B thinking を、llm-jp の llama.cpp fork と本家の llama.cpp で測った（考える強さ low）。返事の最初の文字まで 約 0.5 秒（うち考える部分 約 0.4 秒）。本家でも正しく動いた
- **採点の直し**：読みの CER が英字を読みに直していなかった（「YouTube」と「ユーチューブ」が別の読みになっていた）。e2k で読みに直し、ASR と TTS の全結果を採点し直した。多くのモデルが FLEURS と会話で 0.005 前後よくなり、順位はほとんど変わらない。英語の文を出すことがあるモデル（anime-whisper の CrispASR 版・Granite の会話）は悪くなった（[詳しく](benchmarks/asr/2026-11-3sets.md#採点の直し2026-12-08英字)）
- LLM の測定で、考えるモデルの tok/s が考える部分のトークンまで返事の時間で割っていたのを直した（いままでの結果は考えるのを切っていたので変わらない）

## 2026-11-23

- README を短くした。表は「モデル・ストリーミング・測った値・動かし方・商用・メモ」だけにし、開発元・ライセンス・大きさ・値を測った構成は [モデルの詳細](docs/models.md) に移した
- ベンチマークのページの測り方・わかったことなどの長い節を、開いて読む形にした

## 2026-11-22

- 表の空いていたところを測った（どれも AC 電源で、電源が外れたら止める見張りを付けた）
  - CPU：GPU だけで測っていた ASR 18 構成（NeMo 版・Qwen3-ASR 1.7B・anime-whisper・Kotoba-Whisper v2.2 など）と TTS 9 構成（Style-Bert-VITS2・GPT-SoVITS・AivisSpeech・mio-tts-cpp・Kitten など）
  - 会話：ほかの評価データでは測っていたのに会話では測っていなかった 16 構成と Nemotron 80 ms 版
  - 3 つの評価データ：CrispASR の NeMo 系 3 構成と audio.cpp の Voxtral。CrispASR の Parakeet CTC 1.1B の GGUF がギャルゲーの音声の版から変換されていることが、値で確かめられた
  - TTS のストリーミングとメモリの空き
- 実行系は対応しているのに入れていなかった構成を足した：Moonshine の CrispASR 版、Granite 4.1 の Plus・NAR 版、LFM2.5-Audio JP の audio.cpp 版（ASR・TTS）、Qwen3-TTS 1.7B VoiceDesign（audio.cpp・CrispASR）、Kitten TTS 2 と ZONOS3-Mini の audio.cpp 版。LFM2.5-Audio JP は audio.cpp なら ASR としても使える（CrispASR では繰り返す）
- 測れなかったもの：speech.cpp の Qwen3-TTS のクローン（Base 版が無い）、audio.cpp の Kokoro（日本語の辞書が GGUF に入っていない）、Granite 4.1 NAR 版（日本語に非対応）

## 2026-11-21

- README に「実行系（推論のライブラリ）」の節を足し、sherpa-onnx・faster-whisper・CrispASR・audio.cpp・speech.cpp・llama.cpp・LM Studio へのリンクを載せた
- デモアプリで、ベンチマークで測った構成を全部選べるようにした（ASR 62・TTS 59。実行系ごとにまとめて表示）。ggml 系の実行系の構成はサーバーを自動で立ち上げ、audio.cpp と CrispASR の Nemotron・Voxtral は真のストリーミングで動く
- 公平性を見直した。README の ASR の表に、評価データで学習しているモデルの印（†）を付け、太字のいちばんよい値はそれ以外から選ぶようにした（モデルカードで確かめると、ReazonSpeech で学習しているモデルは 9 つ、Common Voice は 4 つ）。Nemotron の値を元の NeMo 版にし（会話も測った）、Kotoba-Whisper v2.2 も会話で測り、beam や量子化がほかと違う行に注意を書いた。UTMOS が声で大きく変わることを書いた
- README の ASR の表に 4 つの評価データの読みの CER、TTS の表に合成時間・読みの CER・UTMOS・最初の声までの時間の列を足した。README を awesome の一覧の形に整理し、目的別のおすすめを足した
- 名前を awesome-japanese-spoken-dialogue-stack に変えた（前は awesome-japanese-speech）。LLM やターンテイキングのモデルも入る、音声対話の部品の一覧なので
- [ASR の精度](benchmarks/asr/2026-11-3sets.md) に、2 人の自由会話（MagicHub）での 31 構成の比較を追加
- [実行系の比較](benchmarks/2026-11-runtimes.md) に、ストリーミングの遅れ（話し終わってから文字が出るまで・音素ごとの遅れ・TTS の最初の声）、TTS の自然さ（UTMOS）と話者の近さ、LLM の実行系（LM Studio・llama.cpp）の比較を追加
- 一覧に anime-whisper・Style-Bert-VITS2・GPT-SoVITS を追加
- **採点の直し**：読みの CER が算用数字を読みに直していなかった（「72 時間」と「七十二時間」が別の読みになっていた）。直して全結果を採点し直した。漢数字で書くモデルが大きく変わり、ReazonSpeech k2 は ReazonSpeech で 0.055 → 0.025、Nemotron は約 0.03 よくなった。ほかの多くは 0.01 以下の変化（[詳しく](benchmarks/asr/2026-11-3sets.md#採点の直し2026-11-21)）
- 全モデルのライセンスを公式ページで確かめた。Moonshine の日本語版（年商 100 万ドル未満なら商用可）、Supertonic 3（モデルは OpenRAIL-M）などを直し、商用の欄に「条件つき」「不明」を足した
- このリポジトリのライセンスを MIT にした

## 2026-11-18

- 同じモデルを実行系ごとに比べる [ページ](benchmarks/2026-11-runtimes.md) を追加。メモリ・読み込み時間・CPU での速さも測った
- 元の PyTorch の実装でも測り、CosyVoice3 にカタカナで渡す方法を追加

## 2026-11-17

- CrispASR・audio.cpp・speech.cpp を比べる実行系に追加
- ASR の処理時間を、同じ 100 発話で GPU と CPU に分けて測った（[ASR の処理時間](benchmarks/asr/2026-11-timing.md)）。TTS の新しい結果を追加
- 設定の誤りで本来の値が出ていなかった構成を直して測り直した（Parakeet CTC 1.1B の重みの取り違え、Whisper の繰り返し止め、sherpa-onnx の Qwen3-ASR の言語指定）
- デモアプリを PySide6 にして、ブラウザ版を追加

## 2026-11-16

- ASR を 3 つの公開評価データ（FLEURS・ReazonSpeech・Common Voice）で比較
- 新しい ASR の候補（Moonshine・Granite・Fun-ASR-MLT など）と、LLM の応答の速さを測定
- 最小の推論例、マイクで試す ASR アプリ、TTS アプリを追加

## 2026-11-15

- 日本語の ASR・TTS・LLM の一覧と、測定結果のページを作った
