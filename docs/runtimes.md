# 実行系の準備（CrispASR・audio.cpp・speech.cpp）

Python を使わずに動く ggml 系の 3 つの実行系を、このリポジトリの中だけに用意する手順です。システムの `PATH` やユーザーのフォルダーは書き換えません。

| 実行系 | 版 | 入れ方 | GPU | 置き場所 |
|---|---|---|---|---|
| [CrispASR](https://github.com/CrispStrobe/CrispASR) | v0.8.61 | 配布のビルド済み（CUDA 12） | CUDA | `models/src/crispasr-bin-0861/` |
| [audio.cpp](https://github.com/0xShug0/audio.cpp) | v0.9.9 | ソースからビルド（CUDA 12.8） | CUDA | `models/src/audiocpp-099/` |
| [speech.cpp](https://github.com/nyosegawa/speech.cpp) | v0.11.0（モデルにより v0.14.0〜v0.21.0。[下](#speechcpp)） | 配布のビルド済み（Vulkan） | Vulkan（Windows に CUDA 版は無い） | `models/src/speechcpp-bin/` |

確かめた環境は [benchmarks/README.md](../benchmarks/README.md) の PC（Windows 11・RTX 5070 Ti Laptop・CUDA 12.8・Visual Studio 2022）です。

## 入れ方

### CrispASR

```bash
mkdir -p models/src/crispasr-bin-0861 && cd models/src/crispasr-bin-0861
curl -L -o crispasr-cuda.zip https://github.com/CrispStrobe/CrispASR/releases/download/v0.8.61/crispasr-windows-x86_64-cuda.zip
sha256sum crispasr-cuda.zip   # 4c12cfab5e9cd416c0a122fcee177cd4d955c30ab48f86af5b49923a8ae2d363
unzip crispasr-cuda.zip       # → crispasr-windows-x86_64-cuda/crispasr.exe
crispasr-windows-x86_64-cuda/crispasr.exe --diagnostics   # cuda archs に 120-real（RTX 50 系）があること
```

- サーバーは `crispasr.exe --server --backend <バックエンド> -m auto --cache-dir models/crispasr --model-quant q8_0 -l ja`。`-m auto` の既定は多くが Q4_K なので、量子化をそろえるときは `--model-quant` か `-m <パス>` を使う（`runtimes/catalog.py`）
- `parakeet-ja`・`parakeet-ctc-1.1b-ja`・`qwen3-ja-anime` は登録表の別名で、`--backend` には使えない。`--backend parakeet` / `fastconformer-ctc` / `qwen3-1.7b` にして `-m` でファイルを渡す
- ライセンスへの同意が要るモデルがある：Fun-ASR・SenseVoice は `--accept-license funasr-v1.1`、OmniVoice は `omnivoice-terms`、Supertonic 3 は `openrail-m`（測定では同意して使っている）
- CPU で動かすときは `-ng`。`fastconformer-ctc` は `-ng` を無視して GPU で動くので、環境変数 `CUDA_VISIBLE_DEVICES=-1` も付ける
- どのモデルも v0.8.61 で動かす。GPU で動かす TTS の一部には、v0.8.54 で測った値が残っている（[版ごとの値](../benchmarks/README.md#実行系の版)）。前の版を `models/src/crispasr-bin/`（v0.8.54）・`crispasr-bin-0857/`・`crispasr-bin-0860/` に置き、環境変数 `CRISPASR_VERSION=v0.8.60` のように指定すると、同じ条件で比べられる
- LLM 系の TTS の温度（`-tp`）の既定は 0。MioTTS 0.6B はこのままだと止まらない文が出るので、0.8 を渡す

### audio.cpp

ソースから CUDA 版のサーバーをビルドします。Visual Studio 2022（C++）と CUDA 12 以降が要ります。

```powershell
git clone --branch v0.9.9 https://github.com/0xShug0/audio.cpp models/src/audiocpp-099
cd models/src/audiocpp-099
# CUDA 11.8 も入っている PC では既定でそちらを拾って止まるので、12.8 を指す
$env:CUDA_PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"
$env:PATH = "$env:CUDA_PATH\bin;$env:PATH"
.\scripts\build_windows.ps1 -Preset windows-cuda-release -Target audiocpp_server -Jobs 12
# → build\windows-cuda-release\bin\audiocpp_server.exe
```

- 一度 11.8 で失敗したら、`build\windows-cuda-release` を消してからやり直す
- モデルは `tools/model_manager_v2.py install <パッケージ> --models-root models/audiocpp` でも入るが、遅いことがある。`runtimes/servers.py` はパッケージの情報から URL を組み立てて curl で取る
- サーバーの設定の `models` に、モデルごとに `id`・`family`・`path`・`task`・`mode` を書く。MioTTS 1.7B は `session_options` の `miotts.codec_model_path` にコーデック（`miocodec_q8_0`）の場所が要る
- 声のクローンは、リクエストに `voice_ref`（WAV のパス）と、要るモデルでは `reference_text` を付ける
- Nemotron Streaming の言語は `ja` ではなく `ja-JP`
- 前に使っていた `cfc30b04`（2026-11-16）を `models/src/audio.cpp/` に置き、環境変数 `AUDIOCPP_VERSION=cfc30b04` を付けると、同じ条件で比べられる
- Kitten TTS 2 Mini は 0.9.9 で動くが、日本語は読み（音素）を外で作って渡す必要があるので、測っていない

### speech.cpp

公式のインストーラーはユーザーの `PATH` を書き換えるので使わず、リリースの zip を取ります。

```bash
mkdir -p models/src/speechcpp-bin && cd models/src/speechcpp-bin
B=https://github.com/nyosegawa/speech.cpp/releases/download/v0.11.0
curl -L -o speech.zip $B/speech-0.11.0-windows-x64-vulkan.zip
sha256sum speech.zip          # b64f498179fc46d08149317eaea9fe6f24e6fa0cd194557b374c97e76ccc9c67
unzip speech.zip              # → speech.exe・speech.dll
export SPEECH_MODEL_DIR="$PWD/../../speechcpp"   # モデルの置き場所（既定は %LOCALAPPDATA%\speech.cpp\models）
```

- 既定の `--device auto` は最初の GPU なので、内蔵 GPU がある PC ではそちらで動く。`speech devices` で一覧を見て `--device Vulkan1` のように指定する
- サーバーの `model` に名前を渡すと 404 になることがあるので、1 モデルだけ読み込んで `model` を省く
- Irodori は声の指定が必須。参照音声なしなら `voice` に `none` を渡す
- DeNA の対話版 3 種（Haas-ja・Parakeet TDT-CTC・Nemotron streaming）は v0.14.0 から。ほかの構成の値を変えないよう、v0.14.0 は `models/src/speechcpp-bin-0140/` に別に入れ、この 3 つだけに使っている（`runtimes/servers.py` の `SPEECHCPP_EXES`。`speech-0.14.0-windows-x64-vulkan.zip` の sha256 fab2f6b64809ac5087a157d6f886f33cf25f0180c6b4db9ea7af0109d86f09d0）
- KLab-ASR（`klab-asr-v1.0`。0.17.0 から）と Kanaria（`kanaria-v1.0`。0.18.0 から、公式のアプリと同じく前後に 0.32 秒の無音を足す）は v0.18.1 で動かし、`models/src/speechcpp-bin-0181/` に別に入れた（`speech-0.18.1-windows-x64-vulkan.zip` の sha256 aa4221da68a04693195ee534a5370d54c0a5564728d98b71d80e46a391bf3695）
- Haas-ja v1.5（`haas-ja-v1.5`。0.20.0 から）は v0.20.0 で動かし、`models/src/speechcpp-bin-0200/` に別に入れた（`speech-0.20.0-windows-x64-vulkan.zip` の sha256 cf375bfb105aa46ec982c041cd03826d7ff8aff98e31d2cc5cb103bafa3f30c2）
- chibi-asr-v2（`chibi-asr-v2`。0.21.0 から）は v0.21.0 で動かし、`models/src/speechcpp-bin-0210/` に別に入れた（`speech-0.21.0-windows-x64-vulkan.zip` の sha256 1859732d6be42b0856af00b8bf1d7b8609a25822f8f7bfb357dd0a5e830e1945）
- Irodori-TTS v5 の PDD（`irodori-tts-v5-pdd4`・`irodori-tts-v5-pdd2`）は v0.19.0 で動かし、`models/src/speechcpp-bin-0190/` に別に入れた（`speech-0.19.0-windows-x64-vulkan.zip` の sha256 b9f5b6f25525c8cf1573e786a306d90568cae4e5e4518726a5474e55705f358b）。軽いデコーダーはリクエストの `codec_decoder`（`w768-48k`・`w384-48k`）で選ぶ。モデルのダウンロードが途中で切れることがあるので、先に `speech pull` しておく。参照音声の代わりに声を文章で指定するときは、`voice` に `none`、`voice_caption` に説明を渡す
- Irodori-TTS v5（`irodori-tts-v5`。0.15.0 から）と v5 Small MF（`irodori-tts-v5-mf`。0.16.0 から）は v0.16.0 で動かし、`models/src/speechcpp-bin-0160/` に別に入れた（`speech-0.16.0-windows-x64-vulkan.zip` の sha256 b659f3cefd35909c14749cb8f7fff4c75550dd4bd510e0954d0b8393412e6e03）。TTS も catalog の `"exe"` で版を選ぶ。v5 MF は声の文章指定を受け付けない（`voice_caption` は `unsupported`）ので、参照音声を声 `ref` として足して使う

### irodori-cpu

[irodori-cpu](https://github.com/nyosegawa/irodori-cpu) は、Irodori-TTS v5 Small・v5 Small MF・PDD（2-step・4-step）を CPU だけで動かす実行系（C++・Apache-2.0）。公式の対応は Linux と macOS で、Windows には対応しない方針（[ROADMAP](https://github.com/nyosegawa/irodori-cpu/blob/main/ROADMAP.md)。WSL2 で Linux 版を使うよう勧めている）。このリポジトリでは、Windows 用の非公式の直し（[runtimes/patches/irodori-cpu-windows.patch](../runtimes/patches/irodori-cpu-windows.patch)）を当ててビルドした。

- 0.2.1（2026-12-20）をソースからビルドした。0.2.0 から PDD と軽いデコーダー（`--codec-decoder w768-48k`・`w384-48k`、PDD だけ）、0.2.1 から Aratako の Fast Decoder（`fast-24k`、4 モデルとも。先に `irodori-cpu pull fast-24k`）が使える
- 声のファイル（`voice`）は 0.1.8 と 0.2.1 で中身が違うので、版ごとに作り直す（`ttskit` はビルドのフォルダーの `voices/` に作る）
- コンパイラーは [llvm-mingw](https://github.com/mstorsjo/llvm-mingw)（20261215・ucrt-x86_64）、ほかに CMake と Ninja。できる `irodori-cpu.exe` は 1 つで動く（3.2 MB、DLL 不要）
- 確かめたのは Core Ultra 9 275HX（AVX2・AVX-VNNI）の `serve`・`say`・`voice` だけ。`update` は Windows では使えない

```bash
git clone https://github.com/nyosegawa/irodori-cpu models/src/irodori-cpu-win && cd models/src/irodori-cpu-win
git checkout v0.2.1 && git apply ../../../runtimes/patches/irodori-cpu-windows.patch
# PATH に llvm-mingw の bin と ninja を入れておく
cmake -S . -B build-win -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_RC_COMPILER=llvm-windres
ninja -C build-win irodori-cpu
# 参照音声から声のファイルを作り、OpenAI の音声合成 API として待ち受ける
./build-win/irodori-cpu.exe voice --model irodori-tts-v5-mf ref.wav ref.voice.gguf
./build-win/irodori-cpu.exe serve irodori-tts-v5-mf --port 8090 --threads 8 --precision int8 --add-voice ref=ref.voice.gguf
```

`ttskit` と TTS アプリの `irodori-cpu-win` を選ぶと、声のファイル作りとサーバーの起動は自動で行う（設定は `apps/tts_engines.example.toml`）。文を「。」で分けて作り、あいだに 0.3 秒の無音を入れる。

### chibi-runtime

Simulacra の chibi-asr・chibi-tts の公式の実行系（WebAssembly・CPU 1 スレッド）。ブラウザ用だが、Node.js 22 以降でも動く（確かめたのは 24.15）。`asrkit`・`ttskit` の `chibi-asr-wasm`・`chibi-tts-wasm` が使う。

```bash
npm install --prefix models/src/chibi-runtime --ignore-scripts chibi-runtime@0.1.0
```

- 重みは `models/chibi/` に、測った版に固定して取る（`runtimes/chibi.py`）。読み込むときに、パッケージが大きさと SHA-256 を照合する
- アプリと測定は、Node.js の子プロセス（`runtimes/chibi_worker.mjs`）と標準入出力でやり取りする

### mame-tts と kome-tts

chibi-tts をもとにした、さらに小さい TTS（どちらも非公式の派生・Apache-2.0）。JavaScript と WebAssembly だけで動き、重みもリポジトリに入っている。Node.js 20.12 以降があれば、clone するだけで使える（`runtimes/js_tts.py`）。

```bash
git clone https://github.com/shunmoridev/mame-tts models/src/mame-tts    # f44c29d2 で確かめた
git clone https://github.com/satoru-net/kome-tts models/src/kome-tts     # 244108d8 で確かめた
```

- kome-tts は、Windows の辞書で読むネイティブ版もあるが、ビルドに macOS が要るので使っていない。測ったのは `standalone/`（辞書内蔵版。読みは mame-tts と同じ部品）
- kome-tts の辞書内蔵版に付いている声は最小版（16 KB）。`kome-tts` の構成では、いちばん大きい声（`ios/App/Data/voice.lzma`・59 KB）に替えている

### TinyASR

GPL-3.0 の小型の ASR。C の API を持つ共有ライブラリを自分でビルドし、`asrkit` の `tinyasr-ja`・`tinyasr-ja-stream` から呼ぶ（`runtimes/tinyasr.py`）。このリポジトリには、公式のコードもモデルも入れていない。Rust が要る。

```bash
git clone https://github.com/dkaraush/tinyasr models/src/tinyasr
git -C models/src/tinyasr checkout 39021c5372df3d311c9968583c60331e03ab097b
cd models/src/tinyasr && cargo rustc --release --features c-api --crate-type cdylib
```

- 日本語のモデル（`models/ja.tzf.gz`）は clone に入っている。初めて使うときに展開する
- ビームサーチの幅は公式の既定の 4。ストリーミングの途中の文字は、幅によらず貪欲に選ばれる

## このリポジトリから使う

モデルの名前と立ち上げ方は `runtimes/catalog.py` にあります。構成の名前は `<実行系>-<名前>`（例 `speechcpp-haas-ja`・`audiocpp-supertonic-3`）で、ASR は `asrkit`、TTS は `ttskit` からそのまま使えます。サーバーは空いているポートで自動で立ち上げ、終わると止めます。

```bash
# ASR（timing100 の 100 発話。speech.cpp はシェーダーを作るので全発話でウォームアップ）
.venv/Scripts/python benchmarks/asr/scripts/eval_asr.py --manifest data/eval/timing100/manifest.json \
    --backend speechcpp-haas-ja --device cuda --warmup 100 --out data/results/timing_gpu/speechcpp-haas-ja.json
# TTS（100 文）と読みの採点
.venv-tts/Scripts/python benchmarks/tts/scripts/bench_tts.py --engine audiocpp-supertonic-3
.venv/Scripts/python benchmarks/tts/scripts/score_tts.py audiocpp-supertonic-3
# ストリーミング（実時間で送る）
.venv/Scripts/python benchmarks/asr/scripts/stream_asr.py --backend audiocpp-nemotron-streaming
.venv-tts/Scripts/python benchmarks/tts/scripts/stream_tts.py --engine speechcpp-qwen3-tts-0.6b-customvoice
# 専用の環境で動くモデルの速さは、その環境の python で測る（.venv から動かすと、子プロセスとの受け渡しの分が入る）
.venv-haas/Scripts/python benchmarks/asr/scripts/eval_asr.py --manifest data/eval/timing100/manifest.json \
    --backend haas-ja-v1.5 --device cuda --warmup 3 --out data/results/timing_gpu/haas-ja-v1.5.json
# 動くかだけ確かめる（2 発話・2 文）
.venv/Scripts/python benchmarks/asr/scripts/smoke_runtimes.py crispasr-haas-ja
.venv-tts/Scripts/python benchmarks/tts/scripts/smoke_runtimes.py crispasr-supertonic-3
```

- 声をクローンする TTS の参照音声は [data/voices](../data/voices/README.md) にある。アプリと例は `default`、測定は `bench`。Qwen3-TTS の Base などには 24 kHz の `_24k.wav` を使う
- 結果には読み込み時間（`load_s`）・GPU のメモリの増え方の最大（`gpu_mem_mb`）・RAM の最大（`ram_mb`、子プロセスを含む）も入る（`runtimes/memwatch.py`）

### ストリーミングの呼び方

`runtimes/streaming.py` が 3 つの実行系をストリーミングで呼びます（測り方は [実行系の比較](../benchmarks/2026-11-runtimes.md#ストリーミング)）。

| 実行系 | TTS | ASR |
|---|---|---|
| audio.cpp | モデルを `"mode": "streaming"` で登録し、`"stream": true, "stream_format": "audio", "response_format": "pcm"` で int16 の PCM がチャンクで届く。MioTTS・MOSS-TTS-Local・OuteTTS は非対応、VoxCPM2 は `retry_badcase: false` が要る | `POST /v1/audio/transcriptions/live` にチャンク転送で PCM を送り、SSE で文字が返る。最後に長さ 0 のチャンクを送る |
| speech.cpp | `"response_format": "pcm"` でチャンクで届く（`X-Sample-Rate` ヘッダー付き。`"stream"` を付けると 400） | WebSocket `/v1/realtime`（OpenAI Realtime の形）。音声は 24 kHz の PCM を base64 で送る |
| CrispASR | `"stream": true`。逐次に音を出すのは Qwen3-TTS だけで、ほかは 1 文ずつ作ってから送る | `--ws-port` を付けると開く vLLM Realtime（`/v1/realtime`、16 kHz）。途中経過を出すのは Nemotron だけ |

## 比べるための元の実装（PyTorch）

移植で値が変わっていないかを見るため、同じモデルを公式の実装でも測ります。依存がぶつかるので、モデルごとに環境を分けます（PyTorch は RTX 50 系が動く CUDA 12.8 版）。

```bash
T="torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128"
# Qwen3-TTS（qwen-tts は transformers 4.57.3 に固定）
uv venv .venv-qwen-tts --python 3.11 && uv pip install --python .venv-qwen-tts/Scripts/python.exe $T
uv pip install --python .venv-qwen-tts/Scripts/python.exe qwen-tts==0.1.1
# OmniVoice（transformers 5.3 以降）
uv venv .venv-omnivoice --python 3.11 && uv pip install --python .venv-omnivoice/Scripts/python.exe $T
uv pip install --python .venv-omnivoice/Scripts/python.exe omnivoice==0.2.1
# CosyVoice3（requirements.txt は古い PyTorch に固定なので、推論に要るものだけ入れる）
git clone --recursive https://github.com/FunAudioLLM/CosyVoice models/src/CosyVoice
uv venv .venv-cosyvoice --python 3.11 && uv pip install --python .venv-cosyvoice/Scripts/python.exe $T
uv pip install --python .venv-cosyvoice/Scripts/python.exe conformer==0.3.2 diffusers==0.29.0 hydra-core==1.3.2 \
    HyperPyYAML==1.2.3 inflect==7.3.1 librosa lightning omegaconf==2.3.0 onnxruntime openai-whisper \
    x-transformers==2.11.24 wetext==0.0.4 transformers==4.51.3 numpy==1.26.4 pyarrow==18.1.0 pyworld wget \
    soundfile matplotlib huggingface_hub rich gdown
# Style-Bert-VITS2（pip 版。pyopenjtalk-dict が numpy 1 向け、BERT の型がずれるので transformers<4.50）
uv venv .venv-sbv2 --python 3.11
uv pip install --python .venv-sbv2/Scripts/python.exe torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv-sbv2/Scripts/python.exe style-bert-vits2 soundfile "numpy<2" "transformers<4.50" "setuptools<81"
# GPT-SoVITS（公式リポジトリ）
git clone --depth 1 https://github.com/RVC-Boss/GPT-SoVITS models/src/GPT-SoVITS
uv venv .venv-gptsovits --python 3.12
uv pip install --python .venv-gptsovits/Scripts/python.exe torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128
# Moonshine Streaming ja の公式の実行系（moonshine-voice。量子化 ONNX・CPU。モデルは models/moonshine に取る）
uv venv .venv-moonshine --python 3.11 && uv pip install --python .venv-moonshine/Scripts/python.exe moonshine-voice soundfile
# Phonon 40M ja（公式の実行系 ptts。CPU。Hugging Face で利用条件に同意し、hf auth login しておく）
uv venv .venv-phonon --python 3.11 && uv pip install --python .venv-phonon/Scripts/python.exe ptts numpy soundfile psutil huggingface_hub
# Koyori-TTS 2.0（公式の koyori-tts。CPU。Large と Lite でパッケージは同じ。重みは初回に取る）
uv venv .venv-koyori --python 3.12
uv pip install --python .venv-koyori/Scripts/python.exe soundfile psutil "koyori-tts @ https://huggingface.co/yossy79/Koyori-TTS-Large/resolve/9f80654b5a17678cd4b09d59ffe369ed1485f114/python/koyori_tts-2.0.1-py3-none-win_amd64.whl"
# Kitten TTS 2 と 2 Mini（kittenml。日本語の読みに pyopenjtalk-plus などが要る）
uv venv .venv-kitten --python 3.11 && uv pip install --python .venv-kitten/Scripts/python.exe $T
uv pip install --python .venv-kitten/Scripts/python.exe kittenml soundfile psutil pyopenjtalk-plus fugashi unidic-lite jaconv mojimoji
# Pokka 1.0・Pokka Mini（公式の pokka-tts。Rust。CPU と WebGPU。Python 3.12 以降）
uv venv .venv-pokka --python 3.12 && uv pip install --python .venv-pokka/Scripts/python.exe "pokka-tts[cjk]==1.0.6" soundfile psutil
# Hojo-TTS-Light-V2-ja（有志の日本語版。GPU は PyTorch、CPU は ONNX。torch 2.7.1 の CUDA 12.8 版で動いた）
git clone -b dev/japanese-adaptation https://github.com/ayutaz/Hojo-TTS-Light-V2 models/src/hojo-tts-ja   # d0ebd0ab で確かめた
uv venv .venv-hojo --python 3.12
uv pip install --python .venv-hojo/Scripts/python.exe torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv-hojo/Scripts/python.exe "models/src/hojo-tts-ja[jp,eval]"
# KotoLite（公式のコードは clone して読み込む。pyopenjtalk は、元の Style-Bert-VITS2 と同じ pyopenjtalk-dict。pyopenjtalk-plus では「！」で止まる）
git clone https://github.com/Untitled-Story/KotoLite models/src/KotoLite   # bc5c9fca で確かめた
uv venv .venv-kotolite --python 3.11
uv pip install --python .venv-kotolite/Scripts/python.exe "numpy<2" onnxruntime pyopenjtalk-dict==0.3.4.dev2 "setuptools<81" num2words soundfile psutil huggingface_hub
# Pocket TTS ja（pocket-tts 3.3 以降。CPU で動くので PyTorch は PyPI の CPU 版のまま）
uv venv .venv-pocket --python 3.11 && uv pip install --python .venv-pocket/Scripts/python.exe "pocket-tts>=3.3" soundfile psutil
# Ming-3.0-tts 0.5B（requirements.txt の torch 2.6 は RTX 50 系で動かないので 2.8 の CUDA 12.8 版にする。pynini は入れない）
git clone https://github.com/inclusionAI/Ming-3.0-tts models/src/Ming-3.0-tts
uv venv .venv-ming --python 3.11
uv pip install --python .venv-ming/Scripts/python.exe torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv-ming/Scripts/python.exe transformers==4.46.3 tokenizers accelerate==1.3.0 "huggingface_hub<1" numpy soundfile     tqdm loguru x_transformers==2.9.2 diffusers==0.33.0 onnxruntime inflect einops packaging
```

- 構成の名前は `qwen3-tts-0.6b-base` などで、`apps/tts_engines.toml` の節の `python` にその環境を書く（`apps/tts_engines.example.toml`）。モデルは `models/hf` に取ってくる
- CosyVoice3 は日本語をカタカナで渡す（設定の `kana = true`）。漢字のまま渡すと読みが崩れる（CrispASR 版で読みの CER 0.44、カタカナで 0.013）
- GPT-SoVITS は、[公式の Windows 用 wheel](https://huggingface.co/lj1995/GPT-SoVITS-windows-package)（`wheels/cu128/` の jieba_fast・pyopenjtalk・langsegment）を入れてから `requirements.txt`（先頭の `--no-binary=opencc` を除く）を入れる。重みは `XXXXRT/GPT-SoVITS-Pretrained` から v2ProPlus に要るもの（chinese-hubert-base・chinese-roberta-wwm-ext-large・fast_langdetect・s1v3.ckpt・sv・v2Pro/s2Gv2ProPlus.pth）を `GPT_SoVITS/pretrained_models` へ置き、Open JTalk の辞書を pyopenjtalk のフォルダーへ展開する
- Style-Bert-VITS2 の声は公式の例の JVNV コーパス（CC BY-SA 4.0）のモデル `jvnv-F1-jp`
- ReazonSpeech NeMo v2 と Parakeet TDT-CTC 0.6B ja は、Haas-ja と同じ `.venv-haas`（NeMo）で動く
- anime-whisper は transformers・faster-whisper（有志の CTranslate2 変換）・CrispASR（有志の whisper.cpp 変換）の 3 通りで動かす
- LLM-jp-4.1 8B thinking は、モデルカードでは llm-jp の llama.cpp fork（`llmjp-harmony-handler` ブランチ）が要るとしている。比べるために fork も `models/src/llamacpp-llmjp/build_cuda.bat` でビルドした（CUDA 12.8・`llama-server` だけ。浅い clone では Web 画面の部品を取りに行って失敗するので `-DLLAMA_USE_PREBUILT_UI=OFF`）。手元の本家（build 12567）でも、考える部分と返事が正しく分かれて同じ速さだった
- Windows の torchaudio 2.9 以降の `load` は torchcodec（FFmpeg の DLL）を使うので、soundfile で読むように差し替えている

## 既知の問題

- **CrispASR の ReazonSpeech NeMo v2・Parakeet TDT-CTC** は、発話の前後に小さく入った別の人の声まで書き起こすことがあり、ほかの実行系より読みの CER が悪い。0.8.60 で半分ほどまで減った。Haas-ja にも同じ問題があったが、0.8.60 では元の実装と同じ精度
- **CrispASR の `parakeet-ctc-1.1b-ja` の GGUF** は、元のリポジトリのギャル語版（`parakeet-ja-gal.nemo`）から変換されたとみられる
- **CrispASR の CLI** に NeMo 系で 20 秒ほどより長い音声を渡すと、自動で VAD を入れ、そのモデルを `~/.cache/crispasr/` に取ってくる（サーバーでは起きない）
- **CrispASR の Realtime の Qwen3-ASR** は、途中まで文字を送ったあと確定の文字（`completed`）を返さず、接続を開いたまま止まることがある（timing100 の 34 発話中 16 発話。同じ発話で再現する）。サーバーの処理（`examples/server/realtime_server.cpp`）が例外を `catch (...) {}` で記録せずに捨てるので、そこで止まっているとみられる（中身は確かめていない）
- **CrispASR の Realtime の WebSocket** は、0.8.54 では HTTP と同じ番号で `0.0.0.0` に開く。HTTP は `127.0.0.1` に開くので、`127.0.0.1` へつなぐと 404 になる。`127.0.0.2` へつなぐと WebSocket に届く
- **CrispASR の Fun-ASR-MLT-Nano** は、GPU では文字化けした文が混ざり、途中で落ちることがあった（0.8.54・0.8.60）。0.8.61 では落ちなくなったが、100 発話中 5 発話で、文の途中が「。。」に化けた。CPU では正しく動く。Fun-ASR-Nano は 0.8.60 の GPU で timing100 の 100 発話を落ちずに認識した
- **speech.cpp の Vulkan** は、初回に GPU のシェーダーを作るので遅い（Haas-ja で 1 回目 13 秒、2 回目から 98 ms）。新しい長さの音声でも作り直すので、測る前に測る発話をすべて 1 回通しておく
