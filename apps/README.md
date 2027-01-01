# デモアプリ

| アプリ | 内容 |
|---|---|
| [asr_demo.py](asr_demo.py)・[asr_web.py](asr_web.py) | マイクの声をその場で認識する。VAD で区切って確定・疑似ストリーミング・真のストリーミング（Nemotron） |
| [tts_demo.py](tts_demo.py)・[tts_web.py](tts_web.py) | 文を読み上げ、最初の音が出るまでの時間と速さを見る。文ごとに合成して、できた文から再生できる（VOICEVOX Core 0.17.1 は文の途中から再生するストリーミング） |

- `*_demo.py` はデスクトップのアプリ（PySide6。[MaAI-SDS](https://github.com/MaAI-Kyoto/MaAI-SDS) と同じ `pyside6-essentials==6.12.0`）。マイクと再生はこの PC の sounddevice
- `*_web.py` はブラウザで使う版（FastAPI + uvicorn）。マイクと再生はブラウザで、認識・合成はこの PC で行う。起動するとブラウザが開く（ASR は http://127.0.0.1:8765 、TTS は http://127.0.0.1:8766 ）
- 中身は共通（[asr_core.py](asr_core.py)・[tts_core.py](tts_core.py)）なので、どちらでも同じモデル・同じ設定で動く
- ベンチマークで測った構成は全部選べる（ASR 103・TTS 110）。ggml 系の実行系（CrispASR・audio.cpp・speech.cpp）の構成は名前に実行系が付き（例「Haas-ja v1.0（speech.cpp）」。speech.cpp の cuda は Vulkan で GPU を使う）、実行系を [docs/runtimes.md](../docs/runtimes.md) の手順で入れておけば、「起動」でサーバーを立ち上げ「停止」で止める。audio.cpp と CrispASR の Nemotron・Voxtral は真のストリーミング、ほかはアプリの疑似ストリーミングで動く。声を真似る TTS は参照音声に [data/voices](../data/voices/README.md) の `default` を使う
- ブラウザのマイクは安全な接続でしか使えない。この PC で開く（127.0.0.1 / localhost）なら使えるが、`--host 0.0.0.0` でほかの PC から開くときは HTTPS が要る（TTS の再生はそのまま使える）
- Web 版を同時に使えるのは 1 つのページだけ（あとから開いたページが引き継ぐ）
- 使い方：モデル（エンジン）とデバイスを選んで「起動」し、状態が「稼働」になったら使う。「停止」で閉じる。AivisSpeech / VOICEVOX は、動いていなければ「起動」で立ち上げる
- ASR の区切り方と疑似ストリーミングは MaAI-SDS と同じしくみと既定値（Silero VAD で開始 0.7 が 0.1 秒・終了 0.3 が 0.1 秒、プリロール 0.2 秒、途中経過は音声 0.25 秒ごと）。画面の「共通設定」で変えられる。項目名も MaAI-SDS に合わせている

## ASR デモ

```
uv venv --python 3.11 .venv
uv pip install --python .venv sherpa-onnx sounddevice soundfile numpy "pyside6-essentials==6.12.0" fastapi "uvicorn[standard]"
uv pip install --python .venv torch torchaudio --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv --no-deps "silero-vad==6.2.1"   # 発話区間検出（MaAI-SDS と同じ版。torch を入れ替えないよう --no-deps）
# transformers / funasr のモデルも使うなら
uv pip install --python .venv "transformers>=5.16" funasr
.venv/Scripts/python apps/asr_demo.py   # デスクトップ版
.venv/Scripts/python apps/asr_web.py    # Web 版（--host / --port / --no-browser）
```

sherpa-onnx のモデル（Nemotron を含む）は、選んで「読み込み」を押すと models/ に自動でダウンロードする。

追加の準備が要るエンジン（場所は `apps/asr_engines.example.toml` を `apps/asr_engines.toml` にコピーして書く）:

| エンジン | 追加で入れるもの |
|---|---|
| faster-whisper | `uv pip install --python .venv faster-whisper` |
| Nemotron（NeMo・PyTorch） | NeMo 用の別の環境（`nemo-toolkit[asr]==3.0.0`）。アプリがその環境でサーバーを起動して TCP でつなぐ |
| Qwen3-ASR（PyTorch） | `qwen-asr` は transformers 4.57 を要求して Granite（5.16 以上）とぶつかるので、別の環境 `.venv-qwen-asr` に入れて、その環境でアプリや測定を動かす |
| Voxtral Mini 4B Realtime | `"mistral-common[audio]>=1.9"`。GPU のメモリを約 9 GB 使う |
| Granite 4.0 1B Speech・moonshine-base-ja | なし（transformers で動く） |
| Haas-ja v1.0・v1.5（真のストリーミングも）・Parakeet CTC 1.1B 日本語 | 別の環境 `.venv-haas`（下の「Haas」）。NeMo 2.7 を使う。`.venv` の asr_demo から選ぶと、`.venv-haas` の子プロセスで自動的に動く（`asrkit/worker.py`） |
| DeNA の対話版（Parakeet TDT-CTC・Haas-ja） | Haas-ja と同じ `.venv-haas` の子プロセスで動く。speech.cpp 版は v0.14.0 が要る（[docs/runtimes.md](../docs/runtimes.md)） |
| Haas-ja v1.0・v1.5 の非公式の圧縮版（三値・4bit） | なし（配布元の PyTorch のコードを、版を固定して使う） |
| Haas-ja v1.5 の公式の ONNX 版（int8・CPU。真のストリーミングも） | `models/src/Haas-ASR` に clone しておく（下の「Haas」の 1 行目だけでよい。専用の環境は要らない）。重みは初回に取る |
| TinyASR ja（CPU。真のストリーミングも） | 公式のコードを自分でビルドする（[docs/runtimes.md](../docs/runtimes.md#tinyasr)）。GPL-3.0 |
| DeNA の対話版（Nemotron） | Nemotron と同じ NeMo の環境で動く |
| chibi-asr（PyTorch・chibi-runtime） | `uv pip install --python .venv --no-deps "git+https://github.com/simulacra-inc/chibi-asr@9c6bbd68d7e10907b487d06d77848f8859dcd9af"`。chibi-runtime 版は Node.js が要る（[docs/runtimes.md](../docs/runtimes.md#chibi-runtime)） |
| chibi-asr-v2（PyTorch。真のストリーミングも） | `uv pip install --python .venv --no-deps "git+https://github.com/simulacra-inc/chibi-asr-v2@9f45888ac889d950ee881558ddd7d61a1fbb905a"`。speech.cpp 版は v0.21.0 が要る（[docs/runtimes.md](../docs/runtimes.md#speechcpp)） |
| hKomi Transcribe Nano ja（PyTorch） | Cohere Transcribe 2 と同じ `.venv-cohere2` の子プロセスで動く |
| Moonshine Streaming ja（transformers） | なし（`.venv` の transformers 5.23 で動く） |
| Kanaria v1.0（公式の onnxruntime） | `uv pip install --python .venv kaldi-native-fbank`。GPU で動かすには別の環境 `.venv-ort-gpu` に `"onnxruntime-gpu[cuda,cudnn]" kaldi-native-fbank numpy soundfile huggingface_hub`。重みは初回に取得。sherpa-onnx 版は追加なし |
| Nemotron 3.5 streaming ja v0.1・Parakeet（sherpa-onnx） | `uv pip install --python .venv onnx` のあと `python benchmarks/asr/scripts/make_parakeet_nemotron_ja_sherpa.py` で、配布の ONNX を sherpa-onnx で読める形に写す（`models/parakeet-nemotron-ja-sherpa`） |
| KLab-ASR v1.0（NeMo・非商用） | Haas-ja と同じ `.venv-haas` の子プロセスで動く。speech.cpp 版（`speechcpp-klab-asr`）は v0.18.1 の実行ファイルが要る |
| parakeet-ja-fazon（NeMo） | Haas-ja と同じ `.venv-haas` の子プロセスで動く |
| Moonshine Streaming ja（moonshine-voice・真のストリーミング） | 別の環境 `.venv-moonshine` に `moonshine-voice soundfile`。`.venv` の asr_demo から選ぶと、その子プロセスで動く。モデルは初回に `models/moonshine` に取る（`MOONSHINE_VOICE_CACHE`） |
| Cohere Transcribe 2・Nano（PyTorch） | transformers の開発版が要るので、別の環境 `.venv-cohere2` に入れる（下）。`.venv` の asr_demo から選ぶと、その子プロセスで動く。CrispASR 版は v0.8.60 以降が要る（[docs/runtimes.md](../docs/runtimes.md)） |

Cohere Transcribe 2（transformers の開発版。2026-12 の時点で、対応はまだリリースに入っていない）:

```
uv venv --python 3.11 .venv-cohere2
uv pip install --python .venv-cohere2 torch==2.11.* torchaudio==2.11.* --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv-cohere2 "transformers[torch,audio] @ git+https://github.com/huggingface/transformers" soundfile numpy accelerate
```

Haas（公式は Linux 専用だが、Windows 版の Triton を入れると動く。1 回目の認識はカーネルを作るので 10 秒ほどかかる）:

```
git clone https://github.com/third-intelligence/Haas-ASR models/src/Haas-ASR
uv venv --python 3.11 .venv-haas
uv pip install --python .venv-haas torch==2.11.* torchaudio==2.11.* --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv-haas "triton-windows<3.8" fugashi unidic-lite
# NeMo 2.7.3 の古い固定を、Haas-ASR の pyproject.toml と同じく上書きする（torch も上書きしないと CPU 版に入れ替わる）
printf 'fsspec[http]>=2026.6.0
hydra-core>=1.3.8
packaging>=26.3
transformers>=5.10.0
torch==2.11.0
torchaudio==2.11.0
' > haas-overrides.txt
uv pip install --python .venv-haas --override haas-overrides.txt -e models/src/Haas-ASR
```

Parakeet CTC 1.1B 日本語（有志による日本語版）も同じ環境で動く。一般向けの `parakeet-ja.nemo` を使う（同じリポジトリの `parakeet-ja-gal.nemo` はギャルゲーの音声で追加学習した版で、ふつうの音声では CER が大きく悪い）。

## TTS デモ

エンジンごとに必要なものが違い、ライブラリの版もぶつかりやすいので、ASR とは別の環境（`.venv-tts`）を作る。

```
uv venv --python 3.11 .venv-tts
uv pip install --python .venv-tts torch==2.11.* torchaudio==2.11.* --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv-tts sounddevice soundfile numpy "pyside6-essentials==6.12.0" fastapi "uvicorn[standard]"
.venv-tts/Scripts/python apps/tts_demo.py   # デスクトップ版
.venv-tts/Scripts/python apps/tts_web.py    # Web 版
```

エンジンの場所は `apps/tts_engines.example.toml` を `apps/tts_engines.toml` にコピーして書き換える。

| エンジン | 追加で入れるもの | 用意するもの |
|---|---|---|
| AivisSpeech / VOICEVOX | なし | アプリを入れておく（アプリの「エンジンを起動」で既定の場所から起動できる） |
| VOICEVOX Core | `uv pip install https://github.com/VOICEVOX/voicevox_core/releases/download/0.17.0/voicevox_core-0.17.0-cp310-abi3-win_amd64.whl` | voicevox_core のダウンローダーで取った一式（`runtime_dir`）。声の規約はキャラクターごと |
| VOICEVOX Core 0.17.1（ストリーミング） | 別の環境 `.venv-vvcore` に voicevox_core 0.17.1 の wheel と `numpy soundfile`（0.17.0 と同じ環境には入らない） | 新形式（v2）の VVM の一式（0.17.1 のダウンローダーで取る）。GPU は cuDNN 9 の場所を `dll_dirs` に書く。文の途中でも約 0.3 秒ずつ届いた音から再生する |
| Irodori-TTS v4.1 | 下の「Irodori-TTS」 | なし（初回に Hugging Face から取得） |
| Supertonic 3 | `supertonic` | なし（初回に取得） |
| mio-tts-cpp | なし | [mio-tts-cpp](https://github.com/mmnga/mio-tts-cpp) をビルドした `mio-tts-server` とモデル |
| Qwen3-TTS（audio.cpp） | なし | audio.cpp の `audiocpp_server` と Qwen3-TTS CustomVoice の GGUF |
| Qwen3-TTS（PyTorch） | `qwen-tts`（transformers の版がぶつかるので、さらに別の環境に入れる） | なし |
| Tsukasa Speech | 下の「Tsukasa」 | [Respair/Tsukasa_Speech](https://huggingface.co/Respair/Tsukasa_Speech) のフォルダーと、使ってよい参照音声 |
| Kokoro | `kokoro "misaki[ja]"` のあと `python -m unidic download`（辞書 約 500 MB） | なし |
| ZONOS3-Mini | なし | 下の「ZONOS3-Mini」。C++ のサーバーをビルドする |
| Kitten TTS 2 | 別の環境 `.venv-kitten` に `kittenml` | なし（初回に約 8 GB 取得）。商用で使うには Stellon Labs への登録が要る |
| Kitten TTS 2 Mini | 同じ `.venv-kitten` に `pyopenjtalk-plus fugashi unidic-lite jaconv mojimoji` | なし（初回に取得。CPU 版 83 MB・GPU 版 327 MB）。Apache-2.0 で、登録は要らない |
| Pokka 1.0・Pokka Mini | 別の環境 `.venv-pokka`（Python 3.12）に `"pokka-tts[cjk]"` | なし（初回に取得。497 MB・162 MB）。CPU と GPU（WebGPU）で動く。声は付属か、参照音声 |
| Hojo-TTS-Light-V2-ja | 別の環境 `.venv-hojo`（[docs/runtimes.md](../docs/runtimes.md) の「比べるための元の実装」と同じ所に入れ方がある） | なし（初回に取得）。参照音声で声をクローン |
| mame-tts・kome-tts | Node.js 20.12 以降と、clone したリポジトリ（[docs/runtimes.md](../docs/runtimes.md#mame-tts-と-kome-tts)） | なし（重みはリポジトリに入っている）。CPU で動く。mame-tts は文の途中から再生するストリーミング |
| KotoLite | 別の環境 `.venv-kotolite`（[docs/runtimes.md](../docs/runtimes.md) の「比べるための元の実装」と同じ所に入れ方がある） | なし（初回に取得、77 MB）。CPU で動く。声は JVNV の F1（CC BY-SA 4.0）。コードは AGPL-3.0 |
| LFM2.5-Audio-1.5B-JP | 別の環境 `.venv-lfm`（Python 3.12）に `liquid-audio` | なし（初回に取得）。声は選べない |
| MOSS-TTS-Nano | 別の環境 `.venv-nano`（Python 3.12）に clone した MOSS-TTS-Nano | CPU で動く。日本語の声は配布物の 1 つ（Yui） |
| Sarashina2.2-TTS（非商用） | 別の環境 `.venv-sarashina`（Python 3.11）に torch 2.9.0+cu128・torchaudio 2.9.0 を入れてから、公式のコードを `uv pip install -e models/src/sarashina2.2-tts`（e0ac9c9 で確かめた） | なし（初回に取得、3.8 GB）。使うとライセンスに同意したことになる。声は参照音声で決める。透かしは外さない。言語モデルだけを llama.cpp で動かす版（`sarashina2.2-tts-gguf`）は 4 倍以上速く、[llama.cpp の配布](https://github.com/ggml-org/llama.cpp/releases/tag/b13375)の `llama-b13375-bin-win-cuda-13.5-x64.zip` と `cudart-…` を `models/src/llamacpp-b13375/` に展開しておく |
| Phonon 40M ja | 別の環境 `.venv-phonon` に `ptts numpy soundfile` | なし（初回に取得、75 MB）。CPU で動く。非商用で、Hugging Face で利用条件に同意してログインしておく。文の途中から再生するストリーミング |
| Koyori-TTS 2.0（Large・Lite） | 別の環境 `.venv-koyori`（[docs/runtimes.md](../docs/runtimes.md) の「比べるための元の実装」と同じ所に入れ方がある） | なし（初回に取得）。CPU で動く。声は付属の 1 つ。生成した声を素材として配ることはできない |
| chibi-tts（PyTorch・chibi-runtime） | `uv pip install --python .venv-tts --no-deps "git+https://github.com/simulacra-inc/chibi-tts@ea733af9bec50e175dfd12def2d010ed5541e599" "git+https://github.com/simulacra-inc/chibi-yomi@d288b12e09e1121acf4976894041ff1a7b8344a5"` と `safetensors` | なし（初回に取得、60 MB）。CPU で動く。声は付属の yamato と mio。chibi-runtime 版は Node.js が要る（[docs/runtimes.md](../docs/runtimes.md#chibi-runtime)） |
| Pocket TTS ja（6 層・24 層） | 別の環境 `.venv-pocket` に `pocket-tts`（3.3 以降）と `soundfile` | なし（初回に取得）。CPU で動く。声は付属の 10 種類。CC BY 版（商用可・表示が要る）を使う。文の途中から再生するストリーミング |
| Ming-3.0-tts 0.5B | 別の環境 `.venv-ming`（Python 3.11）に、[公式リポジトリ](https://github.com/inclusionAI/Ming-3.0-tts) の requirements.txt（torch は CUDA 12.8 版の 2.11 にする） | 公式リポジトリを `models/src/Ming-3.0-tts` に clone。重みは初回に取得（3 GB）。参照音声で声をクローン |
| Irodori-TTS v5 MF・PDD（irodori-cpu） | なし | [irodori-cpu](../docs/runtimes.md#irodori-cpu) を自分でビルドする。CPU だけで動く。参照音声で声をクローン |
| OmniVoice・CosyVoice3・Style-Bert-VITS2・GPT-SoVITS・Qwen3-TTS Base（PyTorch） | モデルごとの別の環境（[docs/runtimes.md](../docs/runtimes.md) の「比べるための元の実装」と同じ所に入れ方がある） | OmniVoice は非商用。CosyVoice3 と GPT-SoVITS は公式リポジトリの clone が要る |
| Irodori-TTS v5 | 別の環境 `.venv-irodori5`（Python 3.12）に v5 のコード（下） | なし（初回に取得）。v5 のコードは v4.1 を読めないので、v4.1 とは別の環境にする |

Irodori-TTS v5（v5 のコードは `main`。2cb61fb で確かめた。torch の版の上限は追加の指定にだけあるので、2.11 で動かしている。量子化版は torchao 0.16 が要る）:

```
git clone https://github.com/Aratako/Irodori-TTS models/src/Irodori-TTS-v5
uv venv --python 3.12 .venv-irodori5
uv pip install --python .venv-irodori5 torch==2.11.* torchaudio==2.11.* --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv-irodori5 "transformers>=5.12.1,<6" huggingface-hub safetensors sentencepiece "peft>=0.18.0" numba llvmlite pyyaml soundfile tqdm numpy "dacvae @ git+https://github.com/facebookresearch/dacvae"
uv pip install --python .venv-irodori5 --no-deps -e models/src/Irodori-TTS-v5 "torchao>=0.16.0,<0.17.0"
```

DeNA の PDD 版（`irodori-v5-pdd4`・`irodori-v5-pdd2`）は、同じ環境で v5 のコードを 671c62b にして動かす。軽いデコーダーは設定の `decoder` で選ぶ（`w768-48k`・`w384-48k`）。

依存を入れるとき torch が PyPI の CPU 版に入れ替わることがある。そのときは torch を cu128 の版で入れ直す。透かし（SilentCipher）は入れていない。量子化版は `apps/tts_engines.toml` の `[irodori-v5]` の `checkpoint` を `Aratako/Irodori-TTS-v5-Small-Quantized/int8-weight-only` などにする。

Irodori-TTS（学習用の gradio・wandb などは入れず、推論に要るものだけ）:

```
uv pip install --python .venv-tts "transformers>=5.12,<6" accelerate huggingface-hub safetensors "sentencepiece>=0.1.99,<0.2" peft numba llvmlite pyyaml ^
  "dacvae @ git+https://github.com/facebookresearch/dacvae" ^
  "silentcipher @ git+https://github.com/SesameAILabs/silentcipher.git@d46d7d0893a583d8968ab3a6626e2289faec9152"
uv pip install --python .venv-tts --no-deps "irodori-tts @ git+https://github.com/Aratako/Irodori-TTS"
```

Tsukasa:

```
uv pip install --python .venv-tts munch pydub librosa nltk matplotlib unidic-lite xlstm fugashi cutlet einops einops-exts a_unet ^
  konoha setuptools openai "monotonic_align @ git+https://github.com/resemble-ai/monotonic_align.git"
```

別の環境に入れたエンジンは、`apps/tts_engines.toml` の節に `python = ".venv-kitten/Scripts/python.exe"` のようにその環境の Python を書くと、デモアプリ（`.venv-tts`）から子プロセスとして動かせる（`ttskit/worker.py`）。

```
uv venv --python 3.11 .venv-kitten && uv pip install --python .venv-kitten torch==2.11.* --index-url https://download.pytorch.org/whl/cu128 && uv pip install --python .venv-kitten kittenml soundfile
uv venv --python 3.12 .venv-lfm && uv pip install --python .venv-lfm torch==2.11.* torchaudio==2.11.* --index-url https://download.pytorch.org/whl/cu128 && uv pip install --python .venv-lfm liquid-audio soundfile
git clone https://github.com/OpenMOSS/MOSS-TTS-Nano models/src/MOSS-TTS-Nano
uv venv --python 3.12 .venv-nano && uv pip install --python .venv-nano torch==2.11.* torchaudio==2.11.* --index-url https://download.pytorch.org/whl/cu128 && uv pip install --python .venv-nano -e models/src/MOSS-TTS-Nano soundfile
```

torch を先に入れても、あとのパッケージが別の版の torch（GPU 非対応）に入れ替えることがある。入れ替わったら `--override` で torch の版を固定して入れ直す。
MOSS-TTS-Nano は Windows では torchaudio の音声の読み書き（torchcodec が FFmpeg の DLL を要る）が動かないので、`ttskit` の中で soundfile に置き換えている。

ZONOS3-Mini（C++/ggml のサーバー。Rust・CMake・Visual Studio 2022・CUDA 12.8 が要る）:

```
git clone https://github.com/Zyphra/ZONOS3-Mini models/src/ZONOS3-Mini
cd models/src/ZONOS3-Mini
git submodule update --init --depth 1 servers/ggml/ggml third_party/zyphra-textnorm
cd servers/ggml
cmake -B build-cuda -G "Visual Studio 17 2022" -A x64 -T cuda="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.8" -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build-cuda --config Release -j 8
hf download Zyphra/ZONOS3-Mini gguf/backbone-ptq.gguf gguf/zac-keep2.gguf gguf/spk-encoder.gguf --local-dir .
hf download Zyphra/ZONOS3-Mini --include "gguf/voices/*" --local-dir .
```

`CMAKE_CUDA_ARCHITECTURES` は GPU に合わせる（RTX 50 シリーズは 120）。`zonos3-cli` は Windows で日本語の引数が文字化けするので、アプリはサーバー（`zonos3-server`）を起動して UTF-8 の JSON で頼む。日本語の既定の声は配布されていないので、ほかの言語の既定の声で日本語を読ませる。

確認した組み合わせ（2026-11、Windows 11・RTX 5070 Ti Laptop）では、上のすべてを 1 つの `.venv-tts` に入れて、Qwen3-TTS（PyTorch）以外のエンジンが同時に動いた。
