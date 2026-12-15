"""実行系どうしの比較の表を、測定結果の JSON から作り、benchmarks/2026-11-runtimes.md の印の間に書き込む。

    python benchmarks/make_runtime_page.py

使う結果（data/results/ の下。無いところは「—」）
- ASR：timing_gpu・timing_cpu（timing100 の 100 発話）、fleurs-ja・reazonspeech-test・cv8-ja（3 つの評価データ）、
  mem_gpu（最長 10 発話でのメモリと読み込み時間）
- TTS：tts（20 文。CPU は <構成>-cpu）、mem_tts（3 文でのメモリと読み込み時間）
"""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
R = REPO / "data" / "results"
PAGE = REPO / "benchmarks" / "2026-11-runtimes.md"

RT = {"crispasr": "CrispASR", "speechcpp": "speech.cpp（Vulkan）", "audiocpp": "audio.cpp"}

# (モデル, [(構成, 実行系の表示, 注)])
ASR_GROUPS = [
    ("Haas-ja v1.0", [("haas-ja", "haas-asr（PyTorch・NeMo）", ""), ("speechcpp-haas-ja", "", ""),
                      ("audiocpp-haas-ja", "", ""), ("crispasr-haas-ja", "", "※1")]),
    ("Haas-ja v1.0 対話版（DeNA）", [("haas-ja-dialogue", "haas-asr（PyTorch・NeMo）", ""),
                                  ("speechcpp-haas-ja-dialogue", "speech.cpp v0.14.0（Vulkan）", "")]),
    ("ReazonSpeech NeMo v2", [("reazonspeech-nemo-v2", "NeMo", ""), ("speechcpp-reazonspeech-nemo-v2", "", ""),
                              ("crispasr-reazonspeech-nemo-v2", "", "※1")]),
    ("Parakeet TDT-CTC 0.6B ja", [("parakeet-tdt-ctc-0.6b-ja", "NeMo", ""),
                                  ("sherpa-parakeet-ctc", "sherpa-onnx（int8）", ""),
                                  ("speechcpp-parakeet-tdt-ctc-0.6b-ja", "", ""),
                                  ("crispasr-parakeet-tdt-ctc-0.6b-ja", "", "※1")]),
    ("Parakeet TDT-CTC 0.6B ja 対話版（DeNA）", [("parakeet-tdt-ctc-0.6b-ja-dialogue", "NeMo", ""),
                                             ("speechcpp-parakeet-tdt-ctc-0.6b-ja-dialogue", "speech.cpp v0.14.0（Vulkan）", "")]),
    ("Parakeet CTC 1.1B ja", [("parakeet-ctc-1.1b-ja", "NeMo", ""), ("crispasr-parakeet-ctc-1.1b-ja", "", "※2")]),
    ("Qwen3-ASR 0.6B", [("qwen3-asr-0.6b", "qwen-asr（PyTorch）", ""), ("sherpa-qwen3-asr", "sherpa-onnx（int8）", ""),
                        ("speechcpp-qwen3-asr-0.6b", "", ""), ("audiocpp-qwen3-asr-0.6b", "", ""),
                        ("crispasr-qwen3-asr-0.6b", "", "")]),
    ("Qwen3-ASR 1.7B", [("qwen3-asr-1.7b", "qwen-asr（PyTorch）", ""), ("speechcpp-qwen3-asr-1.7b", "", ""),
                        ("audiocpp-qwen3-asr-1.7b", "", ""), ("crispasr-qwen3-asr-1.7b", "", "")]),
    ("Qwen3-ASR 1.7B ja-anime", [("crispasr-qwen3-asr-1.7b-ja-anime", "", "")]),
    ("Fun-ASR-Nano-2512", [("fun-asr-nano", "funasr（PyTorch）", ""), ("sherpa-funasr-nano", "sherpa-onnx", ""),
                           ("audiocpp-fun-asr-nano", "", ""), ("crispasr-fun-asr-nano", "", "")]),
    ("Fun-ASR-MLT-Nano-2512", [("fun-asr-mlt-nano", "funasr（PyTorch）", ""), ("crispasr-fun-asr-mlt-nano", "", "GPU では 2 回目の要求で落ちる（2026-11-20）。3 データは CPU で測った")]),
    ("SenseVoiceSmall", [("sherpa-sensevoice", "sherpa-onnx", ""), ("audiocpp-sensevoice", "", ""),
                         ("crispasr-sensevoice", "", "")]),
    ("Cohere Transcribe", [("sherpa-cohere", "sherpa-onnx（int8）", ""), ("audiocpp-cohere-transcribe", "", ""),
                           ("crispasr-cohere-transcribe", "", "Q4_K")]),
    ("Cohere Transcribe 2", [("cohere-transcribe-2", "transformers（PyTorch）", ""),
                             ("crispasr-cohere-transcribe-2", "CrispASR v0.8.57", "")]),
    ("Cohere Transcribe 2 Nano", [("cohere-transcribe-2-nano", "transformers（PyTorch）", ""),
                                  ("crispasr-cohere-transcribe-2-nano", "CrispASR v0.8.57", "")]),
    ("Cohere ASR ja v0.1", [("crispasr-cohere-asr-ja-v0.1", "", "")]),
    ("Granite 4.0 1B Speech", [("granite-4.0-1b", "transformers", ""), ("crispasr-granite-4.0-1b", "", "Q4_K")]),
    ("Granite 4.1 2B Speech", [("crispasr-granite-4.1-2b", "", "Q4_K・※3"), ("crispasr-granite-4.1-plus", "", "Plus 版"),
                               ("crispasr-granite-4.1-nar", "", "NAR 版。日本語に非対応（ローマ字の断片を出す）")]),
    ("Voxtral Mini 4B Realtime", [("voxtral-realtime", "transformers", ""), ("audiocpp-voxtral-realtime", "", ""),
                                  ("crispasr-voxtral-realtime", "", "")]),
    ("Nemotron 3.5 ASR streaming 0.6B", [("nemotron-nemo", "NeMo", ""), ("nemotron-560ms", "sherpa-onnx（int8・560 ms）", ""),
                                         ("nemotron-80ms", "sherpa-onnx（int8・80 ms）", ""),
                                         ("audiocpp-nemotron-streaming", "", ""),
                                         ("crispasr-nemotron-streaming", "", "F16")]),
    ("Nemotron 3.5 ASR streaming 0.6B ja 対話版（DeNA）", [("nemotron-nemo-dialogue", "NeMo", ""),
                                                      ("speechcpp-nemotron-streaming-ja-dialogue", "speech.cpp v0.14.0（Vulkan）", "")]),
    ("Nemotron 3.5 ASR streaming ja v0.1（Parakeet）", [("parakeet-nemotron-ja", "sherpa-onnx（q8・320 ms・CPU）",
                                                    "配布の ONNX を sherpa-onnx 用に写した")]),
    ("Kanaria v1.0（Parakeet）", [("kanaria", "公式の onnxruntime（CPU は q8・GPU は fp32）", ""),
                                 ("sherpa-kanaria", "sherpa-onnx（CPU は q8・GPU は fp32）", "ONNX Runtime 1.28")]),
    ("parakeet-ja-fazon", [("parakeet-ja-fazon", "NeMo", "Parakeet TDT-CTC 0.6B ja を配信の雑談で追加学習")]),
    ("Whisper large-v3-turbo", [("whisper-large-v3-turbo", "transformers", ""),
                                ("faster-whisper", "faster-whisper（CTranslate2）", ""),
                                ("crispasr-whisper-large-v3-turbo", "", "whisper.cpp の ggml")]),
    ("LFM2.5-Audio-1.5B-JP", [("crispasr-lfm2.5-audio-jp", "", "Q5_K・※3"), ("audiocpp-lfm2.5-audio-jp", "", "Q8_0。CrispASR のような繰り返しは出ない")]),
    ("Moonshine tiny-ja", [("moonshine-tiny-ja", "transformers", ""), ("crispasr-moonshine-tiny-ja", "", "F16・言語は auto で渡す")]),
    ("Moonshine base-ja", [("moonshine-base-ja", "transformers", ""), ("crispasr-moonshine-base-ja", "", "F16・言語は auto で渡す")]),
    ("Moonshine Streaming small-ja", [("moonshine-streaming-small-ja", "transformers", ""),
                                      ("moonshine-voice-small-ja", "moonshine-voice（公式・量子化 ONNX・CPU）", "中の VAD で区切る")]),
    ("Moonshine Streaming tiny-ja", [("moonshine-streaming-tiny-ja", "transformers", ""),
                                     ("moonshine-voice-tiny-ja", "moonshine-voice（公式・量子化 ONNX・CPU）", "中の VAD で区切る")]),
    ("anime-whisper", [("anime-whisper", "transformers", ""), ("anime-whisper-faster", "faster-whisper（有志の CTranslate2 変換）", ""),
                       ("crispasr-anime-whisper", "", "有志の whisper.cpp 変換")]),
]

TTS_GROUPS = [
    ("VOICEVOX（四国めたん）", [("voicevox_core", "voicevox_core 0.17.0（v1 の VVM）", ""),
                           ("voicevox_core_v2", "voicevox_core 0.17.1（v2 の VVM）", "ストリーミング対応（0.17.1 から）")]),
    ("Supertonic 3", [("supertonic", "supertonic（ONNX・CPU 4 スレッド）", ""), ("audiocpp-supertonic-3", "", ""),
                      ("crispasr-supertonic-3", "", "")]),
    ("Irodori-TTS v4 Small", [("speechcpp-irodori-tts-v4-small", "", ""), ("audiocpp-irodori-tts-v4-small", "", "")]),
    ("Irodori-TTS v4.1 Small", [("irodori", "Irodori-TTS（PyTorch）", "キャプションで声を決める")]),
    ("Irodori-TTS v5 Small", [("irodori-v5", "Irodori-TTS v5（PyTorch・BF16）", "キャプションで声を決める"),
                              ("irodori-v5-int8-weight-only", "同・torchao INT8（重みだけ）", "Quantized 版"),
                              ("irodori-v5-int8-dynamic", "同・torchao INT8（重みと活性）", "Quantized 版"),
                              ("irodori-v5-int4-weight-only", "同・torchao INT4（重みだけ）", "Quantized 版"),
                              ("irodori-v5-float8-weight-only", "同・torchao FP8（重みだけ）", "Quantized 版"),
                              ("irodori-v5-float8-dynamic", "同・torchao FP8（重みと活性）", "Quantized 版"),
                              ("speechcpp-irodori-tts-v5", "speech.cpp v0.16.0（Vulkan）", "同じキャプション・40 ステップ")]),
    ("Irodori-TTS v5 Small MF（クローン）", [("irodori-v5-mf", "Irodori-TTS v5（PyTorch・BF16）", "4 ステップ"),
                                         ("irodori-v5-mf-fp32", "Irodori-TTS v5（PyTorch・FP32）", "公式の既定の精度"),
                                         ("speechcpp-irodori-tts-v5-mf", "speech.cpp v0.16.0（Vulkan）", "Q8_0")]),
    ("Irodori-TTS v4.1 Small MF", [("speechcpp-irodori-tts-v4-small-mf", "", ""),
                                   ("audiocpp-irodori-tts-v4-small-mf", "", "")]),
    ("Irodori-TTS v4.1 Anime", [("audiocpp-irodori-tts-v4-anime", "", "")]),
    ("Irodori-TTS Large", [("speechcpp-irodori-tts-large", "", "")]),
    ("Irodori-TTS 500M v3", [("audiocpp-irodori-tts-500m-v3", "", ""), ("crispasr-irodori-tts-500m-v3", "", "")]),
    ("Irodori-TTS 600M v3 VoiceDesign", [("audiocpp-irodori-tts-600m-v3-voicedesign", "", ""),
                                         ("crispasr-irodori-tts-600m-v3-voicedesign", "", "Q4_K")]),
    ("Qwen3-TTS 0.6B Base（クローン）", [("qwen3-tts-0.6b-base", "qwen-tts（PyTorch）", "flash-attn なし"),
                                     ("audiocpp-qwen3-tts-0.6b-base", "", ""), ("crispasr-qwen3-tts-0.6b-base", "", "")]),
    ("Qwen3-TTS 0.6B CustomVoice（Ono_Anna）", [("qwen3-tts-0.6b-customvoice", "qwen-tts（PyTorch）", "flash-attn なし"),
                                             ("speechcpp-qwen3-tts-0.6b-customvoice", "", ""),
                                             ("crispasr-qwen3-tts-0.6b-customvoice", "", "")]),
    ("Qwen3-TTS 1.7B Base（クローン）", [("qwen3-tts-1.7b-base", "qwen-tts（PyTorch）", "flash-attn なし"),
                                     ("audiocpp-qwen3-tts-1.7b-base", "", ""), ("crispasr-qwen3-tts-1.7b-base", "", "")]),
    ("Qwen3-TTS 1.7B CustomVoice（Ono_Anna）", [("qwen3-tts-1.7b-customvoice", "qwen-tts（PyTorch）", "flash-attn なし"),
                                             ("speechcpp-qwen3-tts-1.7b-customvoice", "", ""),
                                             ("audiocpp-qwen3-tts-1.7b-customvoice", "", ""),
                                             ("crispasr-qwen3-tts-1.7b-customvoice", "", "")]),
    ("OmniVoice", [("omnivoice", "omnivoice（PyTorch）", ""), ("audiocpp-omnivoice", "", ""),
                   ("crispasr-omnivoice", "", "")]),
    ("CosyVoice3 0.5B（クローン・カタカナで入力）", [("cosyvoice3", "CosyVoice（公式・PyTorch）", ""),
                                             ("crispasr-cosyvoice3", "", "LLM は Q4_K")]),
    ("MOSS-TTS-Nano（クローン）", [("moss_nano_gpu", "MOSS-TTS-Nano（PyTorch）", ""), ("audiocpp-moss-tts-nano", "", "")]),
    ("MOSS-TTS-Local v1.5（クローン）", [("audiocpp-moss-tts-local", "", "GPU メモリが 12 GB にほぼ届く"), ("crispasr-moss-tts-local", "", "")]),
    ("VoxCPM2（クローン）", [("audiocpp-voxcpm2", "", ""), ("crispasr-voxcpm2", "", "")]),
    ("MioTTS", [("mio", "mio-tts-cpp（0.1B）", ""), ("crispasr-miotts-0.6b", "", "0.6B・温度 0.8"),
                ("audiocpp-miotts-1.7b", "", "1.7B・クローン")]),
    ("Confucius4-TTS（クローン）", [("audiocpp-confucius4-tts", "", ""), ("crispasr-confucius4-tts", "", "")]),
    ("Fish Audio S2 Pro（クローン）", [("audiocpp-fish-s2-pro", "", "")]),
    ("Higgs Audio TTS 3 4B（クローン）", [("audiocpp-higgs-audio-v3-4b", "", "")]),
    ("OuteTTS 1.0 1B（クローン）", [("audiocpp-outetts-1.0-1b", "", "")]),
    ("Style-Bert-VITS2 JP-Extra", [("style-bert-vits2", "Style-Bert-VITS2（PyTorch）", "声は jvnv-F1-jp"),
                                   ("aivisspeech", "AivisSpeech（ONNX）", "同じ系統。声は別のモデル（既定の声）")]),
    ("GPT-SoVITS v2ProPlus（クローン）", [("gpt-sovits", "GPT-SoVITS（PyTorch）", "")]),
    ("Qwen3-TTS 1.7B VoiceDesign（声を文章で指定）", [("audiocpp-qwen3-tts-1.7b-voicedesign", "", "説明：落ち着いた若い女性の声"),
                                                 ("crispasr-qwen3-tts-1.7b-voicedesign", "", "同じ説明")]),
    ("Kitten TTS 2", [("kitten", "kittenml（PyTorch）", "JapaneseAnimeHeroine"),
                      ("audiocpp-kitten-tts-2", "", "同じ声。ストリーミングは非対応")]),
    ("LFM2.5-Audio-1.5B-JP（TTS）", [("lfm_audio", "liquid-audio（PyTorch）", ""), ("audiocpp-lfm2.5-audio-jp", "", "")]),
    ("ZONOS3-Mini", [("zonos3", "ZONOS3 の ggml サーバー", ""), ("audiocpp-zonos3-mini", "", "")]),
    ("Ming-3.0-tts 0.5B（クローン）", [("ming-3.0-tts", "Ming-3.0-tts（PyTorch・BF16）", "数字などの正規化なし")]),
    ("Pocket TTS ja（CC BY 版・声 female_03）", [("pocket-tts-ja", "pocket-tts（PyTorch・CPU 8 スレッド）", "6 層"),
                                             ("pocket-tts-ja-24l", "pocket-tts（PyTorch・CPU 8 スレッド）", "24 層")]),
]


# GPU では測っていない構成 → CPU の結果の名前（表の CPU の欄に入れる）
TTS_CPU_NAME = {"supertonic": "supertonic_t4", "moss_nano_gpu": "moss_nano",
                "pocket-tts-ja": "pocket-tts-ja", "pocket-tts-ja-24l": "pocket-tts-ja-24l"}
TTS_CPU_ONLY = {"supertonic", "pocket-tts-ja", "pocket-tts-ja-24l"}


def load(*parts: str) -> dict | None:
    p = R.joinpath(*parts)
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def runtime_label(name: str, label: str) -> str:
    if label:
        return label
    return RT.get(name.split("-", 1)[0], name)


def ms(d: dict | None, key: str = "mean_ms") -> str:
    return "—" if not d or d.get(key) is None else f"{d[key]:.0f}"


def cer(d: dict | None, key: str = "corpus_cer_kana") -> str:
    return "—" if not d or d.get(key) is None else f"{d[key]:.3f}"


def mem(d: dict | None, key: str) -> str:
    return "—" if not d or d.get(key) is None else f"{d[key] / 1024:.1f}"


def load_s(d: dict | None) -> str:
    return "—" if not d or d.get("load_s") is None else f"{d['load_s']:.1f}"


def asr_table() -> str:
    out = []
    for model, rows in ASR_GROUPS:
        out.append(f"### {model}\n")
        out.append("| 実行系 | GPU 平均 ms | CPU 平均 ms | 読みの CER（timing100） | FLEURS | ReazonSpeech | Common Voice "
                   "| 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |")
        out.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for name, label, note in rows:
            g, c = load("timing_gpu", f"{name}.json"), load("timing_cpu", f"{name}.json")
            m = load("mem_gpu", f"{name}.json") or g
            base = g or c
            sets = [cer(load(ds, f"{name}.json")) for ds in ("fleurs-ja", "reazonspeech-test", "cv8-ja")]
            out.append(f"| {runtime_label(name, label)} | {ms(g)} | {ms(c)} | {cer(base)} | {' | '.join(sets)} | "
                       f"{load_s(m)} | {mem(m, 'gpu_mem_mb')} | {mem(m, 'ram_mb')} | {note} |")
        out.append("")
    return "\n".join(out)


def tts_table() -> str:
    out = []
    for model, rows in TTS_GROUPS:
        out.append(f"### {model}\n")
        out.append("| 実行系 | 1 文の平均 ms | 最初の声 ms | RTF | 読みの CER | UTMOS | 話者の近さ | CPU 1 文の平均 ms "
                   "| 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |")
        out.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for name, label, note in rows:
            d = None if name in TTS_CPU_ONLY else load("tts", f"{name}.json")
            c = load("tts", f"{TTS_CPU_NAME.get(name, name + '-cpu')}.json")
            if c is not None and d is None:  # CPU でだけ測ったものは、読みの CER も CPU の結果から
                d_cer = c
            else:
                d_cer = d
            m = load("mem_tts", f"{name}.json")
            rtf = "—" if not d or d.get("rtf") is None else f"{d['rtf']:.3f}"
            q = load("tts_quality", f"{name}.json") or load("tts_quality", f"{TTS_CPU_NAME.get(name, name)}.json")
            st = load("tts_stream", f"{name}.json")
            utmos = "—" if not q else f"{q['mean_utmos']:.2f}"
            sim = "—" if not q or "クローン" not in model else f"{q['mean_spk_sim']:.2f}"
            out.append(f"| {runtime_label(name, label)} | {ms(d, 'mean_synth_ms')} | {ms(st, 'p50_first_voice_ms')} | {rtf} | "
                       f"{cer(d_cer)} | {utmos} | {sim} | {ms(c, 'mean_synth_ms')} | {load_s(m)} | "
                       f"{mem(m, 'gpu_mem_mb')} | {mem(m, 'ram_mb')} | {note} |")
        out.append("")
    return "\n".join(out)


# ストリーミングの ASR（stream_asr.py）。(構成, 実行系の表示, 話し終えてから 1 回で認識したときの構成, 注)
STREAM_ASR = [
    ("Nemotron 3.5 ASR streaming 0.6B", [
        ("nemotron-80ms", "sherpa-onnx（int8・80 ms・CPU）", "", "真のストリーミング"),
        ("nemotron-560ms", "sherpa-onnx（int8・560 ms・CPU）", "", "真のストリーミング"),
        ("nemotron-nemo", "NeMo（560 ms・GPU）", "nemotron-nemo", "真のストリーミング"),
        ("audiocpp-nemotron-streaming", "", "audiocpp-nemotron-streaming", "真のストリーミング"),
        ("crispasr-nemotron-streaming", "", "crispasr-nemotron-streaming", "真のストリーミング")]),
    ("Nemotron 3.5 ASR streaming 0.6B ja 対話版（DeNA）", [
        ("nemotron-nemo-dialogue", "NeMo（560 ms・GPU）", "nemotron-nemo-dialogue", "真のストリーミング"),
        ("speechcpp-nemotron-streaming-ja-dialogue", "speech.cpp v0.14.0（Vulkan）", "speechcpp-nemotron-streaming-ja-dialogue", "真のストリーミング")]),
    ("Moonshine Streaming ja", [
        ("moonshine-voice-small-ja", "moonshine-voice（small・CPU）", "", "真のストリーミング。約 0.56 秒ごとに途中の文字"),
        ("moonshine-voice-tiny-ja", "moonshine-voice（tiny・CPU）", "", "真のストリーミング。約 0.56 秒ごとに途中の文字")]),
    ("Nemotron 3.5 ASR streaming ja v0.1（Parakeet）", [
        ("parakeet-nemotron-ja", "sherpa-onnx（q8・320 ms・CPU）", "", "真のストリーミング")]),
    ("Voxtral Mini 4B Realtime", [("audiocpp-voxtral-realtime", "", "audiocpp-voxtral-realtime", "80 ms ずつ")]),
    ("Haas-ja v1.0", [
        ("audiocpp-haas-ja", "", "audiocpp-haas-ja", "2 秒の窓で認識し直す（右に 2 秒待つ）"),
        ("speechcpp-haas-ja", "", "speechcpp-haas-ja", "0.2 秒ごとに頭から認識し直す"),
        ("crispasr-haas-ja", "", "crispasr-haas-ja", "途中経過なし（終わりを送ってから 1 回認識）")]),
    ("ReazonSpeech NeMo v2", [("speechcpp-reazonspeech-nemo-v2", "", "speechcpp-reazonspeech-nemo-v2", "0.2 秒ごとに頭から")]),
    ("Parakeet TDT-CTC 0.6B ja", [("speechcpp-parakeet-tdt-ctc-0.6b-ja", "", "speechcpp-parakeet-tdt-ctc-0.6b-ja", "0.2 秒ごとに頭から")]),
    ("DeNA 対話版", [
        ("speechcpp-haas-ja-dialogue", "speech.cpp v0.14.0（Vulkan）", "speechcpp-haas-ja-dialogue", "0.2 秒ごとに頭から"),
        ("speechcpp-parakeet-tdt-ctc-0.6b-ja-dialogue", "speech.cpp v0.14.0（Vulkan）", "speechcpp-parakeet-tdt-ctc-0.6b-ja-dialogue", "0.2 秒ごとに頭から")]),
    ("Qwen3-ASR 0.6B", [
        ("audiocpp-qwen3-asr-0.6b", "", "audiocpp-qwen3-asr-0.6b", "既定の 30 秒の窓"),
        ("speechcpp-qwen3-asr-0.6b", "", "speechcpp-qwen3-asr-0.6b", "0.2 秒ごとに頭から"),
        ("crispasr-qwen3-asr-0.6b", "", "crispasr-qwen3-asr-0.6b", "途中経過なし（終わりを送ってから 1 回認識）")]),
    ("SenseVoiceSmall", [
        ("audiocpp-sensevoice", "", "audiocpp-sensevoice", "窓ごと"),
        ("crispasr-sensevoice", "", "crispasr-sensevoice", "途中経過なし（終わりを送ってから 1 回認識）")]),
]

# ストリーミングの TTS。(構成, 実行系の表示, 注)
STREAM_TTS = [(m, rows) for m, rows in TTS_GROUPS]


def stream_asr_table() -> str:
    out = ["| モデル | 実行系 | 話し終わってから文字が出るまで ms：話しながら送る（中央値 / p95） | 話している途中に文字が出た割合 "
           "| 読みの CER | 比べる：録音をまとめて渡す ms | 注 |", "|---|---|---:|---:|---:|---:|---|"]
    for model, rows in STREAM_ASR:
        for name, label, offline, note in rows:
            d = load("asr_stream", f"{name}.json")
            if not d:
                continue
            off = load("timing_gpu", f"{offline}.json") if offline else None
            n_to = d.get("timeouts") or 0
            if n_to:  # 確定した文字が返らなかった発話がある（CER は返らなかった発話を空として数えた参考の値）
                note += f"。{d['count']} 発話中 {n_to} 発話で確定した文字が返らなかった（CER は参考）"
            out.append(f"| {model} | {runtime_label(name, label)} | {d['p50_final_lag_ms']:.0f} / {d['p95_final_lag_ms']:.0f} "
                       f"| {d['partial_before_end'] * 100:.0f}% | {cer(d)} | {ms(off)} | {note} |")
    return "\n".join(out) + "\n"


# 実行系がサーバーの中でストリーミングする構成の、方式の説明（JSUT の表の「方式」の欄）
STREAM_HOW = {n: note for _, rows in STREAM_ASR for n, _, _, note in rows}
# 疑似ストリーミングで、CPU と GPU の両方を測った構成
APP_LABEL = {"kanaria": "公式の onnxruntime（q8・CPU）", "kanaria-gpu": "公式の onnxruntime（fp32・GPU）",
             "sherpa-kanaria": "sherpa-onnx（q8・CPU）", "sherpa-kanaria-gpu": "sherpa-onnx（fp32・GPU）"}
STREAM_LABEL = {n: label for _, rows in STREAM_ASR for n, label, _, _ in rows if label}


def jsut_asr_table() -> str:
    """JSUT（音素の時刻付き）で、音素を話し終えてから文字が出るまで。ストリーミングの構成と、デモアプリの疑似
    ストリーミング（名前の後ろが -app）をすべて並べる。音素から文字が出るまでの中央値の小さい順。"""
    rows = []
    d = R / "emission"
    for p in sorted(d.glob("*.json")) if d.is_dir() else []:
        e = json.loads(p.read_text(encoding="utf-8"))
        name = p.stem
        if "-app" in name:
            base = name.split("-app")[0]
            how = "アプリの疑似ストリーミング"
        else:
            base, how = name, "ストリーミング：" + STREAM_HOW.get(name, "")
        label = APP_LABEL.get(base) or STREAM_LABEL.get(base) or (runtime_label(base, "") if base.split("-", 1)[0] in RT else base)
        rows.append((e["first_p50_ms"], f"| {base} | {label} | {how} | {e['first_p50_ms']} / {e['first_p90_ms']} | "
                     f"{e['stable_p50_ms']} / {e['stable_p90_ms']} | {e['final_after_speech_p50_ms']} / "
                     f"{e['final_after_speech_p90_ms']} | {cer(e)} | {e['matched'] * 100:.0f}% |"))
    out = ["| 構成 | 実行系 | 方式 | 音素から文字が出るまで ms（中央値 / p90） | 書き換わらなくなるまで ms（中央値 / p90） "
           "| 話し終わってから文字が出るまで ms（中央値 / p90） | 読みの CER | 対応がついた音素 |",
           "|---|---|---|---:|---:|---:|---:|---:|"]
    out += [r for _, r in sorted(rows)]
    return "\n".join(out) + "\n"


def stream_tts_table() -> str:
    out = ["| モデル | 実行系 | 最初の音 ms（中央値） | 最初の声 ms（中央値 / 平均） | 全部届くまで ms（平均） "
           "| 比べる：ストリーミングなし ms | 注 |", "|---|---|---:|---:|---:|---:|---|"]
    for model, rows in STREAM_TTS:
        for name, label, note in rows:
            d = load("tts_stream", f"{name}.json")
            if not d:
                continue
            off = load("tts", f"{name}.json")
            # 最初の声が全部届くまでの半分より早ければ、作りながら逐次に送っている
            fv, tot = d.get("mean_first_voice_ms"), d.get("mean_total_ms")
            how = "" if not fv or not tot else ("逐次に届く" if fv < tot * 0.5 else "ほぼまとめて届く")
            note = "・".join(x for x in (how, note) if x)
            out.append(f"| {model} | {runtime_label(name, label)} | {ms(d, 'p50_first_chunk_ms')} | "
                       f"{ms(d, 'p50_first_voice_ms')} / {ms(d, 'mean_first_voice_ms')} | {ms(d, 'mean_total_ms')} | "
                       f"{ms(off, 'mean_synth_ms')} | {note} |")
    return "\n".join(out) + "\n"


LLM_RT = {"lmstudio": "LM Studio", "llamacpp-cuda": "llama.cpp（CUDA）", "llamacpp-vulkan": "llama.cpp（Vulkan）",
          "llamacpp-llmjp": "llama.cpp の llm-jp fork（CUDA・考える強さ low）"}


def llm_table() -> str:
    out = ["| モデル | 実行系 | TTFT 中央値 / 最悪 ms | tok/s 短い返事 | tok/s 長めの返事 |", "|---|---|---:|---:|---:|"]
    files = sorted(R.joinpath("llm_rt").glob("*.json")) if R.joinpath("llm_rt").is_dir() else []
    models = list(dict.fromkeys(f.stem.split("__")[0] for f in files))
    for m in models:
        for rt, label in LLM_RT.items():
            d = load("llm_rt", f"{m}__{rt}.json")
            if not d:
                continue
            f = lambda k: "—" if d.get(k) is None else f"{d[k]:.0f}"  # noqa: E731
            out.append(f"| {m} | {label} | {f('ttft_median_ms')} / {f('ttft_worst_ms')} | {f('tok_s_median')} | "
                       f"{f('tok_s_long_median')} |")
    return "\n".join(out) + "\n"


def main() -> None:
    text = PAGE.read_text(encoding="utf-8")
    for tag, body in (("asr", asr_table()), ("tts", tts_table()), ("stream-asr", stream_asr_table()), ("jsut-asr", jsut_asr_table()),
                      ("stream-tts", stream_tts_table()), ("llm", llm_table())):
        start, end = f"<!-- {tag}-tables:start -->", f"<!-- {tag}-tables:end -->"
        if start not in text:
            continue
        head, rest = text.split(start, 1)
        _, tail = rest.split(end, 1)
        text = f"{head}{start}\n{body}\n{end}{tail}"
    PAGE.write_text(text, encoding="utf-8")
    print("wrote", PAGE.relative_to(REPO))


if __name__ == "__main__":
    main()
