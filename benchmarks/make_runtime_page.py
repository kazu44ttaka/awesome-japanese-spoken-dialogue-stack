"""実行系どうしの比較の表を、測定結果の JSON から作り、benchmarks/2026-11-runtimes.md の印の間に書き込む。

    python benchmarks/make_runtime_page.py

使う結果（data/results/ の下。無いところは「—」）
- ASR：timing_gpu・timing_cpu（timing100 の 100 発話）、fleurs-ja・reazonspeech-test・cv8-ja（3 つの評価データ）、
  mem_gpu（最長 10 発話でのメモリと読み込み時間）
- TTS：tts（100 文。遅いものは 20 文。CPU は <構成>-cpu）、mem_tts（3 文でのメモリと読み込み時間）
"""

from __future__ import annotations

import json
import re
import statistics
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
R = REPO / "data" / "results"
PAGE = REPO / "benchmarks" / "2026-11-runtimes.md"

RT = {"crispasr": "CrispASR", "speechcpp": "speech.cpp（Vulkan）", "audiocpp": "audio.cpp"}

# (モデル, [(構成, 実行系の表示, 注)])
ASR_GROUPS = [
    ("Haas-ja v1.0", [("haas-ja", "haas-asr（PyTorch・NeMo）", ""), ("speechcpp-haas-ja", "", ""),
                      ("audiocpp-haas-ja", "", ""), ("crispasr-haas-ja", "", ""),
                      ("haas-ja-ternary", "三値圧縮版（PyTorch）", "非公式。ファイルは 167 MB だが、読み込むと元の大きさに展開される")]),
    ("Haas-ja v1.5", [("haas-ja-v1.5", "haas-asr（PyTorch・NeMo）", ""),
                      ("speechcpp-haas-ja-v1.5", "speech.cpp v0.20.0（Vulkan）", ""),
                      ("haas-ja-v1.5-onnx", "onnxruntime（公式の ONNX・int8・CPU 8 スレッド）", ""),
                      ("haas-ja-v1.5-q4", "4bit 圧縮版（PyTorch）", "非公式。ファイルは 339 MB"),
                      ("haas-ja-v1.5-ternary", "三値圧縮版（PyTorch）", "非公式。ファイルは 176 MB")]),
    ("Haas-ja v1.0 対話版（DeNA）", [("haas-ja-dialogue", "haas-asr（PyTorch・NeMo）", ""),
                                  ("speechcpp-haas-ja-dialogue", "speech.cpp v0.14.0（Vulkan）", "")]),
    ("ReazonSpeech NeMo v2", [("reazonspeech-nemo-v2", "NeMo", ""), ("speechcpp-reazonspeech-nemo-v2", "", ""),
                              ("crispasr-reazonspeech-nemo-v2", "", "前後の小さな別の声まで書き起こすことがある")]),
    ("ReazonSpeech k2-v2", [("sherpa-reazonspeech-k2", "sherpa-onnx（CPU は int8・GPU は fp32）", ""),
                            ("sherpa-reazonspeech-k2-sds", "sherpa-onnx（同・先頭に 0.5 秒の無音）", "MaAI-SDS の設定")]),
    ("Parakeet TDT-CTC 0.6B ja", [("parakeet-tdt-ctc-0.6b-ja", "NeMo", ""),
                                  ("sherpa-parakeet-ctc", "sherpa-onnx（int8）", ""),
                                  ("speechcpp-parakeet-tdt-ctc-0.6b-ja", "", ""),
                                  ("crispasr-parakeet-tdt-ctc-0.6b-ja", "", "前後の小さな別の声まで書き起こすことがある")]),
    ("parakeet-ctc-0.6b-ja-far-field（SONATSUKI）", [("sherpa-parakeet-ctc-far-field", "sherpa-onnx v2.0.4（int8）", "CTC だけの配布")]),
    ("Parakeet TDT-CTC 0.6B ja 対話版（DeNA）", [("parakeet-tdt-ctc-0.6b-ja-dialogue", "NeMo", ""),
                                             ("speechcpp-parakeet-tdt-ctc-0.6b-ja-dialogue", "speech.cpp v0.14.0（Vulkan）", "")]),
    ("Parakeet CTC 1.1B ja", [("parakeet-ctc-1.1b-ja", "NeMo", ""), ("crispasr-parakeet-ctc-1.1b-ja", "", "ギャルゲーの音声の版から変換された GGUF とみられる")]),
    ("Qwen3-ASR 0.6B", [("qwen3-asr-0.6b", "qwen-asr（PyTorch）", ""), ("sherpa-qwen3-asr", "sherpa-onnx（int8）", ""),
                        ("speechcpp-qwen3-asr-0.6b", "", ""), ("audiocpp-qwen3-asr-0.6b", "", ""),
                        ("crispasr-qwen3-asr-0.6b", "", "")]),
    ("Qwen3-ASR 1.7B", [("qwen3-asr-1.7b", "qwen-asr（PyTorch）", ""), ("speechcpp-qwen3-asr-1.7b", "", ""),
                        ("audiocpp-qwen3-asr-1.7b", "", ""), ("crispasr-qwen3-asr-1.7b", "", "")]),
    ("Qwen3-ASR 1.7B ja-anime", [("crispasr-qwen3-asr-1.7b-ja-anime", "", "")]),
    ("Fun-ASR-Nano-2512", [("fun-asr-nano", "funasr（PyTorch）", ""), ("sherpa-funasr-nano", "sherpa-onnx", ""),
                           ("audiocpp-fun-asr-nano", "", ""), ("crispasr-fun-asr-nano", "", "")]),
    ("Fun-ASR-MLT-Nano-2512", [("fun-asr-mlt-nano", "funasr（PyTorch）", ""), ("crispasr-fun-asr-mlt-nano", "", "GPU では文の途中が「。。」に化けることがある（100 発話中 5）")]),
    ("SenseVoiceSmall", [("sherpa-sensevoice", "sherpa-onnx", ""), ("audiocpp-sensevoice", "", ""),
                         ("crispasr-sensevoice", "", "")]),
    ("Cohere Transcribe", [("sherpa-cohere", "sherpa-onnx（int8）", ""), ("audiocpp-cohere-transcribe", "", ""),
                           ("crispasr-cohere-transcribe", "", "Q4_K")]),
    ("Cohere Transcribe 2", [("cohere-transcribe-2", "transformers（PyTorch）", ""),
                             ("crispasr-cohere-transcribe-2", "", "")]),
    ("Cohere Transcribe 2 Nano", [("cohere-transcribe-2-nano", "transformers（PyTorch）", ""),
                                  ("crispasr-cohere-transcribe-2-nano", "", "")]),
    ("hKomi Transcribe Nano ja", [("hkomi-nano-ja", "transformers（PyTorch）", "")]),
    ("Cohere ASR ja v0.1", [("crispasr-cohere-asr-ja-v0.1", "", "")]),
    ("Granite Speech 5.0 470M TurboCTC", [("granite", "transformers", "")]),
    ("Granite 4.0 1B Speech", [("granite-4.0-1b", "transformers", ""), ("crispasr-granite-4.0-1b", "", "Q4_K")]),
    ("Granite 4.1 2B Speech", [("crispasr-granite-4.1-2b", "", "Q4_K。同じ句をくり返すことがある"), ("crispasr-granite-4.1-plus", "", "Plus 版"),
                               ("crispasr-granite-4.1-nar", "", "NAR 版。日本語に非対応（ローマ字の断片を出す）")]),
    ("Voxtral Mini 4B Realtime", [("voxtral-realtime", "transformers", ""), ("audiocpp-voxtral-realtime", "", ""),
                                  ("crispasr-voxtral-realtime", "", "")]),
    ("Nemotron 3.5 ASR streaming 0.6B", [("nemotron-nemo", "NeMo", ""), ("nemotron-560ms", "sherpa-onnx（int8・560 ms）", ""),
                                         ("nemotron-80ms", "sherpa-onnx（int8・80 ms）", ""),
                                         ("audiocpp-nemotron-streaming", "", ""),
                                         ("crispasr-nemotron-streaming", "", "F16")]),
    ("Nemotron 3.5 ASR streaming 0.6B ja 対話版（DeNA）", [("nemotron-nemo-dialogue", "NeMo", ""),
                                                      ("speechcpp-nemotron-streaming-ja-dialogue", "speech.cpp v0.14.0（Vulkan）", "")]),
    ("Nemotron 3.5 ASR streaming ja v0.1（Parakeet）", [("parakeet-nemotron-ja", "sherpa-onnx（q8・320 ms）",
                                                    "配布の ONNX を sherpa-onnx 用に写した")]),
    ("Kanaria v1.0（Parakeet）", [("kanaria", "公式の onnxruntime（CPU は q8・GPU は fp32）", ""),
                                 ("sherpa-kanaria", "sherpa-onnx（CPU は q8・GPU は fp32）", "ONNX Runtime 1.28"),
                                 ("speechcpp-kanaria", "speech.cpp v0.18.1（Vulkan）", "")]),
    ("KLab-ASR v1.0", [("klab-asr", "NeMo", ""), ("speechcpp-klab-asr", "speech.cpp v0.18.1（Vulkan）", "")]),
    ("parakeet-ja-fazon", [("parakeet-ja-fazon", "NeMo", "Parakeet TDT-CTC 0.6B ja を配信の雑談で追加学習")]),
    ("Whisper large-v3-turbo", [("whisper-large-v3-turbo", "transformers", ""),
                                ("faster-whisper", "faster-whisper（CTranslate2）", ""),
                                ("crispasr-whisper-large-v3-turbo", "", "whisper.cpp の ggml")]),
    ("Kotoba-Whisper v2.0", [("kotoba-whisper-v2.0", "transformers", "")]),
    ("Kotoba-Whisper v2.2", [("faster-whisper-sds", "faster-whisper（int8・beam 5・先頭に 0.5 秒の無音）", "MaAI-SDS の設定")]),
    ("LFM2.5-Audio-1.5B-JP", [("crispasr-lfm2.5-audio-jp", "", "Q5_K。同じ句をくり返すことがある"), ("audiocpp-lfm2.5-audio-jp", "", "Q8_0。CrispASR のような繰り返しは出ない")]),
    ("TinyASR ja", [("tinyasr-ja", "tinyasr（公式・int4・CPU 8 スレッド）", "ビーム幅 4（公式の既定）")]),
    ("chibi-asr-v2（Simulacra）", [("chibi-asr-v2", "PyTorch（公式）", "ビーム幅 8（公式の既定）"),
                                  ("speechcpp-chibi-asr-v2", "speech.cpp v0.21.0（Vulkan）", "同・Q8_0")]),
    ("chibi-asr（Simulacra）", [("chibi-asr", "chibi-asr（PyTorch）", "ビームサーチ込み（公式の標準）"),
                               ("chibi-asr-wasm", "chibi-runtime（公式・int8・CPU 1 スレッド）", "ブラウザ用の WebAssembly を Node.js で動かした")]),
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
                                         ("speechcpp-irodori-tts-v5-mf", "speech.cpp v0.16.0（Vulkan）", "Q8_0"),
                                         ("irodori-cpu-win", "irodori-cpu（Windows 用に自前でビルド・int8）", "Q8_0"),
                                         ("irodori-cpu-win-f32", "irodori-cpu（Windows 用に自前でビルド・f32）", "Q8_0"),
                                         ("irodori-cpu-win-fast", "irodori-cpu + Fast Decoder（同・int8）", "Q8_0・24 kHz"),
                                         ("irodori-cpu", "irodori-cpu（WSL2・int8）", "Q8_0・前の版（0.1.8）"),
                                         ("irodori-cpu-f32", "irodori-cpu（WSL2・f32）", "Q8_0・前の版（0.1.8）")]),
    ("Irodori-TTS v5 Small PDD（DeNA・クローン）", [("irodori-v5-pdd4", "PyTorch 4-step（BF16）", ""),
                                              ("irodori-v5-pdd2", "PyTorch 2-step（BF16）", ""),
                                              ("irodori-v5-pdd2-dec768", "PyTorch 2-step + w768（BF16）", ""),
                                              ("irodori-v5-pdd2-dec384", "PyTorch 2-step + w384（BF16）", ""),
                                              ("speechcpp-irodori-tts-v5-pdd4", "speech.cpp 4-step（v0.19.0・Vulkan）", "Q8_0"),
                                              ("speechcpp-irodori-tts-v5-pdd4-dec768", "speech.cpp 4-step + w768（v0.19.0・Vulkan）", "Q8_0"),
                                              ("speechcpp-irodori-tts-v5-pdd4-dec768-caption", "speech.cpp 4-step + w768・声を文章で指定（v0.19.0・Vulkan）", "Q8_0・参照音声なし（声が違うので、UTMOS はほかの行と比べられない）"),
                                              ("speechcpp-irodori-tts-v5-pdd4-dec384", "speech.cpp 4-step + w384（v0.19.0・Vulkan）", "Q8_0"),
                                              ("speechcpp-irodori-tts-v5-pdd2", "speech.cpp 2-step（v0.19.0・Vulkan）", "Q8_0"),
                                              ("speechcpp-irodori-tts-v5-pdd2-dec384", "speech.cpp 2-step + w384（v0.19.0・Vulkan）", "Q8_0"),
                                              ("irodori-cpu-win-pdd4", "irodori-cpu 4-step（自前でビルド・int8）", "Q8_0"),
                                              ("irodori-cpu-win-pdd4-w768", "irodori-cpu 4-step + w768（同）", "Q8_0"),
                                              ("irodori-cpu-win-pdd4-w384", "irodori-cpu 4-step + w384（同）", "Q8_0"),
                                              ("irodori-cpu-win-pdd4-fast", "irodori-cpu 4-step + Fast Decoder（同）", "Q8_0・24 kHz"),
                                              ("irodori-cpu-win-pdd2", "irodori-cpu 2-step（同）", "Q8_0"),
                                              ("irodori-cpu-win-pdd2-w768", "irodori-cpu 2-step + w768（同）", "Q8_0"),
                                              ("irodori-cpu-win-pdd2-w384", "irodori-cpu 2-step + w384（同）", "Q8_0"),
                                              ("irodori-cpu-win-pdd2-fast", "irodori-cpu 2-step + Fast Decoder（同）", "Q8_0・24 kHz")]),
    ("Irodori-TTS v4.1 Small MF", [("speechcpp-irodori-tts-v4-small-mf", "", "最初の声の平均は、測るたびに 79〜113 ms とばらつく"),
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
    ("Kitten TTS 2 Mini（付属の声 Yuki）", [("kitten-mini-gpu", "kittenml（PyTorch）", "FP32"), ("kitten-mini", "kittenml（ONNX int8・CPU 8 スレッド）", "")]),
    ("Pokka 1.0（付属の声 ja-f）", [("pokka-gpu", "pokka-tts（Rust・WebGPU）", "q8"), ("pokka", "pokka-tts（Rust・CPU 8 スレッド）", "q8")]),
    ("Pokka Mini（付属の声 ja-f）", [("pokka-mini-gpu", "pokka-tts（Rust・WebGPU）", "q8"), ("pokka-mini", "pokka-tts（Rust・CPU 8 スレッド）", "q8")]),
    ("Pokka（クローン）", [("pokka-gpu-ref", "pokka-tts（Rust・WebGPU）", "Pokka 1.0・q8"), ("pokka-mini-gpu-ref", "pokka-tts（Rust・WebGPU）", "Pokka Mini・q8")]),
    ("Hojo-TTS-Light-V2-ja（クローン）", [("hojo-ja-4step", "公式の PyTorch・拡散 4 回", ""), ("hojo-ja", "公式の PyTorch・拡散 1 回（既定。CPU は ONNX）", "CPU での最初の声は 666 ms")]),
    ("LFM2.5-Audio-1.5B-JP（TTS）", [("lfm_audio", "liquid-audio（PyTorch）", ""), ("audiocpp-lfm2.5-audio-jp", "", "")]),
    ("ZONOS3-Mini", [("zonos3", "ZONOS3 の ggml サーバー", ""), ("audiocpp-zonos3-mini", "", "")]),
    ("Ming-3.0-tts 0.5B（クローン）", [("ming-3.0-tts", "Ming-3.0-tts（PyTorch・BF16）", "数字などの正規化なし")]),
    ("Sarashina2.2-TTS（クローン）", [("sarashina2.2-tts", "sarashina-tts（PyTorch・transformers）", "透かしの処理を含む"),
                                  ("sarashina2.2-tts-gguf", "llama.cpp b13375 + PyTorch（Q8_0）", "言語モデルだけ GGUF（有志の変換）。ほかは公式のまま"),
                                  ("sarashina2.2-tts-gguf-q4", "llama.cpp b13375 + PyTorch（Q4_K_M）", "言語モデルだけ GGUF（有志の変換）。ほかは公式のまま")]),
    ("Phonon 40M ja（付属の声）", [("phonon-40m-ja", "ptts（Rust・CPU 8 スレッド）", "q8")]),
    ("Koyori-TTS 2.0（付属の声）", [("koyori-large", "koyori-tts（公式・CPU 1 スレッド）", "Large"),
                              ("koyori-lite", "koyori-tts（公式・CPU 1 スレッド）", "Lite")]),
    ("chibi-tts（付属の声）", [("chibi-tts", "chibi-tts（PyTorch・CPU 8 スレッド）", "声 yamato"),
                         ("chibi-tts-mio", "chibi-tts（PyTorch・CPU 8 スレッド・声 mio）", "声 mio"),
                         ("chibi-tts-wasm", "chibi-runtime（公式・int4・CPU 1 スレッド）", "声 yamato。ブラウザ用の WebAssembly を Node.js で動かした")]),
    ("mame-tts（付属の声）", [("mame-tts", "公式の JavaScript（Node.js・CPU 1 スレッド）", "声 yamato"),
                        ("mame-tts-mio", "公式の JavaScript（Node.js・CPU 1 スレッド・声 mio）", "声 mio")]),
    ("kome-tts（付属の声 mio）", [("kome-tts", "辞書内蔵版（WebAssembly・Node.js・CPU 1 スレッド）", "声のモデル 59 KB"),
                          ("kome-tts-min", "辞書内蔵版（WebAssembly・Node.js・CPU 1 スレッド・最小版）", "声のモデル 16 KB")]),
    ("KotoLite（JVNV の F1 の声）", [("kotolite-f1", "onnxruntime（公式・CPU 8 スレッド）", "tiered（int8 と FP16）")]),
    ("Pocket TTS ja（CC BY 版・声 female_03）", [("pocket-tts-ja", "pocket-tts（PyTorch・CPU 8 スレッド）", "6 層"),
                                             ("pocket-tts-ja-24l", "pocket-tts（PyTorch・CPU 8 スレッド）", "24 層")]),
]


# GPU では測っていない構成 → CPU の結果の名前（表の CPU の欄に入れる）
# CPU だけで動く構成（結果の名前に -cpu が付かない）
TTS_CPU_ONLY = {"kitten-mini", "pokka", "pokka-mini", "mame-tts", "mame-tts-mio", "kome-tts", "kome-tts-min", "kotolite-f1", "koyori-large", "koyori-lite", "chibi-tts", "chibi-tts-mio", "chibi-tts-wasm", "supertonic", "phonon-40m-ja", "pocket-tts-ja",
                "pocket-tts-ja-24l", "irodori-cpu", "irodori-cpu-f32", *(n for _, rows in TTS_GROUPS for n, _, _ in rows if n.startswith("irodori-cpu-win"))}
TTS_CPU_NAME = {**{n: n for n in TTS_CPU_ONLY}, "supertonic": "supertonic_t4", "moss_nano_gpu": "moss_nano",
                "irodori": ""}  # irodori の CPU は未測定（irodori-cpu は別の実行系の結果なので、拾わないようにする）


def load(*parts: str) -> dict | None:
    p = R.joinpath(*parts)
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def _marks(note: str, d: dict | None, c: dict | None = None) -> str:
    """ほかと条件が違う値に注を付ける。d は GPU、c は CPU の結果。時間がかかるものは 100 文でなく 20 文で測った。"""
    if d and not d.get("clock_locked"):
        note = "。".join(x for x in (note, "GPU はクロック固定前の値") if x)
    if d and d.get("speed_count", d.get("count")) == 20:
        note = "。".join(x for x in (note, "20 文で測定") if x)
    elif c and c.get("speed_count", c.get("count")) == 20:
        note = "。".join(x for x in (note, "CPU は 20 文で測定") if x)
    return note


def runtime_label(name: str, label: str, gpu: dict | None = None, cpu: dict | None = None) -> str:
    """実行系の表示。結果に測ったときの版（runtime_version）があれば付ける。GPU と CPU で版が違うときは両方書く。"""
    if label:
        return label
    base = RT.get(name.split("-", 1)[0], name)
    g, c = ((d or {}).get("runtime_version") for d in (gpu, cpu))
    if g and c and g != c:
        return f"{base} {c}（GPU は {g}）"
    return f"{base} {g or c}" if g or c else base


def ms(d: dict | None, key: str = "mean_ms") -> str:
    return "—" if not d or d.get(key) is None else str(int(d[key] + 0.5))


def cer(d: dict | None, key: str = "corpus_cer_kana") -> str:
    return "—" if not d or d.get(key) is None else f"{d[key]:.3f}"


def mem(d: dict | None, key: str) -> str:
    return "—" if not d or d.get(key) is None else f"{d[key] / 1024:.1f}"


def load_s(d: dict | None) -> str:
    return "—" if not d or d.get("load_s") is None else f"{d['load_s']:.1f}"


# 表の上に置く、モデルごとの結論（1〜2 文）。どの実行系が最も速いかは結果から自動で書くので、ここには書かない
ASR_NOTE = {
    "Haas-ja v1.0": "元の実装・speech.cpp・audio.cpp の GPU は同じ速さ。メモリは speech.cpp が最も少ない。非公式の三値圧縮版は、ファイルが小さいだけで精度が落ち、速くもならない。",
    "Haas-ja v1.5": "GPU の速さは v1.0 と同じで、会話の精度がはっきり上がった。CPU では、公式の ONNX 版（int8）が PyTorch の約 3 倍速く、精度も同じ。非公式の 4bit 圧縮版は、精度がほぼ同じで GPU メモリが半分以下。三値圧縮版は、会話で何も出さないことが多い。",
    "Haas-ja v1.0 対話版（DeNA）": "速さは元の版と同じ。会話では短い相づちを落とすことが増え、元の版より少し悪い。",
    "ReazonSpeech NeMo v2": "speech.cpp にすると、精度は同じまま NeMo の約 3 倍速い。",
    "Parakeet TDT-CTC 0.6B ja": "話している途中の文字が早く出る（疑似ストリーミング）。DeNA の対話版はさらに早い。",
    "Parakeet TDT-CTC 0.6B ja 対話版（DeNA）": "速さは元の版と同じ。会話では短い相づちを落とすことが増え、元の版より少し悪い。",
    "Parakeet CTC 1.1B ja": "CrispASR 向けに配布されている GGUF は別の版からの変換とみられ、精度が大きく悪い。",
    "Qwen3-ASR 0.6B": "LLM 型なので、ggml の実行系で大きく速くなる。",
    "Qwen3-ASR 1.7B": "LLM 型なので、ggml の実行系で大きく速くなる。",
    "Fun-ASR-Nano-2512": "audio.cpp と sherpa-onnx は、元の実装より精度が落ちる。",
    "Fun-ASR-MLT-Nano-2512": "CrispASR は GPU で 4 倍速いが、100 発話中 5 発話で文の途中が「。。」に化ける（CPU では起きない）。会話の精度も落ちる。",
    "Cohere Transcribe 2": "CrispASR は約 2 倍速い。精度は PyTorch と同じで、0.8.60 からは同じ句を繰り返す暴走も減った。",
    "Cohere Transcribe 2 Nano": "CrispASR は約 2 倍速く、CPU でも使える速さ。精度は PyTorch と同じで、0.8.60 からは同じ句を繰り返す暴走も減った。",
    "hKomi Transcribe Nano ja": "Cohere Transcribe 2 Nano を日本語で追加学習したもの。速さは元のモデルの PyTorch 版と同じ。1 発話の暴走を除くと会話は 0.101 → 0.092 と良く、放送の話し言葉は 0.055 → 0.076 と悪い。GGUF は transcribe.cpp 用だけで、ここで測った実行系では動かない。",
    "Granite 4.1 2B Speech": "Plus 版は 2B と同じくらい。NAR 版は日本語に対応していない。",
    "Voxtral Mini 4B Realtime": "PyTorch は遅すぎて対話に使えないが、ggml の実行系なら 1.3〜1.4 秒ほど。",
    "Nemotron 3.5 ASR streaming 0.6B": "audio.cpp が飛び抜けて速いが、精度は NeMo より落ちる。",
    "Nemotron 3.5 ASR streaming 0.6B ja 対話版（DeNA）": "短い相づちをほとんど落とさなくなり、会話が元の版より大きくよい。",
    "Nemotron 3.5 ASR streaming ja v0.1（Parakeet）": "会話の精度は、真のストリーミングのモデルで Haas-ja v1.5 と並んで上位。配布が CPU 向けの q8 だけなので、GPU ではかえって遅い。配布の ONNX は [このスクリプト](asr/scripts/make_parakeet_nemotron_ja_sherpa.py) で sherpa-onnx 用に写す。",
    "Kanaria v1.0（Parakeet）": "CPU でも GPU とあまり変わらない速さ。GPU メモリを減らすなら speech.cpp（0.4 GB）だが、CPU では sherpa-onnx の 3 分の 1 の速さ。公式と sherpa-onnx では、q8 のとき 100 発話中 13 で文字が変わる（ONNX Runtime の版による計算の差。fp32 なら同じ）。",
    "KLab-ASR v1.0": "Haas-ja と同じくらい速く、会話ではずっと正確。speech.cpp は精度が NeMo と同じで、GPU メモリは 5.1 → 0.8 GB。非商用。",
    "parakeet-ja-fazon": "短い発話に聞こえない文を足すことがあり、どの評価データでも元のモデルより悪い。",
    "Whisper large-v3-turbo": "faster-whisper は CPU で約 1.7 倍速い（3.3 秒）が、CER が少し悪い。GPU では CrispASR と同じくらい。",
    "LFM2.5-Audio-1.5B-JP": "CrispASR は同じ句をくり返すので、使うなら audio.cpp。",
    "TinyASR ja": "CPU だけで動く小さなモデル。真のストリーミングでも、音素を話し終えてから 約 90 ms で文字が出る。会話の精度は大きいモデルに届かない。",
    "chibi-asr-v2（Simulacra）": "前の chibi-asr より会話がずっと正確（CER 0.207 → 0.097）。公式の PyTorch 版は、GPU より CPU のほうが速い。speech.cpp は逆で、精度は同じ。声の無い音には「あっ」などと書くことがあるので、VAD と組み合わせて使う（公式の README）。ブラウザ用の chibi-runtime 0.7.0 以降でも動くが、測っていない。",
    "chibi-asr（Simulacra）": "公式の標準の使い方では、時間の 9 割近くが仕上げのビームサーチ（GPU で 260 ms のうち 229 ms）。公式の PyTorch 版は 1 文字ごとにそれまでの文字を計算し直すので、作り次第で縮む余地がある。公式の chibi-runtime（ブラウザ用の WebAssembly・1 スレッド）は計算し直しを省いていて、精度は PyTorch と同じ。公式の値は Apple M5 の Chrome で実時間の 29.7 倍、この PC では同じ数え方で 15.8 倍（JSUT）。",
    "Moonshine tiny-ja": "CrispASR は GPU で約 3 倍速いが、放送の話し言葉の精度が落ちる。",
    "Moonshine base-ja": "CrispASR は GPU で 2 倍以上速いが、放送の話し言葉の精度が落ちる。",
    "Moonshine Streaming small-ja": "公式の moonshine-voice は、途中の文字を約 0.56 秒ごとにしか出さない。",
    "anime-whisper": "CrispASR 向けの変換版は精度が大きく落ちる。",
}
TTS_NOTE = {
    "VOICEVOX（四国めたん）": "0.17.1 からストリーミングできるが、1 文がもともと約 50 ms なので短い文ではほとんど早まらない。",
    "Irodori-TTS v5 Small": "torchao の量子化版は GPU メモリが約半分になるが、速くはならない。",
    "Irodori-TTS v5 Small MF（クローン）": "v5 を 4 ステップにしたもの。声は文章では指定できず、参照音声で決める。CPU では [irodori-cpu](../docs/runtimes.md#irodori-cpu) が speech.cpp の 10 倍以上速い。軽いデコーダー（Fast Decoder・24 kHz）を使うとさらに速い（208 → 121 ms）が、自然さの推定値は少し下がる。",
    "Irodori-TTS v5 Small PDD（DeNA・クローン）": "DeNA が v5 を 4・2 ステップに蒸留したもの。w768・w384 は、同時に公開された軽いデコーダー。speech.cpp の 4 ステップ + w768 は、MF より速く（224 → 146 ms）、自然さの推定値も少し高い（3.78 → 3.86）。w384 と 2 ステップはさらに速いが、w384 は自然さの推定値が下がる。CPU では irodori-cpu が 1 文 82〜201 ms と速い。自然さとの釣り合いがよいのは、4 ステップ + w768（140 ms・3.85）か Fast Decoder（116 ms・3.82）。",
    "Irodori-TTS v4.1 Small MF": "CPU では 1 文 4 秒以上かかり、対話には向かない。",
    "Qwen3-TTS 0.6B Base（クローン）": "公式の PyTorch は 1 文 約 5 秒。ggml の実行系で 7 倍以上速くなる。",
    "Qwen3-TTS 1.7B Base（クローン）": "公式の PyTorch は 1 文 約 5 秒。ggml の実行系で 7 倍以上速くなる。",
    "CosyVoice3 0.5B（クローン・カタカナで入力）": "日本語はカタカナで渡す。漢字のまま渡すと読みが崩れる（CrispASR で CER 0.44）。CrispASR の CER 0.047 の多くは、音声が崩れた 1 文（100 文中）による。",
    "MOSS-TTS-Nano（クローン）": "audio.cpp は 10 倍速いが、漢字の読み間違いはどちらも多い。",
    "MOSS-TTS-Local v1.5（クローン）": "audio.cpp は GPU メモリを 12 GB 近く使い、1 文に約 9 秒かかる。使うなら CrispASR だが、声はあまり似ない。",
    "VoxCPM2（クローン）": "audio.cpp のほうが速く、最初の声も早い（56 ms）が、読みの CER が悪い。",
    "MioTTS": "mio-tts-cpp は、100 文中 3 文で音声が止まらず 25 秒前後続いた。audio.cpp の 1.7B でも 1 文が 28 秒続いた。CrispASR の 0.6B は、温度を 0.8 にしないと止まらない文がある。",
    "Confucius4-TTS（クローン）": "日本語は読みが大きく崩れた。",
    "OuteTTS 1.0 1B（クローン）": "新しい参照音声では音声の終わりが出ず止まらなくなったので、前の参照音声（音割れあり）での値。",
    "Style-Bert-VITS2 JP-Extra": "声と自然さは学習したモデルで変わる。ここの値は例の声（JVNV）のもの。",
    "GPT-SoVITS v2ProPlus（クローン）": "学習なしで声を真似られる。1 文 約 1 秒かかるが、逐次に作れるので最初の声は 約 220 ms で出る。",
    "Qwen3-TTS 1.7B VoiceDesign（声を文章で指定）": "audio.cpp は最初の声が出るのが特に早い（28 ms）が、100 文中 2 文で音声が止まらず 20〜40 秒続いた。CrispASR では起きなかった。",
    "Qwen3-TTS 1.7B CustomVoice（Ono_Anna）": "audio.cpp は、100 文中 1 文（「こんにちは。」）で音声が止まらず 20 秒続いた。読みの CER の悪さは、ほとんどこの 1 文のため。",
    "Kitten TTS 2 Mini（付属の声 Yuki）": "GPU では、自然さの推定値が 3.9 と高いわりに速い。元の Kitten TTS 2（1.6）より自然さの推定値がずっと高いのは、声の違いも大きい。",
    "Pokka 1.0（付属の声 ja-f）": "Mini より自然さの推定値が少し高いが、CPU では 1 文 0.5 秒以上かかる。",
    "Pokka Mini（付属の声 ja-f）": "CPU だけで、最初の声まで 約 30 ms。GPU（WebGPU）にしても、1 文の時間はあまり変わらない。",
    "Pokka（クローン）": "Mini でも声はよく似る。参照音声を使うときの最初の声は、逐次では測っていない。",
    "Hojo-TTS-Light-V2-ja（クローン）": "拡散の回数で音質が大きく変わる。既定の 1 回は声がぼやけて自然さの推定値が低いが、4 回にすると大きく上がり、読みも正確になる。GPU の最初の声は 4 回でも 7 ms しか遅くならない。CPU 用の ONNX は 1 回だけ。",
    "mame-tts（付属の声）": "chibi-tts をもとにした非公式の派生。1 文を作り終えるのは chibi-tts より遅いが、逐次に作れるので、最初の声は全構成で最も早い。",
    "kome-tts（付属の声 mio）": "chibi-tts の声 mio をさらに小さくした非公式の派生。自然さの推定値は、元の chibi-tts の mio と同じくらい。",
    "KotoLite（JVNV の F1 の声）": "BERT を使わない Style-Bert-VITS2 の軽量版。CPU では元の Style-Bert-VITS2 より速く、読みも正確。",
    "Kitten TTS 2": "audio.cpp で 3 倍以上速くなり、読みの正確さは同じ。",
    "LFM2.5-Audio-1.5B-JP（TTS）": "audio.cpp で約 6 倍速くなる。声は選べない。",
    "Ming-3.0-tts 0.5B（クローン）": "読みとクローンは正確だが、作るのに音声の長さと同じくらいの時間がかかる。",
    "Sarashina2.2-TTS（クローン）": "読みが正確で、声の近さも高い。公式の PyTorch は 1 文 3 秒以上かかるが、言語モデルだけを llama.cpp に替えると、質は同じまま 4 倍以上速くなる。残りの時間の多くは、音を作る部分（PyTorch）。非商用。",
    "Phonon 40M ja（付属の声）": "CPU だけで、最初の声が出るのが全構成で最も早い部類。RAM も 0.3 GB と少ない。非商用で、声は付属の 1 つ。",
    "chibi-tts（付属の声）": "CPU だけで、1 文を作り終えるのが Koyori-TTS と並んで最も速い。自然さの推定値は低めで、声 mio はさらに低い。公式の chibi-runtime はブラウザ用の WebAssembly で、1 スレッドだけで動き、RAM が最も少ない。",
    "Koyori-TTS 2.0（付属の声）": "CPU 1 スレッドだけで、1 文を作り終えるのが最も速い部類。読みは正確だが、自然さの推定値は低い。",
    "Pocket TTS ja（CC BY 版・声 female_03）": "CPU だけで動き、最初の声が出るのが早い。24 層より 6 層のほうが速く、自然さの推定値も高い。",
}
TOL = 0.015  # 精度が落ちたとみなす CER の差（先頭の構成と比べる）


def _fastest(cands: list[tuple[str, float | None, float | None]], ref: float | None) -> tuple[str, float] | None:
    """(実行系, ms, CER) から、CER が ref +TOL 以内で最も速いもの。"""
    ok = [(t, n) for n, t, c in cands if t is not None and (c is None or ref is None or c - ref <= TOL)]
    return (min(ok)[1], min(ok)[0]) if ok else None


def _worst_gap(name: str, ref: str) -> float:
    """4 つの評価データの中で、先頭の構成より CER が最も悪くなった差（両方で測ったものだけ）。"""
    gaps = [0.0]
    for ds in ("fleurs-ja", "reazonspeech-test", "cv8-ja", "magichub-conv"):
        a, b = load(ds, f"{name}.json"), load(ds, f"{ref}.json")
        if a and b:
            gaps.append(a["corpus_cer_kana"] - b["corpus_cer_kana"])
    return max(gaps)


def _short_rt(label: str) -> str:
    return re.split(r"（| v\d+\.\d| cfc30b04", label)[0]


def _t(v: float) -> str:
    return f"{v / 1000:.1f} 秒" if v >= 1000 else f"{int(v + 0.5)} ms"


def _conclusion(gpu, cpu, note: str, many: bool) -> str:
    if gpu and cpu and gpu[0] == cpu[0]:
        x = [f"GPU・CPU とも {gpu[0]}（{_t(gpu[1])}・{_t(cpu[1])}）"]
    else:
        x = [f"{d} は {r}（{_t(v)}）" for d, b in (("GPU", gpu), ("CPU", cpu)) if b for r, v in [b]]
    auto = ("精度が落ちない中で最も速いのは、" if many else "") + "、".join(x) + ("。" if x else "")
    return f"**{auto}** {note}".strip()


def _overview(rows: list[tuple]) -> list[str]:
    f = lambda b: "—" if not b else f"{b[0]}（{_t(b[1])}）"  # noqa: E731
    return ["| モデル | GPU で最速 | CPU で最速 |", "|---|---|---|", *(f"| {m} | {f(g)} | {f(c)} |" for m, g, c in rows), ""]


def asr_table() -> str:
    out, over = [], []
    for model, rows in ASR_GROUPS:
        out += [f"### {model}\n"]
        res = []
        for n, lab, note in rows:
            g, c = load("timing_gpu", f"{n}.json"), load("timing_cpu", f"{n}.json")
            res.append((runtime_label(n, lab, g, c), g, c, n, note))
        val = lambda d, k: d.get(k) if d else None  # noqa: E731
        ref = val(res[0][1] or res[0][2], "corpus_cer_kana")
        keep = [r for r in res if _worst_gap(r[3], rows[0][0]) <= TOL]  # 4 つの評価データのどれかで精度が落ちるものは除く
        gpu, cpu = (_fastest([(_short_rt(r[0]), val(r[i], "mean_ms"), val(r[i], "corpus_cer_kana")) for r in keep], ref) for i in (1, 2))
        over.append((model, gpu, cpu))
        out += [_conclusion(gpu, cpu, ASR_NOTE.get(model, ""), len(rows) > 1) + "\n",
                "| 実行系 | GPU ms | CPU ms | CER | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |", "|---|---:|---:|---:|---:|---:|---:|---|"]
        for label, g, c, name, note in res:
            m = load("mem_gpu", f"{name}.json") or g or c
            out.append(f"| {label} | {ms(g)} | {ms(c)} | {cer(g or c)} | {load_s(m)} | {mem(m, 'gpu_mem_mb')} | {mem(m, 'ram_mb')} | {_marks(note, g)} |")
        out.append("")
    return "\n".join([*_overview(over), *out])


def _first_voice(st: dict | None, d: dict | None) -> str:
    """最初の声まで。ストリーミングを測っていない構成は、1 文を作り終えたときに届くので、1 文の時間の中央値に ＊ を付ける。"""
    if st:
        return ms(st, "p50_first_voice_ms")
    d = d or {}
    synth = [r["synth_s"] for r in d.get("speed_rows") or d.get("rows", []) if r.get("synth_s")]
    return f"{int(statistics.median(synth) * 1000 + 0.5)} ＊" if synth else "—"


def tts_table() -> str:
    out, over = [], []
    for model, rows in TTS_GROUPS:
        clone = "クローン" in model
        out += [f"### {model}\n"]
        res = []
        for name, label, note in rows:
            d = None if name in TTS_CPU_ONLY else load("tts", f"{name}.json")
            c = load("tts", f"{TTS_CPU_NAME.get(name, name + '-cpu')}.json")
            res.append((name, runtime_label(name, label, d, c), note, d, c))
        val = lambda d, k: d.get(k) if d else None  # noqa: E731
        # TTS は元の実装を測っていないモデルがあるので、最も正確な構成と比べる
        # 20 文だけの構成があるときは、100 文の構成どうし（100 文）と、全構成（先頭の 20 文）の両方で比べる
        full = [d for r in res for d in r[3:5] if d and len(d.get("rows", [])) > 20 and d.get("corpus_cer_kana") is not None]
        ref = min((d["corpus_cer_kana"] for d in full), default=None)
        ref20 = min((d["corpus_cer_kana_first20"] for r in res for d in r[3:5] if d and d.get("corpus_cer_kana_first20") is not None), default=None)
        # 読みが大きく崩れるモデル（CER 0.15 以上）では、わずかな CER の差で遅いほうを選ばないよう、1 割までの差は同じとみなす
        lim, lim20 = (None if x is None else x + max(TOL, 0.1 * x) for x in (ref, ref20))

        def worse(d: dict | None) -> bool:
            c20 = val(d, "corpus_cer_kana_first20")
            return (d in full and d["corpus_cer_kana"] > lim) or (len(full) < sum(d is not None for r in res for d in r[3:5]) and c20 is not None and c20 > lim20)

        gpu, cpu = (_fastest([(_short_rt(r[1]), val(r[i], "mean_synth_ms"), 1.0 if worse(r[i]) else 0.0) for r in res], 0.0) for i in (3, 4))
        over.append((model, gpu, cpu))
        sim_h, sim_l = ((" 話者の近さ |", "---:|") if clone else ("", ""))
        out += [_conclusion(gpu, cpu, TTS_NOTE.get(model, ""), len(rows) > 1) + "\n",
                f"| 実行系 | GPU 1 文 ms | CPU 1 文 ms | 最初の声 ms | 読みの CER | UTMOS |{sim_h} RTF | 読み込み 秒 | GPU メモリ GB | RAM GB | 注 |",
                f"|---|---:|---:|---:|---:|---:|{sim_l}---:|---:|---:|---:|---|"]
        for name, label, note, d, c in res:
            m = load("mem_tts", f"{name}.json") or (c if name in TTS_CPU_ONLY else None)
            q = load("tts_quality", f"{name}.json") or load("tts_quality", f"{TTS_CPU_NAME.get(name, name)}.json")
            st = load("tts_stream", f"{name}.json")
            rtf = "—" if not d or d.get("rtf") is None else f"{d['rtf']:.3f}"
            sim = (f" {q['mean_spk_sim']:.2f} |" if q and q.get("mean_spk_sim") is not None else " — |") if clone else ""
            out.append(f"| {label} | {ms(d, 'mean_synth_ms')} | {ms(c, 'mean_synth_ms')} | {_first_voice(st, c if name in TTS_CPU_ONLY else d)} | {cer(d or c)} | "
                       f"{'—' if not q else format(q['mean_utmos'], '.2f')} |{sim} {rtf} | {load_s(m)} | {mem(m, 'gpu_mem_mb')} | {mem(m, 'ram_mb')} | {_marks(note, d, c)} |")
        out.append("")
    return "\n".join([*_overview(over), *out])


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
    ("Haas-ja v1.5", [("haas-ja-v1.5-stream", "haas-asr（160 ms・GPU）", "haas-ja-v1.5", "真のストリーミング。右に 0.64 秒待つ"),
                      ("haas-ja-v1.5-onnx-stream", "onnxruntime（公式・int8・CPU）", "", "真のストリーミング。右に 0.64 秒待つ"),
                      ("speechcpp-haas-ja-v1.5-chunk80", "speech.cpp v0.20.0（Vulkan）", "", "真のストリーミング（80 ms ずつ）"),
                      ("speechcpp-haas-ja-v1.5-chunk160", "speech.cpp v0.20.0（Vulkan）", "", "真のストリーミング（160 ms ずつ）")]),
    ("TinyASR ja", [("tinyasr-ja-stream", "tinyasr（公式・int4・CPU）", "", "真のストリーミング")]),
    ("chibi-asr-v2", [("chibi-asr-v2-stream", "PyTorch（公式・CPU）", "", "真のストリーミング（320 ms ずつ・ビーム幅 8）"),
                      ("chibi-asr-v2-stream-greedy", "PyTorch（公式・CPU）", "", "真のストリーミング（320 ms ずつ・貪欲法）")]),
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
            out.append(f"| {model} | {runtime_label(name, label, d)} | {d['p50_final_lag_ms']:.0f} / {d['p95_final_lag_ms']:.0f} "
                       f"| {d['partial_before_end'] * 100:.0f}% | {cer(d)} | {ms(off)} | {note} |")
    return "\n".join(out) + "\n"


# 実行系がサーバーの中でストリーミングする構成の、方式の説明（JSUT の表の「方式」の欄）
STREAM_HOW = {n: note for _, rows in STREAM_ASR for n, _, _, note in rows}
# 疑似ストリーミングで、CPU と GPU の両方を測った構成
APP_LABEL = {"haas-ja-v1.5-onnx": "onnxruntime（公式・int8・CPU）", "speechcpp-haas-ja-v1.5": "speech.cpp v0.20.0（Vulkan）", "tinyasr-ja": "tinyasr（公式・int4・CPU）",
             "chibi-asr-v2": "PyTorch（公式・GPU）", "chibi-asr-v2-cpu": "PyTorch（公式・CPU）", "speechcpp-chibi-asr-v2": "speech.cpp v0.21.0（Vulkan）", "hkomi-nano-ja": "transformers（PyTorch）",
             "haas-ja-ternary": "三値圧縮版（PyTorch）", "haas-ja-v1.5": "haas-asr", "haas-ja-v1.5-q4": "4bit 圧縮版（PyTorch）",
             "haas-ja-v1.5-ternary": "三値圧縮版（PyTorch）", "fun-asr-mlt-nano": "funasr（PyTorch）", "klab-asr": "NeMo", "kanaria": "公式の onnxruntime（q8・CPU）", "kanaria-gpu": "公式の onnxruntime（fp32・GPU）",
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
        src = load("asr_stream_jsut", p.name) or {}
        if src.get("device") != "cpu" and not src.get("clock_locked"):
            how += "（クロック固定前）"
        label = APP_LABEL.get(base) or STREAM_LABEL.get(base) or (runtime_label(base, "", src) if base.split("-", 1)[0] in RT else base)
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
            note = note if name in TTS_CPU_ONLY else _marks(note, d)
            out.append(f"| {model} | {runtime_label(name, label, d)} | {ms(d, 'p50_first_chunk_ms')} | "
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
    PAGE.write_text(text, encoding="utf-8", newline="\n")
    print("wrote", PAGE.relative_to(REPO))


if __name__ == "__main__":
    main()
