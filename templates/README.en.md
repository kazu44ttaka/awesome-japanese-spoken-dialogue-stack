# Awesome Japanese Spoken Dialogue Stack

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

ASR, TTS and LLMs for Japanese spoken dialogue systems, all measured on one PC. [日本語](README.md)

- [Speed, accuracy and memory](benchmarks/2026-11-runtimes.md) of the same model across runtimes
- Latency that matters in dialogue, such as end of speech to text
- [Apps](apps/README.md) to try every measured configuration

[Picks](#quick-picks) · [Updates](#updates) · [ASR](#asr) · [TTS](#tts) · [LLM](#llm) · [Dialogue](#spoken-dialogue) · [Runtimes](#runtimes) · [Try it](#try-it) · [Benchmarks](#benchmarks)

## Quick picks

Models nearer the top left are both faster and better.

<!-- plot:asr-gpu -->

<!-- plot:asr-cpu -->

<!-- plot:tts-gpu -->

<!-- plot:tts-cpu -->

**Treat TTS naturalness (UTMOS) as a rough guide only.** It comes from a predictor trained on English that can miss clipping, and for voice-cloning models it depends heavily on the voice being cloned ([details](benchmarks/README.md#比べるときの注意), in Japanese). TTS models with a reading CER above 0.05 are left out of the plots.

| Goal | Models (runtime) and rough numbers |
|---|---|
| Fast, accurate ASR on GPU | KLab-ASR v1.0 (speech.cpp, non-commercial): 40 ms per utterance, strong on conversation<br>Haas-ja v1.5 (haas-asr): 45 ms per utterance, strong on conversation<br>Parakeet TDT-CTC 0.6B ja (speech.cpp): 42 ms |
| ASR on CPU only | Kanaria v1.0 (sherpa-onnx): 85 ms per utterance<br>ReazonSpeech k2-v2 (sherpa-onnx): 94 ms |
| Casual conversation | Cohere Transcribe 2 (CrispASR): conversation CER 0.086<br>Kanaria v1.0 (sherpa-onnx): 0.087<br>Qwen3-ASR 1.7B (speech.cpp): 0.087 |
| Text while the user speaks | Parakeet TDT-CTC 0.6B ja (speech.cpp, pseudo-streaming): 62 ms from phoneme to text<br>Haas-ja v1.0 (speech.cpp, pseudo-streaming): 94 ms |
| True streaming ASR | Nemotron 3.5 ASR Streaming Japanese, Parakeet (sherpa-onnx): conversation CER 0.097<br>Nemotron 0.6B ja dialogue, DeNA (speech.cpp): 0.126 |
| Fast TTS on GPU | VOICEVOX (voicevox_core): 53 ms per sentence<br>Supertonic 3 (audio.cpp): 91 ms<br>Style-Bert-VITS2: 114 ms |
| Natural-sounding TTS on GPU | Supertonic 3 (audio.cpp): estimated naturalness 4.18, 91 ms per sentence<br>Qwen3-TTS 1.7B (audio.cpp, streaming): 4.04, 161 ms to first audio<br>Irodori-TTS v5 Small PDD 4-step (speech.cpp, w768 decoder): 3.90, 119 ms per sentence |
| TTS on CPU only | chibi-tts (PyTorch): 25 ms per sentence, lower estimated naturalness<br>Phonon 40M ja (ptts, non-commercial): 24 ms to first audio<br>Pocket TTS ja (pocket-tts): 47 ms to first audio<br>Irodori-TTS v5 Small MF (irodori-cpu): 248 ms per sentence, with voice cloning<br>VOICEVOX (voicevox_core): ~500 ms per sentence |
| Voice cloning | Irodori-TTS v5 Small PDD 4-step (speech.cpp, w768 decoder): 66 ms to first audio, 119 ms per sentence<br>Qwen3-TTS 1.7B (audio.cpp): 161 ms |
| Voice from a description | Qwen3-TTS 1.7B VoiceDesign (audio.cpp): 25 ms to first audio<br>Irodori-TTS v5 Small (speech.cpp): 531 ms |
| Fast first LLM reply | ELYZA-Shortcut 7B (LM Studio): 29 ms to first token<br>LFM2.5 1.2B JP (LM Studio): 38 ms |

## Updates

**2026-12-19**
- ASR: added chibi-asr (Simulacra)
- TTS: added chibi-tts (Simulacra)
- ASR: added Haas-ja v1.5 and its unofficial 4-bit and ternary compressions
- ASR: re-measured the speed of models that run in their own environment (e.g. Kanaria on GPU 57 → 53 ms)

**2026-12-17**
- TTS: re-measured the voice-cloning models with an unclipped reference voice
- Added speed vs quality plots
- TTS: added DeNA's Irodori-TTS v5 Small PDD and its lighter decoders (PyTorch, speech.cpp 0.19.0); measured Irodori v5 MF on the CPU-only irodori-cpu
- TTS: added Sarashina2.2-TTS
- ASR: added a ternary compression of Haas-ja v1.0

**2026-12-16**
- ASR: added KLab-ASR v1.0; measured Kanaria v1.0 on speech.cpp too
- TTS: added Phonon 40M ja
- Runtimes: re-measured CrispASR 0.8.60, which fixes Haas-ja accuracy and runs Cohere and Qwen3-ASR ~15% faster on GPU

**2026-12-15**
- Rewrote the README and model details for readability
- ASR: measured Kanaria v1.0 on GPU and with pseudo-streaming; corrected the CPU time of Parakeet CTC 1.1B ja (CrispASR)
- ASR: added phoneme-to-text latency to the table, including Fun-ASR-MLT-Nano
- TTS: scores now follow the same rule as ASR, the fastest runtime without an accuracy loss; filled the missing first-audio times
- Examples: added minimal TTS scripts and Kanaria v1.0 for ASR

**2026-12-12**
- ASR: added Kanaria v1.0, Nemotron 3.5 ASR Streaming Japanese (Parakeet) and parakeet-ja-fazon
- TTS: added Irodori-TTS v5 Small MF; measured v5 Small on speech.cpp

**2026-12-08**
- ASR: added Cohere Transcribe 2 and Nano, DeNA's three dialogue models and Moonshine Streaming ja
- TTS: added Irodori-TTS v5 Small, Pocket TTS ja and Ming-3.0-tts; measured VOICEVOX streaming
- LLM: added LLM-jp-4.1 8B Thinking
- Scoring: Latin letters are now converted to readings; all results rescored

**2026-11-23**
- Shortened the README and moved the full tables to the model details

**2026-11-22**
- Filled gaps: CPU speed, conversation accuracy, TTS memory and more
- Runtimes: added Moonshine and Granite 4.1 Plus (CrispASR), and LFM2.5-Audio, Kitten TTS 2 and ZONOS3-Mini (audio.cpp)

**2026-11-21**
- Added two-person conversation accuracy, streaming latency and TTS naturalness
- Added anime-whisper, Style-Bert-VITS2 and GPT-SoVITS
- Marked models trained on a test set's source with †
- Scoring: digits are now converted to readings; all results rescored
- Every measured configuration can be selected in the apps
- Checked all licenses; renamed the repository and licensed it under MIT

**2026-11-18**
- Added the runtime comparison page

**2026-11-17**
- Added CrispASR, audio.cpp and speech.cpp; measured ASR latency separately on GPU and CPU
- Re-measured configurations with wrong settings; added the browser app

**2026-11-16**
- Compared ASR on three public test sets; measured LLM response speed
- Added the microphone ASR app, the TTS app and minimal examples

**2026-11-15**
- First release

See the [changelog](CHANGELOG.md) (in Japanese) for how values changed.

## ASR

Main models, sorted by conversation CER. **[All models and all four test sets →](docs/models.en.md#asr)**

<!-- table:asr -->

- **CER**: character error rate on katakana readings; lower is better. "Conversation" is free two-person talk, "read speech" is FLEURS
- **ms**: time to recognise one utterance (8.5 s on average), on the fastest runtime without an accuracy loss
- **Phoneme→text**: median time from the end of a phoneme until its text appears while the user is still speaking, with the method in the next column (pseudo: re-recognised every 0.25 s); — means not measured ([method](benchmarks/2026-11-runtimes.md#ストリーミング), in Japanese)
- **Streaming**: "pseudo" re-recognises short segments; — means not measured
- **Bold** is the best of all models. Do not read small gaps as a ranking ([caveats](benchmarks/README.md#比べるときの注意), in Japanese)

## TTS

Main models, sorted by time per sentence. **[All models →](docs/models.en.md#tts)**

<!-- table:tts -->

- **ms/sentence**: mean over 20 sentences. **First audio**: median time until speech starts; ＊ means no streaming, so it arrives when the whole sentence is done
- **Reading CER**: ASR error on the synthesised audio. **UTMOS**: estimated naturalness (1-5; trained on English, so a rough guide only; see [caveats](benchmarks/README.md#比べるときの注意), in Japanese)

## LLM

For knowledge and reasoning see the [Nejumi](https://wandb.ai/llm-leaderboard/nejumi-leaderboard4/reports/Nejumi-LLM-Leaderboaed-4--VmlldzoxNDQyMzkxMA) and [Swallow](https://swallow-llm.github.io/swallow-leaderboard-v2.en.html) leaderboards; only response speed is measured here. **[Notes →](docs/models.en.md#llm)**

<!-- table:llm -->

## Spoken dialogue

<!-- table:dialog -->

## Runtimes

| Runtime | Strength | For |
|---|---|---|
| [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) | Fast on CPU (ONNX, int8) | ASR, TTS, VAD |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper) | Fast Whisper (CTranslate2) | ASR |
| [CrispASR](https://github.com/CrispStrobe/CrispASR) | Supports many models (C++, ggml) | ASR, TTS |
| [audio.cpp](https://github.com/0xShug0/audio.cpp) | CUDA and streaming (C++, ggml) | ASR, TTS |
| [speech.cpp](https://github.com/nyosegawa/speech.cpp) | Vulkan GPU on Windows (C++, ggml) | ASR, TTS |
| [llama.cpp](https://github.com/ggml-org/llama.cpp), [LM Studio](https://lmstudio.ai) | GGUF LLMs | LLM |

Setup: [docs/runtimes.md](docs/runtimes.md) (in Japanese).

## Try it

- [apps/](apps/README.md): a microphone ASR app and a TTS app (desktop and browser)
- Minimal examples: [ASR](examples/asr/README.md) (transcribe one WAV file), [TTS](examples/tts/README.md) (save one sentence as WAV)

## Benchmarks

Pages are in Japanese.

- [Runtime comparison](benchmarks/2026-11-runtimes.md)
- ASR: [accuracy](benchmarks/asr/2026-11-3sets.md) · [latency](benchmarks/asr/2026-11-timing.md)
- TTS: [speed and reading accuracy](benchmarks/tts/2026-11-tts.md)
- LLM: [response speed](benchmarks/llm/2026-11-lmstudio.md)
- [Methods, test machine and caveats](benchmarks/README.md)

## Contributing and license

- See [CONTRIBUTING.md](CONTRIBUTING.md). Tables are generated from `data/models.toml`; do not edit the README
- This repository is [MIT](LICENSE); listed models and datasets follow their own licenses
- The commercial column is a guide checked on official pages, not legal advice

Related: [MaAI-SDS](https://github.com/MaAI-Kyoto/MaAI-SDS), a spoken dialogue system integrating many of these models.
