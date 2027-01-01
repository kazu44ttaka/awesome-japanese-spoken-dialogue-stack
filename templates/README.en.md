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
| Fast, accurate ASR on GPU | KLab-ASR v1.0 (speech.cpp, non-commercial): 43 ms per utterance, strong on conversation<br>Haas-ja v1.5 (haas-asr): 46 ms, strong on conversation<br>Parakeet TDT-CTC 0.6B ja (speech.cpp): 47 ms |
| ASR on CPU only | Kanaria v1.0 (sherpa-onnx): 72 ms per utterance<br>ReazonSpeech k2-v2 (sherpa-onnx): 80 ms<br>Haas-ja v1.5 (official ONNX): 115 ms |
| Casual conversation | Cohere Transcribe 2 (CrispASR): conversation CER 0.086<br>Kanaria v1.0 (sherpa-onnx): 0.087<br>Qwen3-ASR 1.7B (speech.cpp): 0.087 |
| Text while the user speaks | Parakeet TDT-CTC 0.6B ja (speech.cpp, pseudo-streaming): 69 ms from phoneme to text (42 ms for DeNA's dialogue version)<br>Haas-ja v1.0 (speech.cpp, pseudo-streaming): 102 ms<br>TinyASR ja (tinyasr, CPU only, GPL-3.0): 87 ms with true streaming, weak on conversation |
| Accurate true-streaming ASR | Haas-ja v1.5 (official ONNX, CPU): conversation CER 0.090, ~1 s from phoneme to text<br>Nemotron 3.5 ASR Streaming Japanese, Parakeet (sherpa-onnx): 0.097, ~0.6 s |
| Fast TTS on GPU | VOICEVOX (voicevox_core): 51 ms per sentence<br>Kitten TTS 2 Mini (kittenml): 71 ms<br>Supertonic 3 (audio.cpp): 79 ms<br>Style-Bert-VITS2: 112 ms |
| Natural-sounding TTS on GPU | Supertonic 3 (audio.cpp): estimated naturalness 4.15, 79 ms per sentence<br>Qwen3-TTS 1.7B (audio.cpp, streaming): 3.99, 120 ms to first audio<br>Kitten TTS 2 Mini (kittenml): 3.90, 71 ms per sentence<br>Irodori-TTS v5 Small PDD 4-step (speech.cpp, w768 decoder): 3.86, 146 ms per sentence |
| TTS on CPU only | Koyori-TTS 2.0 (koyori-tts, 1 thread): 23 ms per sentence, low estimated naturalness<br>chibi-tts (PyTorch): 23 ms per sentence, fairly low estimated naturalness<br>mame-tts (Node.js, 1 thread): 7 ms to first audio, fairly low estimated naturalness<br>Phonon 40M ja (ptts, non-commercial): 21 ms to first audio<br>Pokka Mini (pokka-tts): 31 ms to first audio, can clone voices<br>Pocket TTS ja (pocket-tts): 40 ms to first audio<br>Irodori-TTS v5 Small PDD 4-step (irodori-cpu, w768 decoder): 140 ms per sentence, natural, with voice cloning<br>VOICEVOX (voicevox_core): ~460 ms per sentence |
| Voice cloning | Irodori-TTS v5 Small PDD 4-step (speech.cpp, w768 decoder): 80 ms to first audio, 146 ms per sentence; 140 ms on CPU alone with irodori-cpu<br>Qwen3-TTS 1.7B (audio.cpp): 120 ms to first audio<br>Pokka Mini (pokka-tts, WebGPU): 122 ms per sentence |
| Voice from a description | Qwen3-TTS 1.7B VoiceDesign (audio.cpp): 28 ms to first audio (occasionally runs on)<br>Irodori-TTS v5 Small PDD 4-step (speech.cpp, w768 decoder): 81 ms to first audio, 149 ms per sentence |
| Fast first LLM reply | ELYZA-Shortcut 7B (LM Studio): 29 ms to first token<br>LFM2.5 1.2B JP (LM Studio): 38 ms |

## Updates

**2027-01-01**
- ASR: added chibi-asr-v2 (Simulacra). 25M parameters, conversation CER 0.096 (0.207 for the previous version)
- ASR: added hKomi Transcribe Nano ja (a Japanese fine-tune of Cohere Transcribe 2 Nano)
- TTS: measured Irodori-TTS v5 Small PDD with the voice described in text (149 ms per sentence). It replaces Irodori-TTS v5 Small (833 ms) in the picks

**2026-12-28**
- TTS: added Kitten TTS 2 Mini, Pokka 1.0 / Mini, Hojo-TTS-Light-V2-ja, mame-tts, kome-tts and KotoLite
- ASR: added parakeet-ctc-0.6b-ja-far-field (SONATSUKI, for distant microphones)
- Runtimes: re-measured with audio.cpp 0.9.9 and CrispASR 0.8.61. With audio.cpp, Supertonic 3 went from 103 to 79 ms and Fish Audio S2 Pro from 2.1 to 1.7 s. With CrispASR, Whisper large-v3-turbo on CPU went from 10.5 to 6.9 s
- Result tables now show the runtime version each value was measured with
- Filled gaps in the lists: LFM2.5-Audio as ASR, missing runtimes for Kanaria and Irodori PDD, and memory and load times for ReazonSpeech k2-v2 and others

**2026-12-27**
- Re-measured every speed (GPU, CPU, streaming) under the same conditions. GPU clocks are now locked, so heavy models read 10-40% slower than before
- TTS now uses 100 sentences instead of 20, with reading CER and naturalness re-scored
- TTS: measured Irodori-TTS v5 Small PDD on the CPU-only irodori-cpu (82-201 ms per sentence)
- ASR: added TinyASR ja and the official ONNX build of Haas-ja v1.5 (115 ms per utterance on CPU)
- TTS: added Koyori-TTS 2.0 (23 ms per sentence on one CPU thread)
- Dialogue: added Euphon VAD-R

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
- **ms**: time to recognise one utterance (8.5 s on average), on the fastest runtime without an accuracy loss. GPU values are measured with locked clocks, so everyday use without the lock can be faster ([details](benchmarks/README.md#gpu-のクロックの固定), in Japanese)
- **Phoneme→text**: median time from the end of a phoneme until its text appears while the user is still speaking, with the method in the next column (pseudo: re-recognised every 0.25 s); — means not measured ([method](benchmarks/2026-11-runtimes.md#ストリーミング), in Japanese)
- **Streaming**: "pseudo" re-recognises short segments; — means not measured. Haas-ja v1.5 also supports true streaming (the table value is pseudo)
- **Bold** is the best of all models. Do not read small gaps as a ranking ([caveats](benchmarks/README.md#比べるときの注意), in Japanese)

## TTS

Main models, sorted by time per sentence. **[All models →](docs/models.en.md#tts)**

<!-- table:tts -->

- **ms/sentence**: mean time per sentence (100 sentences; 20 for those taking ~3 s or more each). GPU clocks are locked, as for ASR. **First audio**: median time until speech starts; ＊ means no streaming, so it arrives when the whole sentence is done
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
| [irodori-cpu](https://github.com/nyosegawa/irodori-cpu) | Fast Irodori-TTS v5 on CPU alone (C++; build it yourself on Windows) | TTS |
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
