"""TTS エンジンで同じ文を 1 文ずつ合成し、時間と音声を保存する（ttskit を使う。デモアプリと同じ読み込み方）。

    python benchmarks/tts/scripts/bench_tts.py --engine aivisspeech --voice 888753760
    python benchmarks/tts/scripts/bench_tts.py --engine kitten          # 声を省くと最初の声

測る前に、測る文に含まれない 2 文でウォームアップする（同じ文を続けて合成すると速くなるエンジンがあるため）。
- mean_synth_ms など：続けて合成したとき
- gap_mean_synth_ms など：1 つおきの文を、前の合成が終わって --gap 秒たってから合成したとき（対話での呼び方に近い）
最初の 20 文の平均が --slow-sec 秒を超えるエンジンは、20 文（間をあけるほうは 10 文）で止める。
結果は data/results/tts/<名前>.json、音声は data/tts_out/<名前>/ に書く（--out-dir・--audio-dir で変えられる）。
読み間違いの検査（ASR で書き起こして CER を見る）は score_tts.py で、合成とは別に行う
（合成中に ASR が GPU を使って時間がずれないように）。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TTSKIT_REF_VOICE", "bench")  # 測定用の参照音声（data/voices/README.md）
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from ttskit.backends import create, load_config  # noqa: E402


# ウォームアップの文（測る文には含めない）
WARMUP = ["ただいまマイクの試験をしています。", "本日は、声の準備のために短い文を読み上げます。"]


def read_sentences(path: Path) -> list[str]:
    """1 行 1 文の .txt か、text の列がある .tsv を読む。"""
    lines = [x for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    if path.suffix == ".tsv":
        col = lines[0].split("\t").index("text")
        return [x.split("\t")[col].strip() for x in lines[1:]]
    return [x.strip() for x in lines]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--voice", default=None, help="声の ID（省くと最初の声）")
    ap.add_argument("--name", default=None, help="結果の名前（省くとエンジン名）")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="エンジンの設定を上書きする（例: --set acceleration=CPU）")
    ap.add_argument("--sentences", type=Path, default=REPO / "benchmarks" / "tts" / "sentences_ja_100.tsv")
    ap.add_argument("--gap", type=float, default=2.0, help="間をあけて測るときの秒数（0 で測らない）")
    ap.add_argument("--slow-sec", type=float, default=3.0, help="最初の 20 文の平均がこれを超えたら 20 文で止める")
    ap.add_argument("--out-dir", type=Path, default=REPO / "data" / "results" / "tts")
    ap.add_argument("--audio-dir", type=Path, default=REPO / "data" / "tts_out")
    args = ap.parse_args()

    import soundfile as sf

    name = args.name or args.engine
    sentences = read_sentences(args.sentences)
    out_dir = args.audio_dir.resolve() / name
    out_dir.mkdir(parents=True, exist_ok=True)

    from runtimes.memwatch import MemWatch, high_qos_tree

    watch = MemWatch().start()  # GPU のメモリは読み込む前を基準にした増え方の最大、RAM は子プロセスも含めた最大
    t0 = time.perf_counter()
    config = load_config()
    for item in args.set:
        key, value = item.split("=", 1)
        config.setdefault(args.engine, {})[key] = value
    engine = create(args.engine, config)
    if hasattr(engine, "start_engine") and not engine.available():
        # AivisSpeech / VOICEVOX は入っていれば起動する（--set device=cpu なら CPU で、cpu_num_threads を付けて）
        sec = config.get(args.engine, {})
        on_cpu = str(sec.get("device", "")).lower() == "cpu"
        engine.start_engine(use_gpu=not on_cpu, cpu_num_threads=int(sec["cpu_num_threads"]) if sec.get("cpu_num_threads") else None)
    if hasattr(engine, "available") and not engine.available():
        raise SystemExit(f"{args.engine} を使えません")
    voice = args.voice if args.voice is not None else engine.voices()[0][0]
    for s in WARMUP:
        try:
            engine.synthesize(s, voice)
        except RuntimeError as ex:  # 準備の文だけ合成できないモデルがある（OuteTTS）
            print(f"準備の文で失敗: {ex}", flush=True)
    load_s = time.perf_counter() - t0

    rows = []
    for i, text in enumerate(sentences):
        t = time.perf_counter()
        audio, rate = engine.synthesize(text, voice)
        sec = time.perf_counter() - t
        dur = len(audio) / rate if rate else 0.0
        wav = out_dir / f"{i:02d}.flac"
        sf.write(str(wav), audio, rate)
        rows.append({"i": i, "text": text, "synth_s": round(sec, 3), "audio_s": round(dur, 3),
                     "rtf": round(sec / dur, 3) if dur else None, "wav": str(wav.relative_to(REPO)).replace("\\", "/")})
        print(f"{i:02d} {sec * 1000:.0f} ms / {dur:.2f} s | {text}", flush=True)
        if i == 19 and len(sentences) > 20 and sum(r["synth_s"] for r in rows) / 20 > args.slow_sec:
            print("遅いので 20 文で止める", flush=True)
            break
    mem = watch.stop()  # 間をあけて測る間は GPU のメモリを見に行かない
    high_qos_tree()
    gap_ms = []
    for r in rows[::2] if args.gap else []:
        time.sleep(args.gap)
        t = time.perf_counter()
        engine.synthesize(r["text"], voice)
        gap_ms.append(round((time.perf_counter() - t) * 1000, 1))
    if hasattr(engine, "close"):
        engine.close()

    synth = sorted(r["synth_s"] for r in rows)
    total_audio = sum(r["audio_s"] for r in rows)
    summary = {
        "engine": args.engine, "name": name, "voice": voice, "settings": args.set, "load_s": round(load_s, 1), **mem, "count": len(rows),
        "mean_synth_ms": round(1000 * sum(synth) / len(synth), 1),
        "p95_synth_ms": round(1000 * synth[min(len(synth) - 1, int(0.95 * len(synth)))], 1),
        "short_synth_ms": round(1000 * sum(r["synth_s"] for r in rows if len(r["text"]) <= 12) /
                                max(1, sum(1 for r in rows if len(r["text"]) <= 12)), 1),
        "rtf": round(sum(synth) / total_audio, 3) if total_audio else None,
        "gap_s": args.gap, "gap_count": len(gap_ms),
        "gap_mean_synth_ms": round(sum(gap_ms) / len(gap_ms), 1) if gap_ms else None,
        "gap_p95_synth_ms": sorted(gap_ms)[min(len(gap_ms) - 1, int(0.95 * len(gap_ms)))] if gap_ms else None,
        "gap_worst_synth_ms": max(gap_ms) if gap_ms else None,
        "measured_at": time.strftime("%Y-%m-%d %H:%M"), "gap_ms": gap_ms,
        "rows": rows,
    }
    res_dir = args.out_dir
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / f"{name}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("rows", "gap_ms")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
