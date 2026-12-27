"""ASR の 1 発話の処理時間だけを測る。続けて呼ぶときと、間をあけて呼ぶときの両方。

    .venv-haas/Scripts/python.exe benchmarks/asr/scripts/time_asr.py --backend haas-ja-v1.5 --device cuda \
        --audio timing100.npz --out data/results/speed/asr_gpu/haas-ja-v1.5.json

専用の環境が要るモデルは、その環境の Python で直接動かす（別プロセスの受け渡しを時間に入れない）。採点用の
パッケージが無い環境でも動くように、音声は 16 kHz の float32 を並べた .npz で渡し、認識結果はそのまま残す。

- mean_ms など：100 発話を続けて認識したとき
- gap_mean_ms など：1 つおきの発話を、前の認識が終わって --gap 秒たってから認識したとき（対話での呼び方に近い。
  間があくと GPU のクロックが下がり、続けて呼ぶより遅くなる）。この間は GPU のメモリを見に行かない
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))


def stats(ms: list[float], prefix: str = "") -> dict:
    s = sorted(ms)
    return {f"{prefix}count": len(s), f"{prefix}mean_ms": round(sum(s) / len(s), 1), f"{prefix}p50_ms": s[len(s) // 2],
            f"{prefix}p95_ms": s[min(len(s) - 1, int(0.95 * len(s)))], f"{prefix}worst_ms": s[-1]}


def make(name: str, device: str, threads: int):
    """eval_asr.py と同じ作り方（ストリーミングのモデルは create_streaming）。"""
    from asrkit import backends as B
    from runtimes.catalog import APP_STREAMING_ASR

    if name in APP_STREAMING_ASR:  # アプリではストリーミングで使う構成も、ここでは発話全体を一度に渡して測る
        from runtimes.servers import create_asr

        runtime, _, key = name.partition("-")
        return create_asr(runtime, key, device=device, threads=threads)

    info = B.BACKENDS.get(name)
    if info is not None and info.streaming:
        config = None
        if name == "nemotron-nemo":
            config = B.load_config()
            config.setdefault("nemotron_nemo", {})["device"] = device
        return B.create_streaming(name, threads=threads, config=config, device=device)
    return B.create(name, device=device, threads=threads)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required=True)
    ap.add_argument("--audio", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--gap", type=float, default=2.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    z = np.load(args.audio)
    audios = [z[k] for k in sorted(z.files)]
    if args.limit:
        audios = audios[: args.limit]
    if args.device == "cpu":
        try:
            import torch

            torch.set_num_threads(args.threads)
        except ImportError:
            pass
    from runtimes.memwatch import MemWatch, _set_high_qos, high_qos_tree

    try:
        import psutil  # noqa: F401

        watch = MemWatch().start()
    except ImportError:
        watch = None
        if sys.platform == "win32":
            _set_high_qos(os.getpid())
    t = time.perf_counter()
    rec = make(args.backend, args.device, args.threads)
    load_s = time.perf_counter() - t
    if type(rec).__name__ == "VenvASR":
        raise SystemExit("Error: 別の環境の子プロセスになっている。その環境の python で動かす")
    if args.device.startswith("cuda") and str(getattr(rec, "device", args.device)) == "cpu":
        raise SystemExit("Error: GPU を指定したのに CPU で動いている。GPU 用の環境の python で動かす")
    for a in audios[: args.warmup]:
        rec(a)

    def timed(a):
        t0 = time.perf_counter()
        text = rec(a)
        return round((time.perf_counter() - t0) * 1000, 1), text

    ms, hyp = zip(*(timed(a) for a in audios))
    mem = watch.stop() if watch else {}
    if watch:
        high_qos_tree()
    gap_ms = []
    for a in audios[::2] if args.gap else []:
        time.sleep(args.gap)
        gap_ms.append(timed(a)[0])
    out = {"backend": args.backend, "device": getattr(rec, "device", args.device), "asked_device": args.device,
           "threads": args.threads if args.device == "cpu" else None, "precision": getattr(rec, "precision", None),
           "load_s": round(load_s, 1), **mem, **stats(list(ms)),
           "mean_audio_s": round(sum(len(a) for a in audios) / 16000 / len(audios), 2),
           "gap_s": args.gap, **(stats(gap_ms, "gap_") if gap_ms else {}),
           "measured_at": time.strftime("%Y-%m-%d %H:%M"), "ms": list(ms), "gap_ms": gap_ms, "hyp": list(hyp)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k not in ("ms", "gap_ms", "hyp")}, ensure_ascii=False), flush=True)
    if hasattr(rec, "close"):
        rec.close()


if __name__ == "__main__":
    main()
