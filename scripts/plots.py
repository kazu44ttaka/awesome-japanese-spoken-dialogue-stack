"""data/models.toml の値から、速さと質の釣り合いの図（SVG）を作る。build_readme.py から呼ばれる。標準ライブラリだけで動く。

図は docs/img/<名前>-<言語>-<light|dark>.svg。名前を付ける点は、主なモデル（main）と、それより速いものの中で最も良い
モデル（線で結んだもの。誤差の範囲の差は数えない）と、速さと質の両方で上回るモデルが 1 つ以下のもの。ほかは小さい点だけにする。
"""

from __future__ import annotations

import math
from html import escape

W, H = 860, 450
LEFT, RIGHT, TOP, BOTTOM = 62, 24, 92, 58
FONT = "system-ui, -apple-system, 'Segoe UI', 'Noto Sans JP', 'Hiragino Sans', 'Yu Gothic UI', sans-serif"
THEMES = {
    "light": {"bg": "#ffffff", "ink": "#191919", "sub": "#666666", "grid": "#e7e7e7", "line": "#9c9c9c", "ok": "#257de0", "lim": "#f47230"},
    "dark": {"bg": "#191919", "ink": "#efefef", "sub": "#9c9c9c", "grid": "#303030", "line": "#777777", "ok": "#338ced", "lim": "#e76624"},
}
EPS = {"asr": 0.008, "tts": 0.05}  # これより小さい差は誤差とみて、線で結ばない（会話の CER の 95% 区間は ±0.008 ほど）
MAX_READING_CER = 0.05  # これより読みを誤る TTS は、自然さを比べても意味が薄いので図から除く

PLOTS = {
    "asr-gpu": {
        "kind": "asr", "x": "gpu_ms", "xr": (12, 2000), "yr": (0.24, 0.06), "yt": [0.24, 0.20, 0.16, 0.12, 0.08], "yf": "{:.2f}",
        "ja": ("ASR：速さと会話の正確さ（GPU）", "縦：会話の CER（上ほど正確）", "1 発話（平均 8.5 秒）を認識し終えるまで ms（左ほど速い）", "左上ほど、速くて正確"),
        "en": ("ASR: speed vs accuracy on conversation (GPU)", "Vertical: conversation CER (higher is more accurate)",
               "ms to recognise one utterance, 8.5 s on average (left is faster)", "Top left: fast and accurate")},
    "asr-cpu": {
        "kind": "asr", "x": "cpu_ms", "xr": (60, 8000), "yr": (0.24, 0.06), "yt": [0.24, 0.20, 0.16, 0.12, 0.08], "yf": "{:.2f}",
        "ja": ("ASR：速さと会話の正確さ（CPU・8 スレッド）", "縦：会話の CER（上ほど正確）", "1 発話（平均 8.5 秒）を認識し終えるまで ms（左ほど速い）", "左上ほど、速くて正確"),
        "en": ("ASR: speed vs accuracy on conversation (CPU, 8 threads)", "Vertical: conversation CER (higher is more accurate)",
               "ms to recognise one utterance, 8.5 s on average (left is faster)", "Top left: fast and accurate")},
    "tts-gpu": {
        "kind": "tts", "x": "first_voice_ms", "xr": (18, 5000), "yr": (1.4, 4.4), "yt": [1.5, 2.0, 2.5, 3.0, 3.5, 4.0], "yf": "{:.1f}",
        "ja": ("TTS：待ち時間と自然さ（GPU）", "縦：自然さの推定値 UTMOS（上ほど自然）", "最初の声が出るまで ms（左ほど速い）", "左上ほど、速くて自然"),
        "en": ("TTS: latency vs naturalness (GPU)", "Vertical: estimated naturalness, UTMOS (higher is better)", "ms to first audio (left is faster)", "Top left: fast and natural")},
    "tts-cpu": {
        "kind": "tts", "x": "cpu_first_voice_ms", "xr": (5, 20000), "yr": (1.2, 4.4), "yt": [1.5, 2.0, 2.5, 3.0, 3.5, 4.0], "yf": "{:.1f}",
        "ja": ("TTS：待ち時間と自然さ（CPU・8 スレッド）", "縦：自然さの推定値 UTMOS（上ほど自然）", "最初の声が出るまで ms（左ほど速い）", "左上ほど、速くて自然"),
        "en": ("TTS: latency vs naturalness (CPU, 8 threads)", "Vertical: estimated naturalness, UTMOS (higher is better)",
               "ms to first audio (left is faster)", "Top left: fast and natural")},
}
TEXT = {"ja": {"ok": "商用可", "lim": "非商用・条件つき", "small": "小さい点：そのほかのモデル", "line": "線：速さと質の釣り合いが最もよい"},
        "en": {"ok": "Commercial use OK", "lim": "Non-commercial or conditional", "small": "Small dots: other models", "line": "Line: best trade-off"}}


def _num(v) -> float | None:
    return None if v is None or v != v else float(v)


def _points(data: dict, plot: dict, lang: str) -> list[dict]:
    out = []
    for r in data[plot["kind"]]:
        x = _num(r.get(plot["x"]))
        cpu = plot["x"].startswith("cpu_")
        y = _num((r.get("cer") or [None] * 4)[3]) if plot["kind"] == "asr" else _num(r.get("cpu_utmos" if cpu else "utmos"))
        if plot["kind"] == "tts" and not cpu and r.get("cpu_only"):  # 一覧の値が CPU のもの
            continue
        if x is None or y is None or (plot["kind"] == "tts" and (_num(r.get("tts_cer")) or 0) > MAX_READING_CER):
            continue
        name = (r.get("plot_en") or r.get("plot") or r.get("name_en") or r["name"]) if lang == "en" else (r.get("plot") or r["name"])
        if plot["kind"] == "tts" and cpu:
            name = r.get("plot_cpu") or name
        out.append({"x": x, "y": y, "name": name, "main": bool(r.get("main") or (cpu and r.get("plot_cpu"))), "ok": r.get("commercial") == "yes",
                    "show": r.get("plot_label", True)})
    sign = -1 if plot["yr"][0] > plot["yr"][1] else 1
    best = -math.inf
    for p in sorted(out, key=lambda p: (p["x"], -sign * p["y"])):
        p["front"] = sign * p["y"] > best + EPS[plot["kind"]]
        best = sign * p["y"] if p["front"] else best
        p["near"] = sum(q["x"] < p["x"] and sign * q["y"] > sign * p["y"] for q in out) <= 1
    return out


def _width(text: str, size: float) -> float:
    return sum(size * (1.0 if ord(c) > 0x2E7F else 0.34 if c in " .,()-/il|1:" else 0.62 if c.isupper() else 0.56) for c in text)


def _end(p: dict, box: tuple) -> tuple[float, float]:
    """引き出し線の、名前の側の端（名前の枠の中で、点に最も近いところ）。"""
    return min(max(p["px"], box[0]), box[2]), min(max(p["py"], box[1]), box[3])


def _crosses(p: dict, box: tuple, q: dict) -> bool:
    """点 p から名前への引き出し線が、ほかの点 q の上を通るか。"""
    (bx, by), x, y = _end(p, box), p["px"], p["py"]
    n = (bx - x) ** 2 + (by - y) ** 2 or 1.0
    k = min(1.0, max(0.0, ((q["px"] - x) * (bx - x) + (q["py"] - y) * (by - y)) / n))
    return math.hypot(x + k * (bx - x) - q["px"], y + k * (by - y) - q["py"]) < q["r"] + 1


def _cuts(p: dict, box: tuple, other: tuple) -> bool:
    """点 p から名前への引き出し線が、ほかの名前の枠 other を通るか。"""
    (bx, by), x, y = _end(p, box), p["px"], p["py"]
    return any(other[0] < x + (bx - x) * k / 20 < other[2] and other[1] < y + (by - y) * k / 20 < other[3] for k in range(21))


def _place(pts: list[dict], size: float, lines: list[tuple]) -> None:
    """名前の置き場所を、ほかの名前・点・枠と重ならない候補から順に選ぶ（同じ入力なら必ず同じ結果になる）。"""
    dots = [(p["px"] - p["r"] - 2, p["py"] - p["r"] - 2, p["px"] + p["r"] + 2, p["py"] + p["r"] + 2) for p in pts]
    used: list[tuple] = []
    hit = lambda a, b: max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))  # noqa: E731
    gap = lambda b, q: math.hypot(max(b[0] - q["px"], 0, q["px"] - b[2]), max(b[1] - q["py"], 0, q["py"] - b[3])) - q["r"]  # noqa: E731
    for i, p in sorted(((i, p) for i, p in enumerate(pts) if p["label"]), key=lambda t: (not t[1]["front"], t[1]["px"])):
        w, h, best = _width(p["name"], size), size * 1.15, None
        for rank, (dx, dy) in enumerate([(1, 0), (-1, 0), (0, -1), (0, 1), (1, -1), (1, 1), (-1, -1), (-1, 1), (1, -2), (1, 2), (-1, -2), (-1, 2), (0, -2), (0, 2),
                                         (1, -3), (1, 3), (-1, -3), (-1, 3), (1, 4), (-1, 4), (1, -4), (-1, -4),
                                         (-2, 0), (2, 0), (-2, 1), (-2, -1), (2, 1), (2, -1), (-2, 2), (-2, -2)]):  # ±2 は少し離して引き出し線を付ける
            g = p["r"] + 5
            far = 16 * (abs(dx) == 2)
            x0 = p["px"] + g + far if dx > 0 else p["px"] - g - w - far if dx < 0 else p["px"] - w / 2
            yc = p["py"] + dy * (h * 0.95 if dx else h * 0.6 + g - 2 if abs(dy) == 1 else h)
            box = (x0, yc - h / 2, x0 + w, yc + h / 2)
            cost = rank * 4 + sum(hit(box, u) for u in used) * 10 + sum(hit(box, d) for j, d in enumerate(dots) if j != i) * 4
            if abs(dy) < 2 and abs(dx) < 2:  # 引き出し線の無い名前が、自分の点より別の点（小さい点も）の近くに来ると、どの点の名前か分からなくなる
                cost += 400 * sum(gap(box, q) < gap(box, p) + 3 for q in pts if q is not p)
            else:
                cost += sum(400 * _crosses(p, box, q) + 60 * (gap(box, q) < 6) for q in pts if q is not p)
                cost += 400 * sum(_cuts(p, box, u) for u in used)
            cost += 400 * sum(_cuts(q, q["box"], box) for q in pts if q.get("leader"))
            cost += 500 * sum(hit(box, s) > 0 for s in lines)  # 線の上には置かない
            cost += 1e5 * (box[0] < LEFT + 2 or box[2] > W - 4 or box[1] < TOP - 4 or box[3] > H - BOTTOM - 2)
            if best is None or cost < best[0]:
                best = (cost, box, dx, dy)
        _, box, dx, dy = best
        p["box"], p["leader"] = box, abs(dy) >= 2 or abs(dx) >= 2
        # 文字の幅は見積もりなので、自分の点の側にそろえて描き、点から離れないようにする
        p["tx"], p["anchor"] = (box[0], "start") if dx > 0 else (box[2], "end") if dx < 0 else ((box[0] + box[2]) / 2, "middle")
        used.append(box)


def render(data: dict, key: str, lang: str, theme: str) -> str:
    plot, c, t = PLOTS[key], THEMES[theme], TEXT[lang]
    title, ylab, xlab, corner = plot[lang]
    (x0, x1), (y0, y1) = plot["xr"], plot["yr"]
    px = lambda v: LEFT + (math.log(v) - math.log(x0)) / (math.log(x1) - math.log(x0)) * (W - LEFT - RIGHT)  # noqa: E731
    py = lambda v: H - BOTTOM - (v - y0) / (y1 - y0) * (H - TOP - BOTTOM)  # noqa: E731
    pts = _points(data, plot, lang)
    for p in pts:
        assert x0 <= p["x"] <= x1 and min(y0, y1) <= p["y"] <= max(y0, y1), f"{key} の範囲の外：{p['name']} {p['x']} {p['y']}"
        p["label"] = p["main"] or p["front"] or (p["near"] and p["show"])
        p["px"], p["py"], p["r"] = px(p["x"]), py(p["y"]), 6 if p["label"] else 3.5
    front = sorted((p for p in pts if p["front"]), key=lambda p: p["x"])
    lines = []
    for a, b in zip(front, front[1:]):
        lines += [(a["px"] + 8, a["py"] - 1, b["px"], a["py"] + 1), (b["px"] - 1, min(a["py"], b["py"]) + 8, b["px"] + 1, max(a["py"], b["py"]))]
    _place(pts, 12.5, lines)
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" font-family="{FONT}">',
         f"<title>{escape(title)}</title>", f'<rect width="{W}" height="{H}" fill="{c["bg"]}"/>']
    text = lambda x, y, s, size=12, fill="sub", anchor="start", weight=400: o.append(  # noqa: E731
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{c[fill]}" text-anchor="{anchor}" font-weight="{weight}">{escape(s)}</text>')
    text(16, 26, title, 17, "ink", weight=600)
    x = 16.0
    for kind in ("ok", "lim"):
        o.append(f'<circle cx="{x + 6:.1f}" cy="47" r="6" fill="{c[kind]}"/>')
        text(x + 17, 51, t[kind])
        x += 17 + _width(t[kind], 12) + 20
    o.append(f'<circle cx="{x + 4:.1f}" cy="47" r="3.5" fill="{c["sub"]}"/>')
    text(x + 13, 51, t["small"])
    x += 13 + _width(t["small"], 12) + 20
    if len(front) > 1:
        o.append(f'<line x1="{x:.1f}" x2="{x + 18:.1f}" y1="47" y2="47" stroke="{c["line"]}" stroke-width="2"/>')
        text(x + 25, 51, t["line"])
    text(16, 78, ylab)
    for v in plot["yt"]:
        o.append(f'<line x1="{LEFT}" x2="{W - RIGHT}" y1="{py(v):.1f}" y2="{py(v):.1f}" stroke="{c["grid"]}"/>')
        text(LEFT - 8, py(v) + 4, plot["yf"].format(v), anchor="end")
    for v in (10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000):
        if x0 <= v <= x1:
            o.append(f'<line x1="{px(v):.1f}" x2="{px(v):.1f}" y1="{TOP}" y2="{H - BOTTOM}" stroke="{c["grid"]}"/>')
            text(px(v), H - BOTTOM + 18, f"{v:,}", anchor="middle")
    text((LEFT + W - RIGHT) / 2, H - 14, xlab, anchor="middle")
    text(W - RIGHT, 78, "↖ " + corner, anchor="end")
    path = f'M{front[0]["px"]:.1f} {front[0]["py"]:.1f}' + "".join(f' H{p["px"]:.1f} V{p["py"]:.1f}' for p in front[1:])
    o.append(f'<path d="{path}" fill="none" stroke="{c["line"]}" stroke-width="2"/>')
    for p in sorted(pts, key=lambda p: p["label"]):
        if p["label"] and p["leader"]:
            bx, by = _end(p, p["box"])
            o.append(f'<line x1="{p["px"]:.1f}" y1="{p["py"]:.1f}" x2="{bx:.1f}" y2="{by:.1f}" stroke="{c["line"]}"/>')
        o.append(f'<circle cx="{p["px"]:.1f}" cy="{p["py"]:.1f}" r="{p["r"]}" fill="{c["ok" if p["ok"] else "lim"]}" stroke="{c["bg"]}" '
                 f'stroke-width="2" paint-order="stroke"><title>{escape(p["name"])}</title></circle>')
    for p in pts:
        if p["label"]:
            o.append(f'<text x="{p["tx"]:.1f}" y="{p["box"][3] - 3.5:.1f}" font-size="12.5" text-anchor="{p["anchor"]}" fill="{c["ink"]}" stroke="{c["bg"]}" '
                     f'stroke-width="3" paint-order="stroke">{escape(p["name"])}</text>')
    return "\n".join([*o, "</svg>", ""])


def files(data: dict) -> dict[str, str]:
    """{docs/img/ からの相対パス: SVG}"""
    return {f"docs/img/{k}-{lang}-{th}.svg": render(data, k, lang, th) for k in PLOTS for lang in TEXT for th in THEMES}


def markdown(key: str, lang: str, prefix: str = "") -> str:
    """GitHub の明るい・暗い表示に合わせて切り替わる図。"""
    base = f"{prefix}docs/img/{key}-{lang}"
    return (f'<picture><source media="(prefers-color-scheme: dark)" srcset="{base}-dark.svg">'
            f'<img src="{base}-light.svg" alt="{escape(PLOTS[key][lang][0])}" width="{W}"></picture>')
