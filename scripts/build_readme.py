"""data/models.toml から README.md（日本語）と README.en.md（英語）の表を作る。

    python scripts/build_readme.py          # README を書き直す
    python scripts/build_readme.py --check  # 書き直しが必要なら 1 で終わる（CI 用）

テンプレート（templates/README.*.md）の `<!-- table:asr -->` などの行を表に置き換える。
README の表は主なモデル（main = true）だけの短い表で、全モデルの表と長いメモは docs/models.md に出す。
README の「ひとこと」（short_ja / short_en）には長さの上限があり、超えると止まる（表がまた読みにくくなるのを防ぐ）。
標準ライブラリだけで動く（tomllib は Python 3.11 以降）。
"""

from __future__ import annotations

import argparse
import sys
import tomllib
from pathlib import Path

import plots

ROOT = Path(__file__).resolve().parents[1]

LABELS = {
    "ja": {
        "header": ["モデル", "開発元", "日本語", "ストリーミング", "動かし方", "大きさ", "ライセンス", "商用", "メモ"],
        "todo_header": ["モデル", "メモ"],
        "ja": {"native": "専用", "multi": "多言語"},
        "streaming": {"true": "○", "pseudo": "△", "no": "—"},
        "commercial": {"yes": "可", "no": "不可", "cond": "条件つき", "model": "声・モデルごと", "unknown": "不明", "tbd": "要確認"},
        "bench": "測定",
        "note": "note_ja",
        "measured": "値：{}",
        "score_cols": {
            "asr": ["FLEURS", "ReazonSpeech", "CV", "会話"],
            "tts": ["1 文 ms", "読みの CER", "UTMOS", "最初の声 ms"],
        },
    },
    "en": {
        "header": ["Model", "Developer", "Japanese", "Streaming", "Runtime", "Size", "License", "Commercial", "Notes"],
        "todo_header": ["Model", "Notes"],
        "ja": {"native": "dedicated", "multi": "multilingual"},
        "streaming": {"true": "yes", "pseudo": "pseudo", "no": "—"},
        "commercial": {"yes": "yes", "no": "no", "cond": "conditional", "model": "per voice/model", "unknown": "unknown", "tbd": "TBD"},
        "bench": "results",
        "note": "note_en",
        "measured": "values: {}",
        "score_cols": {
            "asr": ["FLEURS", "ReazonSpeech", "CV", "Conversation"],
            "tts": ["ms/sentence", "Reading CER", "UTMOS", "First audio ms"],
        },
    },
}

# 英語版で日本語のまま出すと読めない値の置き換え（大きさ・ライセンス欄の定型句）
EN_REPLACE = {
    # 語句（先に置き換える）
    "FunASR モデルライセンス": "FunASR model license",
    "モデル固有": "model-specific",
    "声はキャラクターごとの規約": "per-character terms for voices",
    "声はモデルごと": "voices per model",
    "コード・モデル": "code and model",
    "独立エンジン + HTTP API": "standalone engine + HTTP API",
    "Python 不要": "no Python",
    "要カスタムビルド": "custom build",
    "日本語版の配布は CrispASR": "Japanese build distributed by CrispASR",
    "音声エンコーダ + Qwen3-0.6B デコーダ": "audio encoder + Qwen3-0.6B decoder",
    "AIVMX モデルごと": "per AIVMX model",
    "実行時 VRAM": "runtime VRAM",
    "配布一式": "full download",
    "コーデック": "codec",
    "京都大学": "Kyoto University",
    "国立情報学研究所 LLM-jp": "NII LLM-jp",
    "エンジン": "engine",
    "重み": "weights",
    "活性": "active",
    "以上": "+",
    "要確認": "TBD",
    # 記号（最後に置き換える）
    "約 ": "~",
    "（": " (",
    "）": ")",
    "、": ", ",
    "・": ", ",
    "〜": "-",
}


def _cell(text: str) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _en(text: str) -> str:
    out = str(text)
    for src, dst in EN_REPLACE.items():
        out = out.replace(src, dst)
    return out


# 測った値の列。(フィールド, 小数の桁, よいほう)。値は data/models.toml に書き写してある（nan は測っていない）
SCORES = {
    "asr": [("cer", i, 3, min) for i in range(4)],
    "tts": [("tts_ms", None, 0, min), ("tts_cer", None, 3, min), ("utmos", None, 2, max), ("first_voice_ms", None, 0, min)],
}
# ASR の列と評価データの対応（overlap に入っている評価データの値には † を付ける）
OVERLAP_KEYS = {"asr": ["fleurs", "reazonspeech", "cv", None]}


def _score(row: dict, field: str, idx: int | None) -> float | None:
    v = row.get(field)
    if v is not None and idx is not None:
        v = v[idx] if idx < len(v) else None
    return None if v is None or v != v else float(v)  # nan は v != v


def _score_cells(rows: list[dict], kind: str | None) -> list[list[str]]:
    """行ごとの測った値のセル。各列でいちばんよい値を太字にする。"""
    if not kind:
        return [[] for _ in rows]
    cols = []
    keys = OVERLAP_KEYS.get(kind, [None] * len(SCORES[kind]))
    for (field, idx, nd, better), key in zip(SCORES[kind], keys):
        vals = [_score(r, field, idx) for r in rows]
        dagger = [bool(key) and key in r.get("overlap", []) for r in rows]
        # いちばんよい値は、評価データで学習していないものから選ぶ
        known = [v for v, d in zip(vals, dagger) if v is not None and not d]
        best = round(better(known), nd) if known else None
        cells = []
        for r, v, d in zip(rows, vals, dagger):
            if v is None:
                cells.append("—")
            else:
                star = field == "first_voice_ms" and r.get("first_voice_full")  # 1 文を作り終えてから届く
                text = f"{v:.{nd}f}" + ("†" if d else "") + (" ＊" if star else "")
                cells.append(f"**{text}**" if not d and round(v, nd) == best else text)
        cols.append(cells)
    return [list(c) for c in zip(*cols)]


SHORT_MAX = {"ja": 28, "en": 60}  # README の「ひとこと」の文字数の上限

# README の短い表：(列の見出し 日本語, 英語, 値の種類, 右寄せか)。種類は SCORES の列か、下の _brief_cells を参照
BRIEF = {
    "asr": [("会話 CER", "Conversation CER", "cer3", True), ("読み上げ CER", "Read speech CER", "cer0", True),
            ("GPU ms", "GPU ms", "gpu_ms", True), ("CPU ms", "CPU ms", "cpu_ms", True), ("音素→文字 ms", "Phoneme→text ms", "phoneme_ms", True),
            ("ストリーミング", "Streaming", "streaming", False)],
    "tts": [("1 文 ms", "ms/sentence", "tts_ms", True), ("最初の声 ms", "First audio ms", "first_voice_ms", True),
            ("読みの CER", "Reading CER", "tts_cer", True), ("自然さ（UTMOS）", "Naturalness (UTMOS)", "utmos", True)],
    "llm": [("最初の文字 ms", "First token ms", "ttft_ms", True), ("tok/s", "tok/s", "tok_s", True)],
    "dialog": [],
}
# README の表の並び順（小さい順。値が無いものは後ろ）。書いていないものは models.toml の順
BRIEF_SORT = {"asr": ("cer", 3), "tts": ("tts_ms", None), "llm": ("ttft_ms", None)}
DETAIL_SORT = {"asr": ("cer", 3), "tts": ("tts_ms", None)}


def _sorted(rows: list[dict], key: tuple[str, int | None] | None) -> list[dict]:
    if not key:
        return rows
    v = lambda r: _score(r, *key)  # noqa: E731
    return sorted(rows, key=lambda r: (v(r) is None, v(r) if v(r) is not None else 0.0))


def _num(v: float | None) -> str:
    return "—" if v is None else f"{v:.0f}"


def _phoneme(r: dict) -> str:
    """音素を話し終えてから文字が出るまで（中央値 / p90）。"""
    return f"{r['phoneme_ms']} / {r['phoneme_p90_ms']}" if r.get("phoneme_ms") else "—"


def _link(row: dict, lang: str) -> str:
    return f"[{_cell(row.get('name_en') if lang == 'en' and row.get('name_en') else row['name'])}]({row['url']})"


def _short(row: dict, lang: str) -> str:
    text = row.get(f"short_{lang}", "")
    if not text:
        raise SystemExit(f"{row['name']}: README に載せるには short_{lang} が要ります")
    if len(text) > SHORT_MAX[lang]:
        raise SystemExit(f"{row['name']}: short_{lang} が長すぎます（{len(text)} 文字。上限 {SHORT_MAX[lang]}）。詳しいことは note_{lang} へ")
    return _cell(text)


def _table(header: list[str], right: list[bool], lines: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "".join("---:|" if r else "---|" for r in right)]
    return "\n".join(out + ["| " + " | ".join(x) + " |" for x in lines])


def render_brief(rows: list[dict], lang: str, kind: str) -> str:
    """README 用の短い表。主なモデルがあればそれだけを載せる。太字は全モデルの中でのいちばんよい値。"""
    lab = LABELS[lang]
    scores = dict(zip((id(r) for r in rows), _score_cells(rows, kind if kind in SCORES else None)))
    names = {"asr": ["cer0", "cer1", "cer2", "cer3"], "tts": ["tts_ms", "tts_cer", "utmos", "first_voice_ms"]}.get(kind, [])
    cols = BRIEF[kind]
    shown = _sorted([r for r in rows if r.get("main")] or rows, BRIEF_SORT.get(kind))
    lines = []
    for r in shown:
        val = dict(zip(names, scores[id(r)]))
        cells = []
        for _, _, key, _ in cols:
            cells.append(val[key] if key in val else lab["streaming"][r["streaming"]] if key == "streaming" else _num(_score(r, key, None)))
        lines.append([_link(r, lang), *cells, lab["commercial"].get(r["commercial"], r["commercial"]), _short(r, lang)])
    i = 0 if lang == "ja" else 1
    h = lab["header"]
    return _table([h[0], *(c[i] for c in cols), h[7], "ひとこと" if lang == "ja" else "In short"],
                  [False, *(c[3] for c in cols), False, False], lines)


def render_detail(rows: list[dict], lang: str, kind: str, prefix: str) -> str:
    """詳細のページ：測った値の表・開発元やライセンスの表・メモの 3 つに分ける（1 つの表にすると横に長くて読めない）。"""
    lab, h = LABELS[lang], LABELS[lang]["header"]
    ja = lang == "ja"
    rows = _sorted(rows, DETAIL_SORT.get(kind))

    def conv(r: dict, field: str) -> str:
        if not ja and r.get(f"{field}_en"):
            return _cell(r[f"{field}_en"])
        return _cell(r.get(field, "") if ja else _en(r.get(field, "")))

    out = []
    if kind in SCORES:
        extra = ["GPU ms", "CPU ms", "音素→文字 ms（中央値 / p90）" if ja else "Phoneme→text ms (median / p90)"] if kind == "asr" else []
        n = len(lab["score_cols"][kind])
        lines = []
        for r, sc in zip(rows, _score_cells(rows, kind)):
            measured = r.get("measured" if ja else "measured_en", "—") or "—"
            if r.get("speed_runtime"):
                measured += (f"（速さ：{r['speed_runtime']}）" if ja else f" (speed: {_en(r['speed_runtime'])})")
            if r.get("phoneme_runtime"):
                measured += f"（音素→文字：{r['phoneme_runtime']}）" if ja else f" (phoneme→text: {r['phoneme_runtime']})"
            if r.get("bench"):
                measured = f"[{_cell(measured)}]({prefix}{r['bench']})"
            lines.append([_link(r, lang), *sc, *([_num(_score(r, k, None)) for k in ("gpu_ms", "cpu_ms")] + [_phoneme(r)] if extra else []),
                          *([lab["streaming"][r["streaming"]]] if extra else []), measured])
        out += [_table([h[0], *lab["score_cols"][kind], *extra, *([h[3]] if extra else []), "値を測った構成" if ja else "Measured with"],
                       [False] + [True] * (n + len(extra)) + [False] * (2 if extra else 1), lines), ""]
        out += [("### 開発元・大きさ・ライセンス" if ja else "### Developer, size and license") + f"（{kind.upper()}）" * ja + f" ({kind.upper()})" * (not ja), ""]
    out += [_table([h[0], h[1], h[2], h[4], h[5], h[6], h[7]], [False] * 7,
                   [[_link(r, lang), conv(r, "org"), lab["ja"].get(r.get("ja", ""), r.get("ja", "")), conv(r, "runtime"), conv(r, "size"),
                     conv(r, "license"), lab["commercial"].get(r["commercial"], r["commercial"])] for r in rows]), ""]
    out += [("### メモ" if ja else "### Notes") + (f"（{kind.upper()}）" if ja else f" ({kind.upper()})"), ""]
    name = lambda r: r.get("name_en") if not ja and r.get("name_en") else r["name"]  # noqa: E731
    out += [f"- **{name(r)}**{'：' if ja else ': '}{r.get(lab['note'], '')}" for r in rows if r.get(lab["note"])]
    return "\n".join(out)


def render_todo(rows: list[dict], lang: str) -> str:
    lab = LABELS[lang]
    lines = ["| " + " | ".join(lab["todo_header"]) + " |", "|---|---|"]
    for row in rows:
        lines.append(f"| [{_cell(row['name'])}]({row['url']}) | {_cell(row.get(lab['note'], ''))} |")
    return "\n".join(lines)


DETAIL = {
    "ja": {"path": "docs/models.md", "title": "モデルの詳細",
           "intro": ["一覧に載せている全モデルの、測った値・開発元・大きさ・ライセンス・メモです。"
                     "data/models.toml から scripts/build_readme.py で作るので、直接は編集しません。",
                     "ASR は会話の CER、TTS は 1 文の時間の短い順です。**†** はその評価データで学習していて有利なもの、太字は † を除いた最良。"
                     "ストリーミングの ○ は真のストリーミング、△ は短く区切って認識し直す疑似ストリーミングで測ったもの、— は測っていないもの。"
                     "速さ（GPU・CPU の ms）は、どの評価データでも CER の差が元の構成の +0.015 以内の実行系の中で最も速い値です。"
                     "音素→文字は、音素を話し終えてから対応する文字が初めて出るまでの時間で、ストリーミングの列の方式で測りました（選び方は速さと同じ）。"
                     "最初の声の ＊ は、ストリーミングせず 1 文を作り終えたときに届く時間（1 文の時間の中央値）です。",
                     "商用の「条件つき」は年商などの条件を満たせば使えるもの、「不明」はライセンスの記載が無いもの。"
                     "ライセンスは 2026-11-21 に公式ページで確かめました。使う前に公式ページを見てください。",
                     "[README に戻る](../README.md)"],
           "sections": [("asr", "ASR（音声認識）"), ("asr_todo", "未評価の候補"), ("tts", "TTS（音声合成）"), ("llm", "LLM"),
                        ("dialog", "音声対話の周辺")]},
    "en": {"path": "docs/models.en.md", "title": "Model details",
           "intro": ["Scores, developer, size, license and notes for every listed model. "
                     "Generated from data/models.toml by scripts/build_readme.py; do not edit.",
                     "ASR is sorted by conversation CER and TTS by time per sentence. **†** = trained on that test set's source; bold = best "
                     "without †. Streaming: \"pseudo\" re-recognises short segments; — means not measured. GPU/CPU ms is the fastest runtime whose CER stays within "
                     "+0.015 of the reference configuration on every test set. Phoneme→text is the time from the end of a phoneme until its text first "
                     "appears, measured with the method in the Streaming column and picked by the same rule. "
                     "First audio marked ＊ arrives only when the whole sentence is done (median time per sentence).",
                     "Commercial \"conditional\" means allowed under conditions such as a revenue cap; \"unknown\" means no license "
                     "is stated. Licenses were checked on 2026-11-21; check the official page before use.",
                     "[Back to the README](../README.en.md)"],
           "sections": [("asr", "ASR"), ("asr_todo", "Not yet evaluated"), ("tts", "TTS"), ("llm", "LLM"),
                        ("dialog", "Spoken dialogue (VAD, turn-taking, backchannels)")]},
}


def build_detail(lang: str, data: dict) -> str:
    d = DETAIL[lang]
    out = [f"# {d['title']}", ""]
    for x in d["intro"]:
        out += [x, ""]
    for key, heading in d["sections"]:
        rows = data.get(key, [])
        if not rows:
            continue
        out += [f"## {heading}", ""]
        if key == "asr":  # GPU の図は README にある
            out += [plots.markdown("asr-cpu", lang, "../"), ""]
        out.append(render_todo(rows, lang) if key.endswith("_todo") else render_detail(rows, lang, key, "../"))
        out.append("")
    header = ("<!-- このファイルは scripts/build_readme.py が data/models.toml から作る。直接編集しない。 -->" if lang == "ja"
              else "<!-- Generated by scripts/build_readme.py from data/models.toml. Do not edit. -->")
    return header + "\n" + "\n".join(out).rstrip("\n") + "\n"



def build(lang: str, data: dict) -> str:
    template = (ROOT / "templates" / f"README.{lang}.md").read_text(encoding="utf-8")
    out: list[str] = []
    for line in template.splitlines():
        stripped = line.strip()
        if stripped.startswith("<!-- plot:") and stripped.endswith("-->"):
            out.append(plots.markdown(stripped[len("<!-- plot:"):-len("-->")].strip(), lang))
        elif stripped.startswith("<!-- table:") and stripped.endswith("-->"):
            key = stripped[len("<!-- table:"):-len("-->")].strip()
            if key.endswith("_todo"):
                out.append(render_todo(data.get(key, []), lang))
            else:
                out.append(render_brief(data.get(key, []), lang, key))
        else:
            out.append(line)
    header = "<!-- このファイルは scripts/build_readme.py が templates/ と data/models.toml から作る。直接編集しない。 -->\n"
    if lang == "en":
        header = "<!-- Generated by scripts/build_readme.py from templates/ and data/models.toml. Do not edit. -->\n"
    return header + "\n".join(out) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="README が最新でなければ 1 で終わる")
    args = parser.parse_args()
    data = tomllib.loads((ROOT / "data" / "models.toml").read_text(encoding="utf-8"))
    targets = [(ROOT / "README.md", build("ja", data)), (ROOT / "README.en.md", build("en", data)),
               (ROOT / DETAIL["ja"]["path"], build_detail("ja", data)), (ROOT / DETAIL["en"]["path"], build_detail("en", data)),
               *((ROOT / f, text) for f, text in plots.files(data).items())]
    stale = []
    for path, text in targets:
        current = path.read_text(encoding="utf-8") if path.exists() else ""
        if current != text:
            if args.check:
                stale.append(path.name)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8", newline="\n")
                print(f"wrote {path.name}")
    if stale:
        print("README が最新ではありません: " + ", ".join(stale) + "（python scripts/build_readme.py を実行）")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
