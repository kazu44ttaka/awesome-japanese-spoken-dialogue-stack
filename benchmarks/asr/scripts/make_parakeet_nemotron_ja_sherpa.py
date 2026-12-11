"""Parakeet 社の Nemotron 3.5 ASR Streaming Japanese v0.1 を、sherpa-onnx の NeMo ストリーミング transducer として
読める形に写す（元のファイルは変えない）。

    python benchmarks/asr/scripts/make_parakeet_nemotron_ja_sherpa.py   # → models/parakeet-nemotron-ja-sherpa/

配布の ONNX は NeMo の cache-aware ストリーミングの書き出しで、sherpa-onnx の Nemotron と同じ構造だが、次の 3 点が違う。
- encoder に sherpa-onnx が読む情報（窓・ずらし・キャッシュの形など）が無い → 足す（320 ms：窓 41 フレーム・ずらし 32。
  配布の model.json の既定と同じ）
- blank が 0 番（sherpa-onnx は最後の番号を blank とみなす）→ 番号を 1 つずらす。tokens.txt は元の o 番を o-1 番に、
  <blk> を最後に。decoder は入力を (s + 1) % V に直してから使い、joiner は出力の 0 番を最後へ回す
- decoder の出力に prednet_lengths が無い（sherpa-onnx は出力を番号で取るので、無いと範囲の外を読んで落ちる）→ 足す
"""

from __future__ import annotations

from pathlib import Path

import onnx
from huggingface_hub import snapshot_download
from onnx import TensorProto, helper

REPO = Path(__file__).resolve().parents[3]
HF_REPO, HF_REV = "Parakeet-Inc/nemotron-3.5-asr-streaming-japanese", "fe0b01558504a01d575bd7bda6dfaa192799b3ff"
OUT = REPO / "models" / "parakeet-nemotron-ja-sherpa"


def build(out: Path = OUT) -> Path:
    src = Path(snapshot_download(HF_REPO, revision=HF_REV, allow_patterns=["onnx/v0_1/*"])) / "onnx" / "v0_1"
    out.mkdir(parents=True, exist_ok=True)
    pairs = [line.rsplit(" ", 1) for line in (src / "tokens.txt").read_text(encoding="utf-8").splitlines()]
    tok = {int(i): t for t, i in pairs}
    v = len(tok)
    assert tok[0] == "<blk>"
    (out / "tokens.txt").write_text("".join(f"{tok[o]} {o - 1}\n" for o in range(1, v)) + f"<blk> {v - 1}\n",
                                    encoding="utf-8")

    enc = onnx.load(str(src / "encoder.q8.onnx"))
    meta = {"vocab_size": str(v - 1), "window_size": "41", "chunk_shift": "32", "chunk_size_ms": "320",
            "cache_last_channel_dim1": "24", "cache_last_channel_dim2": "56", "cache_last_channel_dim3": "1024",
            "cache_last_time_dim1": "24", "cache_last_time_dim2": "1024", "cache_last_time_dim3": "8",
            "pred_hidden": "640", "pred_rnn_layers": "2", "subsampling_factor": "8", "feat_dim": "128",
            "normalize_type": "", "model_type": "EncDecRNNTBPEModel", "model_author": "NeMo", "version": "1",
            "comment": f"{HF_REPO}@{HF_REV[:7]} with sherpa-onnx metadata"}
    del enc.metadata_props[:]
    for k, val in meta.items():
        enc.metadata_props.append(onnx.StringStringEntryProto(key=k, value=val))
    onnx.save(enc, str(out / "encoder.q8.onnx"))

    dec = onnx.load(str(src / "decoder.onnx"))
    g = dec.graph
    const = lambda name, val: helper.make_node(  # noqa: E731
        "Constant", [], [name], value=helper.make_tensor(name, TensorProto.INT32, [], [val]))
    for n in g.node:  # 元の番号は targets_orig から読む
        for i, x in enumerate(n.input):
            if x == "targets":
                n.input[i] = "targets_orig"
    for i, node in enumerate([const("k_one", 1), const("k_v", v), helper.make_node("Add", ["targets", "k_one"], ["targets_plus"]),
                              helper.make_node("Mod", ["targets_plus", "k_v"], ["targets_orig"], fmod=0)]):
        g.node.insert(i, node)
    g.node.append(helper.make_node("Identity", ["target_length"], ["prednet_lengths"]))
    outs = list(g.output)
    outs.insert(1, helper.make_tensor_value_info("prednet_lengths", TensorProto.INT32, [1]))
    del g.output[:]
    g.output.extend(outs)
    onnx.checker.check_model(dec)
    onnx.save(dec, str(out / "decoder.onnx"))

    job = onnx.load(str(src / "joiner.onnx"))
    g = job.graph
    name = g.output[0].name
    for n in g.node:
        for i, x in enumerate(n.output):
            if x == name:
                n.output[i] = name + "_orig"
    c64 = lambda nm, vals: helper.make_node(  # noqa: E731
        "Constant", [], [nm], value=helper.make_tensor(nm, TensorProto.INT64, [len(vals)], vals))
    g.node.extend([c64("s1_start", [1]), c64("s1_end", [v]), c64("s0_start", [0]), c64("s0_end", [1]), c64("ax", [-1]),
                   helper.make_node("Slice", [name + "_orig", "s1_start", "s1_end", "ax"], ["rest"]),
                   helper.make_node("Slice", [name + "_orig", "s0_start", "s0_end", "ax"], ["blank"]),
                   helper.make_node("Concat", ["rest", "blank"], [name], axis=-1)])
    onnx.checker.check_model(job)
    onnx.save(job, str(out / "joiner.onnx"))
    return out


if __name__ == "__main__":
    print(build())
