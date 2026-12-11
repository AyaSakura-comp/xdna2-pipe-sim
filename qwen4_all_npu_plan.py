"""
qwen4_all_npu_plan.py - the "everything on the NPU" prefill plan for Qwen4-35B-A3B at 21K tokens, step by step.

Start: the live server as measured last (llama.cpp-xdna-npu, V18a ELF, HC mode 3 = HC post on the NPU).
End:   the live roofline T2 (qwen4_live_roofline.py): every op on the NPU with the best kernel speed shown on this chip,
       plus the overheads that cannot be avoided (one launch per kernel per layer, MoE token-order combine on the
       CPU, embedding/PLE lookups, routing).

Each step moves one group from its current live time (calibrated emulator / last A/B) to its T2 time. Steps marked
"measured" use the live A/B delta instead. The order is the work order (largest saving per unit of work first).

Design notes per step (what has to be written by hand) are in DESIGN below; they are part of the plan output.
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOF = HERE / "results" / "qwen4_live_roofline_21k.json"
OUT = HERE / "results" / "qwen4_all_npu_plan.json"
TOKENS = 21162

# Live measurements after step A (12-12 windows w3/w4, V18a ELF, lean test server, interleaved 21K runs)
LIVE = dict(http_mode1=9112.4, http_mode3=8864.8, trunk_mode3=8291.9, hc_mode1=1923.5, hc_mode3=1723.5)

STEPS = [
    dict(key="A", group="HC", what="HC post (gated mean, accurate LUT sigmoid) fused behind w8_hc_up",
         status="measured", saving_ms=LIVE["http_mode1"] - LIVE["http_mode3"]),
    dict(key="C", group="Shared expert + router", what="router + shared-expert gate as extra columns of w8_shexp_gu, "
         "SwiGLU and top-8 on the NPU", status="estimate"),
    dict(key="F", group="MTP drafter", what="blk.40 (MTP drafter) prefill on the NPU with the trunk kernels "
         "instead of the GPU", status="estimate"),
    dict(key="E", group="QSA attention", what="indexer GEMM + top-512 + RoPE + Q/mask pack + output unpack on the NPU",
         status="estimate"),
    dict(key="D", group="GDN", what="conv1d + SiLU + L2 norm and gated RMSNorm as GEMM epilogues; gdn_wy back to "
         "the V15 speed", status="estimate"),
    dict(key="B", group="HC", what="residual update + RMSNorm + quant (prep) and split-K sum + SiLU (mid) inside "
         "the HC down kernel (one stream per row core, norm applied after the GEMM)", status="estimate"),
    dict(key="G", group="MoE", what="bucket kernels that skip padding, larger buckets, GU+DN in one launch, "
         "zero-copy weights", status="estimate"),
    dict(key="H", group="Embedding + PLE,Head,Per-layer host glue", what="PLE post, LM head and the per-layer "
         "host glue on the NPU", status="estimate"),
]


def main():
    roof = json.loads(ROOF.read_text())
    g = {r["group"]: r for r in roof["groups"]}
    t2 = roof["summary"]["t2_ms"]
    cur = LIVE["http_mode3"]
    rows = [dict(step="now", ms=round(LIVE["http_mode1"], 1), tps=round(TOKENS / LIVE["http_mode1"] * 1e3, 1),
                 note="live V18 (HC post on the CPU)")]
    t = LIVE["http_mode1"]
    hc_after_a = g["HC"]["t3_current"] - (LIVE["hc_mode1"] - LIVE["hc_mode3"])
    for s in STEPS:
        if s["status"] == "measured":
            d = s["saving_ms"]
        elif s["group"] == "HC":
            d = hc_after_a - g["HC"]["t2_total"]
        else:
            d = sum(g[x]["t3_current"] - g[x]["t2_total"] for x in s["group"].split(","))
        t -= d
        rows.append(dict(step=s["key"], group=s["group"], what=s["what"], status=s["status"], saving_ms=round(d, 1),
                         ms=round(t, 1), tps=round(TOKENS / t * 1e3, 1)))
    out = dict(tokens=TOKENS, t2_ms=t2, t2_tps=round(TOKENS / t2 * 1e3, 1), live_now_ms=cur, steps=rows,
               note="steps after A move a group from its live time to its T2 time (qwen4_live_roofline.py); the end "
                    "point differs from T2 by the other groups' model-vs-live residual")
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"{'step':5s} {'saving':>8s} {'21K ms':>8s} {'tok/s':>7s}  what")
    for r in rows:
        print(f"{r['step']:5s} {r.get('saving_ms', 0):8.0f} {r['ms']:8.0f} {r['tps']:7.0f}  {r.get('what', r.get('note'))}")
    print(f"T2 (roofline, all on the NPU): {t2:.0f} ms = {TOKENS / t2 * 1e3:.0f} tok/s")


if __name__ == "__main__":
    main()
