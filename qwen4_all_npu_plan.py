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
# Measured savings of the steps done after A (21K, interleaved A/B windows, lean test server)
MEASURED = dict(
    C=dict(saving_ms=(475.1 + 453.3) / 2 - (342.7 + 336.4) / 2, note="shx 464 -> 340 ms (windows w6-w8); PPL 512x32 6.4152 -> 6.4119"),
    F=dict(saving_ms=600.0 - 64.7, note="MTP catch-up GPU ~600 ms -> NPU 64.7 ms (w12-w14; includes the kpool mask fix)"),
    E1h=dict(saving_ms=104.5, note="Q prep fused into the FA pack on the CPU (w14, bit-exact); NPU kernels of E still to do"),
    D2=dict(saving_ms=(99.6 + 87.3) / 2, note="GDN gated RMSNorm on the NPU (w8_gdn_qkvz + gdn_onorml, hi/lo bf16 products): "
            "GDN stage -99.6 (w21a) / -87.3 ms (w22a); 8192x2 PPL 5.4536 -> 5.4476. Part of D"),
    B0=dict(saving_ms=1708.8 - 1641.4, note="HC post kernel with its sigmoid tables sent by DMA instead of .data in the "
            "PDI (hc_upgml, bit-identical): HC -67.4 ms (w22a; model -74.6). Part of B"),
)

# Glue placement physics: a standalone NPU glue kernel moves the same bytes at the NPU DDR roof (55.3 R / 46 W /
# 78 RW GB/s, asymmetric hull) plus ~0.5 ms per launch, while the CPU streams at ~96 GB/s. Only fused kernels (fewer
# bytes) win. Per 21K prefill: (CPU ms measured w14, GB read, GB written, launches, fused variant read/write GB).
GLUE = {
    "HC prep (residual + norm + quant)": (1102.9, 49.2, 43.3, 80, None),
    "GDN prep (conv1d + SiLU + L2 -> BF16)": (313.9, 5.85, 10.4, 30, (5.85, 5.85)),
    "GDN out gated RMSNorm (CPU part)": (241.0, 10.4, 2.9, 30, (8.1, 2.9)),   # done: gdn_onorml (D2, measured)
    "Shared expert SwiGLU": (49.8, 0.96, 0.48, 40, (0.0, 0.0)),
}


def npu_glue_ms(r_gb: float, w_gb: float, launches: int) -> float:
    return max(r_gb / 55.3, w_gb / 46.0, (r_gb + w_gb) / 78.0) * 1e3 + 0.5 * launches


def glue_table() -> list:
    rows = []
    for name, (cpu, r, w, n, fused) in GLUE.items():
        npu = npu_glue_ms(r, w, n)
        row = dict(step=name, cpu_ms=cpu, npu_standalone_ms=round(npu, 1), standalone_saving_ms=round(cpu - npu, 1))
        if fused is not None:
            f = npu_glue_ms(*fused, n) if fused != (0.0, 0.0) else 0.0
            row.update(npu_fused_ms=round(f, 1), fused_saving_ms=round(cpu - f, 1))
        rows.append(row)
    return rows

STEPS = [
    dict(key="A", group="HC", what="HC post (gated mean, accurate LUT sigmoid) fused behind w8_hc_up",
         status="measured", saving_ms=LIVE["http_mode1"] - LIVE["http_mode3"]),
    dict(key="C", group="Shared expert + router", what="router + shared-expert gate as extra columns of w8_shexp_gu, "
         "SwiGLU and top-8 on the NPU", status="estimate"),
    dict(key="F", group="MTP drafter", what="blk.40 (MTP drafter) prefill on the NPU with the trunk kernels "
         "instead of the GPU", status="estimate"),
    dict(key="C2", group="Shared expert + router", what="SwiGLU as a w8_shexp_gu epilogue, top-8 + routing plan "
         "behind w8_shexp_dn", status="estimate"),
    dict(key="F2", group="MTP drafter", what="eh_proj packing and the drafter HC mix fused on the NPU", status="estimate"),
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
    for s in [x for x in STEPS if x["key"] not in ("C2", "F2")]:
        if s["status"] == "measured":
            d = s["saving_ms"]
        elif s["group"] == "HC":
            d = hc_after_a - g["HC"]["t2_total"]
        else:
            d = sum(g[x]["t3_current"] - g[x]["t2_total"] for x in s["group"].split(","))
        t -= d
        rows.append(dict(step=s["key"], group=s["group"], what=s["what"], status=s["status"], saving_ms=round(d, 1),
                         ms=round(t, 1), tps=round(TOKENS / t * 1e3, 1)))
    for k, v in MEASURED.items():
        for r in rows:
            if r["step"] == k:          # partial steps (E1h, D2, B0) keep their plan row
                r.update(status="measured", saving_ms=round(v["saving_ms"], 1), note=v["note"])
    now = roof["summary"]["t3_measured_prompt_ms"]
    fwd = []
    t = now - roof["summary"]["t3_page_fault_excess_ms"]
    for s_ in STEPS:
        if s_["key"] in ("A", "C", "F"):
            continue
        d = sum(g[x]["t3_current"] - g[x]["t2_total"] for x in s_["group"].split(","))
        t -= d
        fwd.append(dict(step=s_["key"], group=s_["group"], what=s_["what"], saving_ms=round(d, 1), ms=round(t, 1),
                        tps=round(TOKENS / t * 1e3, 1)))
    glue = glue_table()
    out = dict(tokens=TOKENS, t2_ms=t2, t2_tps=round(TOKENS / t2 * 1e3, 1), live_now_ms=cur, steps=rows,
               measured_after_a=MEASURED, now_ms=now, now_ex_page_faults_ms=round(now - roof["summary"]["t3_page_fault_excess_ms"], 1),
               forward_from_now=fwd, glue_physics=glue,
               note="steps after A move a group from its live time to its T2 time (qwen4_live_roofline.py); the end "
                    "point differs from T2 by the other groups' model-vs-live residual")
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"{'step':5s} {'saving':>8s} {'21K ms':>8s} {'tok/s':>7s}  what")
    for r in rows:
        print(f"{r['step']:5s} {r.get('saving_ms', 0):8.0f} {r['ms']:8.0f} {r['tps']:7.0f}  {r.get('what', r.get('note'))}")
    print(f"T2 (roofline, all on the NPU): {t2:.0f} ms = {TOKENS / t2 * 1e3:.0f} tok/s")
    print(f"now (newest live window): {now:.0f} ms; without the PLE page faults {out['now_ex_page_faults_ms']:.0f} ms. "
          "Forward steps:")
    for r in fwd:
        print(f"  {r['step']:3s} {r['saving_ms']:7.0f} -> {r['ms']:7.0f} ms {r['tps']:6.0f} tok/s  {r['group']}")
    print("glue placement (CPU now vs NPU standalone vs NPU fused), ms per 21K:")
    for r in glue:
        print(f"  {r['step']:40s} cpu {r['cpu_ms']:7.1f} npu {r['npu_standalone_ms']:7.1f} ({r['standalone_saving_ms']:+7.1f})"
              + (f" fused {r['npu_fused_ms']:7.1f} ({r['fused_saving_ms']:+7.1f})" if 'npu_fused_ms' in r else ""))


if __name__ == "__main__":
    main()
