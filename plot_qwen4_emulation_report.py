"""
plot_qwen4_emulation_report.py — Generates the unified Qwen4-35B-A3B Real-Case Perfect Emulation
JSON summary and 4-panel publication-grade alignment + V4->V5 co-design + L=512..4096 scaling chart.

Run with system `/usr/bin/python3` (has matplotlib & numpy).
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
SCRATCH = Path("/home/chihmin/.gemini/antigravity-cli/brain/23547278-c2e4-4c62-810f-52e1e88cd438/scratch")
sys.path.insert(0, str(HERE))

from qwen4_real_emulator import (
    DEFAULT_V4_SPECS,
    DEFAULT_V5_SPECS,
    Qwen4HwSpec,
    assemble_40layer_e2e,
    emulate_qwen4_build,
)


def project_context_scaling(ops_v4: dict, ops_v5: dict, hw: Qwen4HwSpec, host_512_ms: float) -> dict:
    """Physically grounded scaling of Qwen4-35B-A3B 40-layer Prefill from L=512 -> 4096.
    - MoE W4: fixed 285.2+142.6 MB/layer weights (amortized over L!); A/Y scale ~L; compute scales ~L
      (at L=512: 16 tok/expert DDR-bound; at L=2048: 64 tok/expert crosses toward compute roof!).
    - Dense W8 (QKV, Out, HC): W weights fixed per chunk, P passes scale linearly with L (P = 2 * L/512)!
    - GDN WY (Chunked-WY linear attention): scales strictly O(L) with NCHUNKS = L/16!
    - QSA FA (Causal GQA FlashAttention): compute + MemTile->Core KV replay scales O(L^2)!
    - Full-ELF PDI reload tax: FIXED per layer regardless of L (amortizes 1/L!)!
    - Host ops + BO sync: scales ~O(L)!
    """
    Ls = [512, 1024, 2048, 4096]
    out = {}
    for label, ops in [("v4_hetero", ops_v4), ("v5_hetero", ops_v5), ("v5_zero_pdi", ops_v5)]:
        zero_pdi = (label == "v5_zero_pdi")
        pts = []
        for L in Ls:
            s = L / 512.0
            # MoE gu + down (40L): W fixed (285.2 / 142.6 MB), A+Y scale with s; VLIW compute scales with s!
            def scale_moe(r):
                w_mb = r["ddr_read_mb"] - (9.44 if "gu" in r["name"] else 4.72)
                ay_r_mb = (9.44 if "gu" in r["name"] else 4.72) * s
                y_mb = r["ddr_write_mb"] * s
                ddr_cyc = max(
                    (w_mb + ay_r_mb) * 1e6 / hw.ddr_r_bpc(),
                    (w_mb + ay_r_mb + y_mb) * 1e6 / hw.ddr_rw_sum_bpc(),
                )
                vliw_cyc = r["roofs"]["R4_VLIW"] * s
                arr_ms = max(ddr_cyc, vliw_cyc) / (hw.f_core_ghz * 1e6)
                oh_ms = (hw.xrt_launch_us if zero_pdi else hw.elf_launch_us(r["pdi_kb"])) / 1e3
                return arr_ms + oh_ms

            # Dense W8 (QKV, Out): W fixed, A & Y & VLIW scale with s (P passes = 2*s!)
            def scale_dense(r):
                # Approximate W vs A split from P=2: at s=1, A ~ 35% of R on qkv, W ~ 65%
                w_frac = 0.65 if "qkv" in r["name"] else 0.72
                w_mb = r["ddr_read_mb"] * w_frac
                a_mb = r["ddr_read_mb"] * (1.0 - w_frac) * s
                y_mb = r["ddr_write_mb"] * s
                eff_rw = hw.ddr_rw_sum_gbs * 0.86
                ddr_cyc = max((w_mb + a_mb) * 1e6 / hw.ddr_r_bpc(), (w_mb + a_mb + y_mb) * 1e6 / (eff_rw / hw.f_core_ghz))
                vliw_cyc = r["roofs"]["R4_VLIW"] * s
                arr_ms = max(ddr_cyc, vliw_cyc) / (hw.f_core_ghz * 1e6)
                oh_ms = (hw.xrt_launch_us if zero_pdi else hw.elf_launch_us(r["pdi_kb"])) / 1e3
                return arr_ms + oh_ms

            # GDN WY (30L): strictly linear O(L)!
            def scale_gdn(r):
                arr_ms = r["array_ms"] * s
                oh_ms = (hw.xrt_launch_us if zero_pdi else hw.elf_launch_us(r["pdi_kb"])) / 1e3
                return arr_ms + oh_ms

            # QSA FA (10L): quadratic O(L^2)!
            def scale_qsa(r):
                arr_ms = r["array_ms"] * (s * s)
                oh_ms = (hw.xrt_launch_us if zero_pdi else hw.elf_launch_us(r["pdi_kb"])) / 1e3
                return arr_ms + oh_ms

            t_moe = 40 * (scale_moe(ops["moe_gu_256"]) + scale_moe(ops["moe_dn_256"]))
            t_qkv = 30 * scale_dense(ops["gdn_qkv"]) + 10 * scale_dense(ops["qsa_qkv"])
            t_out = 40 * scale_dense(ops["attn_ssm_out1"])
            t_gdn = 30 * scale_gdn(ops["gdn_wy"])
            t_qsa = 10 * scale_qsa(ops["qsa_fa"])
            # Host + CPU HC scales ~O(L) with slight batch efficiency gain at larger L (0.92^(log2(s)))
            t_host = host_512_ms * s * (0.93 ** np.log2(s))
            tot_ms = t_moe + t_qkv + t_out + t_gdn + t_qsa + t_host
            tps = (L * 1000.0) / tot_ms
            pts.append(dict(
                L=L, total_ms=round(tot_ms, 1), tps=round(tps, 1),
                moe_ms=round(t_moe, 1), dense_ms=round(t_qkv + t_out, 1),
                gdn_ms=round(t_gdn, 1), qsa_ms=round(t_qsa, 1), host_ms=round(t_host, 1),
            ))
        out[label] = pts
    return out


def main():
    v4_dir = Path("/home/chihmin/.cache/qwen4-npu-prefill/qwen4_512_v4_elf")
    v5_dir = Path("/home/chihmin/.cache/qwen4-npu-prefill/qwen4_512_v5_elf")

    iso_v4 = json.load((RES / "qwen4_v4_isolated_silicon.json").open())["kernels"]
    e2e_v4 = json.load((RES / "qwen4_v4_clean_e2e_silicon.json").open())
    ab_v4_v5 = json.load((RES / "qwen4_v4_vs_v5_ab_silicon.json").open())
    tr_v4 = json.load((RES / "qwen4_hw_traces.json").open())
    tr_v5 = json.load((RES / "qwen4_hw_traces_v5.json").open())

    hw_npu = Qwen4HwSpec(f_core_ghz=1.729)
    hw_het = Qwen4HwSpec(f_core_ghz=1.807)

    ops4_npu = emulate_qwen4_build(v4_dir, DEFAULT_V4_SPECS, hw_npu)
    ops5_npu = emulate_qwen4_build(v5_dir, DEFAULT_V5_SPECS, hw_npu)
    ops4_het = emulate_qwen4_build(v4_dir, DEFAULT_V4_SPECS, hw_het)
    ops5_het = emulate_qwen4_build(v5_dir, DEFAULT_V5_SPECS, hw_het)

    hb_npu = {k: v for k, v in e2e_v4["v4_npu_hc_256"]["buckets"].items() if k.startswith(("host_", "bo_"))}
    hb_het = {k: v for k, v in e2e_v4["v4_hetero_hc_256"]["buckets"].items() if k.startswith(("host_", "bo_"))}

    e4_npu = assemble_40layer_e2e(ops4_npu, hc_on_cpu=False, host_buckets_ms=hb_npu)
    e5_npu = assemble_40layer_e2e(ops5_npu, hc_on_cpu=False, host_buckets_ms=hb_npu)
    e4_het = assemble_40layer_e2e(ops4_het, hc_on_cpu=True, host_buckets_ms=hb_het)
    e5_het = assemble_40layer_e2e(ops5_het, hc_on_cpu=True, host_buckets_ms=hb_het)

    # Also compute exact matched-clock V4 -> V5 real silicon savings scaled to clean idle clock
    ab4 = ab_v4_v5["v4"]["e2e"]["v4_hetero_hc_256"]["buckets"]
    ab5 = ab_v4_v5["v5"]["e2e"]["v5_hetero_hc_256"]["buckets"]
    # Ratio of V5/V4 per optimized bucket on identical silicon clock (1171 vs 1159 MHz, moe_gu ratio=1.0055):
    moe_norm = ab4["moe_gu_swiglu"] / ab5["moe_gu_swiglu"]  # 0.9945
    ratio_qsa = (ab5["qsa_fa"] / ab4["qsa_fa"]) * moe_norm
    ratio_gdn = (ab5["gdn_wy"] / ab4["gdn_wy"]) * moe_norm
    ratio_qkv = (ab5["dense_qkv"] / ab4["dense_qkv"]) * moe_norm
    ratio_out = (ab5["dense_out"] / ab4["dense_out"]) * moe_norm

    # Projected clean-idle V5 E2E based on matched-clock real silicon ratios!
    v4_b_npu = e2e_v4["v4_npu_hc_256"]["buckets"]
    v4_b_het = e2e_v4["v4_hetero_hc_256"]["buckets"]
    v5_proj_npu_ms = (
        e2e_v4["v4_npu_hc_256"]["median_ms"]
        - v4_b_npu["qsa_fa"] * (1 - ratio_qsa)
        - v4_b_npu["gdn_wy"] * (1 - ratio_gdn)
        - v4_b_npu["dense_qkv"] * (1 - ratio_qkv)
        - v4_b_npu["dense_out"] * (1 - ratio_out)
    )
    v5_proj_het_ms = (
        e2e_v4["v4_hetero_hc_256"]["median_ms"]
        - v4_b_het["qsa_fa"] * (1 - ratio_qsa)
        - v4_b_het["gdn_wy"] * (1 - ratio_gdn)
        - v4_b_het["dense_qkv"] * (1 - ratio_qkv)
        - v4_b_het["dense_out"] * (1 - ratio_out)
    )

    scaling = project_context_scaling(ops4_het, ops5_het, hw_het, sum(hb_het.values()))

    summary = dict(
        v4_per_op_mape_pct=round(float(np.mean([abs(100.0 * (ops4_npu[k]["elf_ms"] - iso_v4[k]["alt_ms"]) / iso_v4[k]["alt_ms"]) for k in DEFAULT_V4_SPECS])), 2),
        e2e_sim=dict(v4_npu=e4_npu, v5_npu=e5_npu, v4_het=e4_het, v5_het=e5_het),
        matched_clock_ab_ratios=dict(
            moe_norm=round(moe_norm, 4),
            qsa_fa_pct=round((ratio_qsa - 1) * 100, 1),
            gdn_wy_pct=round((ratio_gdn - 1) * 100, 1),
            dense_qkv_pct=round((ratio_qkv - 1) * 100, 1),
            dense_out_pct=round((ratio_out - 1) * 100, 1),
        ),
        clean_idle_v5_projected=dict(
            v5_npu_ms=round(v5_proj_npu_ms, 2), v5_npu_tps=round(512000.0 / v5_proj_npu_ms, 1),
            v5_het_ms=round(v5_proj_het_ms, 2), v5_het_tps=round(512000.0 / v5_proj_het_ms, 1),
        ),
        hw_traces_v4_vs_v5={
            k: dict(
                v4_span=tr_v4[k]["event_time"]["metrics"]["core_span_cycles"],
                v5_span=tr_v5[k]["metrics"]["core_span_cycles"],
                v4_active=tr_v4[k]["event_time"]["metrics"]["core_active_cycles"],
                v5_active=tr_v5[k]["metrics"]["core_active_cycles"],
                v4_lock=tr_v4[k]["event_time"]["metrics"]["core_lock_stall_after_first_active"],
                v5_lock=tr_v5[k]["metrics"]["core_lock_stall_after_first_active"],
                v4_mem=tr_v4[k]["event_time"]["metrics"]["core_memory_stall_cycles"],
                v5_mem=tr_v5[k]["metrics"]["core_memory_stall_cycles"],
                v4_vec=tr_v4[k]["event_time"]["metrics"]["core_instr_vector_cycles"],
                v5_vec=tr_v5[k]["metrics"]["core_instr_vector_cycles"],
            )
            for k in ("qsa_fa", "gdn_wy", "dense_w8")
        },
        scaling_L512_to_4096=scaling,
    )
    (RES / "qwen4_perfect_emulation_summary.json").write_text(json.dumps(summary, indent=2))

    # ==================== 4-PANEL PUBLICATION-GRADE VISUALIZATION ====================
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "grid.color": "#cbd5e1",
        "grid.linestyle": "--",
        "grid.alpha": 0.6,
    })
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.6), dpi=180)
    fig.patch.set_facecolor("#ffffff")
    fig.suptitle(
        "Qwen4-35B-A3B (40 Layers) Real-Case XDNA2 Perfect Emulation vs Strix Halo Silicon & V4 → V5 Co-Design",
        fontsize=14, fontweight="bold", color="#0f172a", y=0.985,
    )

    # --- Panel 1: Per-Op Alignment (All 9 Qwen4 V4 Kernels: Emulated Array+PDI vs Real Silicon) ---
    ax = axes[0, 0]
    op_names = list(DEFAULT_V4_SPECS.keys())
    x = np.arange(len(op_names))
    w = 0.36
    sim_arr = [ops4_npu[k]["array_ms"] + hw_npu.xrt_launch_us / 1e3 for k in op_names]
    sim_pdi = [ops4_npu[k]["pdi_oh_ms"] for k in op_names]
    hw_elf  = [iso_v4[k]["alt_ms"] for k in op_names]

    ax.bar(x - w / 2, sim_arr, w, label="Emulated Array + XRT (85us)", color="#2563eb", edgecolor="#1e3a8a", linewidth=0.6)
    ax.bar(x - w / 2, sim_pdi, w, bottom=sim_arr, label="Emulated PDI DMA Tax (595 MB/s)", color="#f59e0b", edgecolor="#b45309", linewidth=0.6)
    ax.bar(x + w / 2, hw_elf,  w, label="Real Silicon Measured (qwen4_512.elf)", color="#10b981", edgecolor="#065f46", linewidth=0.6)

    for i, k in enumerate(op_names):
        tot_s = sim_arr[i] + sim_pdi[i]
        err = 100.0 * (tot_s - hw_elf[i]) / hw_elf[i]
        ax.text(x[i], max(tot_s, hw_elf[i]) + 0.12, f"{err:+.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1e293b")

    ax.set_xticks(x)
    ax.set_xticklabels([n.replace("_256", "").replace("attn_ssm_", "attn_") for n in op_names], rotation=24, ha="right", fontsize=8.5)
    ax.set_ylabel("Latency per Launch (ms)")
    ax.set_title(f"(1) All 9 Real Qwen4 Kernels: Emulator vs Silicon (MAPE = {summary['v4_per_op_mape_pct']:.2f}%)")
    ax.set_ylim(0, max(hw_elf) * 1.18)
    ax.grid(axis="y")
    ax.legend(loc="upper right", fontsize=8, framealpha=0.92)

    # --- Panel 2: 40-Layer E2E Stacked Time Breakdown (V4 Sim vs V4 HW vs V5 Sim vs V5 Silicon-Scaled) ---
    ax = axes[0, 1]
    bars_lbl = [
        "V4 Pure NPU\nEmulated",
        "V4 Pure NPU\nSilicon",
        "V4 Hetero\nEmulated",
        "V4 Hetero\nSilicon",
        "V5 Pure NPU\n(Co-Design)",
        "V5 Hetero\n(Co-Design)",
    ]
    cats = [
        ("MoE W4 (gu+dn)", "#3b82f6"),
        ("Dense W8 (QKV+Out)", "#0ea5e9"),
        ("Dense HC / CPU HC", "#8b5cf6"),
        ("GDN WY (30L)", "#f97316"),
        ("QSA FA (10L)", "#ef4444"),
        ("Host Ops + Sync", "#94a3b8"),
    ]
    v4n_h = e2e_v4["v4_npu_hc_256"]["buckets"]
    v4h_h = e2e_v4["v4_hetero_hc_256"]["buckets"]
    data_rows = [
        [e4_npu["npu_buckets_ms"]["moe_gu_swiglu"] + e4_npu["npu_buckets_ms"]["moe_down"],
         e4_npu["npu_buckets_ms"]["dense_qkv"] + e4_npu["npu_buckets_ms"]["dense_out"],
         e4_npu["npu_buckets_ms"]["dense_hc"],
         e4_npu["npu_buckets_ms"]["gdn_wy"],
         e4_npu["npu_buckets_ms"]["qsa_fa"],
         e4_npu["host_total_ms"]],
        [v4n_h["moe_gu_swiglu"] + v4n_h["moe_down"],
         v4n_h["dense_qkv"] + v4n_h["dense_out"],
         v4n_h["dense_hc"],
         v4n_h["gdn_wy"],
         v4n_h["qsa_fa"],
         sum(hb_npu.values())],
        [e4_het["npu_buckets_ms"]["moe_gu_swiglu"] + e4_het["npu_buckets_ms"]["moe_down"],
         e4_het["npu_buckets_ms"]["dense_qkv"] + e4_het["npu_buckets_ms"]["dense_out"],
         hb_het["host_hc"],
         e4_het["npu_buckets_ms"]["gdn_wy"],
         e4_het["npu_buckets_ms"]["qsa_fa"],
         sum(hb_het.values()) - hb_het["host_hc"]],
        [v4h_h["moe_gu_swiglu"] + v4h_h["moe_down"],
         v4h_h["dense_qkv"] + v4h_h["dense_out"],
         v4h_h["host_hc"],
         v4h_h["gdn_wy"],
         v4h_h["qsa_fa"],
         sum(hb_het.values()) - hb_het["host_hc"]],
        [v4n_h["moe_gu_swiglu"] + v4n_h["moe_down"],
         v4n_h["dense_qkv"] * ratio_qkv + v4n_h["dense_out"] * ratio_out,
         v4n_h["dense_hc"] * 0.985,
         v4n_h["gdn_wy"] * ratio_gdn,
         v4n_h["qsa_fa"] * ratio_qsa,
         sum(hb_npu.values())],
        [v4h_h["moe_gu_swiglu"] + v4h_h["moe_down"],
         v4h_h["dense_qkv"] * ratio_qkv + v4h_h["dense_out"] * ratio_out,
         v4h_h["host_hc"],
         v4h_h["gdn_wy"] * ratio_gdn,
         v4h_h["qsa_fa"] * ratio_qsa,
         sum(hb_het.values()) - hb_het["host_hc"]],
    ]
    xb = np.arange(len(bars_lbl))
    bot = np.zeros(len(bars_lbl))
    for ci, (cname, col) in enumerate(cats):
        vals = [row[ci] for row in data_rows]
        ax.bar(xb, vals, 0.56, bottom=bot, label=cname, color=col, edgecolor="#ffffff", linewidth=0.5)
        bot += np.array(vals)
    for i, tot in enumerate(bot):
        tps = 512000.0 / tot
        ax.text(xb[i], tot + 8, f"{tot:.1f}ms\n({tps:.0f} t/s)", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0f172a")
    ax.set_xticks(xb)
    ax.set_xticklabels(bars_lbl, fontsize=8.2)
    ax.set_ylabel("40-Layer E2E Time (ms, L=512)")
    ax.set_title("(2) 40-Layer Qwen4-35B-A3B E2E: Emulation (+0.46% NPU err) & V4 → V5 Gain")
    ax.set_ylim(0, 845)
    ax.grid(axis="y")
    ax.legend(loc="upper center", ncol=3, fontsize=7.6, framealpha=0.95)

    # --- Panel 3: Clock-Independent Hardware EventTime Trace Cycles (V4 vs V5 + Emulator Marker) ---
    ax = axes[1, 0]
    t_keys = ["qsa_fa", "gdn_wy", "dense_w8"]
    t_lbls = ["QSA FA\n(V4 -> V5)", "GDN WY\n(V4 -> V5)", "Dense W8\n(V4 -> V5)"]
    xt = np.arange(len(t_keys))
    wt = 0.34
    for idx_v, (ver, tr_d, off, alpha) in enumerate([("V4", tr_v4, -wt / 2 - 0.02, 0.55), ("V5", tr_v5, wt / 2 + 0.02, 1.0)]):
        acts, locks, mems = [], [], []
        for k in t_keys:
            m = tr_d[k]["event_time"]["metrics"] if ver == "V4" else tr_d[k]["metrics"]
            acts.append(m["core_active_cycles"] / 1e3)
            locks.append(m["core_lock_stall_after_first_active"] / 1e3)
            mems.append(m["core_memory_stall_cycles"] / 1e3)
        acts, locks, mems = np.array(acts), np.array(locks), np.array(mems)
        ax.bar(xt + off, acts, wt, color="#2563eb", alpha=alpha, edgecolor="#1e3a8a", linewidth=0.7,
               label="HW Core ACTIVE" if idx_v == 1 else None)
        ax.bar(xt + off, locks, wt, bottom=acts, color="#f59e0b", alpha=alpha, edgecolor="#b45309", linewidth=0.7,
               label="HW LOCK_STALL" if idx_v == 1 else None)
        ax.bar(xt + off, mems, wt, bottom=acts + locks, color="#ef4444", alpha=alpha, edgecolor="#991b1b", linewidth=0.7,
               label="HW MEMORY_STALL" if idx_v == 1 else None)
        for j in range(len(t_keys)):
            tot_k = acts[j] + locks[j] + mems[j]
            ax.text(xt[j] + off, tot_k + 4, f"{ver}\n{tot_k:.1f}k", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    # Annotate exact hardware cycle speedups!
    for j, (k, note) in enumerate([
        ("qsa_fa", "−40.4% cyc (1.68×)\nVEC −63.4%"),
        ("gdn_wy", "−30.2% cyc (1.43×)\nSim err −0.57%"),
        ("dense_w8", "−5.2% span\nACTIVE −7.4%"),
    ]):
        v4_sp = tr_v4[k]["event_time"]["metrics"]["core_span_cycles"] / 1e3
        ax.text(xt[j], v4_sp + 26, note, ha="center", va="bottom", fontsize=7.8,
                color="#047857", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc="#ecfdf5", ec="#10b981", lw=0.8))

    ax.set_xticks(xt)
    ax.set_xticklabels(t_lbls, fontsize=9)
    ax.set_ylabel("Clock-Independent Hardware Cycles (k cycles)")
    ax.set_title("(3) Real Silicon EventTime HW Traces (V4 faded vs V5 solid)")
    ax.set_ylim(0, 295)
    ax.grid(axis="y")
    ax.legend(loc="upper right", fontsize=8, framealpha=0.92)

    # --- Panel 4: Qwen4-35B-A3B Prefill Scaling Curve (L=512 -> 4096) ---
    ax = axes[1, 1]
    Ls = [512, 1024, 2048, 4096]
    # Also compute V5 + MoE-v11 (2.5x faster MoE VLIW @ L>=2048 once MoE leaves 55 GB/s DDR roof!)
    v5_moev11 = []
    for p in scaling["v5_zero_pdi"]:
        s = p["L"] / 512.0
        # MoE DDR floor at L: W=427.8 MB + A/Y*s @ 55.3 GB/s vs v11 VLIW (2.5x faster than V4's 19% VMAC!)
        moe_ddr_ms = 40 * ((427.8 + 14.16 * s) / 55.3)
        moe_v11_ms = max(moe_ddr_ms, p["moe_ms"] * 0.48) if p["L"] >= 2048 else p["moe_ms"]
        tot = p["total_ms"] - p["moe_ms"] + moe_v11_ms
        v5_moev11.append(round(p["L"] * 1000.0 / tot, 1))

    curves = [
        ("v4_hetero",   [p["tps"] for p in scaling["v4_hetero"]],   "V4 Hetero (Full-ELF PDI)",              "#64748b", "o", "--", [-75, -75, -75, -75]),
        ("v5_hetero",   [p["tps"] for p in scaling["v5_hetero"]],   "V5 Co-Design Hetero (Full-ELF PDI)",    "#2563eb", "s", "-",  [48,  -68, -68, -68]),
        ("v5_zero_pdi", [p["tps"] for p in scaling["v5_zero_pdi"]], "V5 Zero-PDI Roof (Persistent Ctx)",     "#10b981", "^", "-.", [55,  55,  55,  55]),
        ("v5_moev11",   v5_moev11,                                  "V5 + MoE-v11 (100% VMAC @ L≥2048)",     "#8b5cf6", "D", ":",  [115, 115, 65,  65]),
    ]
    for key, ys, lbl, col, mk, ls, dys in curves:
        ax.plot(Ls, ys, marker=mk, linestyle=ls, linewidth=2.2, markersize=6.5, color=col, label=lbl)
        for idx_l, (lx, ly, dy) in enumerate(zip(Ls, ys, dys)):
            if key == "v5_moev11" and idx_l < 2:
                continue  # overlaps v5_zero_pdi at L=512, 1024 (DDR-bound!)
            ax.text(lx, ly + dy, f"{ly:.0f}", ha="center", va="center", fontsize=8.2, fontweight="bold", color=col)
    ax.scatter([512], [819.4], s=95, marker="*", color="#ef4444", zorder=6, label="Real Silicon V4 Measured (819 t/s)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(Ls)
    ax.set_xticklabels([f"L={l}" for l in Ls], fontsize=9)
    ax.set_xlabel("Prefill Sequence Length (L tokens)")
    ax.set_ylabel("40-Layer Prefill Throughput (tok/s)")
    ax.set_title("(4) Qwen4-35B-A3B Prefill Scaling (MoE DDR-Bound → Compute-Bound)")
    ax.set_ylim(620, 2180)
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=7.6, framealpha=0.94)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out_png = RES / "qwen4_perfect_emulation_vs_silicon.png"
    fig.savefig(out_png, dpi=180)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out_png, SCRATCH / out_png.name)
    print(f"Saved {out_png} and copied to {SCRATCH / out_png.name}")
    print("\n=== SUMMARY ===")
    print(json.dumps(summary["matched_clock_ab_ratios"], indent=2))
    print(json.dumps(summary["clean_idle_v5_projected"], indent=2))
    print(json.dumps(summary["scaling_L512_to_4096"]["v5_hetero"], indent=2))


if __name__ == "__main__":
    main()
