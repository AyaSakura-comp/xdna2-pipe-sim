"""Render publication-grade Qwen4-35B-A3B V15 (L=20,480 Pure XDNA2 NPU-Only, 0% GPU) trajectory,
V14->V15 latency waterfall, V9/V14/V15 subsystem breakdown, and calibrated Real-ELF simulator parity charts."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RES = HERE / "results"

BG      = "#0f172a"
PANEL   = "#1e293b"
GRID    = "#334155"
TEXT    = "#f8fafc"
MUTED   = "#94a3b8"
CYAN    = "#38bdf8"
EMERALD = "#34d399"
AMBER   = "#fbbf24"
ROSE    = "#fb7185"
VIOLET  = "#a78bfa"
ORANGE  = "#fb923c"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT,
    "xtick.color": TEXT,
    "ytick.color": TEXT,
    "text.color": TEXT,
    "grid.color": GRID,
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
})

v9_raw  = json.load((RES / "qwen4_v9_20480_continuous_npu_only.json").open())
v14_raw = json.load((RES / "qwen4_v14_20480_continuous_npu_only.json").open())
v15_raw = json.load((RES / "qwen4_v15_20480_continuous_npu_only.json").open())
cal_raw = json.load((RES / "qwen4_v15_20k_calibrated.json").open())

v9_cmp  = v9_raw["v9_20480_pure_npu_14ops_all_compute"]
v9_e2e  = v9_raw["v9_20480_pure_npu_full_e2e"]
v14_cmp = v14_raw["v14_20480_pure_npu_all_compute"]
v14_e2e = v14_raw["v14_20480_pure_npu_full_e2e"]
v15_cmp = v15_raw["v15_20480_pure_npu_all_compute"]
v15_e2e = v15_raw["v15_20480_pure_npu_full_e2e"]

# ---------------------------------------------------------------------------
# CHART 1: Trajectory (V9 -> V15) + V14 -> V15 Full-E2E Latency Waterfall
# ---------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.6, 7.2), gridspec_kw={"width_ratios": [1.08, 1.15]})
fig.subplots_adjust(left=0.06, right=0.98, top=0.83, bottom=0.17, wspace=0.22)

stages = [
    "V9 Base\n(5x4K, 14 Ops)",
    "V11\n(QSA B=6 +\nGDN Neumann)",
    "V12\n(MoE RP=10 +\nW8 P=80 ELF)",
    "V13\n(Zero-QEY +\nA1_D2+BFP16)",
    "V14\n(Shared-L1 HC +\n2-Half Ovl)",
    "V15 Final\n(QSA V12 + II=20\nSwiGLU + fill@4)",
]
cmp_tps = [v9_cmp["tps"], 2116.0, 2685.0, 3315.0, v14_cmp["tps"], v15_cmp["tps"]]
e2e_tps = [v9_e2e["tps"], 2005.0, 2510.0, 2998.0, v14_e2e["tps"], v15_e2e["tps"]]

x = np.arange(len(stages))
ax1.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
ax1.axhline(3500.0, color=AMBER, linestyle="--", linewidth=1.8, zorder=2, label="3,500 tok/s Milestone")
ax1.axhline(4000.0, color=VIOLET, linestyle=":", linewidth=1.6, zorder=2, label="4,000 tok/s Roofline Target")

ax1.plot(x, cmp_tps, marker="o", markersize=8.5, linewidth=2.8, color=CYAN, zorder=4, label="Pure-NPU All-Compute (13 Ops)")
ax1.plot(x, e2e_tps, marker="s", markersize=8.5, linewidth=2.8, color=EMERALD, zorder=5, label="Pure-NPU Full E2E (incl. Gather/Scatter/Sync)")
ax1.fill_between(x, e2e_tps, cmp_tps, color=CYAN, alpha=0.10, zorder=1)

for i, (ct, et) in enumerate(zip(cmp_tps, e2e_tps)):
    c_off = (-10, 12) if i == 4 else (0, 12)
    e_off = (6, -20) if i == 4 else (0, -20)
    ax1.annotate(f"{ct:,.0f}", (x[i], ct), xytext=c_off, textcoords="offset points",
                 ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=CYAN,
                 bbox=dict(boxstyle="round,pad=0.20", facecolor=BG, edgecolor=CYAN, alpha=0.92, lw=1.0))
    ax1.annotate(f"{et:,.0f}", (x[i], et), xytext=e_off, textcoords="offset points",
                 ha="center", va="top", fontsize=9.0, fontweight="bold", color=EMERALD,
                 bbox=dict(boxstyle="round,pad=0.20", facecolor=BG, edgecolor=EMERALD, alpha=0.92, lw=1.0))

ax1.set_xticks(x)
ax1.set_xticklabels(stages, fontsize=8.3)
ax1.set_ylim(1200, 4450)
ax1.set_ylabel("Throughput (tok/s, Continuous L = 20,480)", fontweight="bold")
ax1.set_title("Pure XDNA2 NPU-Only Throughput Trajectory (0% GPU)", fontsize=12, fontweight="bold", pad=12)
ax1.legend(loc="upper left", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8.6)

# Right panel: V14 Full-E2E -> V15 Full-E2E Latency Reduction Waterfall (zoomed 5,100..5,900 ms)
v14b = v14_e2e["buckets"]
v15b = v15_e2e["buckets"]

d_qsa  = v15b["qsa_fa"] - v14b["qsa_fa"]
d_moe  = (v15b["moe_gu"] + v15b["moe_dn"]) - (v14b["moe_gu"] + v14b["moe_dn"])
d_w8   = (v15b["gdn_qkv"] + v15b["qsa_qkv"] + v15b["attn_ssm_out1"] + v15b["shexp_rtr_gu"]) - (
         v14b["gdn_qkv"] + v14b["qsa_qkv"] + v14b["attn_ssm_out1"] + v14b["shexp_rtr_gu"])
d_glue = v15b["glue_gather_ovl"] - v14b["glue_gather_ovl"]
d_gdn  = v15b["gdn_wy"] - v14b["gdn_wy"]
d_hc   = (v15b["hc_fused"] + v15b["hc_down_red"] + v15b["conv1d_k4_bfp"]) - (
         v14b["hc_fused"] + v14b["hc_down_red"] + v14b["conv1d_k4_bfp"])

wf_labels = [
    "V14 E2E\nBase",
    "QSA FA V12\nFused ASM",
    "MoE W4 V15b\nII=20 SwiGLU",
    "Dense W8\nfill@4 ASM",
    "2-Half\nOverlap",
    "GDN WY V15\n98.5% DDR",
    "HC + Elem\nNoise/Jit",
    "V15 E2E\nFinal",
]
deltas = [d_qsa, d_moe, d_w8, d_glue, d_gdn, d_hc]
v14_tot = v14_e2e["wall_ms"]
v15_tot = v15_e2e["wall_ms"]

y_base = 5050.0
bottoms = [y_base]
heights = [v14_tot - y_base]
colors  = [AMBER]
running = v14_tot
for d in deltas:
    new_run = running + d
    bottoms.append(min(running, new_run))
    heights.append(abs(d))
    colors.append(EMERALD if d < 0 else ROSE)
    running = new_run
bottoms.append(y_base)
heights.append(v15_tot - y_base)
colors.append(CYAN)

xw = np.arange(len(wf_labels))
ax2.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
ax2.bar(xw, heights, bottom=bottoms, width=0.62, color=colors, edgecolor="#0b1220", linewidth=1.1, zorder=3)

cur = v14_tot
for i, d in enumerate(deltas):
    nxt = cur + d
    ax2.plot([xw[i] + 0.31, xw[i + 1] - 0.31], [cur, cur], color=MUTED, linestyle=":", linewidth=1.1, zorder=2)
    cur = nxt
ax2.plot([xw[-2] + 0.31, xw[-1] - 0.31], [v15_tot, v15_tot], color=MUTED, linestyle=":", linewidth=1.1, zorder=2)

ax2.text(xw[0], v14_tot + 28, f"{v14_tot:,.1f} ms\n(3,567 tok/s)", ha="center", va="bottom",
         fontsize=8.4, fontweight="bold", color=AMBER,
         bbox=dict(boxstyle="round,pad=0.22", facecolor=BG, edgecolor=AMBER, alpha=0.94))
ax2.text(xw[-1], v15_tot + 28, f"{v15_tot:,.1f} ms\n(3,811 tok/s)\n+244.5 tok/s", ha="center", va="bottom",
         fontsize=8.4, fontweight="bold", color=CYAN,
         bbox=dict(boxstyle="round,pad=0.22", facecolor=BG, edgecolor=CYAN, alpha=0.94))

for idx, d in enumerate(deltas, start=1):
    top_y = bottoms[idx] + heights[idx]
    ax2.text(xw[idx], top_y + 18, f"{d:+.1f} ms", ha="center", va="bottom",
             fontsize=8.3, fontweight="bold", color=EMERALD if d < 0 else ROSE)

ax2.set_xticks(xw)
ax2.set_xticklabels(wf_labels, fontsize=8.2)
ax2.set_ylim(y_base, 5940)
ax2.set_ylabel("Wall-Clock Latency (ms, 40 Layers x 20,480 Tokens)", fontweight="bold")
ax2.set_title(f"V14 -> V15 Full-E2E Latency Reduction Waterfall ({v15_tot - v14_tot:+.1f} ms)", fontsize=12, fontweight="bold", pad=12)

fig.suptitle(
    "Qwen4-35B-A3B Continuous 20,480-Token Prefill on AMD Strix Halo XDNA2 NPU (0% GPU)\n"
    "V9 (1,617 tok/s) -> V14 (3,567 tok/s) -> V15 (3,811.2 tok/s Full E2E / 3,927.1 tok/s All-Compute @ 64.5-76.0 W)",
    fontsize=13.2, fontweight="bold", y=0.96, color=TEXT,
)
out1 = RES / "qwen4_v15_3900tps_trajectory.png"
fig.savefig(out1, dpi=160)
plt.close(fig)
print("Saved", out1)

# ---------------------------------------------------------------------------
# CHART 2: V9 vs V14 vs V15 Subsystem Breakdown + V15 Calibrated Simulator Parity
# ---------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.6, 7.2), gridspec_kw={"width_ratios": [1.02, 1.18]})
fig.subplots_adjust(left=0.175, right=0.98, top=0.83, bottom=0.12, wspace=0.27)

v9b = v9_e2e["buckets"]
cats = [
    "QSA FlashAttention (10L)",
    "HC Up/Down + Resid/RMS (80x)",
    "Routed MoE W4 (GU + DN, 40L)",
    "Dense W8 Proj (QKV/Out/ShExp)",
    "GDN Chunked-WY (30L)",
    "Conv1d-k4 + SwiGLU (Elem)",
    "Host Gather/Scatter + BO Sync",
]
v9_vals = [
    v9b["qsa_fa"],
    v9b["dense_hc"] + v9b["npu_resid_rms"],
    v9b["moe_gu_swiglu"] + v9b["moe_down"],
    v9b["dense_qkv"] + v9b["dense_out"] + v9b["dense_shexp"],
    v9b["gdn_wy"],
    v9b["npu_conv1d"] + v9b["npu_swiglu"],
    v9b["glue_pack_ovl"] + v9b["glue_moe_scat"] + v9b["bo_sync"],
]
v14_vals = [
    v14b["qsa_fa"],
    v14b["hc_fused"] + v14b["hc_down_red"],
    v14b["moe_gu"] + v14b["moe_dn"],
    v14b["gdn_qkv"] + v14b["qsa_qkv"] + v14b["attn_ssm_out1"] + v14b["shexp_rtr_gu"],
    v14b["gdn_wy"],
    v14b["conv1d_k4_bfp"],
    v14b["glue_gather_ovl"],
]
v15_vals = [
    v15b["qsa_fa"],
    v15b["hc_fused"] + v15b["hc_down_red"],
    v15b["moe_gu"] + v15b["moe_dn"],
    v15b["gdn_qkv"] + v15b["qsa_qkv"] + v15b["attn_ssm_out1"] + v15b["shexp_rtr_gu"],
    v15b["gdn_wy"],
    v15b["conv1d_k4_bfp"],
    v15b["glue_gather_ovl"],
]

y = np.arange(len(cats))[::-1]
h = 0.27
ax1.grid(axis="x", linestyle="--", alpha=0.45, zorder=0)
ax1.barh(y + h, v9_vals,  height=h, color=ROSE,  alpha=0.85, edgecolor="#0b1220", label="V9 Full E2E (12,662 ms | 1,617 tok/s)", zorder=3)
ax1.barh(y,     v14_vals, height=h, color=AMBER, alpha=0.88, edgecolor="#0b1220", label="V14 Full E2E (5,742 ms | 3,567 tok/s)", zorder=3)
ax1.barh(y - h, v15_vals, height=h, color=CYAN,  alpha=0.96, edgecolor="#0b1220", label="V15 Full E2E (5,374 ms | 3,811 tok/s)", zorder=3)

for yi, a, c in zip(y, v9_vals, v15_vals):
    spd = a / max(1.0, c)
    ax1.text(a + 45, yi + h, f"{a:,.0f} ms", va="center", ha="left", fontsize=8.0, color=ROSE)
    ax1.text(c + 45, yi - h, f"{c:,.0f} ms ({spd:.2f}x vs V9)", va="center", ha="left", fontsize=8.3, fontweight="bold", color=EMERALD)

ax1.set_yticks(y)
ax1.set_yticklabels(cats, fontsize=9.1)
ax1.set_xlim(0, 4250)
ax1.set_xlabel("Latency across 40 Layers @ L = 20,480 Tokens (ms)", fontweight="bold")
ax1.set_title("V9 -> V14 -> V15 Full-E2E Subsystem Time Breakdown", fontsize=12, fontweight="bold", pad=12)
ax1.legend(loc="lower right", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8.5)

# Right panel: Calibrated V15 Real-ELF Simulator vs Real Silicon Parity (All 12 Full-E2E Buckets)
e2e_cal = cal_raw["summary"]["V15 L=20,480 Pure-NPU Full-E2E"]
cmp_cal = cal_raw["summary"]["V15 L=20,480 Pure-NPU All-Compute"]
sim_b = e2e_cal["sim_buckets"]
hw_b  = e2e_cal["hw_buckets"]
keys = sorted(sim_b.keys(), key=lambda k: -hw_b[k])

y2 = np.arange(len(keys))[::-1]
h2 = 0.37
hw_arr  = [hw_b[k] for k in keys]
sim_arr = [sim_b[k] for k in keys]

ax2.grid(axis="x", linestyle="--", alpha=0.45, zorder=0)
ax2.barh(y2 + h2 / 2, hw_arr, height=h2, color=EMERALD, alpha=0.92, edgecolor="#0b1220",
         label=f"Real Silicon ({e2e_cal['hw_total_ms']:,.1f} ms | {e2e_cal['hw_tps']:,.1f} tok/s)", zorder=3)
ax2.barh(y2 - h2 / 2, sim_arr, height=h2, color=VIOLET, alpha=0.92, edgecolor="#0b1220",
         label=f"V15 Real-ELF Sim ({e2e_cal['sim_total_ms']:,.1f} ms | {e2e_cal['total_err_pct']:+.2f}% err, {e2e_cal['bucket_mape_pct']:.2f}% MAPE)", zorder=3)

for yi, hv, sv in zip(y2, hw_arr, sim_arr):
    ep = 100.0 * (sv - hv) / max(1e-6, hv)
    col_e = EMERALD if abs(ep) <= 2.0 else AMBER
    ax2.text(max(hv, sv) + 22, yi, f"{hv:.0f} vs {sv:.0f} ms ({ep:+.1f}%)",
             va="center", ha="left", fontsize=8.3, fontweight="bold", color=col_e)

ax2.set_yticks(y2)
ax2.set_yticklabels(keys, fontsize=9.0)
ax2.set_xlim(0, 1950)
ax2.set_xlabel("Bucket Wall-Clock Latency across 40 Layers (ms)", fontweight="bold")
ax2.set_title("Calibrated V15 Real-ELF Simulator vs Real Silicon Parity", fontsize=12, fontweight="bold", pad=12)
ax2.legend(loc="lower right", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8.3)

badge = (
    f"All-Compute (13 Ops):\n"
    f"  Sim {cmp_cal['sim_total_ms']:.1f} vs HW {cmp_cal['hw_total_ms']:.1f} ms\n"
    f"  Err {cmp_cal['total_err_pct']:+.2f}% | MAPE {cmp_cal['bucket_mape_pct']:.2f}%\n"
    f"Full-E2E (17 ELFs):\n"
    f"  Sim {e2e_cal['sim_total_ms']:.1f} vs HW {e2e_cal['hw_total_ms']:.1f} ms\n"
    f"  Err {e2e_cal['total_err_pct']:+.2f}% | MAPE {e2e_cal['bucket_mape_pct']:.2f}%"
)
ax2.text(0.98, 0.35, badge, transform=ax2.transAxes, ha="right", va="bottom",
         fontsize=8.3, color=TEXT, family="DejaVu Sans Mono",
         bbox=dict(boxstyle="round,pad=0.45", facecolor=BG, edgecolor=CYAN, alpha=0.96, lw=1.2))

fig.suptitle(
    "Qwen4-35B-A3B V15 (L=20,480 Continuous, 0% GPU): V9->V15 Breakdown & First-Principles Real-ELF Simulator Parity\n"
    "Unified Strix Halo Model: LPDDR5X Convex-Hull Duplex + ELF L1 4x16KiB Bank Map + CFG Trampoline Parser (Zero Fudge Factors)",
    fontsize=12.8, fontweight="bold", y=0.96, color=TEXT,
)
out2 = RES / "qwen4_v15_breakdown_and_sim_parity.png"
fig.savefig(out2, dpi=160)
plt.close(fig)
print("Saved", out2)
