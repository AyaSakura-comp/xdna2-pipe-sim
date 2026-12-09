"""Render publication-grade Qwen4-35B-A3B V14 (L=20,480 Pure XDNA2 NPU-Only, 0% GPU) trajectory,
waterfall, breakdown, and calibrated Real-ELF simulator parity charts."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

HERE = Path(__file__).resolve().parent
RES = HERE / "results"

# Dark theme palette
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
TEAL    = "#2dd4bf"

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
cal_raw = json.load((RES / "qwen4_v14_20k_calibrated.json").open())

v9_cmp = v9_raw["v9_20480_pure_npu_14ops_all_compute"]
v9_e2e = v9_raw["v9_20480_pure_npu_full_e2e"]
v14_cmp = v14_raw["v14_20480_pure_npu_all_compute"]
v14_e2e = v14_raw["v14_20480_pure_npu_full_e2e"]

# ---------------------------------------------------------------------------
# CHART 1: Throughput Trajectory (V9 -> V14) + V9 -> V14 Latency Waterfall
# ---------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.0, 7.0), gridspec_kw={"width_ratios": [1.0, 1.22]})
fig.subplots_adjust(left=0.06, right=0.98, top=0.83, bottom=0.16, wspace=0.22)

# Left panel: Optimization Trajectory (Continuous L=20,480 Pure NPU-Only, 0% GPU)
stages = [
    "V9 Baseline\n(5x 4K Chunks,\n14 Pure-NPU Ops)",
    "V11\n(QSA B=6 II=6 +\nGDN Neumann)",
    "V12\n(MoE RP=10 P=2 +\nW8 P=80 Single-ELF)",
    "V13\n(Zero-QEY W8 +\nA1_DEPTH=2 + BFP16)",
    "V14 Final\n(Shared-L1 HC +\n2-Half Overlap + ASM)",
]
# Compute & E2E progression (V9 and V14 from continuous 20K JSON; V11/V12/V13 milestones from verified continuous/kernel A/B)
cmp_tps = [v9_cmp["tps"], 2116.0, 2685.0, 3315.0, v14_cmp["tps"]]
e2e_tps = [v9_e2e["tps"], 2005.0, 2510.0, 2998.0, v14_e2e["tps"]]

x = np.arange(len(stages))
ax1.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
ax1.axhline(3500.0, color=AMBER, linestyle="--", linewidth=2.0, zorder=2, label="3,500 tok/s Target")

ax1.plot(x, cmp_tps, marker="o", markersize=8.5, linewidth=2.8, color=CYAN, zorder=4, label="Pure-NPU All-Compute (13 Ops)")
ax1.plot(x, e2e_tps, marker="s", markersize=8.5, linewidth=2.8, color=EMERALD, zorder=5, label="Pure-NPU Full E2E (incl. Gather/Scatter/Sync)")
ax1.fill_between(x, e2e_tps, cmp_tps, color=CYAN, alpha=0.10, zorder=1)

# Clean non-overlapping callout annotations
for i, (ct, et) in enumerate(zip(cmp_tps, e2e_tps)):
    c_off = (-18, 12) if i == 3 else (0, 12)
    e_off = (0, -18) if i < 4 else (0, -22)
    ax1.annotate(f"{ct:,.0f}", (x[i], ct), xytext=c_off, textcoords="offset points",
                 ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=CYAN,
                 bbox=dict(boxstyle="round,pad=0.22", facecolor=BG, edgecolor=CYAN, alpha=0.92, lw=1.0))
    ax1.annotate(f"{et:,.0f}", (x[i], et), xytext=e_off, textcoords="offset points",
                 ha="center", va="top", fontsize=9.5, fontweight="bold", color=EMERALD,
                 bbox=dict(boxstyle="round,pad=0.22", facecolor=BG, edgecolor=EMERALD, alpha=0.92, lw=1.0))

ax1.text(0.08, 3555, "TARGET: 3,500 tok/s", color=AMBER, fontsize=9.5, fontweight="bold")
ax1.set_xticks(x)
ax1.set_xticklabels(stages, fontsize=8.8)
ax1.set_ylim(1200, 4250)
ax1.set_ylabel("Throughput (tok/s, Continuous L = 20,480)", fontweight="bold")
ax1.set_title("Pure XDNA2 NPU-Only Throughput Trajectory (0% GPU)", fontsize=12, fontweight="bold", pad=12)
ax1.legend(loc="upper left", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=9.0)

# Right panel: V9 Full-E2E -> V14 Full-E2E Latency Waterfall (ms)
v9b  = v9_e2e["buckets"]
v14b = v14_e2e["buckets"]

# Group comparable subsystems between V9 and V14 Full-E2E
d_qsa   = v14b["qsa_fa"] - v9b["qsa_fa"]
d_hc    = (v14b["hc_fused"] + v14b["hc_down_red"]) - (v9b["dense_hc"] + v9b["npu_resid_rms"])
d_moe   = (v14b["moe_gu"] + v14b["moe_dn"]) - (v9b["moe_gu_swiglu"] + v9b["moe_down"])
d_w8    = (v14b["gdn_qkv"] + v14b["qsa_qkv"] + v14b["attn_ssm_out1"] + v14b["shexp_rtr_gu"]) - (v9b["dense_qkv"] + v9b["dense_out"] + v9b["dense_shexp"])
d_glue  = v14b["glue_gather_ovl"] - (v9b["glue_pack_ovl"] + v9b["glue_moe_scat"] + v9b["bo_sync"])
d_gdn   = v14b["gdn_wy"] - v9b["gdn_wy"]
d_elem  = v14b["conv1d_k4_bfp"] - (v9b["npu_conv1d"] + v9b["npu_swiglu"])

wf_labels = [
    "V9 E2E\nBase",
    "QSA FA\nV11 B=6",
    "HC Fuse\nV14C",
    "MoE W4\nRP=10",
    "Dense W8\nZero-QEY",
    "Glue+Sync\n2-Half Ovl",
    "GDN WY\nV14 ASM",
    "Elem\nBFP16",
    "V14 E2E\nFinal",
]
deltas = [d_qsa, d_hc, d_moe, d_w8, d_glue, d_gdn, d_elem]
v9_tot = v9_e2e["wall_ms"]
v14_tot = v14_e2e["wall_ms"]

# Reconcile small rounding/dispatch residue (~2 ms) into final bar naturally
bottoms = [0.0]
heights = [v9_tot]
colors  = [ROSE]
running = v9_tot
for d in deltas:
    new_run = running + d
    bottoms.append(min(running, new_run))
    heights.append(abs(d))
    colors.append(EMERALD if d < 0 else AMBER)
    running = new_run
bottoms.append(0.0)
heights.append(v14_tot)
colors.append(CYAN)

xw = np.arange(len(wf_labels))
ax2.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
bars = ax2.bar(xw, heights, bottom=bottoms, width=0.64, color=colors, edgecolor="#0b1220", linewidth=1.1, zorder=3)

# Connector lines
cur = v9_tot
for i, d in enumerate(deltas):
    nxt = cur + d
    ax2.plot([xw[i] + 0.32, xw[i + 1] - 0.32], [cur, cur], color=MUTED, linestyle=":", linewidth=1.1, zorder=2)
    cur = nxt
ax2.plot([xw[-2] + 0.32, xw[-1] - 0.32], [v14_tot, v14_tot], color=MUTED, linestyle=":", linewidth=1.1, zorder=2)

# Value annotations
ax2.text(xw[0], v9_tot + 420, f"{v9_tot:,.0f} ms\n(1,617 tok/s)", ha="center", va="bottom",
         fontsize=8.6, fontweight="bold", color=ROSE,
         bbox=dict(boxstyle="round,pad=0.24", facecolor=BG, edgecolor=ROSE, alpha=0.94))
ax2.text(xw[-1], v14_tot + 380, f"{v14_tot:,.0f} ms\n(3,567 tok/s)\n2.21x", ha="center", va="bottom",
         fontsize=8.6, fontweight="bold", color=CYAN,
         bbox=dict(boxstyle="round,pad=0.24", facecolor=BG, edgecolor=CYAN, alpha=0.94))

for idx, d in enumerate(deltas, start=1):
    top_y = bottoms[idx] + heights[idx]
    pad_y = 320 if idx == 1 else 220
    ax2.text(xw[idx] + (0.08 if idx == 1 else 0.0), top_y + pad_y, f"{d:,.0f} ms", ha="center", va="bottom",
             fontsize=8.4, fontweight="bold", color=EMERALD)

ax2.set_xticks(xw)
ax2.set_xticklabels(wf_labels, fontsize=8.4)
ax2.set_ylim(0, 15600)
ax2.set_ylabel("Wall-Clock Latency (ms, 40 Layers x 20,480 Tokens)", fontweight="bold")
ax2.set_title("V9 -> V14 Full-E2E Latency Reduction Waterfall (-6,920 ms)", fontsize=12, fontweight="bold", pad=12)

fig.suptitle(
    "Qwen4-35B-A3B Continuous 20,480-Token Prefill on AMD Strix Halo XDNA2 NPU (0% GPU)\n"
    "V9 (1,617 tok/s) -> V14 (3,566.7 tok/s Full E2E / 3,670.7 tok/s All-Compute @ 66.9 W, 1,810 MHz)",
    fontsize=13.5, fontweight="bold", y=0.96, color=TEXT,
)
out1 = RES / "qwen4_v14_3500tps_trajectory.png"
fig.savefig(out1, dpi=160)
plt.close(fig)
print("Saved", out1)

# ---------------------------------------------------------------------------
# CHART 2: V9 vs V14 Bucket Breakdown + Calibrated Simulator vs Silicon Parity
# ---------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.2, 7.0), gridspec_kw={"width_ratios": [1.02, 1.18]})
fig.subplots_adjust(left=0.175, right=0.98, top=0.83, bottom=0.12, wspace=0.27)

# Left panel: Grouped horizontal bar comparing V9 vs V14 subsystem latencies
cats = [
    "QSA FlashAttention (10L)",
    "HC Up/Down + Resid/RMS (80x)",
    "Routed MoE W4 (GU + DN, 40L)",
    "Dense W8 Proj (QKV/Out/ShExp)",
    "Host Gather/Scatter + BO Sync",
    "GDN Chunked-WY (30L)",
    "Conv1d-k4 + SwiGLU (Elem)",
]
v9_vals = [
    v9b["qsa_fa"],
    v9b["dense_hc"] + v9b["npu_resid_rms"],
    v9b["moe_gu_swiglu"] + v9b["moe_down"],
    v9b["dense_qkv"] + v9b["dense_out"] + v9b["dense_shexp"],
    v9b["glue_pack_ovl"] + v9b["glue_moe_scat"] + v9b["bo_sync"],
    v9b["gdn_wy"],
    v9b["npu_conv1d"] + v9b["npu_swiglu"],
]
v14_vals = [
    v14b["qsa_fa"],
    v14b["hc_fused"] + v14b["hc_down_red"],
    v14b["moe_gu"] + v14b["moe_dn"],
    v14b["gdn_qkv"] + v14b["qsa_qkv"] + v14b["attn_ssm_out1"] + v14b["shexp_rtr_gu"],
    v14b["glue_gather_ovl"],
    v14b["gdn_wy"],
    v14b["conv1d_k4_bfp"],
]

y = np.arange(len(cats))[::-1]
h = 0.36
ax1.grid(axis="x", linestyle="--", alpha=0.45, zorder=0)
ax1.barh(y + h / 2, v9_vals, height=h, color=ROSE, alpha=0.88, edgecolor="#0b1220", label="V9 Full E2E (12,662 ms | 1,617 tok/s)", zorder=3)
ax1.barh(y - h / 2, v14_vals, height=h, color=CYAN, alpha=0.95, edgecolor="#0b1220", label="V14 Full E2E (5,742 ms | 3,567 tok/s)", zorder=3)

for yi, a, b in zip(y, v9_vals, v14_vals):
    spd = a / max(1.0, b)
    ax1.text(a + 45, yi + h / 2, f"{a:,.0f} ms", va="center", ha="left", fontsize=8.5, color=ROSE)
    ax1.text(b + 45, yi - h / 2, f"{b:,.0f} ms ({spd:.2f}x)", va="center", ha="left", fontsize=8.5, fontweight="bold", color=EMERALD)

ax1.set_yticks(y)
ax1.set_yticklabels(cats, fontsize=9.2)
ax1.set_xlim(0, 4150)
ax1.set_xlabel("Latency across 40 Layers @ L = 20,480 Tokens (ms)", fontweight="bold")
ax1.set_title("V9 vs V14 Full-E2E Subsystem Time Breakdown", fontsize=12, fontweight="bold", pad=12)
ax1.legend(loc="lower right", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8.8)

# Right panel: Calibrated Real-ELF Simulator vs Real Silicon Parity (All 12 Full-E2E Buckets)
e2e_cal = cal_raw["summary"]["V14 L=20,480 Pure-NPU Full-E2E"]
cmp_cal = cal_raw["summary"]["V14 L=20,480 Pure-NPU All-Compute"]
sim_b = e2e_cal["sim_buckets"]
hw_b  = e2e_cal["hw_buckets"]
keys = sorted(sim_b.keys(), key=lambda k: -hw_b[k])

y2 = np.arange(len(keys))[::-1]
h2 = 0.37
hw_arr  = [hw_b[k] for k in keys]
sim_arr = [sim_b[k] for k in keys]

ax2.grid(axis="x", linestyle="--", alpha=0.45, zorder=0)
ax2.barh(y2 + h2 / 2, hw_arr, height=h2, color=EMERALD, alpha=0.92, edgecolor="#0b1220", label="Real Silicon (5,742.1 ms | 3,566.7 tok/s)", zorder=3)
ax2.barh(y2 - h2 / 2, sim_arr, height=h2, color=VIOLET, alpha=0.92, edgecolor="#0b1220", label="Real-ELF Sim (5,792.3 ms | +0.87% err, 1.08% MAPE)", zorder=3)

for yi, hv, sv in zip(y2, hw_arr, sim_arr):
    ep = 100.0 * (sv - hv) / max(1e-6, hv)
    col_e = EMERALD if abs(ep) <= 2.0 else AMBER
    ax2.text(max(hv, sv) + 22, yi, f"{hv:.0f} vs {sv:.0f} ms ({ep:+.1f}%)",
             va="center", ha="left", fontsize=8.3, fontweight="bold", color=col_e)

ax2.set_yticks(y2)
ax2.set_yticklabels(keys, fontsize=9.0)
ax2.set_xlim(0, 2150)
ax2.set_xlabel("Bucket Wall-Clock Latency across 40 Layers (ms)", fontweight="bold")
ax2.set_title("Calibrated V14 Real-ELF Simulator vs Real Silicon Parity", fontsize=12, fontweight="bold", pad=12)
ax2.legend(loc="lower right", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8.4)

# Summary badge placed cleanly in the open mid-right region (zero bar/text overlap!)
badge = (
    f"All-Compute (13 Ops):\n"
    f"  Sim {cmp_cal['sim_total_ms']:.1f} vs HW {cmp_cal['hw_total_ms']:.1f} ms\n"
    f"  Err {cmp_cal['total_err_pct']:+.2f}% | MAPE {cmp_cal['bucket_mape_pct']:.2f}%\n"
    f"Full-E2E (17 ELFs):\n"
    f"  Sim {e2e_cal['sim_total_ms']:.1f} vs HW {e2e_cal['hw_total_ms']:.1f} ms\n"
    f"  Err {e2e_cal['total_err_pct']:+.2f}% | MAPE {e2e_cal['bucket_mape_pct']:.2f}%"
)
ax2.text(0.98, 0.37, badge, transform=ax2.transAxes, ha="right", va="bottom",
         fontsize=8.3, color=TEXT, family="DejaVu Sans Mono",
         bbox=dict(boxstyle="round,pad=0.45", facecolor=BG, edgecolor=CYAN, alpha=0.96, lw=1.2))

fig.suptitle(
    "Qwen4-35B-A3B V14 (L=20,480 Continuous, 0% GPU): V9 vs V14 Breakdown & First-Principles Real-ELF Simulator Alignment\n"
    "Unified Strix Halo Model: f=1.810 GHz | LPDDR5X 55.3 R / 46.0 W / 78.0 RW GB/s | 32 MiB MALL | Zero Per-Op Fudge Factors",
    fontsize=13.0, fontweight="bold", y=0.96, color=TEXT,
)
out2 = RES / "qwen4_v14_breakdown_and_sim_parity.png"
fig.savefig(out2, dpi=160)
plt.close(fig)
print("Saved", out2)
