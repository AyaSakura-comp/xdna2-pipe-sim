"""Render publication-grade Qwen4-35B-A3B V16 Live `llama-server` Full-Trunk Pure-NPU Prefill
(L=21,154 tokens, 0% GPU Prefill + 109.5 tok/s Untouched GPU MTP-3 Decode) progression,
latency waterfall, subsystem evolution, and calibrated Real-ELF simulator parity charts."""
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
    "font.size": 10.2,
})

cal = json.load((RES / "qwen4_v16_llama_21k_calibrated.json").open())["summary"]

# Exact silicon-measured live `llama-server` V16 21K progression (0% GPU prefill, gfx_act_med = 1.0%)
# Sources: results/v16_runs/v16_full_{iter0,p2,p3,p4a,p4b,p4c,p4d}_{prof,prod}.json
p2_b = {
    "hc": 3004.6, "qsa_fa": 1916.7, "moe_gu": 1455.5, "moe_dn": 1492.9,
    "gdn_qkv": 789.4, "shexp+rtr": 737.4, "gdn_out": 509.4, "qsa_idx": 996.1,
    "gdn_wy": 355.6, "gdn_prep": 317.2, "emb+ple": 1565.1, "qsa_out": 91.2,
    "comb+head": 17.5 + 27.1,
}
p2_b["qsa_unp+glue"] = round(13697.2 - sum(p2_b.values()), 1)

p4b_b = {
    "hc": 2595.4, "qsa_fa": 1733.0, "moe_gu": 1491.6, "moe_dn": 1538.3,
    "gdn_qkv": 788.0, "shexp+rtr": 535.7, "gdn_out": 488.2, "qsa_idx": 829.1,
    "gdn_wy": 353.8, "gdn_prep": 280.6, "emb+ple": 532.1, "qsa_out": 91.1,
    "comb+head": 11.1 + 36.5,
}
p4b_b["qsa_unp+glue"] = round(11471.3 - sum(p4b_b.values()), 1)

p4d_b = cal["hw_buckets"]

# ---------------------------------------------------------------------------
# CHART 1: Live `llama-server` 21K Trajectory + Pass 2 -> Pass 4D Waterfall
# ---------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18.0, 7.4), gridspec_kw={"width_ratios": [1.10, 1.15]})
fig.subplots_adjust(left=0.055, right=0.985, top=0.82, bottom=0.18, wspace=0.22)

stages = [
    "V15 Single-Op\n(ub=4096,\nmoe+dense)",
    "V16 Iter 0\n(First Full\nTrunk)",
    "V16 Pass 2\n(Stage B+C\nQSA V13)",
    "V16 Pass 3\n(Async MoE\n+ SDMA KV)",
    "V16 Pass 4A\n(AVX-512 HC\n+ ShExp)",
    "V16 Pass 4B\n(8T madvise\nPLE)",
    "V16 Pass 4C\n(V14.1 QSA\n+ Arch-Z BF16)",
    "V16 Pass 4D\n(Split-NT+\nclflushopt)",
]
trunk_tps = [None,   501.6, 1544.4, 1663.5, 1702.6, 1844.1, 2220.7, 2255.6]
e2e_tps   = [1172.5, None,  None,   1582.4, 1569.0, 1766.1, 2082.5, 2107.7]

x = np.arange(len(stages))
ax1.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
ax1.axhline(1172.5, color=ROSE, linestyle="--", linewidth=1.6, zorder=2, label="V15 Single-Op Live Baseline (1,173 tok/s)")
ax1.axhline(2000.0, color=AMBER, linestyle="--", linewidth=1.6, zorder=2, label="2,000 tok/s Live HTTP Milestone")

# Plot Trunk line (indices 1..7)
tx = [i for i, v in enumerate(trunk_tps) if v is not None]
tv = [v for v in trunk_tps if v is not None]
ax1.plot(tx, tv, marker="o", markersize=8.0, linewidth=2.6, color=CYAN, zorder=4, label="V16 Internal Full-Trunk (21,154t, 0% GPU)")

# Plot Live HTTP E2E line (indices 0, 3..7)
ex = [i for i, v in enumerate(e2e_tps) if v is not None]
ev = [v for v in e2e_tps if v is not None]
ax1.plot(ex[1:], ev[1:], marker="s", markersize=8.0, linewidth=2.6, color=EMERALD, zorder=5, label="Live llama-server HTTP E2E (incl. MTP-3 Pre)")
ax1.scatter([0], [1172.5], marker="D", s=85, color=ROSE, zorder=6)

for i, v in enumerate(trunk_tps):
    if v is None:
        continue
    dy = 13 if i not in (3, 4) else (16 if i == 3 else 22)
    dx = -8 if i == 6 else (4 if i == 7 else 0)
    ax1.annotate(f"{v:,.0f}", (i, v), xytext=(dx, dy), textcoords="offset points",
                 ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=CYAN,
                 bbox=dict(boxstyle="round,pad=0.18", facecolor=BG, edgecolor=CYAN, alpha=0.92, lw=0.9))

for i, v in enumerate(e2e_tps):
    if v is None:
        continue
    col = ROSE if i == 0 else EMERALD
    dy = 13 if i == 0 else (-19 if i != 4 else -24)
    dx = -8 if i == 6 else (4 if i == 7 else 0)
    va = "bottom" if i == 0 else "top"
    ax1.annotate(f"{v:,.0f}", (i, v), xytext=(dx, dy), textcoords="offset points",
                 ha="center", va=va, fontsize=8.4, fontweight="bold", color=col,
                 bbox=dict(boxstyle="round,pad=0.18", facecolor=BG, edgecolor=col, alpha=0.92, lw=0.9))

# Accuracy + Decode badge inside ax1
acc_badge = (
    "Pass 4D Silicon Gates (ALL PASS):\n"
    "  WikiText2 8x512  PPL = 7.512 (<=7.55)\n"
    "  WikiText2 1x8192 PPL = 7.865 (<=7.90)\n"
    "  Live 21K GPU MTP-3 Dec = 109.5 tok/s\n"
    "  Prefill SMU: gfx_act=1.0% | 1786 MHz"
)
ax1.text(0.98, 0.04, acc_badge, transform=ax1.transAxes, ha="right", va="bottom",
         fontsize=8.0, color=TEXT, family="DejaVu Sans Mono",
         bbox=dict(boxstyle="round,pad=0.38", facecolor=BG, edgecolor=EMERALD, alpha=0.95, lw=1.1))

ax1.set_xticks(x)
ax1.set_xticklabels(stages, fontsize=7.6)
ax1.set_ylim(250, 2680)
ax1.set_ylabel("Prefill Throughput (tok/s @ L = 21,154)", fontweight="bold")
ax1.set_title("Live llama-server 21K Pure-NPU Prefill Trajectory (0% GPU)", fontsize=11.8, fontweight="bold", pad=12)
ax1.legend(loc="upper left", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8.0)

# Right panel: Pass 2 (13,697 ms) -> Pass 4D (9,378 ms) Latency Reduction Waterfall
d_ple  = p4d_b["emb+ple"] - p2_b["emb+ple"]                                  # -1468.8
d_idx  = p4d_b["qsa_idx"] - p2_b["qsa_idx"]                                  # -609.8
d_moe  = (p4d_b["moe_gu"] + p4d_b["moe_dn"]) - (p2_b["moe_gu"] + p2_b["moe_dn"])  # -591.2
d_hc   = p4d_b["hc"] - p2_b["hc"]                                            # -544.6
d_fa   = p4d_b["qsa_fa"] - p2_b["qsa_fa"]                                    # -533.5
d_sh   = (p4d_b["shexp+rtr"] + p4d_b["gdn_prep"] + p4d_b["gdn_out"] + p4d_b["gdn_qkv"] + p4d_b["gdn_wy"]) - (
          p2_b["shexp+rtr"] + p2_b["gdn_prep"] + p2_b["gdn_out"] + p2_b["gdn_qkv"] + p2_b["gdn_wy"])  # -322.5
d_oth  = (p4d_b["qsa_out"] + p4d_b["comb+head"] + p4d_b["qsa_unp+glue"]) - (
          p2_b["qsa_out"] + p2_b["comb+head"] + p2_b["qsa_unp+glue"])        # -248.6

wf_labels = [
    "Pass 2\nTrunk\nBase",
    "8T madvise\nPLE Gather\nPrefetch",
    "QSA Index\nAVX-512 +\nSDMA KV",
    "Arch-Z BF16\n+ 10-Tier\nMoE W4",
    "FP16 res_hc\n+ Split-NT\nclflushopt",
    "V14.1 Mask\nQSA ASM\n(1508c/tile)",
    "ShExp+Rtr\n+ GDN\nHost Glue",
    "Defer Comb\n+ Unpack\nGlue",
    "Pass 4D\nTrunk\nFinal",
]
deltas = [d_ple, d_idx, d_moe, d_hc, d_fa, d_sh, d_oth]
p2_tot = 13697.2
p4d_tot = 9378.2
y_base = 8200.0

bottoms = [y_base]
heights = [p2_tot - y_base]
colors  = [AMBER]
running = p2_tot
for d in deltas:
    nr = running + d
    bottoms.append(min(running, nr))
    heights.append(abs(d))
    colors.append(EMERALD if d < 0 else ROSE)
    running = nr
bottoms.append(y_base)
heights.append(p4d_tot - y_base)
colors.append(CYAN)

xw = np.arange(len(wf_labels))
ax2.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
bars = ax2.bar(xw, heights, bottom=bottoms, width=0.60, color=colors, edgecolor=BG, linewidth=1.2, zorder=3)

# Connector lines
run_line = p2_tot
for i, d in enumerate(deltas):
    ax2.plot([xw[i] + 0.30, xw[i + 1] - 0.30], [run_line, run_line], color=MUTED, linestyle=":", lw=1.0, zorder=2)
    run_line += d
ax2.plot([xw[-2] + 0.30, xw[-1] - 0.30], [p4d_tot, p4d_tot], color=MUTED, linestyle=":", lw=1.0, zorder=2)

# Labels on bars
ax2.text(xw[0], p2_tot + 95, f"{p2_tot:,.0f} ms\n(1,544 t/s)", ha="center", va="bottom",
         fontsize=8.1, fontweight="bold", color=AMBER)
ax2.text(xw[-1], p4d_tot + 95, f"{p4d_tot:,.0f} ms\n(2,256 t/s)", ha="center", va="bottom",
         fontsize=8.1, fontweight="bold", color=CYAN)
run_y = p2_tot
for i, d in enumerate(deltas, start=1):
    mid_top = max(run_y, run_y + d)
    ax2.text(xw[i], mid_top + 75, f"{d:+.0f}", ha="center", va="bottom",
             fontsize=8.3, fontweight="bold", color=EMERALD if d < 0 else ROSE)
    run_y += d

ax2.set_xticks(xw)
ax2.set_xticklabels(wf_labels, fontsize=7.5)
ax2.set_ylim(y_base, 14750)
ax2.set_ylabel("Internal 40-Layer Trunk Latency (ms, L = 21,154)", fontweight="bold")
ax2.set_title("Pass 2 -> Pass 4D Latency Reduction Waterfall (-4,319 ms / -31.5%)", fontsize=11.8, fontweight="bold", pad=12)

fig.suptitle(
    "Qwen4-35B-A3B V16 Live llama-server Full-Trunk Pure-NPU Prefill (L = 21,154 Tokens, 0% GPU Prefill)\n"
    "1.80x Live HTTP Speedup (1,173 -> 2,108 tok/s E2E | 2,256 tok/s Trunk) + Record PPL + 109.5 tok/s GPU MTP-3 Decode",
    fontsize=12.6, fontweight="bold", y=0.96, color=TEXT,
)
out1 = RES / "qwen4_v16_llama_progression_waterfall.png"
fig.savefig(out1, dpi=160)
plt.close(fig)
print("Saved", out1)

# ---------------------------------------------------------------------------
# CHART 2: Pass 2 / Pass 4B / Pass 4D Subsystem Breakdown + Real-ELF Sim Parity
# ---------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18.2, 7.6), gridspec_kw={"width_ratios": [1.05, 1.10]})
fig.subplots_adjust(left=0.09, right=0.98, top=0.82, bottom=0.11, wspace=0.26)

# Left panel: Pass 2 vs Pass 4B vs Pass 4D Final across top 11 subsystems
sub_keys = [
    ("hc",        "Hyper-Conn (80x)"),
    ("qsa_fa",    "QSA FA (10x NPU+Pack)"),
    ("moe_gu",    "MoE Gate+Up (40L)"),
    ("moe_dn",    "MoE Down (40L)"),
    ("gdn_qkv",   "GDN QKV (30x NPU)"),
    ("shexp+rtr", "ShExp + Router (40L)"),
    ("gdn_out",   "GDN Out (30L)"),
    ("qsa_idx",   "QSA KVI+Idx+SDMA"),
    ("gdn_wy",    "GDN WY V16 (30x NPU)"),
    ("gdn_prep",  "GDN Conv+Pack (30L)"),
    ("emb+ple",   "Emb + PLE (40L Gath)"),
]
sub_keys = list(reversed(sub_keys))
y1 = np.arange(len(sub_keys))
h = 0.26

v_p2  = [p2_b[k]  for k, _ in sub_keys]
v_p4b = [p4b_b[k] for k, _ in sub_keys]
v_p4d = [p4d_b[k] for k, _ in sub_keys]

ax1.grid(axis="x", linestyle="--", alpha=0.45, zorder=0)
ax1.barh(y1 + h, v_p2,  height=h, color=ROSE,    alpha=0.85, label="V16 Pass 2 (13,697 ms / 1,544 t/s)", zorder=3)
ax1.barh(y1,     v_p4b, height=h, color=AMBER,   alpha=0.90, label="V16 Pass 4B (11,471 ms / 1,844 t/s)", zorder=3)
ax1.barh(y1 - h, v_p4d, height=h, color=EMERALD, alpha=0.95, label="V16 Pass 4D Final (9,378 ms / 2,256 t/s)", zorder=3)

for yi, (a, c) in enumerate(zip(v_p2, v_p4d)):
    pct = 100.0 * (c - a) / max(1.0, a)
    lbl_col = EMERALD if pct <= -5.0 else (MUTED if abs(pct) < 5.0 else ROSE)
    ax1.text(max(a, c) + 35, yi, f"{c:.0f} ms ({pct:+.0f}%)", va="center", ha="left",
             fontsize=8.0, fontweight="bold", color=lbl_col)

ax1.set_yticks(y1)
ax1.set_yticklabels([lbl for _, lbl in sub_keys], fontsize=8.8)
ax1.set_xlim(0, 3680)
ax1.set_xlabel("40-Layer Subsystem Wall-Clock Latency (ms, L = 21,154)", fontweight="bold")
ax1.set_title("Subsystem Optimization Evolution: Pass 2 -> Pass 4B -> Pass 4D", fontsize=11.8, fontweight="bold", pad=12)
ax1.legend(loc="lower right", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8.2)

# Right panel: Calibrated V16 Real-ELF Simulator vs Live Silicon Pass 4D (ALL 14 subsystems)
sim_b = cal["sim_buckets"]
hw_b  = cal["hw_buckets"]
order = sorted(hw_b.keys(), key=lambda k: hw_b[k])
pretty = {
    "hc":           "Hyper-Conn (80x)",
    "qsa_fa":       "QSA FA V14.1 (10x)",
    "moe_gu":       "MoE Gate+Up (10-Tier)",
    "moe_dn":       "MoE Down (Arch-Z)",
    "gdn_qkv":      "GDN QKV W8 (30x)",
    "shexp+rtr":    "ShExp + Router (40L)",
    "gdn_out":      "GDN Out W8 (30x)",
    "qsa_idx":      "QSA KVI+Idx+SDMA",
    "gdn_wy":       "GDN WY V16 (30x)",
    "gdn_prep":     "GDN Conv+Pack (30L)",
    "qsa_unp+glue": "QSA Unp + 40L Glue",
    "emb+ple":      "Emb + PLE (8T mad.)",
    "qsa_out":      "QSA Out W8 (10x)",
    "comb+head":    "L39 Comb + Head",
}
y2 = np.arange(len(order))
h2 = 0.36
sv = [sim_b[k] for k in order]
hv = [hw_b[k]  for k in order]

ax2.grid(axis="x", linestyle="--", alpha=0.45, zorder=0)
ax2.barh(y2 + h2 / 2, hv, height=h2, color=CYAN,    alpha=0.92, label="Real Silicon (llama-server Pass 4D)", zorder=3)
ax2.barh(y2 - h2 / 2, sv, height=h2, color=VIOLET,  alpha=0.92, label="V16 Real-ELF Simulator (30 Active ELFs)", zorder=3)

for yi, (s_val, h_val) in enumerate(zip(sv, hv)):
    ep = 100.0 * (s_val - h_val) / max(1e-6, h_val)
    ax2.text(max(s_val, h_val) + 32, yi, f"{s_val:.0f} vs {h_val:.0f} ({ep:+.1f}%)",
             va="center", ha="left", fontsize=7.8, fontweight="bold",
             color=EMERALD if abs(ep) <= 2.0 else AMBER)

ax2.set_yticks(y2)
ax2.set_yticklabels([pretty[k] for k in order], fontsize=8.6)
ax2.set_xlim(0, 3220)
ax2.set_xlabel("Subsystem Wall-Clock Latency across 40 Layers (ms)", fontweight="bold")
ax2.set_title("Calibrated V16 Real-ELF Simulator vs Live Silicon Parity", fontsize=11.8, fontweight="bold", pad=12)
ax2.legend(loc="lower right", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8.2)

badge = (
    f"V16 Live 21K Parity (30/60 ELFs):\n"
    f"  Internal Trunk (14 Subsystems):\n"
    f"    Sim {cal['sim_trunk_ms']:.1f} vs HW {cal['hw_trunk_ms']:.1f} ms\n"
    f"    Err {cal['trunk_err_pct']:+.2f}% | MAPE {cal['bucket_mape_pct']:.2f}%\n"
    f"  Live HTTP E2E (incl. MTP-3 Pre):\n"
    f"    Sim {cal['sim_e2e_ms']:.1f} vs HW {cal['hw_e2e_ms']:.1f} ms\n"
    f"    Err {cal['e2e_err_pct']:+.2f}% (2,111 vs 2,108 t/s)"
)
ax2.text(0.98, 0.28, badge, transform=ax2.transAxes, ha="right", va="bottom",
         fontsize=8.0, color=TEXT, family="DejaVu Sans Mono",
         bbox=dict(boxstyle="round,pad=0.42", facecolor=BG, edgecolor=CYAN, alpha=0.96, lw=1.2))

fig.suptitle(
    "Qwen4-35B-A3B V16 Live llama-server (L = 21,154, 0% GPU): Pass 2->4D X-Ray & First-Principles Real-ELF Parity\n"
    "Unified Strix Halo Model: LPDDR5X Convex-Hull Duplex + ELF L1 Bank Map + V14.1 Sparse Mask Sync + Zen-5 clflushopt Coherence",
    fontsize=12.4, fontweight="bold", y=0.96, color=TEXT,
)
out2 = RES / "qwen4_v16_llama_breakdown_and_sim_parity.png"
fig.savefig(out2, dpi=160)
plt.close(fig)
print("Saved", out2)
