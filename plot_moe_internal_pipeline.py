"""Render two high-resolution engineering diagrams from moe_internal_pipeline_model.json:
  1) moe_tile_routing_and_pdi_architecture.png:
     Left : Exact 8x6 Strix Halo Tile Spatial Topology & Inter-Tile Circuit/Multicast/West-Turn/Packet Routing
     Right: Control-Plane Reconfiguration Pipeline (XRT + PDI CDO Config Bus 595 MB/s) across all 7 V6 ops
  2) moe_cycle_accurate_pipeline_gantt.png:
     Top         : Cycle-Accurate Internal Pipeline Gantt (5 steady-state iters of moe_gu_256, 7 HW tracks)
     Bottom-Left : All 10 Internal Stages Per-Iteration Cycle Floor (moe_gu vs moe_dn)
     Bottom-Right: Counterfactual Bottleneck Leverage on the 4 Circled Items (404.5 ms)
"""
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.sans-serif"] = [
    "Noto Sans CJK JP", "Noto Sans CJK SC", "WenQuanYi Zen Hei", "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = Path("/home/chihmin/src/xdna2-pipe-sim/results/time_breakdown")
SCRATCH_DIR = Path("/home/chihmin/.gemini/antigravity-cli/brain/23547278-c2e4-4c62-810f-52e1e88cd438/scratch")
MODEL = json.loads((OUT_DIR / "moe_internal_pipeline_model.json").read_text())


def render_diagram1_topology_and_pdi():
    fig = plt.figure(figsize=(17.2, 9.8), dpi=180)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.48, 1.0], height_ratios=[0.95, 1.05], wspace=0.20, hspace=0.34)

    # =========================================================================
    # LEFT (spans both rows): Exact 8x6 Tile Topology & Inter-Tile Routing Map
    # =========================================================================
    ax = fig.add_subplot(gs[:, 0])
    ax.set_xlim(-0.85, 8.35)
    ax.set_ylim(-1.72, 6.72)
    ax.axis("off")

    ax.text(-0.75, 6.48, "A. moe_gu_256 真實 8×6 Tile 內部資料流、硬體廣播與封包/電路路由拓樸",
            fontsize=12.0, fontweight="bold", color="#0f172a")
    ax.text(-0.75, 6.18, "直接解析自 moe_gu_256.mlir：48 Switchboxes | 246 Circuit Edges | 24 W-Multicast Forks | 4 West-Turn Hops | 0 Data-Packet (僅 8 Control-Packet TCT)",
            fontsize=8.2, color="#334155")

    # Row labels
    row_labels = [
        (0, "Row 0\nShimNOC\n(DMA+Mux)"),
        (1, "Row 1\nMemTile\n(512 KiB L2)"),
        (2, "Row 2\nCore (r=0)"),
        (3, "Row 3\nCore (r=1)"),
        (4, "Row 4\nCore (r=2)"),
        (5, "Row 5\nCore (r=3)"),
    ]
    for r, lbl in row_labels:
        ax.text(-0.18, r + 0.36, lbl, ha="right", va="center", fontsize=7.8, fontweight="bold", color="#334155")

    # Draw Host DDR bottleneck bar at bottom
    ddr_box = FancyBboxPatch((0.0, -1.56), 7.82, 0.72, boxstyle="round,pad=0.05",
                             fc="#fee2e2", ec="#dc2626", lw=2.2, zorder=2)
    ax.add_patch(ddr_box)
    ax.text(3.91, -1.09, "【一級死牆】Host LPDDR5X ↔ Infinity Fabric 共享匯流排：實測 55.3 GB/s Read (100% 滿載飽和!)",
            ha="center", va="center", fontsize=9.3, fontweight="bold", color="#991b1b", zorder=3)
    ax.text(3.91, -1.38, "moe_gu: 讀 285.2 MB W (96.8%) + 9.4 MB A + 寫 4.2 MB Y  |  moe_dn: 讀 142.6 MB W + 4.7 MB A + 寫 16.8 MB Y",
            ha="center", va="center", fontsize=7.7, color="#7f1d1d", zorder=3)

    # Draw all 48 tiles (cols 0..7, rows 0..5)
    for c in range(8):
        # Col header
        role_txt = "HEAD" if c == 0 else ("TAIL+SwiGLU" if c == 7 else ("Y-Aux" if c == 6 else "BODY"))
        ax.text(c + 0.41, 5.88, f"Col {c}\n({role_txt})", ha="center", va="center",
                fontsize=7.5, fontweight="bold", color="#1e293b" if c < 7 else "#1d4ed8")

        for r in range(6):
            if r == 0:
                fc, ec = "#e2e8f0", "#475569"
                t_lbl = f"Shim({c},0)"
            elif r == 1:
                fc, ec = "#fef3c7", "#d97706"
                t_lbl = f"MT({c},1)\nPad36→72"
            else:
                if c == 0:
                    fc, ec = "#dbeafe", "#2563eb"
                elif c == 7:
                    fc, ec = "#ede9fe", "#7c3aed"
                else:
                    fc, ec = "#f1f5f9", "#64748b"
                t_lbl = f"({c},{r})"

            box = FancyBboxPatch((c + 0.06, r + 0.08), 0.70, 0.58, boxstyle="round,pad=0.03",
                                 fc=fc, ec=ec, lw=1.2 if (r <= 1 or c in (0, 7)) else 0.9, zorder=2)
            ax.add_patch(box)
            ax.text(c + 0.41, r + 0.37, t_lbl, ha="center", va="center",
                    fontsize=6.8 if r == 1 else 7.1, fontweight="bold" if (r <= 1 or c in (0, 7)) else "normal",
                    color="#0f172a", zorder=4)

        # DDR -> Shim vertical arrows (Red for W, Green for A)
        ax.annotate("", xy=(c + 0.28, 0.08), xytext=(c + 0.28, -0.82),
                    arrowprops=dict(arrowstyle="-|>", color="#2563eb", lw=1.8), zorder=3)
        ax.annotate("", xy=(c + 0.50, 0.08), xytext=(c + 0.50, -0.82),
                    arrowprops=dict(arrowstyle="-|>", color="#16a34a", lw=1.1), zorder=3)

        # Control-packet overlay tiny crimson tag on every Shim (South:0)
        ax.plot([c + 0.14, c + 0.14], [0.08, -0.26], color="#dc2626", ls=":", lw=1.3, zorder=4)
        ax.scatter([c + 0.14], [-0.26], s=14, color="#dc2626", marker="v", zorder=5)

        # Shim -> MemTile (W blue + A green)
        ax.annotate("", xy=(c + 0.28, 1.08), xytext=(c + 0.28, 0.68),
                    arrowprops=dict(arrowstyle="-|>", color="#2563eb", lw=1.8), zorder=3)
        ax.annotate("", xy=(c + 0.50, 1.08), xytext=(c + 0.50, 0.68),
                    arrowprops=dict(arrowstyle="-|>", color="#16a34a", lw=1.1), zorder=3)

        # MemTile -> Cores: W Circuit-Switched Hardware Multicast Tree (left side of col, blue!)
        ax.plot([c + 0.19, c + 0.19], [1.68, 5.26], color="#2563eb", lw=1.8, zorder=3)
        for r in range(2, 6):
            # Fork tap into Core DMA S2MM:1
            ax.annotate("", xy=(c + 0.30, r + 0.22), xytext=(c + 0.19, r + 0.22),
                        arrowprops=dict(arrowstyle="-|>", color="#2563eb", lw=1.3), zorder=4)
            if r < 5:
                ax.scatter([c + 0.19], [r + 0.22], s=15, color="#1d4ed8", zorder=5)  # hardware multicast fork node!

        # MemTile -> Cores: A 4-way Dedicated Circuit Split (right side of col, green!)
        for r in range(2, 6):
            ax.annotate("", xy=(c + 0.63, r + 0.08), xytext=(c + 0.63, r - 0.32),
                        arrowprops=dict(arrowstyle="-|>", color="#16a34a", lw=1.0, alpha=0.85), zorder=3)

    # 512-bit Horizontal Cascade Bus across all 4 rows (Col 0 -> Col 7)
    for r in range(2, 6):
        for c in range(7):
            ax.annotate("", xy=(c + 1.06, r + 0.48), xytext=(c + 0.77, r + 0.48),
                        arrowprops=dict(arrowstyle="-|>", color="#7c3aed", lw=1.6), zorder=5)

    # Y Drain Path for moe_gu_256 (Col 7 rows 2,3 straight South; rows 4,5 West-Turn at (7,3)->(6,3)->South!)
    # Rows 2,3 straight South on Col 7 (orange/gold)
    ax.annotate("", xy=(7.68, 0.68), xytext=(7.68, 3.22),
                arrowprops=dict(arrowstyle="-|>", color="#ea580c", lw=2.1), zorder=5)
    ax.annotate("", xy=(7.68, -0.82), xytext=(7.68, 0.08),
                arrowprops=dict(arrowstyle="-|>", color="#ea580c", lw=2.1), zorder=5)
    # Rows 4,5 down to (7,3) -> WEST TURN to (6,3) -> South to MT(6,1) -> Shim(6,0) -> DDR!
    ax.plot([7.72, 7.72], [5.22, 3.16], color="#f59e0b", lw=2.3, zorder=5)
    ax.annotate("", xy=(6.73, 3.16), xytext=(7.72, 3.16),
                arrowprops=dict(arrowstyle="-|>", color="#f59e0b", lw=2.5), zorder=6)
    ax.annotate("", xy=(6.73, 0.68), xytext=(6.73, 3.16),
                arrowprops=dict(arrowstyle="-|>", color="#f59e0b", lw=2.3), zorder=5)
    ax.annotate("", xy=(6.73, -0.82), xytext=(6.73, 0.08),
                arrowprops=dict(arrowstyle="-|>", color="#f59e0b", lw=2.3), zorder=5)

    # Callout annotations on topology (placed cleanly between Shim and DDR without crossing tiles!)
    ax.annotate("Col 7→6 西轉路由 (West-Turn)：SB(7,3) North→West→SB(6,3)→MT(6,1)→Shim(6,0) (僅 5.5% 鏈路)",
                xy=(6.73, -0.35), xytext=(2.85, -0.58),
                fontsize=7.1, fontweight="bold", color="#92400e",
                bbox=dict(boxstyle="round,pad=0.22", fc="#fffbeb", ec="#f59e0b", lw=1.0),
                arrowprops=dict(arrowstyle="->", color="#d97706", lw=1.2), zorder=7)

    ax.annotate("唯一 Packet-Switched 路徑!\nTileControl:0→South:0 (ID=15, amsel<5>)\n僅回報 32b 完成權杖 (資料面 0 封包)",
                xy=(1.14, -0.26), xytext=(-0.78, -0.66),
                fontsize=7.0, fontweight="bold", color="#991b1b",
                bbox=dict(boxstyle="round,pad=0.22", fc="#fef2f2", ec="#dc2626", lw=0.9),
                arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.1), zorder=7)

    # Legend under topology
    leg_items = [
        mpatches.Patch(color="#2563eb", label="W 硬體廣播樹 (Circuit Multicast, 8 B/cyc, 47% 用量)"),
        mpatches.Patch(color="#16a34a", label="A 4-Way 獨立電路 + MT 硬體補零 (36→72B, 3% 用量)"),
        mpatches.Patch(color="#7c3aed", label="512-bit 水平 Cascade (64 B/cyc, 16 cyc, 1.4% 用量)"),
        mpatches.Patch(color="#ea580c", label="Y 回寫 + Col7→6 西轉 (8 B/cyc, 5.5% 用量)"),
        mpatches.Patch(color="#dc2626", label="Control-Packet Overlay (ID=15) / DDR 55.3 GB/s 死牆"),
    ]
    ax.legend(handles=leg_items, loc="lower center", bbox_to_anchor=(0.48, -0.095), ncol=2, frameon=False, fontsize=7.6)

    # =========================================================================
    # TOP-RIGHT: Control-Plane Reconfiguration Pipeline (89.92 ms, 200 calls)
    # =========================================================================
    ax_pdi = fig.add_subplot(gs[0, 1])
    pdi = MODEL["pdi_control_plane"]
    stages = [
        ("1. Host XRT 派發\n(ioctl+doorbell+IRQ)", pdi["xrt_dispatch_ms"], "#f97316", "200 × 85.3 µs"),
        ("2. uC/ERT 交握+\n全欄 Reset (固定稅)", pdi["pdi_handshake_reset_ms"], "#dc2626", "200 × 107.0 µs"),
        ("3. cdo_elfs 重灌\n32 Core 16KB PM!", pdi["pdi_cdo_elfs_pm_ms"], "#991b1b", "595 MB/s 配置匯流排 (最大宗!)"),
        ("4. cdo_init 重燒\n48 Switchbox+DMA", pdi["pdi_cdo_init_sb_dma_ms"], "#b91c1c", "246 條電路+224 Locks"),
        ("5. cdo_enable\n解除 Core Reset", pdi["pdi_cdo_enable_ms"], "#fca5a5", "200 × 0.65 KB"),
    ]
    y_p = list(range(len(stages)))
    vals = [s[1] for s in stages]
    cols = [s[2] for s in stages]
    ax_pdi.barh(y_p, vals, height=0.62, color=cols, edgecolor="#1e293b", linewidth=0.5)
    for i, (lbl, val, _, note) in enumerate(stages):
        pct = 100.0 * val / pdi["total_tax_ms"]
        ax_pdi.text(val + 0.8, i, f"{val:.2f} ms ({pct:.1f}%)  — {note}",
                    va="center", ha="left", fontsize=7.8, fontweight="bold" if val >= 20 else "normal", color="#0f172a")
    ax_pdi.set_yticks(y_p)
    ax_pdi.set_yticklabels([s[0] for s in stages], fontsize=8.0, fontweight="bold")
    ax_pdi.invert_yaxis()
    ax_pdi.set_xlim(0, 86)
    ax_pdi.set_xlabel("40 層 200 次 Full-ELF 呼叫累計耗時 (ms)", fontsize=8.8, fontweight="bold")
    ax_pdi.set_title(f"B. 控制面 PDI+XRT 內部 5 階段拆解 (合計 {pdi['total_tax_ms']:.2f} ms = E2E 16.2%)",
                     fontsize=10.4, fontweight="bold", loc="left", pad=6)
    ax_pdi.grid(axis="x", linestyle="--", alpha=0.4)
    ax_pdi.spines["top"].set_visible(False)
    ax_pdi.spines["right"].set_visible(False)

    # =========================================================================
    # BOTTOM-RIGHT: Per-Kernel PDI CDO Payload Breakdown (KB) across all 7 ops
    # =========================================================================
    ax_cdo = fig.add_subplot(gs[1, 1])
    per_op = sorted(pdi["per_op"], key=lambda x: -x["total_tax_ms"])
    y_c = list(range(len(per_op)))
    elfs_ms = [o["cdo_elfs_ms"] for o in per_op]
    init_ms = [o["cdo_init_ms"] for o in per_op]
    rst_ms  = [o["reset_ms"] for o in per_op]
    xrt_ms  = [o["xrt_ms"] for o in per_op]

    ax_cdo.barh(y_c, elfs_ms, height=0.60, color="#991b1b", label="cdo_elfs (Core PM 程式碼)")
    ax_cdo.barh(y_c, init_ms, left=elfs_ms, height=0.60, color="#ef4444", label="cdo_init (Switchbox+DMA)")
    l2 = [a + b for a, b in zip(elfs_ms, init_ms)]
    ax_cdo.barh(y_c, rst_ms, left=l2, height=0.60, color="#f87171", label="uC 交握+Reset (107µs)")
    l3 = [a + b for a, b in zip(l2, rst_ms)]
    ax_cdo.barh(y_c, xrt_ms, left=l3, height=0.60, color="#f97316", label="XRT 派發 (85.3µs)")

    for i, o in enumerate(per_op):
        tot = o["total_tax_ms"]
        ax_cdo.text(tot + 0.45, i, f"{tot:.1f}ms ({o['calls']}×, PDI {o['pdi_kb']:.0f}KB: PM {o['elfs_kb']:.0f}+SB {o['init_kb']:.0f}KB)",
                    va="center", ha="left", fontsize=7.5, color="#0f172a", fontweight="bold" if tot >= 15 else "normal")

    ax_cdo.set_yticks(y_c)
    ax_cdo.set_yticklabels([o["op"] for o in per_op], fontsize=8.3, fontweight="bold")
    ax_cdo.invert_yaxis()
    ax_cdo.set_xlim(0, 44.5)
    ax_cdo.set_xlabel("40 層累計控制面稅金 (ms) — 每個 kernel 都被 aiex.npu.load_pdi 強制重灌", fontsize=8.6, fontweight="bold")
    ax_cdo.set_title("C. 各算子 PDI CDO 組成 (gdn_wy 294KB 程式碼是頭號 PDI 殺手!)",
                     fontsize=10.4, fontweight="bold", loc="left", pad=6)
    ax_cdo.grid(axis="x", linestyle="--", alpha=0.4)
    ax_cdo.spines["top"].set_visible(False)
    ax_cdo.spines["right"].set_visible(False)
    ax_cdo.legend(loc="lower right", frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=7.4)

    plt.subplots_adjust(left=0.055, right=0.985, top=0.945, bottom=0.115)
    out_png = OUT_DIR / "moe_tile_routing_and_pdi_architecture.png"
    plt.savefig(out_png, dpi=180)
    plt.close(fig)
    shutil.copy2(out_png, SCRATCH_DIR / out_png.name)
    print("Saved Diagram 1 ->", out_png)


def render_diagram2_cycle_gantt_and_bottlenecks():
    fig = plt.figure(figsize=(17.0, 11.4), dpi=180)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 1.18], width_ratios=[1.04, 1.08], hspace=0.40, wspace=0.44)

    gu = MODEL["sims"]["moe_gu_256"]
    dn = MODEL["sims"]["moe_dn_256"]
    val = MODEL["validation"]

    # =========================================================================
    # TOP (full width): Cycle-Accurate Internal Pipeline Gantt (5 iters of moe_gu_256)
    # =========================================================================
    ax1 = fig.add_subplot(gs[0, :])
    tracks = [
        ("DDR_IF_55GBs", "1. Host LPDDR5X ↔ IF\n(55.3 GB/s 共享匯流排)"),
        ("SHIM_TO_MT",   "2. Shim(c,0)→MT(c,1)\n(64b Stream 8 B/cyc)"),
        ("MT_W_MCAST",   "3. MT→Core W 廣播樹\n(Circuit Multicast 4列)"),
        ("CORE_HEAD",    "4. Core(0,2) HEAD\n(VLIW 279 cyc)"),
        ("CORE_BODY",    "5. Core(1,2) BODY\n(VLIW 286 cyc)"),
        ("CORE_TAIL",    "6. Core(7,2) TAIL\n(VLIW+2×SwiGLU 741c)"),
        ("Y_DRAIN_WEST", "7. Y 回寫 + Col7→6 西轉\n(64b Stream 64 cyc)"),
    ]
    y_map = {k: len(tracks) - 1 - i for i, (k, _) in enumerate(tracks)}
    colors = {
        "DDR_IF_55GBs": "#dc2626",
        "SHIM_TO_MT":   "#2563eb",
        "MT_W_MCAST":   "#0284c7",
        "CORE_HEAD":    "#16a34a",
        "CORE_BODY":    "#0d9488",
        "CORE_TAIL":    "#7c3aed",
        "Y_DRAIN_WEST": "#d97706",
    }

    spans = gu["trace_spans"]
    # Shift X so iter 0 DDR start = 0 (makes cycle math super readable!)
    t_off = min(s["start"] for s in spans if s["track"] == "DDR_IF_55GBs")

    # Shade stall gaps on Core tracks explicitly so user SEES the 70-76% idle stalls!
    for tk, stall_lbl, stall_col, hatch in [
        ("CORE_HEAD", "W LOCK_STALL\n(75.9% 空等 DDR!)", "#fecaca", "///"),
        ("CORE_BODY", "CASCADE_STALL\n(75.3% 等上游傳導)", "#fed7aa", "///"),
        ("CORE_TAIL", "CAS 36%\n(等上游)", "#e9d5ff", "///"),
    ]:
        t_list = sorted([s for s in spans if s["track"] == tk], key=lambda x: x["start"])
        for a, b in zip(t_list, t_list[1:]):
            s0, s1 = a["end"] - t_off, b["start"] - t_off
            if s1 > s0 + 50:
                ax1.barh(y_map[tk], s1 - s0, left=s0, height=0.46, color=stall_col,
                         edgecolor="#94a3b8", linewidth=0.5, hatch=hatch, alpha=0.82, zorder=2)
        if len(t_list) >= 3:
            mid = 0.5 * ((t_list[1]["end"] - t_off) + (t_list[2]["start"] - t_off))
            ax1.text(mid, y_map[tk], stall_lbl, ha="center", va="center", fontsize=7.0,
                     fontweight="bold", color="#7f1d1d" if tk == "CORE_HEAD" else "#475569", zorder=5)

    for sp in spans:
        tk = sp["track"]
        if tk not in y_map:
            continue
        s0 = sp["start"] - t_off
        dur = sp["end"] - sp["start"]
        it = sp["iter"]
        ax1.barh(y_map[tk], dur, left=s0, height=0.58, color=colors[tk],
                 edgecolor="#0f172a", linewidth=0.6, alpha=0.95 if it % 2 == 0 else 0.78, zorder=3)
        if tk == "DDR_IF_55GBs":
            ax1.text(s0 + dur * 0.5, y_map[tk], f"W[{it}] DDR ({dur:.0f}c)",
                     ha="center", va="center", fontsize=7.5, color="white", fontweight="bold", zorder=4)
        elif tk == "SHIM_TO_MT":
            ax1.text(s0 + dur * 0.5, y_map[tk], f"Shim→MT[{it}]",
                     ha="center", va="center", fontsize=7.4, color="white", fontweight="bold", zorder=4)
        elif tk == "MT_W_MCAST":
            ax1.text(s0 + dur * 0.5, y_map[tk], f"W_mc[{it}]",
                     ha="center", va="center", fontsize=7.1, color="white", fontweight="bold", zorder=4)
        elif tk in ("CORE_HEAD", "CORE_BODY", "CORE_TAIL"):
            short_c = f"H[{it}]" if tk == "CORE_HEAD" else (f"B1[{it}]" if tk == "CORE_BODY" else f"T[{it}] (741c)")
            ax1.text(s0 + dur * 0.5, y_map[tk], short_c,
                     ha="center", va="center", fontsize=7.0, color="white", fontweight="bold", zorder=4)

    # Annotate causal chain cleanly in empty whitespace!
    t_ddr_4 = [s for s in spans if s["track"] == "DDR_IF_55GBs" and s["iter"] == 4][0]
    t_hd_0  = [s for s in spans if s["track"] == "CORE_HEAD" and s["iter"] == 0][0]
    t_tl_0  = [s for s in spans if s["track"] == "CORE_TAIL" and s["iter"] == 0][0]
    ax1.annotate("穩態每輪 1,158 cyc 100% 黏死無縫隙!\n(Host DDR 55.3 GB/s 全速讀 8×4,352B W，\nMT W 廣播鏈路僅用 47%，53% 在等 DDR)",
                 xy=(t_ddr_4["end"] - t_off, y_map["DDR_IF_55GBs"]),
                 xytext=(6450, 5.25),
                 fontsize=7.9, fontweight="bold", color="#991b1b",
                 bbox=dict(boxstyle="round,pad=0.28", fc="#fef2f2", ec="#dc2626", lw=1.0),
                 arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.3), zorder=7)

    ax1.annotate("8 欄 512b Cascade 波前傳導\n(Col 0 → Col 7 共 7 跳 ≈ 2,030 cyc 填滿，\n穩態後 8 欄重疊，全被 DDR 鎖在 1,158c 節奏!)",
                 xy=(t_tl_0["start"] - t_off, y_map["CORE_TAIL"] + 0.15),
                 xytext=(720, 0.85),
                 fontsize=7.5, fontweight="bold", color="#5b21b6",
                 bbox=dict(boxstyle="round,pad=0.25", fc="#f5f3ff", ec="#7c3aed", lw=0.9),
                 arrowprops=dict(arrowstyle="->", color="#7c3aed", lw=1.2, connectionstyle="arc3,rad=-0.10"), zorder=7)

    ax1.set_yticks([y_map[k] for k, _ in tracks])
    ax1.set_yticklabels([lbl for _, lbl in tracks], fontsize=8.4, fontweight="bold")
    ax1.set_xlim(-100, 9800)
    ax1.set_ylim(-0.75, len(tracks) - 0.35)
    ax1.set_xlabel("內部時脈週期 Clock Cycles (@ 1.78 GHz，約 5.4 µs 視窗；完整 1 次呼叫為 8,192 輪 = 9.48M cyc = 5.23 ms)", fontsize=9.2, fontweight="bold")
    ax1.set_title(
        f"A. moe_gu_256 週期級內部管線離散事件模擬 (驗證誤差：moe_gu {val['moe_gu_err_pct']:+.2f}% / moe_dn {val['moe_dn_err_pct']:+.2f}%)",
        fontsize=11.5, fontweight="bold", loc="left", pad=8,
    )
    ax1.grid(axis="x", linestyle="--", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # =========================================================================
    # BOTTOM-LEFT: All 10 Internal Stages Cycle Floor Comparison (moe_gu vs moe_dn)
    # =========================================================================
    ax2 = fig.add_subplot(gs[1, 0])
    st_gu = gu["stages_per_iter"]
    st_dn = dn["stages_per_iter"]
    y_s = list(range(len(st_gu)))
    h = 0.38
    gu_c = [s["cycles"] for s in st_gu]
    dn_c = [s["cycles"] for s in st_dn]

    ax2.barh([y - h/2 for y in y_s], gu_c, height=h, color=["#dc2626", "#7c3aed", "#2563eb", "#2563eb", "#16a34a", "#64748b", "#d97706", "#059669", "#9333ea", "#94a3b8"],
             edgecolor="#0f172a", linewidth=0.4, label="moe_gu_256 (KB=32, CH=8)")
    ax2.barh([y + h/2 for y in y_s], dn_c, height=h, color=["#fca5a5", "#ddd6fe", "#93c5fd", "#93c5fd", "#86efac", "#cbd5e1", "#fde68a", "#6ee7b7", "#d8b4fe", "#e2e8f0"],
             edgecolor="#475569", linewidth=0.4, hatch="///", label="moe_dn_256 (KB=16, CH=4)")

    for i, (g, d) in enumerate(zip(gu_c, dn_c)):
        lbl = f"gu={g:.0f}c  /  dn={d:.0f}c" if g >= 1 else "gu<1c / dn<1c (僅結束 TCT)"
        ax2.text(max(g, d) + 18, i, lbl, va="center", ha="left", fontsize=7.7,
                 fontweight="bold" if i in (0, 1) else "normal",
                 color="#991b1b" if i == 0 else ("#5b21b6" if i == 1 else "#0f172a"))

    ax2.set_yticks(y_s)
    ax2.set_yticklabels([s["stage"] for s in st_gu], fontsize=8.0, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1560)
    ax2.set_xlabel("每 W-tile 迭代的硬體理論週期下限 (Cycles / Iteration)", fontsize=9.0, fontweight="bold")
    ax2.set_title("B. 10 級硬體週期下限：DDR (1158c) > TAIL 2×SwiGLU (741c) > Stream (544c)!",
                  fontsize=10.0, fontweight="bold", loc="left", pad=8)
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="center right", bbox_to_anchor=(0.98, 0.25), frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=7.9)

    # =========================================================================
    # BOTTOM-RIGHT: Counterfactual Leverage on the 4 Circled Items (404.5 ms)
    # =========================================================================
    ax3 = fig.add_subplot(gs[1, 1])
    cfs = MODEL["counterfactuals"]
    short_cf_labels = [
        "0. 現況基準 V6\n(L=512, 55.3 GB/s)",
        "A. 單獨優化 Core\nVLIW / SwiGLU",
        "B. Stream/Packet\n路由頻寬加倍",
        "C. 消除 200 次 PDI\n(Super-Kernel/常駐)",
        "D. 權重複用 2×\n(撞 TAIL 741c 牆!)",
        "E. 2.2× 複用+SwiGLU32\n+消 PDI (撞 R2 牆)",
    ]
    y_f = list(range(len(cfs)))
    f_vals = [c["circled_ms"] for c in cfs]
    f_cols = ["#475569", "#94a3b8", "#94a3b8", "#f97316", "#2563eb", "#16a34a"]

    ax3.barh(y_f, f_vals, height=0.60, color=f_cols, edgecolor="#0f172a", linewidth=0.5)
    ax3.axvline(f_vals[0], color="#dc2626", linestyle="--", linewidth=1.1, alpha=0.7)

    for i, c in enumerate(cfs):
        delta_str = "基準" if i == 0 else (f"省 {abs(c['delta_ms']):.1f} ms!" if c["delta_ms"] < 0 else "省 0.0 ms (無效!)")
        ax3.text(c["circled_ms"] + 8, i - 0.13, f"{c['circled_ms']:.1f} ms  ({delta_str})",
                 va="center", ha="left", fontsize=7.9, fontweight="bold",
                 color="#dc2626" if c["delta_ms"] == 0 and i > 0 else ("#15803d" if c["delta_ms"] < -100 else "#0f172a"))
        ax3.text(c["circled_ms"] + 8, i + 0.19, c["note"],
                 va="center", ha="left", fontsize=6.7, color="#475569")

    ax3.set_yticks(y_f)
    ax3.set_yticklabels(short_cf_labels, fontsize=7.8, fontweight="bold")
    ax3.invert_yaxis()
    ax3.set_xlim(0, 810)
    ax3.set_xlabel("紅圈 4 大項總耗時 (ms)：MoE 陣列 + PDI + XRT (基準 = 404.5 ms)", fontsize=8.8, fontweight="bold")
    ax3.set_title("C. 反事實敏感度實驗：改 Core/路由 省 0ms，唯有減 PDI 與提權重複用有效!",
                  fontsize=10.2, fontweight="bold", loc="left", pad=8)
    ax3.grid(axis="x", linestyle="--", alpha=0.4)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    plt.subplots_adjust(left=0.195, right=0.985, top=0.945, bottom=0.065)
    out_png = OUT_DIR / "moe_cycle_accurate_pipeline_gantt.png"
    plt.savefig(out_png, dpi=180)
    plt.close(fig)
    shutil.copy2(out_png, SCRATCH_DIR / out_png.name)
    print("Saved Diagram 2 ->", out_png)


if __name__ == "__main__":
    render_diagram1_topology_and_pdi()
    render_diagram2_cycle_gantt_and_bottlenecks()
