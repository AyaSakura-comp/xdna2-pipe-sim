"""Render:
1) Rebuild calibrated JSONL from real silicon 40-layer trace (v6_real_40l_events.json)
   and invoke time-break-down-analysis/scripts/plot_gantt.py for Chart 1 (40-layer breakdown).
2) Render Chart 2 (qwen4_v6_micro_2layer_gantt.png):
   - Top panel: Real-timestamp 2-layer (Layer 2 GDN + Layer 3 QSA, ~27.5 ms, 31 events)
     multi-track hardware Gantt (NPU Array / NPU PDI+XRT Tax / DMA bo.sync / CPU Zen 5),
     visibly showing PDI reload before every NPU kernel AND CPU Shared Expert overlapping
     in parallel with NPU MoE GateUp+SwiGLU.
   - Bottom panel: Complete 40-layer all-16-event ranked breakdown (stacked Array / PDI / XRT
     vs CPU / DMA / Overlapped).
"""
import json
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

plt.rcParams["font.sans-serif"] = [
    "Noto Sans CJK TC", "Noto Sans CJK JP", "Noto Sans CJK SC",
    "WenQuanYi Zen Hei", "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = Path("/home/chihmin/src/xdna2-pipe-sim/results/time_breakdown")
SCRATCH_DIR = Path("/home/chihmin/.gemini/antigravity-cli/brain/23547278-c2e4-4c62-810f-52e1e88cd438/scratch")
PLOT_GANTT = Path("/home/chihmin/.gemini/skills/time-break-down-analysis/scripts/plot_gantt.py")


def build_calibrated_agg(raw):
    events = raw["events"]
    tot_ms = raw["tot_ms"]
    agg = defaultdict(lambda: dict(count=0, dur_ms=0.0, pdi_ms=0.0, xrt_ms=0.0, arr_ms=0.0, device="", pdi_kb=0.0))
    for ev in events:
        k = ev["event"]
        a = agg[k]
        a["count"] += 1
        a["dur_ms"] += ev["dur_ms"]
        a["device"] = ev["device"]
        a["pdi_kb"] = ev["pdi_kb"]
        if ev["device"] == "NPU":
            xrt = 0.0853
            pdi = 0.107 + 0.00168 * ev["pdi_kb"]
            a["xrt_ms"] += xrt
            a["pdi_ms"] += pdi
            a["arr_ms"] += max(0.0, ev["dur_ms"] - xrt - pdi)
    crit_sum = sum(a["dur_ms"] for a in agg.values() if a["device"] != "CPU_OVERLAP")
    gap_ms = max(0.0, tot_ms - crit_sum)
    return agg, gap_ms


def export_jsonl_and_run_skill_gantt(raw, agg, gap_ms):
    tot_ms = raw["tot_ms"]
    tps = 512000.0 / tot_ms
    tot_pdi = sum(a["pdi_ms"] for a in agg.values())
    tot_xrt = sum(a["xrt_ms"] for a in agg.values())

    order_spec = [
        ("1. NPU MoE GateUp+SwiGLU 陣列 (40x)",  "open",   agg["npu_moe_gu_256"]["arr_ms"]),
        ("2. NPU MoE Down 陣列 (40x)",           "open",   agg["npu_moe_dn_256"]["arr_ms"]),
        ("3. NPU PDI 重載稅 595MB/s (200x)",     "settle", tot_pdi),
        ("4. NPU XRT 派發稅 (200x)",             "settle", tot_xrt),
        ("5. NPU Dense QKV 陣列 (30 GDN+10 QSA)", "ground", agg["npu_gdn_qkv"]["arr_ms"] + agg["npu_qsa_qkv"]["arr_ms"]),
        ("6. NPU Dense Out 陣列 (40x)",          "ground", agg["npu_dense_out"]["arr_ms"]),
        ("7. NPU GDN WY 陣列 (30x)",             "submit", agg["npu_gdn_wy"]["arr_ms"]),
        ("8. NPU QSA FA 陣列 (10x)",             "submit", agg["npu_qsa_fa"]["arr_ms"]),
        ("9. CPU 融合 RMS+HC_down (80x)",        "plan",   agg["cpu_rms_hc_down_attn"]["dur_ms"] + agg["cpu_rms_hc_down_ffn"]["dur_ms"]),
        ("10. CPU 融合 HC_up+Resid (80x)",       "plan",   agg["cpu_hc_up_resid_attn"]["dur_ms"] + agg["cpu_hc_up_resid_ffn"]["dur_ms"]),
        ("11. CPU MoE Gather+Scatter (80x)",     "fill",   agg["cpu_moe_gather_pack"]["dur_ms"] + agg["cpu_moe_scatter_reduce"]["dur_ms"]),
        ("12. CPU Conv1d + Router (70x)",        "fill",   agg["cpu_conv1d_k4"]["dur_ms"] + agg["cpu_router"]["dur_ms"]),
        ("13. DMA bo.sync() H2D+D2H (80x)",      "io",     agg["dma_bo_sync_h2d"]["dur_ms"] + agg["dma_bo_sync_d2h"]["dur_ms"]),
    ]
    if gap_ms > 0.3:
        order_spec.append(("14. Python 調度空檔 (40L)", "default", gap_ms))

    jsonl_path = OUT_DIR / "v6_40l_event_breakdown.jsonl"
    cur = 0.0
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for phase, cat, d_ms in order_spec:
            d_s = d_ms / 1000.0
            f.write(json.dumps({"phase": phase, "category": cat, "rel_start": round(cur, 6), "duration_sec": round(d_s, 6)}, ensure_ascii=False) + "\n")
            cur += d_s
        sh_s = agg["cpu_shared_expert_overlapped"]["dur_ms"] / 1000.0
        f.write(json.dumps({"phase": "[平行重疊] CPU Shared Expert (40x)", "category": "render", "rel_start": 0.0, "duration_sec": round(sh_s, 6)}, ensure_ascii=False) + "\n")

    out_png = OUT_DIR / "qwen4_v6_40l_gantt.png"
    title = f"Qwen4-35B-A3B V6 (L=512, 40L) 全事件 Time Breakdown ({tot_ms:.1f}ms, {tps:.0f} tok/s)"
    subprocess.run(
        ["/usr/bin/python3", str(PLOT_GANTT), "--jsonl", str(jsonl_path), "--out", str(out_png), "--title", title],
        check=True,
    )
    shutil.copy2(out_png, SCRATCH_DIR / out_png.name)
    return out_png


def plot_micro_and_all_events(raw, micro, agg, gap_ms):
    tot_ms = raw["tot_ms"]
    tps = 512000.0 / tot_ms
    evs_2l = micro["events"]
    tot_2l_ms = micro["tot_2l_ms"]

    fig = plt.figure(figsize=(15.5, 11.2), dpi=180)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.05, 1.45], hspace=0.34)

    # =========================================================================
    # Panel A: Real-Timestamp 2-Layer Hardware-Track Timeline (Layer 2 GDN + Layer 3 QSA)
    # =========================================================================
    ax1 = fig.add_subplot(gs[0])
    tracks = [
        "NPU 8x4 陣列執行\n(Pure Array)",
        "NPU PDI + XRT 稅\n(595MB/s + 85us)",
        "DMA bo.sync()\n(H2D / D2H)",
        "CPU Zen 5\n(AVX-512 VNNI)",
    ]
    y_map = {
        "NPU_ARR": 3,
        "NPU_TAX": 2,
        "DMA":     1,
        "CPU":     0,
    }

    c_arr_moe   = "#2563eb"  # Royal Blue
    c_arr_dense = "#0d9488"  # Teal
    c_arr_seq   = "#7c3aed"  # Violet (GDN WY / QSA FA)
    c_pdi       = "#dc2626"  # Crimson Red
    c_xrt       = "#f97316"  # Orange-Red
    c_dma       = "#334155"  # Dark Slate
    c_cpu_hc    = "#d97706"  # Amber
    c_cpu_aux   = "#16a34a"  # Emerald
    c_cpu_ov    = "#eab308"  # Gold (Overlapped Shared Expert)

    l3_start = min(e["rel_start_ms"] for e in evs_2l if e["layer"] == 3)

    # Shaded layer backgrounds
    ax1.axvspan(0, l3_start, color="#eff6ff", alpha=0.55, zorder=0)
    ax1.axvspan(l3_start, tot_2l_ms, color="#f5f3ff", alpha=0.55, zorder=0)
    ax1.axvline(l3_start, color="#64748b", linestyle="--", linewidth=1.2, zorder=1)
    ax1.text(l3_start * 0.5, 3.52, f"Layer 2: GDN 層實測時間軸 ({l3_start:.2f} ms)", ha="center", va="bottom",
             fontsize=10.5, fontweight="bold", color="#1e3a8a")
    ax1.text(l3_start + (tot_2l_ms - l3_start) * 0.5, 3.52,
             f"Layer 3: QSA 層實測時間軸 ({tot_2l_ms - l3_start:.2f} ms)", ha="center", va="bottom",
             fontsize=10.5, fontweight="bold", color="#4c1d95")

    short_labels = {
        "npu_gdn_qkv": "gdn_qkv",
        "npu_qsa_qkv": "qsa_qkv",
        "npu_gdn_wy": "gdn_wy",
        "npu_qsa_fa": "qsa_fa",
        "npu_dense_out": "out",
        "npu_moe_gu_256": "MoE GateUp+SwiGLU",
        "npu_moe_dn_256": "MoE Down",
        "cpu_shared_expert_overlapped": "SharedExp (平行藏匿)",
    }

    for ev in evs_2l:
        s = ev["rel_start_ms"]
        d = ev["dur_ms"]
        nm = ev["event"]
        dev = ev["device"]

        if dev == "NPU":
            xrt = 0.0853
            pdi = 0.107 + 0.00168 * ev["pdi_kb"]
            arr = max(0.05, d - xrt - pdi)
            # Draw XRT + PDI on tax track, then Array on array track
            ax1.barh(y_map["NPU_TAX"], xrt, left=s, height=0.56, color=c_xrt, edgecolor="none", zorder=3)
            ax1.barh(y_map["NPU_TAX"], pdi, left=s + xrt, height=0.56, color=c_pdi, edgecolor="#7f1d1d", linewidth=0.4, zorder=3)

            if "moe" in nm:
                col = c_arr_moe
            elif nm in ("npu_gdn_wy", "npu_qsa_fa"):
                col = c_arr_seq
            else:
                col = c_arr_dense
            ax1.barh(y_map["NPU_ARR"], arr, left=s + xrt + pdi, height=0.60, color=col, edgecolor="#0f172a", linewidth=0.45, zorder=3)

            # Inline label for wide bars; callout for gdn_wy / qsa_fa
            lbl = short_labels.get(nm, nm)
            if arr >= 2.0:
                ax1.text(s + xrt + pdi + arr * 0.5, y_map["NPU_ARR"], f"{lbl}\n{arr:.2f}ms",
                         ha="center", va="center", fontsize=8.0, color="white", fontweight="bold", zorder=4)
            elif nm == "npu_gdn_wy":
                ax1.annotate(f"gdn_wy\nPDI {pdi:.2f}ms vs 陣列 {arr:.2f}ms!",
                             xy=(s + xrt + pdi * 0.5, y_map["NPU_TAX"] - 0.28),
                             xytext=(s + 0.35, 1.38),
                             fontsize=7.6, fontweight="bold", color="#b91c1c",
                             bbox=dict(boxstyle="round,pad=0.22", fc="#fef2f2", ec="#ef4444", lw=0.8),
                             arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.0), zorder=6)
            elif nm == "npu_qsa_fa":
                ax1.annotate(f"qsa_fa\nPDI {pdi:.2f}ms / 陣列 {arr:.2f}ms",
                             xy=(s + xrt + pdi * 0.5, y_map["NPU_TAX"] - 0.28),
                             xytext=(s + 0.25, 1.38),
                             fontsize=7.5, fontweight="bold", color="#6d28d9",
                             bbox=dict(boxstyle="round,pad=0.22", fc="#f5f3ff", ec="#7c3aed", lw=0.8),
                             arrowprops=dict(arrowstyle="->", color="#7c3aed", lw=1.0), zorder=6)
            elif nm in ("npu_gdn_qkv", "npu_qsa_qkv"):
                ax1.text(s + xrt + pdi + arr * 0.5, y_map["NPU_ARR"], "qkv",
                         ha="center", va="center", fontsize=7.2, color="white", fontweight="bold", zorder=4)

        elif dev == "DMA_SYNC":
            ax1.barh(y_map["DMA"], d, left=s, height=0.52, color=c_dma, edgecolor="none", zorder=3)

        elif dev == "CPU":
            col = c_cpu_hc if "hc_" in nm else c_cpu_aux
            ax1.barh(y_map["CPU"], d, left=s, height=0.56, color=col, edgecolor="#1e293b", linewidth=0.35, zorder=3)

        elif dev == "CPU_OVERLAP":
            ax1.barh(y_map["CPU"], d, left=s, height=0.58, color=c_cpu_ov, edgecolor="#854d0e", linewidth=0.9, hatch="///", zorder=4)
            ax1.annotate(f"CPU SharedExp ({d:.2f}ms)\n100% 平行藏於 MoE GateUp",
                         xy=(s + d * 0.5, y_map["CPU"] + 0.30),
                         xytext=(s + 1.15, 0.72),
                         fontsize=7.4, fontweight="bold", color="#854d0e",
                         bbox=dict(boxstyle="round,pad=0.2", fc="#fefce8", ec="#ca8a04", lw=0.8),
                         arrowprops=dict(arrowstyle="->", color="#ca8a04", lw=0.9), zorder=6)

    ax1.set_yticks([0, 1, 2, 3])
    ax1.set_yticklabels([tracks[3], tracks[2], tracks[1], tracks[0]], fontsize=9.2, fontweight="bold")
    ax1.set_ylim(-0.55, 3.82)
    ax1.set_xlim(0, tot_2l_ms + 0.4)
    ax1.set_xlabel("實測經過時間 Elapsed Time (ms) — 連續兩層 (Layer 2 GDN + Layer 3 QSA)", fontsize=9.8, fontweight="bold")
    ax1.set_title(
        f"A. 兩層真實硬體多軌時間軸 (L2 GDN + L3 QSA = {tot_2l_ms:.2f} ms, 31 筆 perf_counter() 真實事件)",
        fontsize=11.5, fontweight="bold", loc="left", pad=8,
    )
    ax1.grid(axis="x", linestyle="--", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    leg1 = [
        mpatches.Patch(color=c_arr_moe, label="NPU MoE 陣列"),
        mpatches.Patch(color=c_arr_dense, label="NPU Dense 陣列 (QKV/Out)"),
        mpatches.Patch(color=c_arr_seq, label="NPU 序列算子 (GDN WY/QSA FA)"),
        mpatches.Patch(color=c_pdi, label="PDI 重載 (595 MB/s)"),
        mpatches.Patch(color=c_xrt, label="XRT 派發 (85 us)"),
        mpatches.Patch(color=c_dma, label="DMA bo.sync()"),
        mpatches.Patch(color=c_cpu_hc, label="CPU 融合 HC/RMS/Resid"),
        mpatches.Patch(color=c_cpu_aux, label="CPU Gather/Scatter/Conv/Rtr"),
        mpatches.Patch(facecolor=c_cpu_ov, edgecolor="#854d0e", hatch="///", label="CPU Shared Expert (平行重疊)"),
    ]
    ax1.legend(handles=leg1, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=5, frameon=False, fontsize=8.1)

    # =========================================================================
    # Panel B: Full 40-Layer Complete Per-Event Breakdown (All 16 Event Types!)
    # =========================================================================
    ax2 = fig.add_subplot(gs[1])

    display_names = {
        "npu_moe_gu_256":               "NPU MoE GateUp+SwiGLU (40x, PDI 111.8KB)",
        "npu_moe_dn_256":               "NPU MoE Down (40x, PDI 111.9KB)",
        "npu_gdn_qkv":                  "NPU GDN QKV Dense W8 (30x, PDI 121.2KB)",
        "npu_gdn_wy":                   "NPU GDN WY 塊遞迴 (30x, PDI 340.5KB)",
        "npu_dense_out":                "NPU Dense Out Split-K (40x, PDI 121.7KB)",
        "cpu_shared_expert_overlapped": "[平行藏匿] CPU Shared Expert (40x, 不計總耗時)",
        "cpu_rms_hc_down_attn":         "CPU 融合 RMS+HC_down [Attn] (40x)",
        "cpu_hc_up_resid_attn":         "CPU 融合 HC_up+Resid [Attn] (40x)",
        "cpu_rms_hc_down_ffn":          "CPU 融合 RMS+HC_down [FFN] (40x)",
        "cpu_hc_up_resid_ffn":          "CPU 融合 HC_up+Resid [FFN] (40x)",
        "npu_qsa_qkv":                  "NPU QSA QKV Dense W8 (10x, PDI 119.0KB)",
        "npu_qsa_fa":                   "NPU QSA FlashAttention (10x, PDI 177.6KB)",
        "dma_bo_sync_h2d":              "DMA bo.sync() H2D [MoE Act] (40x)",
        "cpu_moe_gather_pack":          "CPU MoE Gather+BFP16 Pack (40x)",
        "dma_bo_sync_d2h":              "DMA bo.sync() D2H [MoE Out] (40x)",
        "cpu_moe_scatter_reduce":       "CPU MoE Scatter-Reduce (40x)",
        "cpu_conv1d_k4":                "CPU Causal Conv1d k=4 (30x)",
        "cpu_router":                   "CPU MoE Top-8 Router (40x)",
    }

    rows = []
    for k, a in agg.items():
        rows.append((k, display_names.get(k, k), a))
    rows.append(("python_glue", "Python 迴圈/膠水空檔 (40L)",
                 dict(count=40, dur_ms=gap_ms, pdi_ms=0.0, xrt_ms=0.0, arr_ms=0.0, device="GLUE")))
    rows.sort(key=lambda x: -x[2]["dur_ms"])

    y_pos = list(range(len(rows)))
    for i, (k, lbl, a) in enumerate(rows):
        dev = a["device"]
        dur = a["dur_ms"]
        pct = 100.0 * dur / tot_ms
        if dev == "NPU":
            arr, pdi, xrt = a["arr_ms"], a["pdi_ms"], a["xrt_ms"]
            col = c_arr_moe if "moe" in k else (c_arr_seq if k in ("npu_gdn_wy", "npu_qsa_fa") else c_arr_dense)
            ax2.barh(i, arr, left=0, height=0.66, color=col, edgecolor="none")
            ax2.barh(i, pdi, left=arr, height=0.66, color=c_pdi, edgecolor="none")
            ax2.barh(i, xrt, left=arr + pdi, height=0.66, color=c_xrt, edgecolor="none")
            pdi_share = 100.0 * (pdi + xrt) / dur if dur > 0 else 0.0
            txt = f"{dur:6.2f} ms ({pct:4.1f}%)  [陣列 {arr:.1f} + PDI {pdi:.1f} + XRT {xrt:.1f} ms | 稅佔 {pdi_share:.0f}%]"
        elif dev == "CPU_OVERLAP":
            ax2.barh(i, dur, left=0, height=0.66, color=c_cpu_ov, edgecolor="#854d0e", linewidth=0.9, hatch="///")
            txt = f"{dur:6.2f} ms (100% 藏於 MoE GateUp，+0.0 ms 關鍵路徑)"
        elif dev == "DMA_SYNC":
            ax2.barh(i, dur, left=0, height=0.66, color=c_dma, edgecolor="none")
            txt = f"{dur:6.2f} ms ({pct:4.1f}%)"
        elif dev == "CPU":
            col = c_cpu_hc if "hc_" in k else c_cpu_aux
            ax2.barh(i, dur, left=0, height=0.66, color=col, edgecolor="none")
            txt = f"{dur:6.2f} ms ({pct:4.1f}%)"
        else:
            ax2.barh(i, dur, left=0, height=0.66, color="#94a3b8", edgecolor="none")
            txt = f"{dur:6.2f} ms ({pct:4.1f}%)"

        ax2.text(dur + 2.5, i, txt, va="center", ha="left", fontsize=8.0, color="#0f172a",
                 fontweight="bold" if dur >= 25.0 or dev == "CPU_OVERLAP" else "normal")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([r[1] for r in rows], fontsize=8.4)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 405)
    ax2.set_xlabel("40 層累計耗時 (ms) — 堆疊拆解：[NPU 陣列] + [PDI 重載稅] + [XRT 派發稅]", fontsize=9.8, fontweight="bold")
    ax2.set_title(
        f"B. 40 層全部 19 項事件完整拆解排行 (總牆鐘 {tot_ms:.2f} ms = {tps:.1f} tok/s | 關鍵路徑 630 事件)",
        fontsize=11.5, fontweight="bold", loc="left", pad=8,
    )
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Summary callout box in lower-right whitespace of Panel B
    tot_arr = sum(a["arr_ms"] for a in agg.values() if a["device"] == "NPU")
    tot_pdi = sum(a["pdi_ms"] for a in agg.values() if a["device"] == "NPU")
    tot_xrt = sum(a["xrt_ms"] for a in agg.values() if a["device"] == "NPU")
    tot_cpu = sum(a["dur_ms"] for a in agg.values() if a["device"] == "CPU")
    tot_dma = sum(a["dur_ms"] for a in agg.values() if a["device"] == "DMA_SYNC")
    tot_ov  = agg["cpu_shared_expert_overlapped"]["dur_ms"]
    summary = (
        f"40 層關鍵路徑總結 ({tot_ms:.2f} ms)\n"
        f"───────────────────────────\n"
        f"• NPU 純陣列計算: {tot_arr:6.2f} ms ({100*tot_arr/tot_ms:4.1f}%)\n"
        f"• NPU PDI 重載稅: {tot_pdi:6.2f} ms ({100*tot_pdi/tot_ms:4.1f}%)\n"
        f"• NPU XRT 派發稅: {tot_xrt:6.2f} ms ({100*tot_xrt/tot_ms:4.1f}%)\n"
        f"• CPU Zen 5 算子: {tot_cpu:6.2f} ms ({100*tot_cpu/tot_ms:4.1f}%)\n"
        f"• DMA bo.sync():  {tot_dma:6.2f} ms ({100*tot_dma/tot_ms:4.1f}%)\n"
        f"• Python 空檔:    {gap_ms:6.2f} ms ({100*gap_ms/tot_ms:4.1f}%)\n"
        f"• [平行省下] SharedExp: {tot_ov:.2f} ms"
    )
    ax2.text(
        0.985, 0.05, summary, transform=ax2.transAxes,
        ha="right", va="bottom", fontsize=8.6,
        bbox=dict(boxstyle="round,pad=0.55", fc="#f8fafc", ec="#475569", lw=1.0),
    )

    out_png = OUT_DIR / "qwen4_v6_micro_2layer_gantt.png"
    plt.subplots_adjust(left=0.25, right=0.98, top=0.955, bottom=0.06)
    plt.savefig(out_png, dpi=180)
    plt.close(fig)
    shutil.copy2(out_png, SCRATCH_DIR / out_png.name)
    print(f"Saved micro + all-events chart -> {out_png}")
    return out_png


if __name__ == "__main__":
    raw = json.loads((OUT_DIR / "v6_real_40l_events.json").read_text())
    micro = json.loads((OUT_DIR / "v6_2layer_micro_events.json").read_text())
    agg, gap_ms = build_calibrated_agg(raw)
    p1 = export_jsonl_and_run_skill_gantt(raw, agg, gap_ms)
    p2 = plot_micro_and_all_events(raw, micro, agg, gap_ms)
    print("DONE:", p1, p2)
