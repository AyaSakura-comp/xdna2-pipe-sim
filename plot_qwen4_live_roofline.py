"""Chart for qwen4_live_roofline.py: tier ladder (top) and per-subsystem split of the measured time (bottom)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
res = json.load((HERE / "results" / "qwen4_live_roofline_21k.json").open())
S, G = res["summary"], res["groups"]

for f in ("Noto Sans CJK TC", "Noto Sans CJK JP", "Noto Sans TC"):
    if any(f == x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = [f, "DejaVu Sans"]
        break
TXT, TXT2, SURF, GRID, REF = "#191919", "#666666", "#ffffff", "#e6e6e6", "#bdbdbd"
COL = ["#257de0", "#f47230", "#00b894", "#f2a600"]
SEG = ["物理下限（MAC / DDR roof）", "避不開的 overhead", "kernel 效率差（距已驗證最佳）", "可避免的整合開銷"]
ZH = {"HC": "HC（hyper-connection）", "MoE": "MoE（路由專家）", "QSA attention": "QSA attention",
      "GDN": "GDN", "Shared expert + router": "共享專家 + router", "Embedding + PLE": "embedding + PLE",
      "Head": "head（最後的 logits）", "Per-layer host glue": "每層 host 雜項", "MTP drafter": "MTP drafter（blk.40）"}
L = S["tokens"]


def segs(t0, t1, t2, t3):
    return [t0, t1 - t0, t2 - t1, t3 - t2]


fig = plt.figure(figsize=(12.5, 10.2), facecolor=SURF)
ax1 = fig.add_axes([0.235, 0.60, 0.70, 0.29])
ax2 = fig.add_axes([0.235, 0.075, 0.70, 0.425])
for a in (ax1, ax2):
    a.set_facecolor(SURF)
    for sp in ("top", "right", "left"):
        a.spines[sp].set_visible(False)
    a.spines["bottom"].set_color(GRID)
    a.tick_params(colors=TXT2, labelsize=10, length=0)
    a.xaxis.grid(True, color=GRID, lw=0.8)
    a.set_axisbelow(True)


def stacked(ax, y, parts, h, label_min):
    x = 0.0
    for i, v in enumerate(parts):
        if v <= 0:
            continue
        ax.barh(y, max(v - 6.0, 0.5), left=x + 3.0, height=h, color=COL[i], edgecolor="none")
        if v >= label_min:
            ax.text(x + v / 2, y, f"{v:,.0f}", ha="center", va="center", fontsize=9, color=TXT)
        x += v
    return x


# --- top: tier ladder ---------------------------------------------------------------------------------------------
t0, t1, t2 = S["t0_floor_ms"], S["t1_ms"], S["t2_ms"]
pf = S.get("t3_page_fault_excess_ms", 0.0)
t3 = S["t3_measured_prompt_ms"] - pf
old = S["old_roofline_v15_scaled_ms"]
tiers = [("T0 物理下限", segs(t0, t0, t0, t0), "模型"),
         ("T1 ＋ 避不開的 overhead", segs(t0, t1, t1, t1), "模型"),
         ("舊 roofline（V15 單機基準）", None, "合成的均勻路由，沒算 live 才有的工作"),
         ("T2 已驗證的 kernel 速度\n＋ 避不開的 overhead", segs(t0, t1, t2, t2), "模型 · 實際可達目標"),
         ("T3 現在（12-12 live）", segs(t0, t1, t2, t3),
          "實測 5 次平均（V22 ELF）" + (f"；PLE page fault 另計 +{pf:,.0f} ms" if pf > 0.5 else ""))]
ys = list(range(len(tiers)))[::-1]
for (name, parts, note), y in zip(tiers, ys):
    if parts is None:
        ax1.barh(y, old - 6.0, left=3.0, height=0.58, color=REF, edgecolor="none")
        end = old
    else:
        end = stacked(ax1, y, parts, 0.58, 330)
    tps = L / end * 1e3
    ax1.text(end + 90, y + 0.06, f"{end:,.0f} ms · {tps:,.0f} tok/s", ha="left", va="bottom", fontsize=10.5,
             color=TXT if parts is not None else TXT2, fontweight="bold")
    ax1.text(end + 90, y - 0.06, note, ha="left", va="top", fontsize=9, color=TXT2)
ax1.set_yticks(ys)
ax1.set_yticklabels([t[0] for t in tiers], fontsize=10.5, color=TXT)
ax1.set_xlim(0, 11600)
ax1.set_ylim(-0.55, ys[0] + 0.55)
ax1.set_xlabel("21K prompt 的 prefill 時間（ms）", fontsize=10, color=TXT2)

# --- bottom: per subsystem ---------------------------------------------------------------------------------------------
rows = sorted(G, key=lambda r: r["t3_current"])
yb = list(range(len(rows)))
for r, y in zip(rows, yb):
    parts = segs(r["t0_floor"], r["t1_physics_plus_unavoidable"], r["t2_total"], r["t3_current"])
    end = stacked(ax2, y, parts, 0.62, 150)
    ax2.text(end + 25, y, f"現在 {r['t3_current']:,.0f} ms · 目標 {r['t2_total']:,.0f}", ha="left", va="center",
             fontsize=9, color=TXT2)
ax2.set_yticks(yb)
ax2.set_yticklabels([ZH[r["group"]] for r in rows], fontsize=10, color=TXT)
ax2.set_xlim(0, 2900)
ax2.set_ylim(-0.6, len(rows) - 0.4)
ax2.set_xlabel("每個子系統的時間（ms）；條長 = 現在實測，T2 目標 = 前三段", fontsize=10, color=TXT2)

handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COL]
fig.legend(handles, SEG, loc="upper left", bbox_to_anchor=(0.235, 0.927), ncol=4, frameon=False, fontsize=9.5,
           labelcolor=TXT, handlelength=1.0, columnspacing=1.6)
fig.text(0.02, 0.968, "21K prefill 的實際 roofline：把避不開的 overhead 算進去", fontsize=14, color=TXT, fontweight="bold")
fig.text(0.02, 0.940, f"Qwen4-35B-A3B，{L:,} token，目標設計 = 全部算子在 NPU（含 MTP drafter 層）。"
         "T0–T2 是模型估算，T3 是實測；只有 host 做得到的部分（查表、路由、搬回 token 順序）算避不開。",
         fontsize=9.5, color=TXT2)
fig.text(0.02, 0.535, "各子系統：現在的時間由哪幾段組成", fontsize=12, color=TXT, fontweight="bold")
out = HERE / "results" / "qwen4_live_roofline_21k.png"
fig.savefig(out, dpi=150, facecolor=SURF)
print(out)
