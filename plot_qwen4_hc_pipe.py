"""HC step per A/B arm (21K live prefill, 80 HC per prefill): measured vs simulated, stacked by step.
Usage: /usr/bin/python3 plot_qwen4_hc_pipe.py results/hc_pipe_ab_w4.json"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
d = json.load(open(sys.argv[1]))
STEPS = [("prep", "prep (CPU)"), ("dn", "hc_down 等待 (NPU)"), ("mid", "mid (CPU)"), ("up", "hc_up 等待 (NPU)"),
         ("post", "post (CPU)")]
COL = {"prep": "#257de0", "dn": "#f47230", "mid": "#00b894", "up": "#f2a600", "post": "#ee7fac"}
LABEL = {"0 0": "原版（循序）", "0 1": "BFP16 暫存", "1 0": "HC 管線", "1 1": "HC 管線 + BFP16"}
rows = []
for a in ("0 0", "0 1", "1 0", "1 1"):
    if a not in d["meas"]:
        continue
    rows.append((f"{LABEL[a]}  實測", d["meas"][a]))
    if a in d["sim"]:
        rows.append((f"{LABEL[a]}  模擬", d["sim"][a]))
from matplotlib import font_manager
for f in ("Noto Sans CJK JP", "Noto Sans CJK TC", "Noto Sans TC", "WenQuanYi Zen Hei"):
    if any(f == x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = [f, "DejaVu Sans"]
        break
plt.rcParams["font.size"] = 10
fig, ax = plt.subplots(figsize=(9.2, 0.52 * len(rows) + 2.0), dpi=150)
fig.patch.set_facecolor("#ffffff")
ax.set_facecolor("#ffffff")
y = list(range(len(rows)))[::-1]
for yi, (name, v) in zip(y, rows):
    x0 = 0.0
    for k, _ in STEPS:
        w = v[k]
        ax.barh(yi, w, left=x0, height=0.62, color=COL[k], edgecolor="#ffffff", linewidth=1.0)
        x0 += w
    ax.text(x0 + 25, yi, f"{x0:,.0f} ms", va="center", ha="left", color="#191919", fontsize=9)
ax.set_yticks(y)
ax.set_yticklabels([r[0] for r in rows], color="#191919")
ax.set_xlabel("21K prefill 的 HC 總時間（ms，80 次 HC 加總）", color="#666666")
ax.set_xlim(0, max(sum(r[1][k] for k, _ in STEPS) for r in rows) * 1.16)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color("#cccccc")
ax.tick_params(axis="x", colors="#666666")
ax.tick_params(axis="y", length=0)
ax.grid(axis="x", color="#eeeeee", linewidth=0.8)
ax.set_axisbelow(True)
handles = [plt.Rectangle((0, 0), 1, 1, color=COL[k]) for k, _ in STEPS]
ax.legend(handles, [n for _, n in STEPS], ncol=5, loc="upper center", bbox_to_anchor=(0.42, -0.13), frameon=False,
          fontsize=8.5, handlelength=1.0, columnspacing=1.2)
ax.set_title(d.get("title", ""), loc="left", color="#191919", fontsize=11, pad=10)
fig.tight_layout()
out = HERE / "results" / "qwen4_hc_pipe_ab.png"
fig.savefig(out, facecolor="#ffffff")
print(out)
