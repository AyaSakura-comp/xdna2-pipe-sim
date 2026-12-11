"""HC step per mode (21K live prefill, 80 HC per prefill): measured vs simulated, stacked by step.
Mode 1 = V18 (post on the CPU), 2 = post on the NPU (hc_upgm, sequential), 3 = post on the NPU + 3-chunk pipeline.
Usage: /usr/bin/python3 plot_qwen4_hc_upgm.py results/hc_upgm_ab.json"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
d = json.load(open(sys.argv[1]))
STEPS = [("prep", "prep (CPU)"), ("dn", "hc_down 等待 (NPU)"), ("mid", "mid (CPU)"), ("up", "hc_up / hc_upgm 等待 (NPU)"),
         ("post", "post (CPU) / 轉存 (CPU)")]
COL = {"prep": "#257de0", "dn": "#f47230", "mid": "#00b894", "up": "#f2a600", "post": "#ee7fac"}
LABEL = {"1 1": "V18：post 在 CPU", "2 1": "post 上 NPU（循序）", "3 1": "post 上 NPU + 管線"}
rows = []
for a in ("1 1", "2 1", "3 1"):
    if a not in d["meas"]:
        continue
    rows.append((f"{LABEL[a]}  實測", d["meas"][a]))
    if a in d.get("sim", {}):
        rows.append((f"{LABEL[a]}  模擬", d["sim"][a]))
for f in ("Noto Sans CJK JP", "Noto Sans CJK TC", "Noto Sans TC", "WenQuanYi Zen Hei"):
    if any(f == x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = [f, "DejaVu Sans"]
        break
plt.rcParams["font.size"] = 10
fig, ax = plt.subplots(figsize=(9.6, 0.52 * len(rows) + 2.1), dpi=150)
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
ax.legend(handles, [n for _, n in STEPS], ncol=3, loc="upper center", bbox_to_anchor=(0.42, -0.13), frameon=False,
          fontsize=8.5, handlelength=1.0, columnspacing=1.2)
ax.set_title(d.get("title", ""), loc="left", color="#191919", fontsize=11, pad=10)
fig.tight_layout()
out = HERE / "results" / "qwen4_hc_upgm_ab.png"
fig.savefig(out, facecolor="#ffffff")
print(out)
