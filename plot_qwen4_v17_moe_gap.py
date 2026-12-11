import json, sys, collections
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import qwen4_moe_live_model as m
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

D = str(__import__("pathlib").Path(__file__).resolve().parent / "results" / "v17_runs" / "moe_gap") + "/"
for f in ("Noto Sans CJK TC", "Noto Sans CJK JP", "Noto Sans TC"):
    if any(f == x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = [f, "DejaVu Sans"]; break
TXT, TXT2, SURF, GRID = "#191919", "#666666", "#ffffff", "#e6e6e6"
COL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
NAMES = ["有效 token 計算", "padding 空格計算", "launch 固定開銷", "輸出 cache invalidate", "露出的 CPU 等待"]

def decompose(rows, sched):
    t_slot = m.GU["tok"] + m.DN["tok"]
    useful = pad = fixed = inv = npu_inv = total = 0.0
    for r in rows:
        bl = r["buckets"]; costs = [m.bucket_costs(b["NC"], b["cap"], b["nj"], b["useful"]) for b in bl]
        g, d = m.layer_time(costs, sched); total += g + d
        for b, c in zip(bl, costs):
            s = b["NC"] * b["cap"]
            useful += b["useful"] * t_slot; pad += (s - b["useful"]) * t_slot
            fixed += c["gu"] + c["dn"] - s * t_slot; inv += c["ginv"] + c["dinv"]
            npu_inv += c["gu"] + c["dn"] + c["ginv"] + c["dinv"]
    return [useful, pad, fixed, inv, total - npu_inv], total

ab2 = [json.loads(l) for l in open(D + "ab2.trace.jsonl")]
def cfg_rows(rows, cfg, skip_first=True):
    P = collections.OrderedDict()
    for r in rows:
        if r["M"] > 10000: P.setdefault(r["pass"], []).append(r)
    out = [L for i, L in enumerate(P.values()) if (L[0].get("sched", 0), L[0].get("plan", 0)) == cfg and not (skip_first and i == 0)]
    return out
v16p = cfg_rows(ab2, (0, 0)); v17p = cfg_rows(ab2, (1, 3))
v16, v17 = v16p[0], v17p[0]
hw_v16 = sum(sum(r["gu_phase_ms"] + r["dn_phase_ms"] for r in L) for L in v16p) / len(v16p)
hw_v17 = sum(sum(r["gu_phase_ms"] + r["dn_phase_ms"] for r in L) for L in v17p) / len(v17p)
ab = [json.loads(l) for l in open(D + "ab1.trace.jsonl")]
# V15 standalone: 40 layers x 2 halves x (GU + DN), NC=256, cap=320, every slot used (synthetic uniform routing)
gu15, dn15 = m.npu_launch(m.GU, 256, 320), m.npu_launch(m.DN, 256, 320)
s15 = 80 * 256 * 320
st = [s15 * (m.GU["tok"] + m.DN["tok"]), 0.0, 80 * (gu15 + dn15) - s15 * (m.GU["tok"] + m.DN["tok"]), 0.0, 0.0]
bars = [("V15 單機基準\n（合成均勻路由）", st, 80 * (10.025 + 6.241), 160),
        ("V16 live\n（真實路由）", *decompose(v16, 0)[:1], hw_v16, sum(len(r["buckets"]) for r in v16)),
        ("V17 live\n（sched1 + DP 分桶 + 順序）", *decompose(v17, 1)[:1], hw_v17, sum(len(r["buckets"]) for r in v17))]

fig = plt.figure(figsize=(12.5, 7.6), facecolor=SURF)
ax = fig.add_axes([0.20, 0.47, 0.76, 0.37]); ax2 = fig.add_axes([0.20, 0.07, 0.76, 0.27])
for a in (ax, ax2):
    a.set_facecolor(SURF)
    for sp in ("top", "right", "left"): a.spines[sp].set_visible(False)
    a.spines["bottom"].set_color(GRID); a.tick_params(colors=TXT2, labelsize=10, length=0)
ys = [2, 1, 0]
for (lbl, parts, hw, nl), y in zip(bars, ys):
    x = 0.0
    for i, v in enumerate(parts):
        if v <= 0.5: continue
        ax.barh(y, v - 2.0, left=x + 1.0, height=0.56, color=COL[i], edgecolor="none")
        if v > 90: ax.text(x + v / 2, y, f"{v:.0f}", ha="center", va="center", fontsize=9.5, color=TXT)
        x += v
    ax.text(x + 25, y + 0.05, f"實測 {hw:,.0f} ms" + (" (3 次平均)" if y < 2 else ""), ha="left", va="bottom", fontsize=10.5, color=TXT, fontweight="bold")
    ax.text(x + 25, y - 0.05, f"模型 {x:,.0f} ms · {nl} 次 launch", ha="left", va="top", fontsize=9, color=TXT2)
ax.set_yticks(ys); ax.set_yticklabels([b[0] for b in bars], fontsize=10.5, color=TXT)
ax.set_xlim(0, 3050); ax.xaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.set_xlabel("21K prefill 的 MoE 時間（40 層，ms）", fontsize=10, color=TXT2)
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COL]
fig.legend(handles, NAMES, ncol=5, loc="center left", bbox_to_anchor=(0.02, 0.885),
           frameon=False, fontsize=9.5, labelcolor=TXT, handlelength=1.0, columnspacing=1.6)
fig.text(0.02, 0.965, "MoE 差距拆解：live 比單機基準多出來的時間在哪", fontsize=14, color=TXT, fontweight="bold")
fig.text(0.02, 0.935, "分段由校正後的逐 bucket 模型計算；單機基準是合成的均勻路由（20,480 token，每個專家剛好 320 token × 2 半，沒有 padding）", fontsize=9.5, color=TXT2)

# panel 2: model error per measured 21K pass (first 21K pass of each window = BO allocation, excluded)
runs = []
for nm, lab, ser in (("real_ser", "V16 真實路由 序列", True), ("uni_ser", "V16 均勻路由 序列", True),
                     ("real_ovl", "V16 真實路由 重疊", False), ("uni_ovl", "V16 均勻路由 重疊", False)):
    R = m.trace_layers(D + nm + ".trace.jsonl"); h = sum(r["gu_phase_ms"] + r["dn_phase_ms"] for r in R)
    g, d = m.simulate_layers(R, 0, ser); runs.append((lab, [100 * (g + d - h) / h]))
names = {(0, 0): "A/B V16", (1, 0): "A/B 只改 sched", (0, 2): "A/B 只改分桶", (1, 2): "A/B V17 分桶", (1, 3): "A/B V17 分桶+順序"}
grp = collections.OrderedDict((v, []) for v in names.values())
for rows in (ab, ab2):
    for k_ in names:
        for L in cfg_rows(rows, k_):
            h = sum(r["gu_phase_ms"] + r["dn_phase_ms"] for r in L); g, d = m.simulate_layers(L, k_[0])
            grp[names[k_]].append(100 * (g + d - h) / h)
runs += [(f"{k_}（{len(v)} 次）", v) for k_, v in grp.items() if v]
yy = list(range(len(runs)))[::-1]
ax2.axvspan(-3, 3, color="#f2f2f2", zorder=0); ax2.axvline(0, color="#bdbdbd", lw=1)
for (lab, es), y in zip(runs, yy):
    ax2.scatter(es, [y] * len(es), s=46, color=COL[0], zorder=3, edgecolors=SURF, linewidths=2)
    mx = max(es, key=abs)
    ax2.text(3.25, y, ", ".join(f"{e:+.1f}" for e in es) + "%", ha="left", va="center", fontsize=8.5, color=TXT2)
ax2.set_yticks(yy); ax2.set_yticklabels([l for l, _ in runs], fontsize=9, color=TXT)
ax2.set_xlim(-6, 8); ax2.set_xlabel("模擬器 MoE 誤差（模擬 − 實測）/ 實測；灰色帶 = ±3% 校正門檻", fontsize=10, color=TXT2)
allv = [e for _, es in runs for e in es]; mape = sum(abs(e) for e in allv) / len(allv)
fig.text(0.02, 0.385, f"模擬器校正：{len(allv)} 次實測的 MoE 誤差（平均絕對誤差 {mape:.2f}%）", fontsize=12, color=TXT, fontweight="bold")
out = str(__import__("pathlib").Path(__file__).resolve().parent / "results" / "qwen4_v17_moe_gap.png")
fig.savefig(out, dpi=150, facecolor=SURF); print(out, [round(sum(b[1]), 1) for b in bars], round(mape, 2))
