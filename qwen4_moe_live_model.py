"""
qwen4_moe_live_model.py - per-bucket MoE model for the live llama.cpp V16/V17 NPU prefill (Qwen4-35B-A3B, 21K).

Fitted on silicon traces of the live server (LLAMA_XDNA_MOE_TRACE, 21,158 tokens, 40 layers):
  real routing / balanced routing x overlapped (production schedule) / serialized (NPU and CPU timed alone).
Every bucket launch is one GU + one DN kernel on the 8x4 array plus host steps on 16 Zen 5 threads.

Physical terms (no per-tier factors):
  NPU launch    t = fixed + NC x max(cap x t_tok + t_exp, t_w + a x cap x t_tok)
                fixed  = dispatch + PDI + pipeline fill/drain (GU 0.576 ms, DN 0.548 ms)
                t_tok  = MAC time per token slot (GU 0.1142 us, DN 0.0548 us)
                t_w    = weight stream per expert slot (GU 18.9 us, DN 9.4 us); a = overlap of compute with stream
                checked out of sample on the V15 standalone NC=256 kernels (GU -1.0 %, DN -3.9 %)
  Host steps    gather / W copy / GU->DN repack / unpack / invalidate, linear in slots, useful tokens, experts
  Overlap       CPU host steps run 4 % slower and NPU DN 3 % slower while the other side streams DDR
                (GU is MAC bound: 0 %); measured overlapped vs serialized on the same buckets
Pipeline      shexp:   NPU w8_shexp_dn || CPU prep_gu(0)       (exposed = max(0, 1.04 x prep_gu(0) - PREP0_T))
              Phase A: NPU gu(b) || CPU prep_gu(b+1)          (sched 1 also repacks b-1 here)
              Phase B: NPU dn(b) || CPU unpack(b-1) + prep_dn(b+1)
Planners      V16 tier ladder (plan 0), DP over tiers on full X-token chunks (plan 2), plan 2 + launch order
              that starts with the cheapest prep and ramps up (plan 3); plan_v17() mirrors the C++ code.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

TIERS = [  # name, NC (expert slots per launch), cap (token slots per expert) - the kernels in the merged V16 ELF
    ("b8p8", 8, 2560), ("b16p6", 16, 1920), ("b16p4", 16, 1280), ("b32p3", 32, 960), ("b64p2", 64, 640),
    ("b32p2", 32, 640), ("b64p1", 64, 320), ("b64rp4", 64, 128), ("b16rp4", 16, 128), ("b64rp2", 64, 64)]

GU = dict(fixed=0.576, tok=0.11416e-3, w=0.0189, a=0.38, exp=0.0)
DN = dict(fixed=0.548, tok=0.05479e-3, w=0.0094, a=0.43, exp=0.00375)
CPU = dict(gath_s=5.108e-6, gath_u=3.750e-5, gath_c=0.1223, wgu=0.01809, wgu_c=-0.0070,
           rep_s=1.0428e-5, rep_u=1.8486e-5, rep_c=0.0068, wdn=0.009791, wdn_c=0.0019,
           unp_u=6.5415e-5, unp_s=5.393e-6, unp_c=-0.0254,
           ginv_s=4.753e-6, ginv_c=0.0135, dinv_s=1.0389e-5, dinv_c=0.0387)
OVL = dict(cpu=1.04, dn=1.03, gu=1.00)
UNP_WRITE_FRAC = 0.11  # share of the per-useful-row unpack cost that grows with the staged row size (4,096 B BF16).
                       # The rest is reading the DN output blocks, which does not change. Fitted on the BF16 vs
                       # BFP16-row A/B (12-11 w4: MoE -16.5 / -17.5 / -18.9 ms in three arm pairs, model -17.7 ms;
                       # scaling the whole term with the row size would give -90 ms)
PREP0_T = 1.675  # ms that hides prep_gu(0) = live time of w8_shexp_dn_p84 in the calibrated V16 emulator
                 # (check: plan 2 vs V16 shexp phase +20..+65 ms measured in two windows, +59 ms modeled)


def npu_launch(p: dict, NC: int, cap: int) -> float:
    c = cap * p["tok"]
    return p["fixed"] + NC * max(c + p["exp"], p["w"] + p["a"] * c)


def bucket_costs(NC: int, cap: int, nj: int, useful: float, flat_row_b: float = 4096.0) -> dict:
    """flat_row_b = bytes of one staged DN row in moe_y_flat (4,096 B BF16, 2,304 B when the rows stay BFP16):
    the per-useful-row unpack term is the row write, so it scales with the row size."""
    s = NC * cap
    return dict(
        gu=npu_launch(GU, NC, cap), dn=npu_launch(DN, NC, cap),
        gather=CPU["gath_s"] * s + CPU["gath_u"] * useful + CPU["gath_c"],
        wgu=max(0.0, CPU["wgu"] * nj + CPU["wgu_c"]),
        rep=CPU["rep_s"] * s + CPU["rep_u"] * useful + CPU["rep_c"],
        wdn=CPU["wdn"] * nj + CPU["wdn_c"],
        unp=max(0.0, CPU["unp_u"] * useful * (1.0 - UNP_WRITE_FRAC + UNP_WRITE_FRAC * flat_row_b / 4096.0)
                + CPU["unp_s"] * s + CPU["unp_c"]),
        ginv=CPU["ginv_s"] * s + CPU["ginv_c"], dinv=CPU["dinv_s"] * s + CPU["dinv_c"])


def layer_time(bl: list, sched: int = 0, serial: bool = False) -> tuple:
    """bl = bucket cost dicts in launch order -> (gu_phase_ms, dn_phase_ms). prep_gu(0) runs in the shexp phase."""
    n = len(bl)
    if n == 0:
        return 0.0, 0.0
    if serial:
        gu = sum(b["gu"] + b["ginv"] for b in bl) + sum(b["gather"] + b["wgu"] for b in bl[1:])
        dn = sum(b["dn"] + b["dinv"] + b["rep"] + b["wdn"] + b["unp"] for b in bl)
        return gu, dn
    k = OVL["cpu"]
    gu = dn = 0.0
    for i, b in enumerate(bl):
        cpu = 0.0
        if i + 1 < n:
            cpu += bl[i + 1]["gather"] + bl[i + 1]["wgu"]
        if sched == 1 and i >= 1:
            cpu += bl[i - 1]["rep"]
        if i == n - 1:
            cpu += bl[0]["wdn"] if sched == 1 else bl[0]["rep"] + bl[0]["wdn"]
        gu += max(b["gu"] * OVL["gu"], k * cpu) + b["ginv"]
    if sched == 1 and n == 1:
        gu += bl[0]["rep"]
    for i, b in enumerate(bl):
        cpu = 0.0
        if i >= 1:
            cpu += bl[i - 1]["unp"]
        if i + 1 < n:
            cpu += bl[i + 1]["wdn"] if sched == 1 else bl[i + 1]["rep"] + bl[i + 1]["wdn"]
        if sched == 1 and i == 0 and n > 1:
            cpu += bl[n - 1]["rep"]
        dn += max(b["dn"] * (OVL["dn"] if cpu > 0 else 1.0), k * cpu) + b["dinv"]
    dn += bl[-1]["unp"] * k
    return gu, dn


def prep_ms(c: dict) -> float:
    return c["gather"] + c["wgu"]


def prep0_exposed(bl: list) -> float:
    """prep_gu(0) runs behind the short w8_shexp_dn launch in the shexp phase; the rest is exposed."""
    if not bl:
        return 0.0
    c = bucket_costs(bl[0]["NC"], bl[0]["cap"], bl[0]["nj"], bl[0]["useful"])
    return max(0.0, OVL["cpu"] * prep_ms(c) - PREP0_T)


def order_ramp(bl: list, steps: int = 2) -> list:
    """Mirror of LLAMA_XDNA_MOE_PLAN=3: cheapest prep first, then for `steps` launches the bucket with the longest
    GU whose prep fits under the previous GU (else the cheapest prep); the rest keeps the DP order."""
    if len(bl) <= 2:
        return list(bl)
    cs = [bucket_costs(b["NC"], b["cap"], b["nj"], b["useful"]) for b in bl]
    rest = list(range(len(bl)))
    out = [min(rest, key=lambda i: prep_ms(cs[i]))]
    rest.remove(out[0])
    for _ in range(steps):
        if not rest:
            break
        g = cs[out[-1]]["gu"]
        fit = [i for i in rest if OVL["cpu"] * prep_ms(cs[i]) <= g]
        nxt = max(fit, key=lambda i: cs[i]["gu"]) if fit else min(rest, key=lambda i: prep_ms(cs[i]))
        out.append(nxt)
        rest.remove(nxt)
    return [bl[i] for i in out + rest]


def tier_cost(NC: int, cap: int) -> float:
    """Planner objective (same constants as the C++ planner 2): NPU GU + DN launch + output invalidate."""
    s = NC * cap
    return (npu_launch(GU, NC, cap) + npu_launch(DN, NC, cap)
            + CPU["ginv_c"] + CPU["dinv_c"] + s * (CPU["ginv_s"] + CPU["dinv_s"]))


def plan_v17(cnt: list, tiers=TIERS, splits=(640, 960, 1920, 2560), order: str | None = None) -> list:
    """Mirror of LLAMA_XDNA_MOE_PLAN=2 (order=None) / 3 (order="ramp"): split experts into full X-token chunks
    + remainder, DP over tiers, optional launch order."""
    best = None
    tc = [tier_cost(NC, cap) for _, NC, cap in tiers]
    for X in splits:
        items = []
        for n in cnt:
            while n > X:
                items.append(X)
                n -= X
            if n > 0:
                items.append(n)
        items.sort(reverse=True)
        m = len(items)
        f = [1e30] * (m + 1)
        ch = [-1] * (m + 1)
        f[m] = 0.0
        for i in range(m - 1, -1, -1):
            for t, (_, NC, cap) in enumerate(tiers):
                if items[i] > cap:
                    continue
                j = min(m, i + NC)
                if tc[t] + f[j] < f[i]:
                    f[i], ch[i] = tc[t] + f[j], t
        if m and (best is None or f[0] < best[0]):
            out, i = [], 0
            while i < m:
                t = ch[i]
                _, NC, cap = tiers[t]
                j = min(m, i + NC)
                out.append(dict(tier=t, NC=NC, cap=cap, nj=j - i, useful=sum(items[i:j])))
                i = j
            best = (f[0], out)
    bl = best[1] if best else []
    return order_ramp(bl) if order == "ramp" else bl


def trace_layers(path, min_m: int = 10000, sched=None, plan=None) -> list:
    rows = [json.loads(ln) for ln in open(path)]
    rows = [r for r in rows if r["M"] >= min_m]
    if sched is not None:
        rows = [r for r in rows if r.get("sched", 0) == sched]
    if plan is not None:
        rows = [r for r in rows if r.get("plan", 0) == plan]
    return rows


def simulate_layers(rows: list, sched: int = 0, serial: bool = False, replan: bool = False,
                    order: str | None = None, with_prep0: bool = False, flat_row_b: float = 4096.0) -> tuple:
    """Sum of (gu_phase, dn_phase) over trace rows; with_prep0 also returns the exposed prep_gu(0) (shexp phase).
    replan=True plans each layer from its expert histogram instead of using the traced buckets."""
    gu = dn = p0 = 0.0
    for r in rows:
        bl = plan_v17(r["cnt"], order=order) if replan else r["buckets"]
        costs = [bucket_costs(b["NC"], b["cap"], b["nj"], b["useful"], flat_row_b) for b in bl]
        g, d = layer_time(costs, sched, serial)
        gu += g
        dn += d
        p0 += prep0_exposed(bl)
    return (gu, dn, p0) if with_prep0 else (gu, dn)


def validate(trace_dir: Path) -> dict:
    cases = [("real_ser", True), ("uni_ser", True), ("real_ovl", False), ("uni_ovl", False)]
    out, errs = {}, []
    print(f"{'run':10s} {'HW gu':>8s} {'sim gu':>8s} {'err':>6s} | {'HW dn':>8s} {'sim dn':>8s} {'err':>6s} | "
          f"{'HW moe':>8s} {'sim moe':>8s} {'err':>6s}")
    for name, serial in cases:
        p = trace_dir / f"{name}.trace.jsonl"
        if not p.exists():
            continue
        rows = trace_layers(p)
        hg = sum(r["gu_phase_ms"] for r in rows)
        hd = sum(r["dn_phase_ms"] for r in rows)
        sg, sd = simulate_layers(rows, 0, serial)
        errs += [abs(sg - hg) / hg, abs(sd - hd) / hd]
        out[name] = dict(hw_gu=hg, sim_gu=sg, hw_dn=hd, sim_dn=sd)
        print(f"{name:10s} {hg:8.1f} {sg:8.1f} {100*(sg-hg)/hg:+6.1f} | {hd:8.1f} {sd:8.1f} {100*(sd-hd)/hd:+6.1f} | "
              f"{hg+hd:8.1f} {sg+sd:8.1f} {100*(sg+sd-hg-hd)/(hg+hd):+6.1f}")
    out["phase_mape_pct"] = 100.0 * sum(errs) / max(1, len(errs))
    print(f"phase MAPE: {out['phase_mape_pct']:.2f} %")
    # out of sample: V15 standalone kernels (NC=256, uniform routing), elf_ms from qwen4_v15_20k_calibrated.json
    v15 = json.load((HERE / "results" / "qwen4_v15_20k_calibrated.json").open())["ops"]
    for nm, p, cap in (("moe_gu_p1", GU, 320), ("moe_dn_p1", DN, 320), ("moe_gu", GU, 640), ("moe_dn", DN, 640)):
        s = npu_launch(p, 256, cap)
        h = v15[nm]["elf_ms"]
        print(f"V15 {nm:10s} NC=256 cap={cap}: sim {s:6.3f} ms vs HW {h:6.3f} ms ({100*(s-h)/h:+.1f} %)")
    return out


if __name__ == "__main__":
    d = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results" / "v17_runs" / "moe_gap"
    validate(d)
