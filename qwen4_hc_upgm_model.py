"""
qwen4_hc_upgm_model.py - model of the HC step when the gated mean (post) runs on the NPU (V18 ELF, HC modes 2 / 3).

  mode 2: CPU prep -> NPU w8_hc_down2 (P = 84) -> CPU mid -> NPU hc_upgm (P = 84, writes the next op's dense A)
          -> CPU derive (BF16 copy for the router / GDN beta-g, token-major BFP16 copy for the MoE gather)
  mode 3: the same on 3 chunks of 28 passes. One NPU run in flight, order dn0 up0 dn1 up1 dn2 up2. The CPU runs prep in
          8 pieces per chunk and polls the NPU between pieces; priority mid(k) (gates up(k)) > prep > derive(k).
          This mirrors run_hc_mix_upgm_pipe in llama.cpp-xdna-npu (src/xdna-full-prefill-qwen4.cpp).

Laws (reused from qwen4_hc_pipeline_model.py unless noted):
  - CPU step time scales with the real tokens of a chunk; CPU and NPU share LPDDR5X (SHARED_GBS, fitted on the V18
    HC pipeline A/B): when both run, the pair moves at most max(SHARED_GBS, faster solo demand), shares ~ demand.
  - NPU run = live launch cost (FIXED_MS, the V16 emulator value: PDI reload because dn and up alternate) +
    array time per pass x kernel passes (padded passes included). Array slopes: standalone silicon runs of
    w8_hc_down2 / hc_upgm at P = 28 and P = 84 (12-11/12-12, bench_hc_down2.py / bench_hc_upgm.py).
  - The CPU only sees an NPU completion between two of its tasks (polling executor): an NPU that finishes in the
    middle of a CPU task idles until that task ends.
  - derive moves DERIVE_MB per HC at DERIVE_GBS (to be fitted on the mode-2 post bucket).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qwen4_hc_pipeline_model as HP  # noqa: E402

M_REAL, P_FULL, SLOT = 21158, 84, 256
SHARED_GBS = 109.0
FIXED_MS = 0.42
# standalone silicon (min of 5 runs, Python launch included): (P, ms)
DN2_PTS = ((28, 1.401), (84, 3.798))
UPGM_PTS = ((28, 2.021), (84, 5.337))          # P = 28: mean of the 3 pass-offset variants 1.915 / 2.005 / 2.142


def slope(pts):
    (p0, t0), (p1, t1) = pts
    return (t1 - t0) / (p1 - p0)


NPU = dict(dn=dict(pp=slope(DN2_PTS), mb_pp=(198.2 + 27.9 + 2.4) / 84, inv_mb_pp=27.9 / 84, inv_gbs=170.0),
           up=dict(pp=slope(UPGM_PTS), mb_pp=(198.2 + 8 * 6.19 + 49.5 + 2.2) / 84, inv_mb_pp=0.0, inv_gbs=1.0))
# CPU per HC at 21,158 tokens, sequential (V18 window w4, arm '0 1' = BFP16 MoE rows, old post on the CPU)
CPU_SEQ = dict(prep=913.3 / 80, mid=58.9 / 80)
CPU_MB = dict(prep=HP.CPU_MB["prep"] - 152.0, mid=HP.CPU_MB["mid"])   # BFP16 MoE rows: -303 MB on the FFN side
# derive: read cur_a (49.5 MB) + write cur_bf16 (88 MB, write-allocate x2) [+ write x_bfp 49.5 MB on the FFN side]
DERIVE_MB = dict(ffn=49.5 + 2 * 88.0 + 49.5, gdn=49.5 + 2 * 88.0, qsa=0.0)
DERIVE_GBS = 90.0
CUR_INV_GBS = 320.0
N_HC = dict(ffn=40, gdn=30, qsa=10)            # HC applications per prefill by derive kind


EXTRA_MODE = "per_pass"   # live extra over the standalone law: "per_pass" (scales with data, e.g. IOMMU/TLB walks on
                          # the live server's large BOs) or "per_run" (fixed launch cost); both fitted on mode 2


def npu_ms(kind: str, passes: int) -> float:
    ex = FIXED_LIVE[kind] * (passes / P_FULL if EXTRA_MODE == "per_pass" else 1.0)
    return FIXED_MS + FIXED_ADJ[kind] + ex + NPU[kind]["pp"] * passes


FIXED_ADJ = dict(dn=0.0, up=0.0)   # per-run launch cost change vs the calibrated kernels (e.g. a smaller PDI)


def npu_mb(kind: str, passes: int) -> float:
    return NPU[kind]["mb_pp"] * passes


def derive_task(kind: str, frac: float, vpass: int, derive_gbs: float) -> dict:
    mb = DERIVE_MB[kind] * frac
    inv = 49.5 * vpass / 84 / CUR_INV_GBS if mb > 0 else 0.0
    return dict(ms=(mb / derive_gbs if mb > 0 else 0.0) + inv, mb=mb, cat="post")


def simulate(cpu_order_fn, npu_jobs: list, tasks: dict, shared_gbs: float) -> dict:
    """Event executor. npu_jobs: list of (name, deps) in launch order; tasks: name -> dict(ms, mb, cat).
    cpu_order_fn(state) -> next CPU task name or None. Returns bucket times + total."""
    t = 0.0
    out = dict(prep=0.0, dn=0.0, mid=0.0, up=0.0, post=0.0)
    done = set()
    npu = None          # dict(name, left_ms, rate_mb_per_ms)
    nj = 0

    def start_npu():
        nonlocal npu, nj
        if npu is None and nj < len(npu_jobs):
            name, deps = npu_jobs[nj]
            if all(d in done for d in deps):
                tk = tasks[name]
                npu = dict(name=name, left=tk["ms"], rate=tk["mb"] / tk["ms"], fin=False)
                nj += 1

    while True:
        if npu is not None and npu["fin"]:
            done.add(npu["name"]); npu = None
        start_npu()
        c = cpu_order_fn(done)
        if c is None:
            if npu is not None:          # block on the NPU
                dt = npu["left"]
                t += dt
                out[tasks[npu["name"]]["cat"]] += dt
                done.add(npu["name"]); npu = None
                continue
            if nj < len(npu_jobs):
                raise RuntimeError("stuck")
            break
        tk = dict(tasks[c])
        left, mb_left = tk["ms"], tk["mb"]
        while left > 1e-12:
            if npu is not None and not npu["fin"]:
                d_n, d_c = npu["rate"], (mb_left / left)
                share = min(1.0, max(shared_gbs, d_n, d_c) / (d_n + d_c)) if (d_n > 0 and d_c > 0) else 1.0
                dt = min(left / share, npu["left"] / share)
                npu["left"] -= dt * share
                frac = (dt * share) / left
                mb_left *= (1 - frac)
                left -= dt * share
                if npu["left"] <= 1e-12:
                    npu["fin"] = True
            else:
                dt = left
                left = 0.0
            t += dt
            out[tk["cat"]] += dt
        done.add(c)
    out["total"] = t
    return out


def hc_mode3(kind: str, cpu: dict = None, shared_gbs: float = SHARED_GBS, derive_gbs: float = DERIVE_GBS,
             M: int = M_REAL, n_sub: int = 8, pc: int = 28) -> dict:
    cpu = cpu or CPU_SEQ
    n_pass = -(-M // SLOT)
    n_ch = -(-n_pass // pc)
    tasks, order = {}, []
    for k in range(n_ch):
        lo, hi = k * pc * SLOT, min(M, (k + 1) * pc * SLOT)
        f = max(0, hi - lo) / M
        vpass = min(pc, n_pass - k * pc)
        for s in range(n_sub):
            tasks[f"prep{k}_{s}"] = dict(ms=cpu["prep"] * f / n_sub, mb=CPU_MB["prep"] * f / n_sub, cat="prep")
        inv = NPU["dn"]["inv_mb_pp"] * vpass / NPU["dn"]["inv_gbs"]
        tasks[f"mid{k}"] = dict(ms=cpu["mid"] * f + inv, mb=CPU_MB["mid"] * f, cat="mid")
        tasks[f"der{k}"] = derive_task(kind, f, vpass, derive_gbs)
        tasks[f"dn{k}"] = dict(ms=npu_ms("dn", pc), mb=npu_mb("dn", pc), cat="dn")
        tasks[f"up{k}"] = dict(ms=npu_ms("up", pc), mb=npu_mb("up", pc), cat="up")
    jobs = []
    for k in range(n_ch):
        jobs.append((f"dn{k}", [f"prep{k}_{s}" for s in range(n_sub)]))
        jobs.append((f"up{k}", [f"mid{k}"]))

    def nxt(done):
        for k in range(n_ch):
            if f"dn{k}" in done and f"mid{k}" not in done:
                return f"mid{k}"
        for k in range(n_ch):
            for s in range(n_sub):
                if f"prep{k}_{s}" not in done:
                    return f"prep{k}_{s}"
        if DERIVE_MB[kind] > 0:
            for k in range(n_ch):
                if f"up{k}" in done and f"der{k}" not in done:
                    return f"der{k}"
        return None

    return simulate(nxt, jobs, tasks, shared_gbs)


def hc_mode2(kind: str, cpu: dict = None, derive_gbs: float = DERIVE_GBS, M: int = M_REAL) -> dict:
    cpu = cpu or CPU_SEQ
    n_pass = -(-M // SLOT)
    f = M / M_REAL
    out = dict(prep=cpu["prep"] * f,
               dn=npu_ms("dn", P_FULL) + NPU["dn"]["inv_mb_pp"] * n_pass / NPU["dn"]["inv_gbs"],
               mid=cpu["mid"] * f, up=npu_ms("up", P_FULL),
               post=derive_task(kind, f, n_pass, derive_gbs)["ms"])
    out["total"] = sum(out.values())
    return out


def per_prefill(fn, **kw) -> dict:
    tot = dict(prep=0.0, dn=0.0, mid=0.0, up=0.0, post=0.0, total=0.0)
    for kind, n in N_HC.items():
        r = fn(kind, **kw)
        for k in tot:
            tot[k] += n * r[k]
    return {k: round(v, 1) for k, v in tot.items()}


# ---- live calibration (12-12 window w2, lean test server, 4 interleaved 21K runs per arm; native-tanh hc_upgm) ----
# Fitted on mode 2 (sequential: every step runs alone): CPU step times of the window, derive bandwidth, and the
# live per-run extra of each NPU kernel over the standalone array law (C++ launch + BO sync in llama.cpp).
# Mode 3 (the pipeline) is the out-of-sample check.
MEAS_W2 = {
    "1 1": dict(prep=986.8, dn=26.5, mid=58.4, up=115.2, post=963.2, total=2165.0, http=9427.6, trunk=8826.9),
    "2 1": dict(prep=942.7, dn=346.4, mid=58.2, up=457.5, post=178.7, total=1983.5, http=9178.2, trunk=8616.8),
    "3 1": dict(prep=1102.7, dn=73.7, mid=54.2, up=187.8, post=193.6, total=1640.3, http=8811.8, trunk=8245.6),
}   # mode 2 dn = median (one run had a +135 ms stall: 481 ms; mean 379.6)


def calibrate(meas2: dict) -> dict:
    global FIXED_LIVE
    cpu = dict(prep=meas2["prep"] / 80, mid=meas2["mid"] / 80)
    n_pass = -(-M_REAL // SLOT)
    inv = sum(n * 49.5 * n_pass / 84 / CUR_INV_GBS for kind, n in N_HC.items() if DERIVE_MB[kind] > 0)
    mb = sum(n * DERIVE_MB[kind] for kind, n in N_HC.items())
    derive_gbs = mb / (meas2["post"] - inv)
    base = hc_mode2_raw()
    extra = dict(dn=(meas2["dn"] - base["dn"]) / 80, up=(meas2["up"] - base["up"]) / 80)
    return dict(cpu=cpu, derive_gbs=derive_gbs, extra=extra)


FIXED_LIVE = dict(dn=0.0, up=0.0)


def hc_mode2_raw() -> dict:
    return per_prefill(hc_mode2)


# ---- V18a (12-12 windows w3/w4): hc_upgm with the hand-scheduled LUT sigmoid (gen_hc_gm_asm.py) ----
# Standalone silicon: P = 84 5.804 ms, P = 28 chunks 2.169 / 2.154 / 2.391 ms (native core: 5.337 / 2.021).
# The LUT core is data dependent (vldb.4x64 gather bank conflicts): P = 84 takes 5.87 ms with gates ~N(0, 1.15) or all
# equal, 7.43 ms with gates ~N(0, 0.26), 8.46 ms with gates ~N(0, 3.8); the live gates land at ~6.8 ms per P = 84 run.
# Calibrated on mode 2 of window w4 (per-pass live extra), mode 3 is the out-of-sample check.
UPGM_ACC_PTS = ((28, 2.238), (84, 5.804))
MEAS_W4 = {
    "2 1": dict(prep=909.7, dn=350.0, mid=56.9, up=541.2, post=177.6),            # dn = median of 3 (one +132 ms stall)
    "3 1": dict(prep=1030.7, dn=83.9, mid=49.6, up=352.3, post=193.6, total=1737.3),
}
MEAS_W3_MODE3_TOTAL = 1723.5                    # window w3, 4 runs (same ELF, other A/B arm = CPU post)


def check_v18a() -> dict:
    global FIXED_LIVE
    NPU["up"]["pp"] = slope(UPGM_ACC_PTS)
    FIXED_LIVE = dict(dn=0.0, up=0.0)          # calibrate() measures the extra over the bare standalone law
    cal = calibrate(MEAS_W4["2 1"])
    FIXED_LIVE = cal["extra"]
    p3 = per_prefill(hc_mode3, cpu=cal["cpu"], derive_gbs=cal["derive_gbs"])
    NPU["up"]["pp"] = slope(UPGM_PTS)
    FIXED_LIVE = dict(dn=0.0, up=0.0)
    return dict(extra=cal["extra"], mode3=p3, err_w4=p3["total"] / MEAS_W4["3 1"]["total"] - 1,
                err_w3=p3["total"] / MEAS_W3_MODE3_TOTAL - 1)


# ---- V22 (12-12 window w22a): hc_upgml = hc_upgm with the sigmoid tables sent by DMA, not .data in the PDI ----
# Each launch rewrites the PDI: .data goes at 1.14 us/KB (probe_pdi_data.py, two kernel pairs). The 16 post cores
# carried 387 KB of .data (two 8 KiB tables + alignment padding each); hc_upgml keeps 3 KB. Prediction: the V18a
# calibrated mode-3 model with the up launch cost lowered by that difference.
PDI_DATA_US_PER_KB = 1.14
UPGM_DATA_KB = dict(pdi=387.0, ls=3.0)


def check_v22_ls() -> dict:
    global FIXED_LIVE
    NPU["up"]["pp"] = slope(UPGM_ACC_PTS)
    FIXED_LIVE = dict(dn=0.0, up=0.0)
    cal = calibrate(MEAS_W4["2 1"])
    FIXED_LIVE = cal["extra"]
    base = per_prefill(hc_mode3, cpu=cal["cpu"], derive_gbs=cal["derive_gbs"])
    FIXED_ADJ["up"] = -(UPGM_DATA_KB["pdi"] - UPGM_DATA_KB["ls"]) * PDI_DATA_US_PER_KB / 1e3
    ls = per_prefill(hc_mode3, cpu=cal["cpu"], derive_gbs=cal["derive_gbs"])
    FIXED_ADJ["up"] = 0.0
    NPU["up"]["pp"] = slope(UPGM_PTS)
    FIXED_LIVE = dict(dn=0.0, up=0.0)
    return dict(base=base, ls=ls, d_total=round(ls["total"] - base["total"], 1), d_up=round(ls["up"] - base["up"], 1),
                npu_ms_saved=round(240 * (UPGM_DATA_KB["pdi"] - UPGM_DATA_KB["ls"]) * PDI_DATA_US_PER_KB / 1e3, 1))


def main():
    global FIXED_LIVE
    print("NPU laws:", {k: dict(pp=round(v["pp"], 4), fixed=FIXED_MS, mb_pp=round(v["mb_pp"], 2)) for k, v in NPU.items()})
    print("per-prefill (80 HC) predictions at 21,158 tokens, ms (pre-measurement constants):")
    pre2, pre3 = per_prefill(hc_mode2), per_prefill(hc_mode3)
    print("  mode 2 (sequential):", pre2)
    print("  mode 3 (28-pass pipe):", pre3)
    cal = calibrate(MEAS_W2["2 1"])
    FIXED_LIVE = cal["extra"]
    print("calibrated on mode 2 (window w2):", {"cpu_ms_per_hc": {k: round(v, 3) for k, v in cal["cpu"].items()},
          "derive_gbs": round(cal["derive_gbs"], 1), "npu_live_extra_ms_per_run": {k: round(v, 3) for k, v in cal["extra"].items()}})
    c2 = per_prefill(hc_mode2, cpu=cal["cpu"], derive_gbs=cal["derive_gbs"])
    c3 = per_prefill(hc_mode3, cpu=cal["cpu"], derive_gbs=cal["derive_gbs"])
    global EXTRA_MODE
    keep = EXTRA_MODE
    for em in ("per_run", "per_pass"):
        EXTRA_MODE = em
        t3 = per_prefill(hc_mode3, cpu=cal["cpu"], derive_gbs=cal["derive_gbs"])["total"]
        print(f"  extra {em:8s}: mode 3 total {t3:.0f} vs {MEAS_W2['3 1']['total']:.0f} ({100 * (t3 / MEAS_W2['3 1']['total'] - 1):+.1f}%)")
    EXTRA_MODE = keep
    c3 = per_prefill(hc_mode3, cpu=cal["cpu"], derive_gbs=cal["derive_gbs"])
    for name, sim, meas in (("mode 2 (in-sample)", c2, MEAS_W2["2 1"]), ("mode 3 (out-of-sample)", c3, MEAS_W2["3 1"])):
        print(f"  {name}: " + " ".join(f"{k}={sim[k]:.0f}/{meas[k]:.0f}" for k in ("prep", "dn", "mid", "up", "post", "total"))
              + f"  total err {100 * (sim['total'] / meas['total'] - 1):+.1f}%")
    out = dict(title="21K prefill 的 HC：post 移到 NPU（12-12 交錯 A/B，各 4 次；模擬 = 用 mode 2 校正後預測 mode 3）",
               meas={k: {kk: v[kk] for kk in ("prep", "dn", "mid", "up", "post")} for k, v in MEAS_W2.items()},
               sim={"2 1": {k: c2[k] for k in ("prep", "dn", "mid", "up", "post")},
                    "3 1": {k: c3[k] for k in ("prep", "dn", "mid", "up", "post")}},
               pre={"2 1": pre2, "3 1": pre3}, cal=cal, http={k: v["http"] for k, v in MEAS_W2.items()},
               trunk={k: v["trunk"] for k, v in MEAS_W2.items()})
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "hc_upgm_ab.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for n_sub in (2, 4, 8, 16):
        print(f"    mode 3 n_sub={n_sub:2d}:", per_prefill(hc_mode3, cpu=cal["cpu"], derive_gbs=cal["derive_gbs"], n_sub=n_sub)["total"])
    for pc in (14, 21, 28):
        print(f"    mode 3 chunk={pc:2d} passes:", per_prefill(hc_mode3, cpu=cal["cpu"], derive_gbs=cal["derive_gbs"], pc=pc)["total"])
    v = check_v18a()
    print(f"V18a (LUT sigmoid): live extra per P = 84 run dn {v['extra']['dn']:.3f} up {v['extra']['up']:.3f} ms; mode 3 "
          f"{v['mode3']['total']:.0f} ms vs w4 {MEAS_W4['3 1']['total']:.0f} ({100 * v['err_w4']:+.1f}%), "
          f"w3 {MEAS_W3_MODE3_TOTAL:.0f} ({100 * v['err_w3']:+.1f}%)")
    w = check_v22_ls()
    print(f"V22 hc_upgml (tables by DMA): NPU time -{w['npu_ms_saved']:.0f} ms per prefill; mode-3 HC predicted "
          f"{w['d_total']:+.1f} ms (up bucket {w['d_up']:+.1f})")


if __name__ == "__main__":
    main()
