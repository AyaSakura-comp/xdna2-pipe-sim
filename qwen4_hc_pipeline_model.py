"""
qwen4_hc_pipeline_model.py - model of the live HC step (run_hc_mix) when the 21K tokens are cut into chunks of
32 passes (8,192 tokens) so the CPU steps of one chunk run while the NPU runs w8_hc_down / w8_hc_up of another chunk.

Today the five steps of one HC run in series over all tokens: CPU prep -> NPU dn -> CPU mid -> NPU up -> CPU post.
The NPU sits idle during ~19 ms of CPU work per HC, and the CPU sits idle during ~9 ms of NPU work.

The schedule is a list of steps. A step starts at most one NPU run, then runs its CPU tasks in order, then waits
for the NPU run. This is exactly how the C++ executor (run_hc_mix_pipe) works.

Laws (same as the calibrated emulator):
  - NPU run = array time (scales with the passes of the kernel, padded passes included) + fixed launch cost
  - CPU step time scales with the real tokens of the chunk
  - clflushopt invalidate of an NPU output: 170 GB/s (hcd_y) / 320 GB/s (hcu_y), no DRAM traffic
  - w8_hc_down right after the CPU wrote its input: +1.55 ms per 84 passes (emulator law #6)
  - CPU and NPU share LPDDR5X: a task alone runs at its measured speed; when both run, the pair moves at most
    max(SHARED_GBS, faster solo demand) and each task gets a share proportional to its demand
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

M_REAL, P_FULL, PC, SLOT = 21158, 84, 32, 256
SHARED_GBS = 108.0

# per HC at P = 84, V16 P4D live profile (2,460 ms over 80 HC applications)
MEAS_SEQ = dict(prep=895.6 / 80, dn=484.7 / 80, mid=47.9 / 80, up=446.0 / 80, post=585.8 / 80)
CPU = dict(prep=MEAS_SEQ["prep"], mid=MEAS_SEQ["mid"], post=MEAS_SEQ["post"])
# DDR MB of each CPU step per HC at 21,158 tokens (mean of the attention side and the FFN side)
CPU_MB = dict(prep=1312.0, mid=40.0, post=546.0)
# NPU kernels at P = 84: array ms (calibrated emulator), fixed launch ms, DDR MB, output MB (invalidated on the CPU)
NPU = dict(dn=dict(array=3.861, fixed=0.42, mb=228.3, out_mb=27.9, inv_gbs=170.0),
           up=dict(array=4.524, fixed=0.44, mb=212.6, out_mb=198.2, inv_gbs=320.0))
# w8_hc_down started right after the CPU wrote its A operand ran slower than isolated in the V16 P4D profile
# (emulator law #6: 198.2 MB / 128 GB/s = +1.55 ms at 84 passes). The V17 per-step profile (12-11, 3 windows)
# does not show it: sequential dn = 4.31 ms per HC = array + fixed + invalidate (4.44 ms) without the extra term.
DN_TURN_MS = 0.0


def chunk_tokens(order: list) -> list:
    """Real tokens of each execution slot; order[k] = chunk index (pass range [32 c, 32 c + 32))."""
    out = []
    for c in order:
        lo, hi = c * PC * SLOT, min(M_REAL, (c + 1) * PC * SLOT)
        out.append(max(0, hi - lo))
    return out


def make_tasks(order: list, cpu: dict | None = None) -> dict:
    """cpu = sequential CPU step ms per HC over all tokens (default: the V16 P4D measurement)."""
    cpu = cpu or CPU
    t = {}
    for k, tok in enumerate(chunk_tokens(order)):
        f = tok / M_REAL
        fpass = -(-tok // SLOT) / P_FULL           # valid passes / 84 (only valid passes are invalidated)
        for s in ("prep", "mid", "post"):
            t[f"{s}{k}"] = dict(ms=cpu[s] * f, mb=CPU_MB[s] * f)
        for kname in ("dn", "up"):
            n = NPU[kname]
            turn = DN_TURN_MS * fpass if kname == "dn" else 0.0
            t[f"{kname}{k}"] = dict(ms=n["array"] * PC / P_FULL + n["fixed"] + turn, mb=n["mb"] * PC / P_FULL)
            t[f"inv_{kname}{k}"] = dict(ms=n["out_mb"] * fpass / n["inv_gbs"], mb=0.0)
    return t


def split(t: dict, name: str, fr: float) -> tuple:
    a, b = f"{name}a", f"{name}b"
    t[a] = dict(ms=t[name]["ms"] * fr, mb=t[name]["mb"] * fr)
    t[b] = dict(ms=t[name]["ms"] * (1 - fr), mb=t[name]["mb"] * (1 - fr))
    return a, b


def run_steps(steps: list, t: dict, shared_gbs: float = SHARED_GBS) -> float:
    total = 0.0
    for npu, cpus in steps:
        n_left = t[npu]["ms"] if npu else 0.0
        n_rate = (t[npu]["mb"] / t[npu]["ms"]) if npu else 0.0
        queue = [dict(t[c]) for c in cpus]
        while n_left > 1e-9 or queue:
            c = queue[0] if queue else None
            d_n = n_rate if n_left > 1e-9 else 0.0
            d_c = (c["mb"] / c["ms"]) if (c and c["ms"] > 0) else 0.0
            share = min(1.0, max(shared_gbs, d_n, d_c) / (d_n + d_c)) if (d_n > 0 and d_c > 0) else 1.0
            cand = []
            if n_left > 1e-9:
                cand.append(n_left / share)
            if c is not None:
                cand.append(c["ms"] / share)
            dt = min(cand)
            total += dt
            if n_left > 1e-9:
                n_left -= dt * share
            if c is not None:
                done = dt * share
                if c["ms"] - done <= 1e-9:
                    queue.pop(0)
                else:
                    c["mb"] *= (c["ms"] - done) / c["ms"]
                    c["ms"] -= done
    return total


def category(name: str) -> str:
    """Profile bucket of a task, as the C++ executor counts it (exposed NPU waits go to dn / up)."""
    for pre, cat in (("inv_dn", "dn"), ("inv_up", "up"), ("prep", "prep"), ("mid", "mid"), ("post", "post"),
                     ("dn", "dn"), ("up", "up")):
        if name.startswith(pre):
            return cat
    raise ValueError(name)


def run_steps_detail(steps: list, t: dict, shared_gbs: float = SHARED_GBS) -> dict:
    """Same executor as run_steps, but returns the time per profile bucket (prep / dn / mid / up / post)."""
    out = dict(prep=0.0, dn=0.0, mid=0.0, up=0.0, post=0.0)
    for npu, cpus in steps:
        n_left = t[npu]["ms"] if npu else 0.0
        n_rate = (t[npu]["mb"] / t[npu]["ms"]) if npu else 0.0
        queue = [(c, dict(t[c])) for c in cpus]
        while n_left > 1e-9 or queue:
            name, c = queue[0] if queue else (None, None)
            d_n = n_rate if n_left > 1e-9 else 0.0
            d_c = (c["mb"] / c["ms"]) if (c and c["ms"] > 0) else 0.0
            share = min(1.0, max(shared_gbs, d_n, d_c) / (d_n + d_c)) if (d_n > 0 and d_c > 0) else 1.0
            cand = []
            if n_left > 1e-9:
                cand.append(n_left / share)
            if c is not None:
                cand.append(c["ms"] / share)
            dt = min(cand)
            out[category(name) if c is not None else category(npu)] += dt
            if n_left > 1e-9:
                n_left -= dt * share
            if c is not None:
                done = dt * share
                if c["ms"] - done <= 1e-9:
                    queue.pop(0)
                else:
                    c["mb"] *= (c["ms"] - done) / c["ms"]
                    c["ms"] -= done
    return out


def seq_today() -> tuple:
    """Today: one chunk of 84 passes, the five steps in series (measured step times)."""
    t = {k: dict(ms=v, mb=0.0) for k, v in MEAS_SEQ.items()}
    return t, [(None, ["prep"]), (None, ["dn"]), (None, ["mid"]), (None, ["up"]), (None, ["post"])]


def seq_model() -> float:
    """The same five steps from the laws of this model (check against MEAS_SEQ)."""
    f = 83 / 84
    dn = NPU["dn"]["array"] + NPU["dn"]["fixed"] + DN_TURN_MS * f + NPU["dn"]["out_mb"] * f / NPU["dn"]["inv_gbs"]
    up = NPU["up"]["array"] + NPU["up"]["fixed"] + NPU["up"]["out_mb"] * f / NPU["up"]["inv_gbs"]
    return CPU["prep"] + dn + CPU["mid"] + up + CPU["post"]


def sched_a(order: list, fr_p2: float = 0.5, fr_q0: float = 0.5, cpu: dict | None = None) -> tuple:
    """3 chunks. NPU order dn0 dn1 up0 dn2 up1 up2; prep2 and post0 cut in two to fill the NPU runs.
    This is the schedule of the C++ executor run_hc_mix_pipe (prep2 / post0 split at half of their tiles)."""
    t = make_tasks(order, cpu)
    p2a, p2b = split(t, "prep2", fr_p2)
    q0a, q0b = split(t, "post0", fr_q0)
    steps = [(None, ["prep0"]),
             ("dn0", ["prep1"]),
             ("dn1", ["inv_dn0", "mid0", p2a]),
             ("up0", ["inv_dn1", p2b]),
             ("dn2", ["inv_up0", "mid1", q0a]),
             ("up1", ["inv_dn2", "mid2", q0b]),
             ("up2", ["inv_up1", "post1"]),
             (None, ["inv_up2", "post2"])]
    return t, steps


def sched_b(order: list, fr_p2: float = 0.5) -> tuple:
    """3 chunks. mid1 right after dn1 so post0 gets a whole step."""
    t = make_tasks(order)
    p2a, p2b = split(t, "prep2", fr_p2)
    steps = [(None, ["prep0"]),
             ("dn0", ["prep1"]),
             ("dn1", ["inv_dn0", "mid0", p2a]),
             ("up0", ["inv_dn1", "mid1", p2b]),
             ("dn2", ["inv_up0", "post0"]),
             ("up1", ["inv_dn2", "mid2"]),
             ("up2", ["inv_up1", "post1"]),
             (None, ["inv_up2", "post2"])]
    return t, steps


def evaluate(shared_gbs: float) -> dict:
    out = {}
    t, s = seq_today()
    out["sequential (today, measured steps)"] = run_steps(s, t, shared_gbs)
    for oname, order in (("chunks 0,1,2", [0, 1, 2]), ("chunks 2,0,1 (small first)", [2, 0, 1])):
        for fr in (0.3, 0.5, 0.7):
            t, s = sched_a(order, fr, fr)
            out[f"A {oname} split {fr:.1f}"] = run_steps(s, t, shared_gbs)
        t, s = sched_b(order)
        out[f"B {oname}"] = run_steps(s, t, shared_gbs)
    return out


KEYS = ("prep", "dn", "mid", "up", "post")


def predict_pipe(seq: dict, shared_gbs: float) -> dict:
    """Per-HC bucket times of the 3-chunk pipeline from the sequential CPU step times (ms per HC)."""
    t, st = sched_a([0, 1, 2], cpu={k: seq[k] for k in ("prep", "mid", "post")})
    return run_steps_detail(st, t, shared_gbs)


def calibrate(summary: dict, grid=None) -> dict:
    """Fit SHARED_GBS on the pipeline arm ('1 0') from the sequential arm ('0 0') of the same A/B window, then check
    the pipeline + BFP16-rows arm ('1 1') out of sample from the BFP16 sequential arm ('0 1')."""
    grid = grid or [g / 2 for g in range(160, 601)]
    arms = summary["arms"]
    per = {a: {k: arms[a]["mean"][k] / 80.0 for k in KEYS} for a in arms}
    seq, pipe = per["0 0"], per["1 0"]
    best = min(grid, key=lambda g: abs(sum(predict_pipe(seq, g).values()) - sum(pipe.values())))
    out = dict(shared_gbs=best, arms={})
    for a, base in (("1 0", "0 0"), ("1 1", "0 1")):
        if a not in per or base not in per:
            continue
        pr = predict_pipe(per[base], best)
        out["arms"][a] = dict(base=base, meas={k: round(80 * per[a][k], 1) for k in KEYS},
                              sim={k: round(80 * pr[k], 1) for k in KEYS},
                              meas_total=round(80 * sum(per[a].values()), 1), sim_total=round(80 * sum(pr.values()), 1),
                              err_pct=round(100 * (sum(pr.values()) / sum(per[a].values()) - 1), 2),
                              in_sample=(a == "1 0"))
    npu_seq = dict(dn=NPU["dn"]["array"] + NPU["dn"]["fixed"] + NPU["dn"]["out_mb"] * 83 / 84 / NPU["dn"]["inv_gbs"],
                   up=NPU["up"]["array"] + NPU["up"]["fixed"] + NPU["up"]["out_mb"] * 83 / 84 / NPU["up"]["inv_gbs"])
    out["npu_seq_check"] = {k: dict(model=round(80 * v, 1), meas=round(80 * seq[k], 1)) for k, v in npu_seq.items()}
    return out


def main() -> dict:
    """Calibrate on the 12-11 A/B window (results/v18_runs/w4.summary.json) and print the schedule options at the
    fitted shared bandwidth, from the V17 sequential step times of that window."""
    summ = json.load((HERE / "results" / "v18_runs" / "w4.summary.json").open())
    cal = calibrate(summ)
    g = cal["shared_gbs"]
    print(f"fitted shared DDR: {g:.1f} GB/s")
    for a, r in cal["arms"].items():
        tag = "in sample" if r["in_sample"] else "out of sample"
        print(f"  arm {a} ({tag}): measured {r['meas_total']:.1f} ms, model {r['sim_total']:.1f} ms ({r['err_pct']:+.2f} %)")
        print(f"    measured {r['meas']}")
        print(f"    model    {r['sim']}")
    seq = {k: summ["arms"]["0 0"]["mean"][k] / 80.0 for k in KEYS}
    rows = {}
    base = sum(seq.values())
    for oname, order in (("chunks 0,1,2", [0, 1, 2]), ("chunks 2,0,1 (small first)", [2, 0, 1])):
        for fr in (0.3, 0.5, 0.7):
            t, st = sched_a(order, fr, fr, cpu=seq)
            rows[f"A {oname} split {fr:.1f}"] = run_steps(st, t, g)
        t, st = sched_b(order)
        for k in ("prep", "mid", "post"):  # sched_b uses the module default CPU times; rescale to this window
            for i in range(3):
                t[f"{k}{i}"]["ms"] *= seq[k] / CPU[k]
        rows[f"B {oname}"] = run_steps(st, t, g)
    print(f"\nschedules at {g:.0f} GB/s (per HC; x80 per 21K prefill), sequential {80 * base:.1f} ms")
    for k, v in sorted(rows.items(), key=lambda kv: kv[1]):
        print(f"  {k:36s} {80 * v:7.1f} ms ({80 * (v - base):+7.1f} ms)")
    res = dict(calibration=cal, schedules_ms_per_21k={k: round(80 * v, 1) for k, v in rows.items()},
               sequential_ms_per_21k=round(80 * base, 1))
    (HERE / "results").mkdir(exist_ok=True)
    json.dump(res, (HERE / "results" / "qwen4_hc_pipeline_model.json").open("w"), indent=1)
    return res


if __name__ == "__main__":
    main()
