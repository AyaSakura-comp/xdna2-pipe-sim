"""
qwen4_rtr_npu_model.py - router logits + shared-expert gate on the NPU (V19 ELF, w8_shexp_rtr_gu) vs the CPU router.

The NPU variant appends the 256 router rows and the 1 shared-expert gate row to the shared-expert gate/up GEMM
(w8_shexp_rtr_gu_p84: NW 42 instead of 32, so N = 1344 columns). The CPU then only decodes the BFP16 logits.

Shared-expert phase per FFN (40 per prefill), as timed by run_layer_ffn:
  t = t_rtr + t_top + t_plan + t_sgu + t_swi + t_rest
  CPU router: t_rtr = router GEMM (2 * M * 2048 * 256 FLOP, BF16 AVX-512) at CPU_RTR_GFLOPS; w8_shexp_gu runs behind it
              (t_sgu = what is left of it)
  NPU router: t_rtr = w8_shexp_rtr_gu_p84 (real-ELF price, live launch + invalidate) + logit decode
              (M * 256 values: BFP16 read + F32 write at the CPU stream rate); t_sgu = 0
  t_top (softmax + top-8), t_plan (counting sort + bucket plan), t_swi (SwiGLU + w8_shexp_dn launch),
  t_rest (prep_gu of MoE bucket 0 + w8_shexp_dn tail): measured host phases, pooled over both arms.
HC side: with the NPU router the FFN-side HC derive (mode 3) no longer writes the BF16 copy of the FFN input
  (cur_bf16, M * 2048 * 2 B): qwen4_hc_upgm_model.DERIVE_MB["ffn"] drops the 2 x 88 MB (write + read-for-ownership).

Measurements (12-12 live windows, lean test server, V19 ELF, 21,158-token prompt, HC mode 3):
  w6: CPU router vs NPU router (no rescoring), 4 runs per arm
  w7: CPU router (5 runs) vs NPU router + exact rescoring of the top 16 (not modelled)
  w8: NPU router only (8 runs at 21K)
"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

V19_ELF = Path("/home/chihmin/.cache/qwen4-npu-prefill/qwen4_llama_v19_elf")
M_REAL = 21158
ROUTER_FLOP = 2.0 * M_REAL * 2048 * 256
CPU_WB_STREAM_GBS = 96.0

# per-prefill phase sums (ms), mean over the runs of each arm
MEAS = {
    "w6_cpu": dict(shx=475.1, rtr=265.1, top=49.8, plan=12.5, sgu=5.7, swi=43.1, post=195.9, n=4),
    "w6_npu": dict(shx=342.7, rtr=151.8, top=52.3, plan=12.3, sgu=0.0, swi=45.6, post=159.6, n=4),
    "w7_cpu": dict(shx=453.3, rtr=247.5, top=52.6, plan=12.2, sgu=5.6, swi=42.6, post=194.3, n=5),
    "w8_npu": dict(shx=336.4, rtr=147.5, top=57.1, plan=12.5, sgu=0.0, swi=39.8, post=157.0, n=8),
}


def pooled(key: str, arms) -> float:
    w = sum(MEAS[a]["n"] for a in arms)
    return sum(MEAS[a][key] * MEAS[a]["n"] for a in arms) / w


def rest(a: str) -> float:
    m = MEAS[a]
    return m["shx"] - m["rtr"] - m["top"] - m["plan"] - m["sgu"] - m["swi"]


CPU_ARMS, NPU_ARMS = ("w6_cpu", "w7_cpu"), ("w6_npu", "w8_npu")
ALL = CPU_ARMS + NPU_ARMS
CPU_RTR_GFLOPS = ROUTER_FLOP / 1e9 / (pooled("rtr", CPU_ARMS) / 40 / 1e3)     # fitted on the CPU arms
T_TOP = pooled("top", ALL) / 40
T_PLAN = pooled("plan", ALL) / 40
T_SWI = pooled("swi", ALL) / 40
T_REST = sum(rest(a) * MEAS[a]["n"] for a in ALL) / sum(MEAS[a]["n"] for a in ALL) / 40


def kernel_ms(names=("w8_shexp_gu_p84", "w8_shexp_rtr_gu_p84")) -> dict:
    import qwen4_v16_llama_emulator as E
    from spec_db import calibrated_strix_halo_spec
    hw, spec = E.Qwen4HwSpecV16(), calibrated_strix_halo_spec()
    man = json.load((V19_ELF / "manifest.json").open())["kernels"]
    prj = V19_ELF / "elf.prj"
    out = {}
    for nm in names:
        cfg = man[nm]["cfg"]
        col = {"head": next((prj / f"elfs_{nm}_core_0_2").glob("*.elf")),
               "body": next((prj / f"elfs_{nm}_core_1_2").glob("*.elf")),
               "tail": next((prj / f"elfs_{nm}_core_{cfg['CH'] - 1}_2").glob("*.elf"))}
        pdi_kb = (prj / f"{nm}.pdi").stat().st_size / 1024.0
        out[nm] = E.simulate_dense_w8_v16(nm, cfg, man[nm]["bo_sizes"], col, pdi_kb, hw, spec)["live_with_inv_ms"]
    return out


def shexp_phase(rtr_npu: bool, k: dict, M: int = M_REAL) -> dict:
    f = M / M_REAL
    if rtr_npu:
        dec = M * 256 * (1.125 + 4.0) / (CPU_WB_STREAM_GBS * 1e9) * 1e3
        t_rtr, t_sgu = k["w8_shexp_rtr_gu_p84"] + dec, 0.0
    else:
        t_rtr = 2.0 * M * 2048 * 256 / (CPU_RTR_GFLOPS * 1e9) * 1e3
        t_sgu = max(0.0, k["w8_shexp_gu_p84"] - t_rtr)
    ph = dict(rtr=t_rtr, top=T_TOP * f, plan=T_PLAN * f, sgu=t_sgu, swi=T_SWI * f, rest=T_REST * f)
    out = {key: 40.0 * v for key, v in ph.items()}
    out["shx"] = sum(out.values())
    return out


def hc_post(rtr_npu: bool) -> float:
    """Mode-3 HC 'post' (derive) per prefill from the calibrated V18a model, with or without the FFN BF16 copy."""
    import qwen4_hc_upgm_model as U
    keep_mb, keep_pp, keep_fx = dict(U.DERIVE_MB), U.NPU["up"]["pp"], dict(U.FIXED_LIVE)
    try:
        U.NPU["up"]["pp"] = U.slope(U.UPGM_ACC_PTS)
        U.FIXED_LIVE = dict(dn=0.0, up=0.0)
        cal = U.calibrate(U.MEAS_W4["2 1"])            # fitted with the BF16 copy on both sides (V18a, CPU router)
        U.FIXED_LIVE = cal["extra"]
        if rtr_npu:
            U.DERIVE_MB["ffn"] = 49.5 + 49.5
        return U.per_prefill(U.hc_mode3, cpu=cal["cpu"], derive_gbs=cal["derive_gbs"])
    finally:
        U.DERIVE_MB.clear(); U.DERIVE_MB.update(keep_mb)
        U.NPU["up"]["pp"], U.FIXED_LIVE = keep_pp, keep_fx


def main():
    k = kernel_ms()
    print("real-ELF kernels (live + invalidate, ms):", {n: round(v, 3) for n, v in k.items()})
    print(f"fitted: CPU router {CPU_RTR_GFLOPS:.0f} GFLOP/s, host phases per FFN top={T_TOP:.3f} plan={T_PLAN:.3f} "
          f"swi={T_SWI:.3f} rest={T_REST:.3f} ms")
    res = {}
    for arm in ALL:
        npu = arm.endswith("npu")
        p = shexp_phase(npu, k)
        m = MEAS[arm]
        res[arm] = dict(sim_shx=round(p["shx"], 1), hw_shx=m["shx"], err_shx=round(100 * (p["shx"] / m["shx"] - 1), 2),
                        sim_rtr=round(p["rtr"], 1), hw_rtr=m["rtr"], err_rtr=round(100 * (p["rtr"] / m["rtr"] - 1), 2))
        print(f"{arm:7s} shx sim {p['shx']:6.1f} hw {m['shx']:6.1f} ({res[arm]['err_shx']:+.1f}%) | "
              f"rtr sim {p['rtr']:6.1f} hw {m['rtr']:6.1f} ({res[arm]['err_rtr']:+.1f}%)")
    h0, h1 = hc_post(False), hc_post(True)
    d_hw = st.mean([MEAS["w6_npu"]["post"] - MEAS["w6_cpu"]["post"]])
    print(f"HC mode-3 post: CPU router {h0['post']:.1f} -> NPU router {h1['post']:.1f} ms (sim delta {h1['post'] - h0['post']:+.1f}, "
          f"w6 delta {d_hw:+.1f}); HC total {h0['total']:.1f} -> {h1['total']:.1f}")
    out = dict(kernels=k, cpu_rtr_gflops=CPU_RTR_GFLOPS, host=dict(top=T_TOP, plan=T_PLAN, swi=T_SWI, rest=T_REST),
               arms=res, hc_post=dict(cpu=h0, npu=h1, w6_delta=d_hw))
    p = HERE / "results" / "qwen4_rtr_npu_model.json"
    json.dump(out, p.open("w"), indent=1)
    print("saved", p)


if __name__ == "__main__":
    main()
