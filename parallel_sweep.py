"""
parallel_sweep.py — 32-Thread Parallel XDNA2 (AIE2P) Pipeline Simulator Sweep,
Parallel Peano Kernel Compiler, and Design-Space Explorer.

Leverages all 32 CPU threads (ProcessPoolExecutor) on AMD Ryzen AI MAX+ 395 to:
  1. Sweep hundreds of (M_t, N_t, K_t, n_cols, n_rows, dtype, depth, VLIW_II)
     configurations through our cycle-accurate DMA-to-Engine simulator + 5-stage Roofline.
  2. Parallel-compile multiple C++ AIE2P kernel variants with Peano clang++ and
     disassemble/analyze their VLIW 7-slot schedules concurrently.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path("/home/chihmin/src/xdna2-pipe-sim")
sys.path.insert(0, str(ROOT))

from elf_analyzer import FunctionProfile, analyze_elf
from pipeline_sim import OperandStream, WorkloadSimSpec, simulate_workload
from spec_db import XDNA2ArchSpec, calibrated_strix_halo_spec

MAX_WORKERS = min(32, os.cpu_count() or 32)


def _synth_kernel_profile(
    m_t: int,
    n_t: int,
    k_t: int,
    ii_per_4vmac: float,
    c_overhead_per_2x2: float,
    zero_c_cycles: int,
) -> Tuple[FunctionProfile, int]:
    """
    Build a parameterized VLIW FunctionProfile for exploring tile shapes BEFORE writing C++.
    Models a 2x2 (16x16) 4-accumulator microkernel:
      - n_blocks = (m_t // 16) * (n_t // 16)
      - k_steps  = k_t // 8
      - vmacs    = n_blocks * k_steps * 4  (= m_t * n_t * k_t / 512)
      - active   = n_blocks * (k_steps * ii_per_4vmac + c_overhead_per_2x2) + 20
    """
    n_blocks = (m_t // 16) * (n_t // 16)
    k_steps = k_t // 8
    vmacs = n_blocks * k_steps * 4
    active = int(round(n_blocks * (k_steps * ii_per_4vmac + c_overhead_per_2x2) + 20))
    nops = max(0, int(round(active - vmacs * 2.1)))
    kp = FunctionProfile(
        name=f"synth_{m_t}x{n_t}x{k_t}",
        start_pc=0,
        end_pc=0,
        num_bundles=80,
        zloops=[],
        est_active_cycles=active,
        est_vmac_cycles=vmacs,
        est_vec_cycles=vmacs,
        est_load_cycles=int(vmacs * 1.1),
        est_store_cycles=n_blocks * 8,
        est_unpack_cycles=0,
        est_nop_cycles=nops,
        est_cascade_cycles=0,
        est_dual_load_cycles=0,
        est_ld_st_same_cycles=0,
        dual_load_pcs=[],
        est_lock_ops=[],
        category_cycles={"VMAC_BUSY": vmacs},
        slot_utilization={"VEC": 100.0 * vmacs / max(1, active)},
        pc_hotspots=[],
    )
    return kp, zero_c_cycles


def _eval_candidate(cfg: dict) -> Optional[dict]:
    """Worker function executed across 32 processes."""
    m_t = cfg["m_t"]
    n_t = cfg["n_t"]
    k_t = cfg["k_t"]
    k_iters = cfg["k_iters"]
    n_cols = cfg["n_cols"]
    n_rows = cfg["n_rows"]
    dtype = cfg["dtype"]          # "int8" or "w4a8"
    depth = cfg["depth"]
    c_elem_bytes = cfg["c_elem_bytes"]  # 2 for int16, 1 for int8
    skip_zero_c = cfg["skip_zero_c"]
    ii_4 = cfg["ii_per_4vmac"]
    c_oh = cfg["c_overhead_per_2x2"]
    spec = calibrated_strix_halo_spec()

    a_bytes = m_t * k_t
    b_bytes = (k_t * n_t) // 2 if dtype == "w4a8" else (k_t * n_t)
    c_bytes = m_t * n_t * c_elem_bytes

    # Check AIE2P hardware memory limits (64 KB L1 w/ 6 KB stack margin, 512 KB MemTile L2)
    l1_bytes = depth * a_bytes + depth * b_bytes + c_bytes
    if l1_bytes > 58 * 1024:
        return None
    l2_bytes = depth * a_bytes + depth * b_bytes + n_rows * c_bytes
    if l2_bytes > 480 * 1024:
        return None

    zero_cyc = 0 if skip_zero_c else int((c_bytes // 64) * 3 + 16)
    kp, ep_cyc = _synth_kernel_profile(m_t, n_t, k_t, ii_4, c_oh, zero_cyc)

    operands = [
        OperandStream(
            name="A", direction="in", bytes_per_core_iter=a_bytes,
            mode="broadcast", depth_l2=depth, depth_l1=depth,
            every_n_iters=1, banks_l1=(0, 3), shim_task_order=0, n_shim_streams=n_rows,
        ),
        OperandStream(
            name="B", direction="in", bytes_per_core_iter=b_bytes,
            mode="broadcast", depth_l2=depth, depth_l1=depth,
            every_n_iters=1, banks_l1=(1, 2), shim_task_order=n_rows, n_shim_streams=n_cols,
        ),
        OperandStream(
            name="C", direction="out", bytes_per_core_iter=c_bytes,
            mode="split", depth_l2=1, depth_l1=1,
            every_n_iters=k_iters, banks_l1=(1,), shim_task_order=n_rows + n_cols, n_shim_streams=n_cols,
        ),
    ]
    wl = WorkloadSimSpec(
        name=f"{dtype}_{n_cols}x{n_rows}_{m_t}x{n_t}x{k_t}_k{k_iters}_d{depth}",
        n_cols=n_cols,
        n_rows_per_col=n_rows,
        n_iters=k_iters,
        macs_per_core_iter=m_t * n_t * k_t,
        dtype=dtype,
        operands=operands,
        kernel_profile=kp,
        wrapper_cycles_per_iter=16,
        epilogue_cycles=ep_cyc,
        wraparound_out_op=None if skip_zero_c else "C",
    )
    res = simulate_workload(wl, spec=spec, record_timeline_iters=0)
    n_cores = n_cols * n_rows
    total_ops = n_cores * k_iters * m_t * n_t * k_t * 2.0
    array_s = res.core_finish_cycles / (spec.f_core_ghz * 1e9)
    eff_tops = (total_ops / array_s) / 1e12 if array_s > 0 else 0.0
    per_core_tops = eff_tops / n_cores
    peak_tops = n_cores * 512 * 2.0 * spec.f_core_ghz / 1e3
    return {
        **cfg,
        "l1_kb": round(l1_bytes / 1024, 1),
        "l2_kb": round(l2_bytes / 1024, 1),
        "n_cores": n_cores,
        "core_finish_cycles": round(res.core_finish_cycles, 1),
        "core_active_cycles": round(res.core_active_cycles, 1),
        "core_lock_stall": round(res.core_lock_stall_cycles, 1),
        "vmac_util_pct": round(100.0 * res.core_vmac_cycles / max(1.0, res.core_finish_cycles), 1),
        "kernel_vmac_pct": round(100.0 * kp.est_vmac_cycles / max(1, kp.est_active_cycles), 1),
        "eff_tops": round(eff_tops, 2),
        "per_core_tops": round(per_core_tops, 3),
        "peak_util_pct": round(100.0 * eff_tops / peak_tops, 1),
        "ai_ops_per_byte": round(res.arithmetic_intensity_ops_per_byte, 1),
        "primary_bottleneck": res.primary_bottleneck,
    }


def run_32thread_sweep(n_workers: int = MAX_WORKERS) -> List[dict]:
    candidates = []
    # Sweep tile shapes, K_t, K_total, mesh geometries, dtypes, and kernel schedule qualities
    # Total K = 512..2048 so we see both short (K=512, matching W1) and deep (K=2048) regimes!
    for dtype in ("int8", "w4a8"):
        for (n_cols, n_rows) in [(4, 3), (6, 3), (7, 3), (7, 4), (8, 4)]:
            for (m_t, n_t, k_t) in [
                (64, 64, 64),
                (64, 64, 128),
                (64, 96, 64),
                (96, 96, 64),
                (96, 128, 64),
                (128, 64, 64),
                (128, 96, 64),
                (128, 128, 32),
                (128, 128, 64),
            ]:
                for k_total in (512, 1024, 2048):
                    if k_total % k_t != 0:
                        continue
                    for (sched_tag, ii_4, c_oh, skip_z) in [
                        ("v0_baseline_C_reload", 4.5, 22.0, False),
                        ("v1_ptr_pipelined", 4.2, 14.0, False),
                        ("v2_II4_zloop_nozero", 4.0, 12.0, True),
                        ("v3_II4_tight_c10", 4.0, 10.0, True),
                    ]:
                        candidates.append({
                            "dtype": dtype,
                            "n_cols": n_cols,
                            "n_rows": n_rows,
                            "m_t": m_t,
                            "n_t": n_t,
                            "k_t": k_t,
                            "k_iters": k_total // k_t,
                            "k_total": k_total,
                            "depth": 2,
                            "c_elem_bytes": 2,
                            "sched_tag": sched_tag,
                            "ii_per_4vmac": ii_4,
                            "c_overhead_per_2x2": c_oh,
                            "skip_zero_c": skip_z,
                        })

    # Benchmark 1-thread vs 32-thread parallel execution speed
    t0 = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
        raw = list(ex.map(_eval_candidate, candidates, chunksize=max(1, len(candidates) // (n_workers * 4))))
    dt_par = time.perf_counter() - t0
    valid = [r for r in raw if r is not None]

    # Quick single-thread baseline on 1/8th slice to report exact speedup
    t1 = time.perf_counter()
    slice_n = min(150, len(candidates))
    _ = [_eval_candidate(c) for c in candidates[:slice_n]]
    dt_1t_est = (time.perf_counter() - t1) * (len(candidates) / max(1, slice_n))

    print(
        f"=== 32-Thread Parallel Simulator Sweep ===\n"
        f"  Evaluated {len(candidates)} designs ({len(valid)} fit L1<=58KB & L2<=480KB) "
        f"in {dt_par*1e3:.1f} ms across {n_workers} threads (vs ~{dt_1t_est*1e3:.0f} ms 1-thread => {dt_1t_est/max(dt_par,1e-6):.1f}x speedup!)"
    )
    return valid


def _compile_and_analyze_one(item: Tuple[str, str, str]) -> dict:
    """Parallel worker: compile one C++ AIE2P kernel with Peano and analyze its VLIW schedule."""
    name, src_path, obj_path = item
    peano = Path(os.environ.get(
        "PEANO_INSTALL_DIR",
        "/home/chihmin/src/Triton-XDNA/sandbox/lib/python3.13/site-packages/llvm-aie",
    ))
    inc = peano.parent / "mlir_aie" / "include"
    t0 = time.perf_counter()
    cmd = [
        str(peano / "bin" / "clang++"),
        "-O2", "-std=c++20", "--target=aie2p-none-unknown-elf",
        "-DNDEBUG", "-Wno-deprecated-declarations",
        f"-I{inc}", "-fstack-size-section", "-D__AIE_API_AIE_ADF_HPP__",
        "-c", src_path, "-o", obj_path,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if r.returncode != 0:
        return {"name": name, "ok": False, "error": r.stderr[-1500:], "compile_s": round(dt, 2)}
    profs = analyze_elf(Path(obj_path), spec=calibrated_strix_halo_spec(), peano_dir=peano)
    return {
        "name": name,
        "ok": True,
        "compile_s": round(dt, 2),
        "obj_path": obj_path,
        "funcs": {
            fn: {
                "bundles": p.num_bundles,
                "est_active": p.est_active_cycles,
                "est_vmac": p.est_vmac_cycles,
                "est_nop": p.est_nop_cycles,
                "est_dual_load": p.est_dual_load_cycles,
                "vmac_pct": round(100.0 * p.est_vmac_cycles / max(1, p.est_active_cycles), 1),
                "slots": {k: round(v, 1) for k, v in p.slot_utilization.items()},
            }
            for fn, p in profs.items()
        },
    }


def parallel_compile_kernels(items: List[Tuple[str, str, str]], n_workers: int = MAX_WORKERS) -> List[dict]:
    t0 = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(n_workers, max(1, len(items)))) as ex:
        results = list(ex.map(_compile_and_analyze_one, items))
    print(f"  [parallel Peano] compiled & analyzed {len(items)} kernels in {time.perf_counter()-t0:.2f}s across {min(n_workers, len(items))} threads")
    return results


if __name__ == "__main__":
    valid = run_32thread_sweep()

    print("\n--- Top INT8 Candidates on 4x3 (12 cores, K=512..2048, apples-to-apples with W1!) ---")
    c_4x3 = [r for r in valid if r["dtype"] == "int8" and r["n_cols"] == 4 and r["n_rows"] == 3 and r["sched_tag"] == "v2_II4_zloop_nozero"]
    c_4x3.sort(key=lambda x: -x["eff_tops"])
    print(f"{'Shape (MxNxK)':<14} {'Ktot':>5} {'L1KB':>5} | {'Cyc':>8} {'LCK':>6} | {'KrnVMAC%':>8} {'E2E_VMAC%':>9} | {'TOPS':>6} {'Peak%':>6} | {'Primary Bottleneck'}")
    for r in c_4x3[:10]:
        sh = f"{r['m_t']}x{r['n_t']}x{r['k_t']}"
        print(f"{sh:<14} {r['k_total']:>5} {r['l1_kb']:>5.1f} | {r['core_finish_cycles']:>8.0f} {r['core_lock_stall']:>6.0f} | {r['kernel_vmac_pct']:>7.1f}% {r['vmac_util_pct']:>8.1f}% | {r['eff_tops']:>6.2f} {r['peak_util_pct']:>5.1f}% | {r['primary_bottleneck']}")

    print("\n--- Top Scaled Array Candidates (7x3=21 cores traced, 7x4=28 cores, 8x4=32 cores, K=2048) ---")
    c_big = [r for r in valid if r["n_cols"] >= 6 and r["k_total"] == 2048 and r["sched_tag"] == "v2_II4_zloop_nozero"]
    c_big.sort(key=lambda x: -x["eff_tops"])
    print(f"{'Dtype':<5} {'Mesh':<5} {'Shape':<12} {'L1KB':>5} | {'Cyc':>8} {'LCK':>6} | {'E2E_VMAC%':>9} | {'TOPS':>6} {'Peak%':>6} | {'Primary Bottleneck'}")
    for r in c_big[:12]:
        sh = f"{r['m_t']}x{r['n_t']}x{r['k_t']}"
        ms = f"{r['n_cols']}x{r['n_rows']}"
        print(f"{r['dtype']:<5} {ms:<5} {sh:<12} {r['l1_kb']:>5.1f} | {r['core_finish_cycles']:>8.0f} {r['core_lock_stall']:>6.0f} | {r['vmac_util_pct']:>8.1f}% | {r['eff_tops']:>6.2f} {r['peak_util_pct']:>5.1f}% | {r['primary_bottleneck']}")

    out = ROOT / "results" / "parallel_sweep_32t.json"
    out.write_text(json.dumps({"count": len(valid), "top_4x3": c_4x3[:15], "top_scaled": c_big[:20]}, indent=2))
    print(f"\nSaved sweep results -> {out}")
