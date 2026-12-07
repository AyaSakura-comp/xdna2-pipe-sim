"""
opt_iter_runner.py — Iterative XDNA2 Kernel Rewrite + 32-Thread Parallel Build/Sim +
Real Silicon HW Trace Verification & Co-Calibration Harness.

Executes Round 1 (4x3=12 cores, apples-to-apples vs W1 baseline = 5.17 TOPS, 36.7% VMAC):
  R1_V2_128x128x32_K512   : Tile-direct linear C/B + mul-on-k0 zero-skip (same shape as W1!)
  R2_V7B_INT8_128x96x64   : Pure INT8 100%-ZLOOP (II=8) at K=512 and K=2048
  R3_V9_W4A8_128x128x64   : W4A8 hoisted-unpack 100%-ZLOOP (II=8) at K=512 and K=2048
  R4_V10_W4A8_96x96x128   : Deep K_t=128 W4A8 100%-ZLOOP (II=8, 64 VMAC/block) at K=2048
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = Path("/home/chihmin/src/xdna2-pipe-sim")
sys.path.insert(0, str(ROOT))

from elf_analyzer import analyze_elf
from hw_trace_runner import XclbinRunner, _pack_signed_int4, parse_event_pc_trace, parse_event_time_trace
from mlir_parser import parse_mlir_dataflow
from parallel_sweep import parallel_compile_kernels
from pipeline_sim import OperandStream, WorkloadSimSpec, simulate_workload
from spec_db import XDNA2ArchSpec, calibrated_strix_halo_spec

CAND_DIR = ROOT / "kernels" / "opt_candidates"
OBJ_DIR = ROOT / "build" / "opt_objs"
BUILD_DIR = ROOT / "build" / "opt_rounds"
RESULTS_DIR = ROOT / "results" / "opt_rounds"
DESIGN_BUILDER = ROOT / "opt_design_builder.py"


def peano_root() -> str:
    return os.environ.get(
        "PEANO_INSTALL_DIR",
        "/home/chihmin/src/Triton-XDNA/sandbox/lib/python3.13/site-packages/llvm-aie",
    )


def _build_one_design(task: Tuple[dict, str]) -> Tuple[str, bool, str]:
    params, out_dir = task
    out = Path(out_dir)
    obj = Path(params["obj"])
    if (
        (out / "final.xclbin").exists()
        and (out / "insts.bin").exists()
        and (out / "input_with_addresses.mlir").exists()
        and (out / "main_core_0_2.elf").exists()
        and os.path.getmtime(out / "final.xclbin") >= os.path.getmtime(obj)
    ):
        return params["tag"], True, "cached"
    shutil.rmtree(out, ignore_errors=True)
    t0 = time.perf_counter()
    env = dict(os.environ, PEANO_INSTALL_DIR=peano_root())
    r = subprocess.run(
        [sys.executable, str(DESIGN_BUILDER), json.dumps(params), str(out)],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(OBJ_DIR),
    )
    if r.returncode != 0:
        return params["tag"], False, (r.stdout + r.stderr)[-3000:]
    return params["tag"], True, f"built in {time.perf_counter()-t0:.1f}s"


def prepare_packed_gemm_data(cfg: dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate random small-int inputs & bit-exact CPU reference for packed tile-direct layouts."""
    rng = np.random.default_rng(123)
    m_t, n_t, k_t = cfg["m_t"], cfg["n_t"], cfg["k_t"]
    n_cols, n_rows, k_iters = cfg["n_cols"], cfg["n_rows"], cfg["k_iters"]
    gp_n = m_t // 16
    hp_n = n_t // 16
    ks_n = k_t // 8
    # Keep values in [-1, 1] when K_total >= 1024 (max |C| <= 2048 << 32767) or [-2, 2] for K=512
    hi = 2 if (k_t * k_iters >= 1024) else 3
    lo = -1 if (k_t * k_iters >= 1024) else -2

    # A: [n_rows, k_iters, gp_n, ks_n, 2(ga), 8(mr), 8(mk)]
    A = rng.integers(lo, hi, size=(n_rows, k_iters, gp_n, ks_n, 2, 8, 8), dtype=np.int8)
    # B: [n_cols, k_iters, hp_n, ks_n, 2(hb), 8(mk), 8(nc)]
    B = rng.integers(lo, hi, size=(n_cols, k_iters, hp_n, ks_n, 2, 8, 8), dtype=np.int8)

    if cfg.get("c_hp_outer", False):
        # C: [n_cols, n_rows, hp_n, gp_n, 2(ga), 2(hb), 8(mr), 8(nc)]
        C_ref = np.einsum(
            "rigsamk,cihsbkn->crhgabmn",
            A.astype(np.int32),
            B.astype(np.int32),
            optimize=True,
        ).astype(np.int16)
    else:
        # C: [n_cols, n_rows, gp_n, hp_n, 2(ga), 2(hb), 8(mr), 8(nc)]
        C_ref = np.einsum(
            "rigsamk,cihsbkn->crghabmn",
            A.astype(np.int32),
            B.astype(np.int32),
            optimize=True,
        ).astype(np.int16)

    a_bytes = A.reshape(-1).view(np.uint8)
    if cfg.get("b_int4", False):
        b_bytes = _pack_signed_int4(B)
    else:
        b_bytes = B.reshape(-1).view(np.uint8)
    return a_bytes, b_bytes, C_ref


def run_blind_sim(cfg: dict, et_dir: Path, spec: XDNA2ArchSpec) -> dict:
    """Run our calibrated simulator on the newly compiled MLIR + ELF BEFORE looking at silicon trace!"""
    mlir_path = et_dir / "input_with_addresses.mlir"
    elf_path = et_dir / "main_core_0_2.elf"
    g = parse_mlir_dataflow(mlir_path)
    profs = analyze_elf(elf_path, spec=spec)
    kp_first = profs[cfg["first_sym"]]
    kp_acc = profs[cfg["acc_sym"]]
    main_p = profs.get("main")

    t02_bufs = g.tile_buffers((0, 2))
    def _banks_for(prefix: str) -> Tuple[int, ...]:
        matched = sorted([b for b in t02_bufs if b.sym_name.startswith(prefix)], key=lambda x: x.sym_name)
        return tuple(b.mem_bank for b in matched) if matched else (0,)

    banks_a = _banks_for("a1_0_0")
    banks_b = _banks_for("b1_0_0")
    banks_c = _banks_for("c1_0_0")
    # Read EXACT MLIR mem_bank of `b_scratch_0_0` or `core_data_0_2` (.bss) instead of guessing!
    banks_scratch = _banks_for("b_scratch_0_0") if any(b.sym_name.startswith("b_scratch") for b in t02_bufs) else _banks_for("core_data_0_2")
    b_unp_in_scratch = bool(cfg.get("b_int4", False))

    m_t, n_t, k_t = cfg["m_t"], cfg["n_t"], cfg["k_t"]
    n_cols, n_rows, k_iters = cfg["n_cols"], cfg["n_rows"], cfg["k_iters"]
    a_bytes = m_t * k_t
    b_bytes = (k_t * n_t) // 2 if cfg.get("b_int4", False) else (k_t * n_t)
    c_bytes = m_t * n_t * 2
    depth = int(cfg.get("fifo_depth", 2))

    # Build weighted average kernel profile across 1 x first_k + (k_iters - 1) x acc_k!
    # Wait: even more exact, adjust epilogue_cycles by (kp_first - kp_acc)!
    first_delta = kp_first.est_active_cycles - kp_acc.est_active_cycles
    wrapper_per_iter = round((main_p.est_active_cycles - 10) / max(1, k_iters)) if main_p else 16

    # Check dual-load operand pair:
    # - v2_packed_c pairs vlda.ups(C) + vldb(B)
    # - v7b_int8 pairs vlda(A) + vldb(B)
    # - v9/v10_w4a8 pairs vlda(A) + vldb(b_unp in Bank 0!)
    if cfg.get("dual_pair_override"):
        dual_pair = tuple(cfg["dual_pair_override"])
    elif b_unp_in_scratch:
        dual_pair = ("A", "B_UNP")
    elif cfg["m_t"] == 128 and cfg["k_t"] == 32:
        dual_pair = ("C", "B")
    else:
        dual_pair = ("A", "B")

    interleave = bool(cfg.get("interleave_ab_launch", False))
    operands = [
        OperandStream(
            name="A", direction="in", bytes_per_core_iter=a_bytes,
            mode="broadcast", depth_l2=depth, depth_l1=depth,
            every_n_iters=1, banks_l1=banks_a, shim_task_order=0, n_shim_streams=n_rows,
        ),
        OperandStream(
            name="B", direction="in", bytes_per_core_iter=b_bytes,
            mode="broadcast", depth_l2=depth, depth_l1=depth,
            every_n_iters=1, banks_l1=banks_b,
            shim_task_order=(1 if interleave else n_rows), n_shim_streams=n_cols,
        ),
        OperandStream(
            name="C", direction="out", bytes_per_core_iter=c_bytes,
            mode="split", depth_l2=1, depth_l1=1,
            every_n_iters=k_iters, banks_l1=banks_c,
            shim_task_order=n_rows + n_cols, n_shim_streams=n_cols,
        ),
    ]
    if b_unp_in_scratch:
        operands.append(OperandStream(
            name="B_UNP", direction="in", bytes_per_core_iter=0,
            mode="direct", depth_l2=1, depth_l1=1, stationary=True,
            every_n_iters=k_iters, banks_l1=banks_scratch, shim_task_order=0, n_shim_streams=0,
        ))

    wl = WorkloadSimSpec(
        name=cfg["tag"],
        n_cols=n_cols,
        n_rows_per_col=n_rows,
        n_iters=k_iters,
        macs_per_core_iter=m_t * n_t * k_t,
        dtype="w4a8" if cfg.get("b_int4", False) else "int8",
        operands=operands,
        kernel_profile=kp_acc,
        wrapper_cycles_per_iter=wrapper_per_iter,
        epilogue_cycles=first_delta,   # Exact adjustment for iter 0 running `first` instead of `acc`!
        # No `zero_c` epilogue -> core execution window ends at C release (before next-launch wraparound drain)
        wraparound_out_op=None,
        dual_load_operands=dual_pair,
        kernel_start_pc=kp_acc.start_pc,
    )
    res = simulate_workload(wl, spec=spec, record_timeline_iters=16)
    n_cores = n_cols * n_rows
    total_ops = n_cores * k_iters * m_t * n_t * k_t * 2.0
    sim_tops = (total_ops / (res.core_finish_cycles / (spec.f_core_ghz * 1e9))) / 1e12
    return {
        "sim_core_finish_cycles": round(res.core_finish_cycles, 1),
        "sim_active_cycles": round(res.core_active_cycles, 1),
        "sim_vmac_cycles": round(res.core_vmac_cycles, 1),
        "sim_lock_stall": round(res.core_lock_stall_cycles, 1),
        "sim_mem_stall": round(res.core_mem_stall_cycles, 1),
        "sim_tops": round(sim_tops, 3),
        "primary_bottleneck": res.primary_bottleneck,
        "secondary_bottleneck": res.secondary_bottleneck,
        "banks": {"A": banks_a, "B": banks_b, "C": banks_c, "B_UNP": banks_scratch if b_unp_in_scratch else ()},
        "elf_first_cyc": kp_first.est_active_cycles,
        "elf_acc_cyc": kp_acc.est_active_cycles,
        "elf_acc_vmac_pct": round(100.0 * kp_acc.est_vmac_cycles / max(1, kp_acc.est_active_cycles), 1),
        "elf_acc_dual_loads": kp_acc.est_dual_load_cycles,
        "elf_first_dual_loads": kp_first.est_dual_load_cycles,
        "elf_acc_zloops": [(z.body_bundles, z.vmac_per_iter, z.trip_count) for z in kp_acc.zloops],
    }


def run_on_silicon(cfg: dict, plain_dir: Path, et_dir: Path, pc_dir: Optional[Path] = None) -> dict:
    import pyxrt

    a_bytes, b_bytes, C_ref = prepare_packed_gemm_data(cfg)
    out_nbytes = C_ref.size * 2
    to_dev = pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE
    from_dev = pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE

    # 1. Plain run: verify 100.00% bit-exact + median wall time (25 reps)
    r_plain = XclbinRunner(plain_dir)
    try:
        bo_a, va = r_plain.alloc_bo(a_bytes.size, 0)
        bo_b, vb = r_plain.alloc_bo(b_bytes.size, 1)
        bo_c, vc = r_plain.alloc_bo(out_nbytes, 2)
        va[:] = a_bytes
        vb[:] = b_bytes
        vc[:] = 0
        for b in (bo_a, bo_b, bo_c):
            b.sync(to_dev)
        r_plain.run(bo_a, bo_b, bo_c)
        bo_c.sync(from_dev)
        got = np.frombuffer(vc.tobytes(), dtype=np.int16).reshape(C_ref.shape)
        max_abs = int(np.max(np.abs(got.astype(np.int32) - C_ref.astype(np.int32))))
        exact_pct = float(np.mean(got == C_ref)) * 100.0
        if max_abs != 0:
            raise RuntimeError(f"BIT-EXACT VERIFY FAILED for {cfg['tag']}: max_abs={max_abs}, exact={exact_pct:.2f}%")
        for _ in range(3):
            r_plain.run(bo_a, bo_b, bo_c)
        ts = []
        for _ in range(25):
            t0 = time.perf_counter()
            r_plain.run(bo_a, bo_b, bo_c)
            ts.append((time.perf_counter() - t0) * 1e6)
        ts.sort()
        wall_us = ts[len(ts) // 2]
    finally:
        r_plain.close()

    # 2. EventTime trace run (synchronized 4 units — WITH 2 warmups to eliminate cold SMMU TLB fault!)
    et_parsed = None
    if et_dir is not None and (et_dir / "final.xclbin").exists():
        et_size = int(cfg.get("trace_size", 2 << 20))
        r_et = XclbinRunner(et_dir)
        try:
            bo_a, va = r_et.alloc_bo(a_bytes.size, 0)
            bo_b, vb = r_et.alloc_bo(b_bytes.size, 1)
            bo_c, vc = r_et.alloc_bo(out_nbytes, 2)
            bo_tr, vtr = r_et.alloc_bo(et_size, 3)
            va[:] = a_bytes
            vb[:] = b_bytes
            vc[:] = 0
            vtr[:] = 0
            for b in (bo_a, bo_b, bo_c, bo_tr):
                b.sync(to_dev)
            # 2 warmups to populate SMMU TLB + ramp NPU DPM clock, then clear trace buffer & capture!
            for _ in range(2):
                r_et.run(bo_a, bo_b, bo_c, bo_tr)
            vtr[:] = 0
            bo_tr.sync(to_dev)
            r_et.run(bo_a, bo_b, bo_c, bo_tr)
            bo_tr.sync(from_dev)
            tr_u32 = np.frombuffer(vtr.tobytes(), dtype=np.uint32)
        finally:
            r_et.close()

        et_parsed = parse_event_time_trace(tr_u32, (et_dir / "input_with_addresses.mlir").read_text())
        (RESULTS_DIR / f"{cfg['tag']}_event_time.json").write_text(json.dumps(et_parsed, indent=2))

    pc_parsed = None
    if pc_dir is not None and (pc_dir / "final.xclbin").exists():
        pc_size = 4 << 20
        r_pc = XclbinRunner(pc_dir)
        try:
            bo_a, va = r_pc.alloc_bo(a_bytes.size, 0)
            bo_b, vb = r_pc.alloc_bo(b_bytes.size, 1)
            bo_c, vc = r_pc.alloc_bo(out_nbytes, 2)
            bo_tr, vtr = r_pc.alloc_bo(pc_size, 3)
            va[:] = a_bytes
            vb[:] = b_bytes
            vc[:] = 0
            vtr[:] = 0
            for b in (bo_a, bo_b, bo_c, bo_tr):
                b.sync(to_dev)
            for _ in range(2):
                r_pc.run(bo_a, bo_b, bo_c, bo_tr)
            vtr[:] = 0
            bo_tr.sync(to_dev)
            r_pc.run(bo_a, bo_b, bo_c, bo_tr)
            bo_tr.sync(from_dev)
            tr_pc = np.frombuffer(vtr.tobytes(), dtype=np.uint32)
        finally:
            r_pc.close()
        pc_parsed = parse_event_pc_trace(tr_pc, (pc_dir / "input_with_addresses.mlir").read_text(), pc_dir / "main_core_0_2.elf")
        (RESULTS_DIR / f"{cfg['tag']}_event_pc.json").write_text(json.dumps(pc_parsed, indent=2))

    return {
        "verify": f"max_abs={max_abs}, bit_exact={exact_pct:.2f}%",
        "untraced_median_us": round(wall_us, 2),
        "hw_metrics": et_parsed["metrics"] if et_parsed else None,
        "hw_pc_top": {
            "top_mem_stall": pc_parsed["top_memory_stall_pcs"][:4] if pc_parsed else [],
            "top_lock_stall": pc_parsed["top_lock_stall_pcs"][:4] if pc_parsed else [],
            "top_vec": pc_parsed["top_instr_vector_pcs"][:3] if pc_parsed else [],
        },
    }


def run_experiments(experiments: List[dict], round_name: str, spec: Optional[XDNA2ArchSpec] = None) -> dict:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    OBJ_DIR.mkdir(parents=True, exist_ok=True)
    if spec is None:
        spec = calibrated_strix_halo_spec()

    # 1. Parallel-compile all needed C++ kernels across CPU threads
    src_set = sorted({e["src"] for e in experiments})
    comp_items = [(Path(s).stem, str(CAND_DIR / s), str(OBJ_DIR / (Path(s).stem + ".o"))) for s in src_set]
    comp_res = parallel_compile_kernels(comp_items, n_workers=32)
    for cr in comp_res:
        if not cr["ok"]:
            raise RuntimeError(f"Compile failed for {cr['name']}:\n{cr['error']}")

    # 2. Parallel-build all IRON designs (plain + optional event_time + optional event_pc) across CPU threads!
    build_tasks = []
    dirs_by_tag: Dict[str, Dict[str, Path]] = {}
    for cfg in experiments:
        obj = str(OBJ_DIR / (Path(cfg["src"]).stem + ".o"))
        dirs_by_tag[cfg["tag"]] = {}
        modes = [("none", 0)]
        if cfg.get("capture_et", True):
            modes.append(("event_time", cfg.get("trace_size", 2 << 20)))
        if cfg.get("capture_pc", False):
            modes.append(("event_pc", 4 << 20))
        for mode, tr_sz in modes:
            p = dict(cfg, obj=obj, trace_mode=mode, trace_size=tr_sz, tag=f"{cfg['tag']}_{mode}")
            out_d = BUILD_DIR / f"{cfg['tag']}_{mode}"
            dirs_by_tag[cfg["tag"]][mode] = out_d
            build_tasks.append((p, str(out_d)))

    t0 = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(12, len(build_tasks))) as ex:
        b_res = list(ex.map(_build_one_design, build_tasks))
    print(f"=== {round_name}: Built {len(b_res)} IRON designs in parallel in {time.perf_counter()-t0:.1f}s ===", flush=True)
    for tag, ok, msg in b_res:
        if not ok:
            raise RuntimeError(f"IRON build failed for {tag}:\n{msg}")
        print(f"  [iron] {tag:<46s} {msg}", flush=True)

    # 3. For each experiment: BLIND Sim prediction -> Real Silicon NPU execution -> Side-by-side diff!
    print("\n" + "=" * 144)
    print(f"{'Experiment':<30} | {'Shape':<11} {'Mesh':<4} | {'HW cyc':>7} {'SimCyc':>7} {'Err%':>6} | {'HW ACT':>7} {'SimACT':>7} {'Err%':>6} | {'HW LCK':>6} {'SimLCK':>6} | {'HW MEM':>6} {'SimMEM':>6} | {'WallUs':>6} {'HW TOPS':>7} {'VMAC%':>6}")
    print("-" * 144)

    out_rows = {}
    for cfg in experiments:
        tag = cfg["tag"]
        d_plain = dirs_by_tag[tag]["none"]
        d_et = dirs_by_tag[tag].get("event_time")
        d_pc = dirs_by_tag[tag].get("event_pc")

        sim = run_blind_sim(cfg, d_et if d_et is not None else d_plain, spec)
        hw = run_on_silicon(cfg, d_plain, d_et, d_pc)
        m = hw["hw_metrics"]
        wall_us = hw["untraced_median_us"]

        n_cores = cfg["n_cols"] * cfg["n_rows"]
        total_ops = n_cores * cfg["k_iters"] * cfg["m_t"] * cfg["n_t"] * cfg["k_t"] * 2.0
        sh = f"{cfg['m_t']}x{cfg['n_t']}x{cfg['k_t']}"
        ms = f"{cfg['n_cols']}x{cfg['n_rows']}"

        if m is not None:
            hw_cyc = float(m["e2e_cycles"])
            hw_act = float(m["core_active_cycles"])
            hw_lck = float(m["core_lock_stall_in_window"])
            hw_mem = float(m["core_memory_stall_cycles"])
            hw_vec = float(m["core_instr_vector_cycles"])
            hw_tops = (total_ops / (hw_cyc / (spec.f_core_ghz * 1e9))) / 1e12
            e2e_vmac_pct = 100.0 * hw_vec / max(1.0, hw_cyc)
            err_cyc = 100.0 * (sim["sim_core_finish_cycles"] - hw_cyc) / max(1.0, hw_cyc)
            err_act = 100.0 * (sim["sim_active_cycles"] - hw_act) / max(1.0, hw_act)
            print(
                f"{tag:<30} | {sh:<11} {ms:<4} | {hw_cyc:7.0f} {sim['sim_core_finish_cycles']:7.0f} {err_cyc:+5.1f}% | "
                f"{hw_act:7.0f} {sim['sim_active_cycles']:7.0f} {err_act:+5.2f}% | "
                f"{hw_lck:6.0f} {sim['sim_lock_stall']:6.0f} | "
                f"{hw_mem:6.0f} {sim['sim_mem_stall']:6.0f} | "
                f"{wall_us:6.1f} {hw_tops:7.2f} {e2e_vmac_pct:5.1f}%",
                flush=True,
            )
            derived = {
                "hw_tops": round(hw_tops, 3),
                "hw_tops_e2e_wall": round((total_ops / (wall_us * 1e-6)) / 1e12, 3),
                "sim_tops": sim["sim_tops"],
                "hw_e2e_vmac_pct": round(e2e_vmac_pct, 1),
                "hw_kernel_vmac_pct": round(100.0 * hw_vec / max(1.0, hw_act), 1),
                "err_e2e_pct": round(err_cyc, 2),
                "err_active_pct": round(err_act, 2),
            }
        else:
            # Untraced full-array run (28/32 cores): derive array TOPS from wall_us - xrt_oh & E2E TOPS from wall_us
            hw_tops_e2e = (total_ops / (wall_us * 1e-6)) / 1e12
            arr_us_est = max(1.0, wall_us - spec.host_launch_us_xclbin)
            hw_tops_arr = (total_ops / (arr_us_est * 1e-6)) / 1e12
            print(
                f"{tag:<30} | {sh:<11} {ms:<4} | {'(plain)':>7} {sim['sim_core_finish_cycles']:7.0f} {'--':>6} | "
                f"{'--':>7} {sim['sim_active_cycles']:7.0f} {'--':>6} | "
                f"{'--':>6} {sim['sim_lock_stall']:6.0f} | "
                f"{'--':>6} {sim['sim_mem_stall']:6.0f} | "
                f"{wall_us:6.1f} {hw_tops_arr:7.2f} {'(est)':>6}",
                flush=True,
            )
            derived = {
                "hw_tops_array_est": round(hw_tops_arr, 3),
                "hw_tops_e2e_wall": round(hw_tops_e2e, 3),
                "sim_tops": sim["sim_tops"],
                "sim_e2e_wall_us": round(sim["sim_core_finish_cycles"] / (spec.f_core_ghz * 1e3) + spec.host_launch_us_xclbin, 1),
            }

        out_rows[tag] = {
            "config": cfg,
            "blind_sim": sim,
            "silicon_hw": hw,
            "derived": derived,
        }
    print("=" * 144)

    out_path = RESULTS_DIR / f"{round_name}.json"
    out_path.write_text(json.dumps(out_rows, indent=2))
    print(f"Saved {round_name} results -> {out_path}")
    return out_rows


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "round2"
    if mode == "round2":
        # Round 2: Warm traces (no cold SMMU fault!) + Co-Calibrated Sim v2 + Bank-Fixed Unpeeled ZLOOP Super-Kernels!
        round2_exps = [
            {
                "tag": "R1w_V2_128x128x32_K512",
                "src": "v2_packed_c_128x128x32.cc",
                "first_sym": "gemm_v2_first",
                "acc_sym": "gemm_v2_acc",
                "m_t": 128, "n_t": 128, "k_t": 32, "k_iters": 16,
                "n_cols": 4, "n_rows": 3, "b_int4": False, "c_hp_outer": False,
                "interleave_ab_launch": True, "capture_pc": False, "trace_size": 2 << 20,
            },
            {
                "tag": "R2w_V7B_INT8_128x96x64_K2048",
                "src": "v7b_int8_128x96x64.cc",
                "first_sym": "gemm_v7b_first",
                "acc_sym": "gemm_v7b_acc",
                "m_t": 128, "n_t": 96, "k_t": 64, "k_iters": 32,
                "n_cols": 4, "n_rows": 3, "b_int4": False, "c_hp_outer": False,
                "interleave_ab_launch": True, "capture_pc": False, "trace_size": 2 << 20,
            },
            {
                "tag": "R4w_V10_W4A8_96x96x128_PRE",
                "src": "v10_z2x_w4a8_96x96x128.cc",
                "first_sym": "gemm_v10_w4_first",
                "acc_sym": "gemm_v10_w4_acc",
                "m_t": 96, "n_t": 96, "k_t": 128, "k_iters": 16,
                "n_cols": 4, "n_rows": 3, "b_int4": True, "c_hp_outer": True,
                "interleave_ab_launch": True, "capture_pc": False, "trace_size": 2 << 20,
            },
            {
                "tag": "R5_V11_W4A8_96x96x128_BFIX",
                "src": "v11_w4a8_96x96x128_z8.cc",
                "first_sym": "gemm_v11_w4_first",
                "acc_sym": "gemm_v11_w4_acc",
                "m_t": 96, "n_t": 96, "k_t": 128, "k_iters": 16,
                "n_cols": 4, "n_rows": 3, "b_int4": True, "c_hp_outer": True,
                "b_scratch_bytes": 2048, "b_scratch_bank": 3,
                "interleave_ab_launch": True, "capture_pc": True, "trace_size": 2 << 20,
            },
            {
                "tag": "R6_V12_INT8_64x96x128_K2048",
                "src": "v12_int8_64x96x128_z8.cc",
                "first_sym": "gemm_v12_first",
                "acc_sym": "gemm_v12_acc",
                "m_t": 64, "n_t": 96, "k_t": 128, "k_iters": 16,
                "n_cols": 4, "n_rows": 3, "b_int4": False, "c_hp_outer": False,
                "interleave_ab_launch": True, "capture_pc": True, "trace_size": 2 << 20,
            },
            {
                "tag": "R7_V13_W4A8_128x128x64_BFIX",
                "src": "v13_w4a8_128x128x64_z4.cc",
                "first_sym": "gemm_v13_w4_first",
                "acc_sym": "gemm_v13_w4_acc",
                "m_t": 128, "n_t": 128, "k_t": 64, "k_iters": 32,
                "n_cols": 4, "n_rows": 3, "b_int4": True, "c_hp_outer": True,
                "b_scratch_bytes": 1024, "b_scratch_bank": 2,
                "interleave_ab_launch": True, "capture_pc": True, "trace_size": 2 << 20,
            },
        ]
        run_experiments(round2_exps, "round2_4x3_warm")
    elif mode == "scale":
        # Round 3: Scale our bank-fixed 100%-ZLOOP winners up to 7x3 (21c traced), 7x4 (28c), and 8x4 (32c FULL NPU!)
        scale_exps = [
            {
                "tag": "S1_V11_W4A8_7x3_21c_K2048",
                "src": "v11_w4a8_96x96x128_z8.cc",
                "first_sym": "gemm_v11_w4_first",
                "acc_sym": "gemm_v11_w4_acc",
                "m_t": 96, "n_t": 96, "k_t": 128, "k_iters": 16,
                "n_cols": 7, "n_rows": 3, "b_int4": True, "c_hp_outer": True,
                "b_scratch_bytes": 2048, "b_scratch_bank": 3,
                "interleave_ab_launch": True, "capture_et": True, "capture_pc": False, "trace_size": 2 << 20,
            },
            {
                "tag": "S2_V13_W4A8_7x3_21c_K2048",
                "src": "v13_w4a8_128x128x64_z4.cc",
                "first_sym": "gemm_v13_w4_first",
                "acc_sym": "gemm_v13_w4_acc",
                "m_t": 128, "n_t": 128, "k_t": 64, "k_iters": 32,
                "n_cols": 7, "n_rows": 3, "b_int4": True, "c_hp_outer": True,
                "b_scratch_bytes": 1024, "b_scratch_bank": 2,
                "interleave_ab_launch": True, "capture_et": True, "capture_pc": False, "trace_size": 2 << 20,
            },
            {
                "tag": "S3_V11_W4A8_8x4_32c_K2048",
                "src": "v11_w4a8_96x96x128_z8.cc",
                "first_sym": "gemm_v11_w4_first",
                "acc_sym": "gemm_v11_w4_acc",
                "m_t": 96, "n_t": 96, "k_t": 128, "k_iters": 16,
                "n_cols": 8, "n_rows": 4, "b_int4": True, "c_hp_outer": True,
                "b_scratch_bytes": 2048, "b_scratch_bank": 3,
                "interleave_ab_launch": True, "capture_et": False, "capture_pc": False, "trace_size": 0,
            },
            {
                "tag": "S4_V13_W4A8_8x4_32c_K4096",
                "src": "v13_w4a8_128x128x64_z4.cc",
                "first_sym": "gemm_v13_w4_first",
                "acc_sym": "gemm_v13_w4_acc",
                "m_t": 128, "n_t": 128, "k_t": 64, "k_iters": 64,
                "n_cols": 8, "n_rows": 4, "b_int4": True, "c_hp_outer": True,
                "b_scratch_bytes": 1024, "b_scratch_bank": 2,
                "interleave_ab_launch": True, "capture_et": False, "capture_pc": False, "trace_size": 0,
            },
            {
                "tag": "S5_V11_W4A8_8x4_32c_K4096",
                "src": "v11_w4a8_96x96x128_z8.cc",
                "first_sym": "gemm_v11_w4_first",
                "acc_sym": "gemm_v11_w4_acc",
                "m_t": 96, "n_t": 96, "k_t": 128, "k_iters": 32,
                "n_cols": 8, "n_rows": 4, "b_int4": True, "c_hp_outer": True,
                "b_scratch_bytes": 2048, "b_scratch_bank": 3,
                "interleave_ab_launch": True, "capture_et": False, "capture_pc": False, "trace_size": 0,
            },
            {
                "tag": "S6_V12_INT8_8x4_32c_K4096",
                "src": "v12_int8_64x96x128_z8.cc",
                "first_sym": "gemm_v12_first",
                "acc_sym": "gemm_v12_acc",
                "m_t": 64, "n_t": 96, "k_t": 128, "k_iters": 32,
                "n_cols": 8, "n_rows": 4, "b_int4": False, "c_hp_outer": False,
                "interleave_ab_launch": True, "capture_et": False, "capture_pc": False, "trace_size": 0,
            },
        ]
        run_experiments(scale_exps, "round3_full_array")
