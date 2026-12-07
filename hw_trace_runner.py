"""
hw_trace_runner.py — Builds, verifies (against CPU reference), runs on real
AMD Strix Halo XDNA2 (AIE2P) silicon, and extracts synchronized EventTime +
EventPC hardware traces across all 5 pipeline regimes.

Outputs:
  results/hw_traces_summary.json            — Unified HW trace + timing table
  results/<workload>_event_time.json        — Parsed EventTime spans + counters
  results/<workload>_event_pc.json          — Per-PC hardware event histogram
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = Path("/home/chihmin/src/xdna2-pipe-sim")
KERNELS_DIR = ROOT / "kernels"
BUILD_DIR = ROOT / "build"
OBJS_DIR = BUILD_DIR / "objs"
RESULTS_DIR = ROOT / "results"
DESIGN_BUILDER = ROOT / "design_builder.py"

NCOL = 4
NROW = 3

WORKLOADS = [
    {
        "name": "W1_GEMM_COMPUTE",
        "kind": "gemm",
        "kernel_src": "gemm_i8_opt.cc",
        "kernel_sym": "gemm_i8_opt",
        "iters": 16,
        "b_int4": False,
        "fifo_depth": 2,
        "expected_regime": "COMPUTE_ENGINE_BOUND",
    },
    {
        "name": "W2_GEMM_SINGLEBUF",
        "kind": "gemm",
        "kernel_src": "gemm_i8_opt.cc",
        "kernel_sym": "gemm_i8_opt",
        "iters": 16,
        "b_int4": False,
        "fifo_depth": 1,
        "expected_regime": "CORE_LOCK_PINGPONG_BOUND",
    },
    {
        "name": "W3_GEMM_BAD_SCHED",
        "kind": "gemm",
        "kernel_src": "gemm_i8_bad.cc",
        "kernel_sym": "gemm_i8_bad",
        "iters": 16,
        "b_int4": False,
        "fifo_depth": 2,
        "expected_regime": "VLIW_RAW_NOP_BOUND",
    },
    {
        "name": "W4_MOE_W4_UNPACK",
        "kind": "gemm",
        "kernel_src": "gemm_w4_unpack.cc",
        "kernel_sym": "gemm_w4_unpack",
        "iters": 16,
        "b_int4": True,
        "fifo_depth": 2,
        "expected_regime": "VLIW_UNPACK_CONTENTION",
    },
    {
        "name": "W5_ELEM_DMA_BOUND",
        "kind": "elem",
        "kernel_src": "elem_stream.cc",
        "kernel_sym": "elem_mul_add_bf16",
        "iters": 16,
        "tile_elems": 2048,
        "b_int4": False,
        "fifo_depth": 2,
        "expected_regime": "SHIM_STREAM_DMA_BOUND",
    },
]


def peano_root() -> str:
    return os.environ.get(
        "PEANO_INSTALL_DIR",
        "/home/chihmin/src/Triton-XDNA/sandbox/lib/python3.13/site-packages/llvm-aie",
    )


def compile_kernel(src_name: str) -> str:
    OBJS_DIR.mkdir(parents=True, exist_ok=True)
    src = KERNELS_DIR / src_name
    obj = OBJS_DIR / (src.stem + ".o")
    inc = Path(peano_root()).parent / "mlir_aie" / "include"
    cmd = [
        str(Path(peano_root()) / "bin" / "clang++"),
        "-O2",
        "-std=c++20",
        "--target=aie2p-none-unknown-elf",
        "-DNDEBUG",
        "-Wno-deprecated-declarations",
        f"-I{inc}",
        "-fstack-size-section",
        "-D__AIE_API_AIE_ADF_HPP__",
        "-c",
        str(src),
        "-o",
        str(obj),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Peano compile failed for {src_name}:\n{res.stderr}")
    return str(obj)


def build_design(wl: dict, obj_path: str, trace_mode: str, trace_size: int, iters_override: Optional[int] = None) -> Path:
    iters = iters_override if iters_override is not None else wl["iters"]
    tag = f"{wl['name']}_{trace_mode}" + (f"_it{iters}" if iters_override is not None else "")
    out_dir = BUILD_DIR / tag
    if (
        (out_dir / "final.xclbin").exists()
        and (out_dir / "insts.bin").exists()
        and (out_dir / "input_with_addresses.mlir").exists()
        and (out_dir / "main_core_0_2.elf").exists()
    ):
        # Check if object file is newer than final.xclbin
        if os.path.getmtime(out_dir / "final.xclbin") >= os.path.getmtime(obj_path):
            return out_dir
    shutil.rmtree(out_dir, ignore_errors=True)
    params = {
        "workload": wl["name"],
        "trace_mode": trace_mode,
        "trace_size": trace_size,
        "iters": iters,
        "tile_elems": wl.get("tile_elems", 2048),
        "obj": obj_path,
    }
    t0 = time.perf_counter()
    env = dict(os.environ, PEANO_INSTALL_DIR=peano_root())
    res = subprocess.run(
        [sys.executable, str(DESIGN_BUILDER), json.dumps(params), str(out_dir)],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(OBJS_DIR),
    )
    if res.returncode != 0:
        raise RuntimeError(f"Design build failed for {tag}:\n{(res.stdout + res.stderr)[-4000:]}")
    dt = time.perf_counter() - t0
    print(f"  [build] {tag:<36s} ok in {dt:.1f}s", flush=True)
    return out_dir


class XclbinRunner:
    def __init__(self, out_dir: Path):
        import pyxrt
        self.dev = pyxrt.device(0)
        self.xclbin = pyxrt.xclbin(str(out_dir / "final.xclbin"))
        self.dev.register_xclbin(self.xclbin)
        self.ctx = pyxrt.hw_context(self.dev, self.xclbin.get_uuid())
        self.kernel = pyxrt.kernel(self.ctx, self.xclbin.get_kernels()[0].get_name())
        insts = np.fromfile(out_dir / "insts.bin", dtype=np.uint32)
        self.insts = pyxrt.bo(self.dev, insts.nbytes, pyxrt.bo.cacheable, self.kernel.group_id(1))
        self.insts.write(insts.view(np.uint8), 0)
        self.insts.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
        self.ninsts = insts.nbytes

    def alloc_bo(self, nbytes: int, arg_idx: int):
        import pyxrt
        b = pyxrt.bo(self.dev, nbytes, pyxrt.bo.host_only, self.kernel.group_id(3 + arg_idx))
        arr = np.frombuffer(b.map(), dtype=np.uint8, count=nbytes)
        return b, arr

    def run(self, *bos):
        import pyxrt
        state = self.kernel(3, self.insts, self.ninsts, *bos).wait()
        if state != pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
            raise RuntimeError(f"NPU run ended with state {state}")

    def close(self):
        # Release hardware context explicitly so NPU returns to 0 active contexts
        del self.insts
        del self.kernel
        del self.ctx
        del self.xclbin
        del self.dev


def _pack_signed_int4(arr_i8: np.ndarray) -> np.ndarray:
    """Pack signed int4 values in [-8, 7] into uint8: low nibble = even idx, high nibble = odd idx."""
    flat = arr_i8.reshape(-1)
    assert flat.size % 2 == 0
    lo = (flat[0::2].astype(np.int16) & 0xF).astype(np.uint8)
    hi = (flat[1::2].astype(np.int16) & 0xF).astype(np.uint8)
    return (lo | (hi << 4)).astype(np.uint8)


def prepare_inputs_and_ref(wl: dict, iters: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    rng = np.random.default_rng(42)
    if wl["kind"] == "gemm":
        # A: [NROW=3, iters, 16, 4, 8, 8] int8 in [-2, 2]
        A = rng.integers(-2, 3, size=(NROW, iters, 16, 4, 8, 8), dtype=np.int8)
        # B: [NCOL=4, iters, 16, 4, 8, 8] int8 in [-2, 2] (fits signed int4 [-8, 7] too!)
        B = rng.integers(-2, 3, size=(NCOL, iters, 16, 4, 8, 8), dtype=np.int8)
        # Reference: C[c, r, g, h, mr, nc] = sum_{it, s, mk} A[r, it, g, s, mr, mk] * B[c, it, h, s, mk, nc]
        C_ref = np.einsum(
            "rigsmk,cihskn->crghmn",
            A.astype(np.int32),
            B.astype(np.int32),
            optimize=True,
        ).astype(np.int16)
        a_bytes = A.reshape(-1).view(np.uint8)
        if wl["b_int4"]:
            b_bytes = _pack_signed_int4(B)
        else:
            b_bytes = B.reshape(-1).view(np.uint8)
        return a_bytes, b_bytes, C_ref, "int16"
    else:
        from ml_dtypes import bfloat16
        tile = wl["tile_elems"]
        # x: [NCOL, iters, NROW, tile] bf16; w: [NCOL, tile] bf16
        x = rng.standard_normal((NCOL, iters, NROW, tile)).astype(np.float32).astype(bfloat16)
        w = rng.standard_normal((NCOL, tile)).astype(np.float32).astype(bfloat16)
        y_ref = (x.astype(np.float32) * w.astype(np.float32)[:, None, None, :] + w.astype(np.float32)[:, None, None, :])
        a_bytes = x.reshape(-1).view(np.uint8)
        b_bytes = w.reshape(-1).view(np.uint8)
        return a_bytes, b_bytes, y_ref, "bf16"


def verify_output(out_bytes: np.ndarray, ref: np.ndarray, out_kind: str) -> Tuple[bool, str]:
    if out_kind == "int16":
        got = np.frombuffer(out_bytes.tobytes(), dtype=np.int16).reshape(ref.shape)
        max_abs = int(np.max(np.abs(got.astype(np.int32) - ref.astype(np.int32))))
        exact = float(np.mean(got == ref)) * 100.0
        ok = (max_abs == 0)
        return ok, f"max_abs={max_abs}, bit_exact={exact:.2f}%"
    else:
        from ml_dtypes import bfloat16
        got = np.frombuffer(out_bytes.tobytes(), dtype=bfloat16).reshape(ref.shape).astype(np.float32)
        rel = float(np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1e-12))
        ok = (rel < 1e-2)
        return ok, f"rel_err={rel:.3e}"


def parse_event_time_trace(trace_u32: np.ndarray, mlir_text: str) -> dict:
    from aie.utils.trace.parse import parse_trace

    events = parse_trace(trace_u32, mlir_text)
    pid_names: Dict[int, str] = {}
    tid_names: Dict[Tuple[int, int], str] = {}
    for ev in events:
        if ev.get("ph") == "M":
            if ev.get("name") == "process_name":
                pid_names[ev["pid"]] = ev["args"]["name"]
            elif ev.get("name") == "thread_name":
                tid_names[(ev["pid"], ev["tid"])] = ev["args"]["name"]

    # Reconstruct duration spans from B/E pairs per (pid, tid, name)
    open_ev: Dict[Tuple[int, int, str], float] = {}
    spans_by_unit: Dict[str, List[dict]] = defaultdict(list)
    totals_by_unit_event: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    counts_by_unit_event: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    first_ts_by_unit_event: Dict[str, Dict[str, float]] = defaultdict(dict)
    last_ts_by_unit_event: Dict[str, Dict[str, float]] = defaultdict(dict)

    all_ts = []
    for ev in events:
        ph = ev.get("ph")
        if ph not in ("B", "E", "X", "i"):
            continue
        pid = ev["pid"]
        tid = ev.get("tid", 0)
        name = ev["name"]
        ts = float(ev["ts"])
        unit = pid_names.get(pid, f"pid_{pid}")
        all_ts.append(ts)

        if ph == "B":
            open_ev[(pid, tid, name)] = ts
            if name not in first_ts_by_unit_event[unit]:
                first_ts_by_unit_event[unit][name] = ts
        elif ph == "E":
            t0 = open_ev.pop((pid, tid, name), None)
            if t0 is not None:
                dur = max(0.0, ts - t0)
                totals_by_unit_event[unit][name] += dur
                counts_by_unit_event[unit][name] += 1
                last_ts_by_unit_event[unit][name] = ts
                spans_by_unit[unit].append({"name": name, "ts": t0, "dur": dur})
        elif ph == "X":
            dur = float(ev.get("dur", 0.0))
            totals_by_unit_event[unit][name] += dur
            counts_by_unit_event[unit][name] += 1
            if name not in first_ts_by_unit_event[unit]:
                first_ts_by_unit_event[unit][name] = ts
            last_ts_by_unit_event[unit][name] = ts + dur
            spans_by_unit[unit].append({"name": name, "ts": ts, "dur": dur})
        elif ph == "i":
            counts_by_unit_event[unit][name] += 1
            if name not in first_ts_by_unit_event[unit]:
                first_ts_by_unit_event[unit][name] = ts
            last_ts_by_unit_event[unit][name] = ts
            spans_by_unit[unit].append({"name": name, "ts": ts, "dur": 1.0})

    # Find canonical unit keys
    def _find_unit(sub: str) -> Optional[str]:
        for k in sorted(pid_names.values()):
            if sub.lower() in k.lower():
                return k
        return None

    core_u = _find_unit("tile(0, 2)") or _find_unit("core")
    # Distinguish all 4 synchronized hardware trace units:
    # mlir-aie names them: "core_trace for tile2,0", "mem_trace for tile2,0",
    # "memtile_trace for tile1,0", "shim_trace for tile0,0"
    core_tile_u = next((v for v in pid_names.values() if v.startswith("core_trace")), None)
    core_mem_u = next((v for v in pid_names.values() if v.startswith("mem_trace")), None)
    mem_tile_u = next((v for v in pid_names.values() if v.startswith("memtile_trace")), None)
    shim_tile_u = next((v for v in pid_names.values() if v.startswith("shim_trace")), None)

    # Extract key scalar metrics
    def _get(u, ev_name):
        if u is None:
            return 0.0
        return float(totals_by_unit_event.get(u, {}).get(ev_name, 0.0))

    def _cnt(u, ev_name):
        if u is None:
            return 0
        return int(counts_by_unit_event.get(u, {}).get(ev_name, 0))

    def _first(u, ev_name):
        if u is None:
            return None
        return first_ts_by_unit_event.get(u, {}).get(ev_name)

    def _last(u, ev_name):
        if u is None:
            return None
        return last_ts_by_unit_event.get(u, {}).get(ev_name)

    # Core execution window & End-to-End window
    shim_starts = [v for k, v in first_ts_by_unit_event.get(shim_tile_u or "", {}).items() if "MM2S" in k and "START" in k]
    shim_ends = [v for k, v in last_ts_by_unit_event.get(shim_tile_u or "", {}).items() if "S2MM" in k and "FINISHED" in k]
    # Note: ACTIVE often stays high continuously (B without closing E before stop_broadcast),
    # so we derive exact core work span from the actual executed instruction events (LOAD/STORE/VECTOR/LOCK_REL)!
    core_exec_firsts = [
        v for k, v in first_ts_by_unit_event.get(core_tile_u or "", {}).items()
        if k in ("INSTR_VECTOR", "INSTR_LOAD", "INSTR_STORE")
    ]
    core_exec_lasts = [
        v for k, v in last_ts_by_unit_event.get(core_tile_u or "", {}).items()
        if k in ("INSTR_VECTOR", "INSTR_LOAD", "INSTR_STORE", "INSTR_LOCK_RELEASE_REQ")
    ]
    core_first_active = min(core_exec_firsts) if core_exec_firsts else _first(core_tile_u, "ACTIVE")
    core_last_active = max(core_exec_lasts) if core_exec_lasts else _last(core_tile_u, "ACTIVE")
    core_first_vec = _first(core_tile_u, "INSTR_VECTOR")
    core_last_vec = _last(core_tile_u, "INSTR_VECTOR")

    t_start = min(shim_starts) if shim_starts else (min(all_ts) if all_ts else 0.0)
    # Use last Shim S2MM finish if present, else last MemTile S2MM / Core last active
    t_end_cands = list(shim_ends)
    if core_last_active is not None:
        t_end_cands.append(core_last_active)
    for k, v in last_ts_by_unit_event.get(mem_tile_u or "", {}).items():
        if "FINISHED_BD" in k:
            t_end_cands.append(v)
    t_end = max(t_end_cands) if t_end_cands else (max(all_ts) if all_ts else 0.0)

    # Exact Core execution span & stall decomposition within [core_first_active, core_last_active]
    core_span = (core_last_active - core_first_active) if (core_first_active is not None and core_last_active is not None) else 0.0
    lock_stall_in_window = 0.0
    lock_stall_after_first_active = 0.0
    lock_stall_before_first_active = 0.0
    mem_stall_in_window = 0.0
    if core_tile_u:
        for sp in spans_by_unit.get(core_tile_u, []):
            s0, s1 = sp["ts"], sp["ts"] + sp["dur"]
            if sp["name"] == "LOCK_STALL" and core_last_active is not None:
                if s0 <= core_last_active:
                    ov_all = max(0.0, min(s1, core_last_active) - max(s0, t_start))
                    lock_stall_in_window += ov_all
                    if core_first_active is not None:
                        ov_post = max(0.0, min(s1, core_last_active) - max(s0, core_first_active))
                        lock_stall_after_first_active += ov_post
                        ov_pre = max(0.0, min(s1, core_first_active) - max(s0, t_start))
                        lock_stall_before_first_active += ov_pre
            elif sp["name"] == "MEMORY_STALL" and core_last_active is not None and core_first_active is not None:
                ov_m = max(0.0, min(s1, core_last_active) - max(s0, core_first_active))
                mem_stall_in_window += ov_m

    # True Core ACTIVE cycles inside the execution window = core_span - post-start LOCK_STALL - MEMORY_STALL
    # (Always prefer derived_active when raw_active is missing or smaller than INSTR_VECTOR due to unclosed ACTIVE spans!)
    raw_active = _get(core_tile_u, "ACTIVE")
    derived_active = max(0.0, core_span - lock_stall_after_first_active - mem_stall_in_window)
    core_active_eff = derived_active if (raw_active <= 0 or raw_active < _get(core_tile_u, "INSTR_VECTOR")) else raw_active

    # Measure core pipeline fill = time from Shim MM2S start to Core's first kernel execution (first INSTR_VECTOR or post-zero ACTIVE)
    # Also record Shim MM2S start -> Core first DMA_S2MM_0_FINISHED_BD
    core_s2mm0_fin = _first(core_mem_u, "DMA_S2MM_0_FINISHED_BD")
    mem_s2mm0_fin = _first(mem_tile_u, "DMA_S2MM_SEL0_FINISHED_BD")
    shim_mm2s0_start = _first(shim_tile_u, "DMA_MM2S_0_START_TASK")
    shim_mm2s0_fin = _last(shim_tile_u, "DMA_MM2S_0_FINISHED_BD")
    shim_s2mm0_fin = _last(shim_tile_u, "DMA_S2MM_0_FINISHED_BD")

    return {
        "pid_names": pid_names,
        "units": {
            "core_tile": core_tile_u,
            "core_mem": core_mem_u,
            "mem_tile": mem_tile_u,
            "shim_tile": shim_tile_u,
        },
        "total_events_parsed": len(events),
        "metrics": {
            "e2e_cycles": round(t_end - t_start, 1),
            "core_span_cycles": round(core_span, 1),
            "t_start": round(t_start, 1),
            "t_end": round(t_end, 1),
            "shim_mm2s0_start_ts": shim_mm2s0_start,
            "mem_s2mm0_first_bd_ts": mem_s2mm0_fin,
            "core_s2mm0_first_bd_ts": core_s2mm0_fin,
            "core_first_active_ts": core_first_active,
            "core_first_vec_ts": core_first_vec,
            "core_last_active_ts": core_last_active,
            "shim_s2mm0_last_bd_ts": shim_s2mm0_fin,
            "fill_shim_to_core_s2mm_bd": round(core_s2mm0_fin - shim_mm2s0_start, 1) if (core_s2mm0_fin and shim_mm2s0_start) else None,
            "fill_shim_to_core_vec": round(core_first_vec - shim_mm2s0_start, 1) if (core_first_vec and shim_mm2s0_start) else None,
            "drain_core_to_shim_s2mm": round(shim_s2mm0_fin - core_last_active, 1) if (shim_s2mm0_fin and core_last_active) else None,
            "core_active_cycles": round(core_active_eff, 1),
            "core_active_raw": round(raw_active, 1),
            "core_instr_vector_cycles": round(_get(core_tile_u, "INSTR_VECTOR"), 1),
            "core_instr_load_cycles": round(_get(core_tile_u, "INSTR_LOAD"), 1),
            "core_instr_store_cycles": round(_get(core_tile_u, "INSTR_STORE"), 1),
            "core_lock_stall_total": round(_get(core_tile_u, "LOCK_STALL"), 1),
            "core_lock_stall_in_window": round(lock_stall_in_window, 1),
            "core_lock_stall_after_first_active": round(lock_stall_after_first_active, 1),
            "core_lock_stall_before_first_active": round(lock_stall_before_first_active, 1),
            "core_memory_stall_cycles": round(_get(core_tile_u, "MEMORY_STALL"), 1),
            "core_lock_acq_cycles": round(_get(core_tile_u, "INSTR_LOCK_ACQUIRE_REQ"), 1),
            "core_lock_rel_cycles": round(_get(core_tile_u, "INSTR_LOCK_RELEASE_REQ"), 1),
            "coremem_s2mm0_bd_cnt": _cnt(core_mem_u, "DMA_S2MM_0_FINISHED_BD"),
            "coremem_s2mm1_bd_cnt": _cnt(core_mem_u, "DMA_S2MM_1_FINISHED_BD"),
            "coremem_mm2s0_bd_cnt": _cnt(core_mem_u, "DMA_MM2S_0_FINISHED_BD"),
            "coremem_s2mm0_lock_stall": round(_get(core_mem_u, "DMA_S2MM_0_STALLED_LOCK"), 1),
            "coremem_bank0_conflict": round(_get(core_mem_u, "CONFLICT_DM_BANK_0"), 1),
            "coremem_bank1_conflict": round(_get(core_mem_u, "CONFLICT_DM_BANK_1"), 1),
            "memtile_s2mm0_bd_cnt": _cnt(mem_tile_u, "DMA_S2MM_SEL0_FINISHED_BD"),
            "memtile_mm2s0_bd_cnt": _cnt(mem_tile_u, "DMA_MM2S_SEL0_FINISHED_BD"),
            "memtile_mm2s0_backpressure": round(_get(mem_tile_u, "DMA_MM2S_SEL0_STREAM_BACKPRESSURE"), 1),
            "shim_mm2s0_backpressure": round(_get(shim_tile_u, "DMA_MM2S_0_STREAM_BACKPRESSURE"), 1),
            "shim_s2mm0_backpressure": round(_get(shim_tile_u, "DMA_S2MM_0_MEMORY_BACKPRESSURE"), 1),
        },
        "totals_by_unit": {u: dict(d) for u, d in totals_by_unit_event.items()},
        "counts_by_unit": {u: dict(d) for u, d in counts_by_unit_event.items()},
        "spans_by_unit": {
            u: [s for s in spans if s["name"] in ("LOCK_STALL", "MEMORY_STALL", "INSTR_LOCK_ACQUIRE_REQ", "INSTR_LOCK_RELEASE_REQ") or "DMA" in s["name"] or "CONFLICT" in s["name"]][:4000]
            + [s for s in spans if s["name"] == "INSTR_VECTOR"][:2500]
            for u, spans in spans_by_unit.items()
        },
    }


def parse_event_pc_trace(trace_u32: np.ndarray, mlir_text: str, elf_path: Path) -> dict:
    from aie.utils.trace.parse import parse_trace

    sys.path.insert(0, str(ROOT))
    from elf_analyzer import build_pc_map

    events = parse_trace(trace_u32, mlir_text)
    pc_map = build_pc_map(elf_path)

    hist_by_event: Dict[str, Counter] = defaultdict(Counter)
    total_by_event: Counter = Counter()
    for ev in events:
        if ev.get("ph") != "i":
            continue
        args = ev.get("args") or {}
        if "pc" not in args:
            continue
        name = ev["name"]
        pc = int(args["pc"])
        hist_by_event[name][pc] += 1
        total_by_event[name] += 1

    def _annotate_top(ev_name: str, top_k: int = 12) -> List[dict]:
        rows = []
        tot = total_by_event.get(ev_name, 0)
        for pc, cnt in hist_by_event.get(ev_name, Counter()).most_common(top_k):
            info = pc_map.get(pc)
            exact_match = True
            matched_pc = pc
            # Some AIE2P hardware EventPC samples point to PC or PC+offset; try exact first, else nearest <= pc
            if info is None:
                cands = [k for k in pc_map.keys() if k <= pc and pc - k <= 16]
                if cands:
                    matched_pc = max(cands)
                    info = pc_map[matched_pc]
                    exact_match = False
            rows.append({
                "pc_hex": f"0x{pc:x}",
                "pc": pc,
                "matched_pc_hex": f"0x{matched_pc:x}",
                "exact_match": exact_match,
                "cycles": int(cnt),
                "pct": round(100.0 * cnt / max(tot, 1), 2),
                "func": info.func if info else "unknown",
                "category": info.category if info else "unknown",
                "asm": info.raw_text if info else "",
                "nop_cause": info.nop_cause if info else "",
                "lock_id": info.lock_id if info else None,
            })
        return rows

    return {
        "total_event_pc_samples": sum(total_by_event.values()),
        "totals_by_event": dict(total_by_event),
        "top_lock_stall_pcs": _annotate_top("LOCK_STALL", 12),
        "top_memory_stall_pcs": _annotate_top("MEMORY_STALL", 12),
        "top_instr_vector_pcs": _annotate_top("INSTR_VECTOR", 12),
        "top_instr_load_pcs": _annotate_top("INSTR_LOAD", 10),
        "top_lock_acq_pcs": _annotate_top("INSTR_LOCK_ACQUIRE_REQ", 10),
        "top_active_pcs": _annotate_top("ACTIVE", 15),
    }


def run_one_mode(wl: dict, out_dir: Path, trace_size: int, reps: int = 1, iters_override: Optional[int] = None):
    import pyxrt

    iters = iters_override if iters_override is not None else wl["iters"]
    a_bytes, b_bytes, ref, out_kind = prepare_inputs_and_ref(wl, iters)
    out_nbytes = ref.size * (2 if out_kind in ("int16", "bf16") else 4)

    runner = XclbinRunner(out_dir)
    try:
        to_dev = pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE
        from_dev = pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE

        bo_a, va = runner.alloc_bo(a_bytes.size, 0)
        bo_b, vb = runner.alloc_bo(b_bytes.size, 1)
        bo_c, vc = runner.alloc_bo(out_nbytes, 2)
        va[:] = a_bytes
        vb[:] = b_bytes
        vc[:] = 0
        for b in (bo_a, bo_b, bo_c):
            b.sync(to_dev)

        bos = [bo_a, bo_b, bo_c]
        bo_tr = None
        vtr = None
        if trace_size > 0:
            bo_tr, vtr = runner.alloc_bo(trace_size, 3)
            vtr[:] = 0
            bo_tr.sync(to_dev)
            bos.append(bo_tr)

        # Warmup / correctness run
        runner.run(*bos)
        bo_c.sync(from_dev)
        ok, verify_msg = verify_output(vc, ref, out_kind)
        if not ok:
            raise RuntimeError(f"VERIFICATION FAILED for {wl['name']}: {verify_msg}")

        trace_u32 = None
        if bo_tr is not None:
            bo_tr.sync(from_dev)
            trace_u32 = np.frombuffer(vtr.tobytes(), dtype=np.uint32)

        times_us = []
        if reps > 1:
            # 3 warmups then timed reps
            for _ in range(3):
                runner.run(*bos)
            for _ in range(reps):
                t0 = time.perf_counter()
                runner.run(*bos)
                times_us.append((time.perf_counter() - t0) * 1e6)
            times_us.sort()
            med_us = times_us[len(times_us) // 2]
        else:
            med_us = None

        return verify_msg, med_us, trace_u32
    finally:
        runner.close()


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Step 1: Compiling all 4 AIE2P kernels with Peano ===", flush=True)
    objs = {}
    for src in sorted({w["kernel_src"] for w in WORKLOADS}):
        objs[src] = compile_kernel(src)
        print(f"  [peano] {src} -> {objs[src]}", flush=True)

    summary = {"workloads": {}, "clock_calibration": {}}

    print("\n=== Step 2: Calibrating true AIE2P core clock (XRT overhead canceled) ===", flush=True)
    # Run W1_GEMM_COMPUTE untraced at iters=16 and iters=64 + EventTime at iters=16 and iters=64
    w1 = WORKLOADS[0]
    d16_plain = build_design(w1, objs[w1["kernel_src"]], "none", 0, iters_override=16)
    d64_plain = build_design(w1, objs[w1["kernel_src"]], "none", 0, iters_override=64)
    d64_et = build_design(w1, objs[w1["kernel_src"]], "event_time", 2 << 20, iters_override=64)
    _, t16_us, _ = run_one_mode(w1, d16_plain, 0, reps=25, iters_override=16)
    _, t64_us, _ = run_one_mode(w1, d64_plain, 0, reps=25, iters_override=64)
    _, _, tr64_u32 = run_one_mode(w1, d64_et, 2 << 20, reps=1, iters_override=64)
    et64 = parse_event_time_trace(tr64_u32, (d64_et / "input_with_addresses.mlir").read_text())

    print("\n=== Step 3: Building, verifying & tracing all 5 regimes on Strix Halo NPU ===", flush=True)
    for wl in WORKLOADS:
        name = wl["name"]
        obj = objs[wl["kernel_src"]]
        print(f"\n--- {name} ({wl['expected_regime']}) ---", flush=True)

        # 3a. Untraced timing + correctness
        d_plain = build_design(wl, obj, "none", 0)
        ver_msg, wall_us, _ = run_one_mode(wl, d_plain, 0, reps=25)
        print(f"  [plain] verify={ver_msg} | median_wall={wall_us:.1f} us", flush=True)

        # 3b. EventTime (4-unit synchronized: CoreTile + CoreMem + MemTile + ShimTile)
        et_size = 2 << 20 if name == "W3_GEMM_BAD_SCHED" else (1 << 20)
        d_et = build_design(wl, obj, "event_time", et_size)
        ver_et, _, tr_et = run_one_mode(wl, d_et, et_size, reps=1)
        et_parsed = parse_event_time_trace(tr_et, (d_et / "input_with_addresses.mlir").read_text())
        (RESULTS_DIR / f"{name}_event_time.json").write_text(json.dumps(et_parsed, indent=2))
        m = et_parsed["metrics"]
        print(
            f"  [EventTime] e2e={m['e2e_cycles']:.0f} cyc | core_span={m['core_span_cycles']:.0f} | "
            f"ACTIVE={m['core_active_cycles']:.0f} | VEC={m['core_instr_vector_cycles']:.0f} | "
            f"LOCK_STALL={m['core_lock_stall_in_window']:.0f} (post_act={m['core_lock_stall_after_first_active']:.0f}) | "
            f"MEM_STALL={m['core_memory_stall_cycles']:.0f} | fill_s2mm={m['fill_shim_to_core_s2mm_bd']} | "
            f"drain={m['drain_core_to_shim_s2mm']}",
            flush=True,
        )

        # 3c. EventPC (exact hardware PCs on CoreTile(0,2)!)
        pc_size = 4 << 20 if name == "W3_GEMM_BAD_SCHED" else (2 << 20)
        d_pc = build_design(wl, obj, "event_pc", pc_size)
        ver_pc, _, tr_pc = run_one_mode(wl, d_pc, pc_size, reps=1)
        elf_pc = d_pc / "main_core_0_2.elf"
        pc_parsed = parse_event_pc_trace(tr_pc, (d_pc / "input_with_addresses.mlir").read_text(), elf_pc)
        (RESULTS_DIR / f"{name}_event_pc.json").write_text(json.dumps(pc_parsed, indent=2))
        top_ls = pc_parsed["top_lock_stall_pcs"][:3]
        top_vec = pc_parsed["top_instr_vector_pcs"][:2]
        print(
            f"  [EventPC] samples={pc_parsed['total_event_pc_samples']} | "
            f"top LOCK_STALL PCs={[(x['pc_hex'], x['cycles'], x['func']) for x in top_ls]} | "
            f"top VEC PCs={[(x['pc_hex'], x['cycles'], x['func']) for x in top_vec]}",
            flush=True,
        )

        summary["workloads"][name] = {
            "config": wl,
            "verify": ver_msg,
            "untraced_median_us": round(wall_us, 2),
            "event_time_dir": str(d_et),
            "event_pc_dir": str(d_pc),
            "event_time_metrics": m,
            "event_pc_summary": {
                "totals_by_event": pc_parsed["totals_by_event"],
                "top_lock_stall_pcs": pc_parsed["top_lock_stall_pcs"][:5],
                "top_memory_stall_pcs": pc_parsed["top_memory_stall_pcs"][:5],
                "top_instr_vector_pcs": pc_parsed["top_instr_vector_pcs"][:5],
                "top_lock_acq_pcs": pc_parsed["top_lock_acq_pcs"][:5],
            },
        }

    # Derive exact silicon core clock frequency from delta(iters=64 - iters=16)
    c16 = summary["workloads"]["W1_GEMM_COMPUTE"]["event_time_metrics"]["e2e_cycles"]
    c64 = et64["metrics"]["e2e_cycles"]
    d_cyc = c64 - c16
    d_us = t64_us - t16_us
    f_ghz = (d_cyc / (d_us * 1e3)) if d_us > 1.0 else 1.8
    xrt_oh_us = t16_us - (c16 / (f_ghz * 1e3))
    summary["clock_calibration"] = {
        "w1_it16_cycles": c16,
        "w1_it64_cycles": c64,
        "w1_it16_wall_us": round(t16_us, 2),
        "w1_it64_wall_us": round(t64_us, 2),
        "delta_cycles": round(d_cyc, 1),
        "delta_wall_us": round(d_us, 2),
        "measured_core_ghz": round(f_ghz, 4),
        "estimated_xrt_launch_overhead_us": round(xrt_oh_us, 2),
    }
    print(
        f"\n=== Silicon Clock Calibration ===\n"
        f"  it16: {c16:.0f} cyc ({t16_us:.1f} us) -> it64: {c64:.0f} cyc ({t64_us:.1f} us)\n"
        f"  Delta: {d_cyc:.0f} cyc / {d_us:.1f} us => f_core = {f_ghz:.4f} GHz, XRT overhead ~ {xrt_oh_us:.1f} us",
        flush=True,
    )

    out_json = RESULTS_DIR / "hw_traces_summary.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved full summary -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
