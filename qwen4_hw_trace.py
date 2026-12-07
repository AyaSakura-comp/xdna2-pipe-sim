"""
qwen4_hw_trace.py — Real Silicon EventTime + EventPC Hardware Trace Capture
for Qwen4-35B-A3B's Production NPU Kernels (`gdn_wy`, `qsa_fa`, `dense_w8`).

Uses the EXACT compiled Peano `.o` kernel binaries from Qwen4 V4:
  1. `gdn_wy_v4.o`       (NCHUNKS=4, PASSES=1, 7 cols, egress col 7)
  2. `merged_qsa_fa.o`   (NTILES=16, NQBLKS=2, 7 cols, egress col 7)
  3. `w8_compact` KB=32  (P=2, NC=1, NW=8, CH=8, YS=2, 8 cols, egress col 0)

Captures BOTH:
  - `EventTime`: exact hardware ACTIVE, LOCK_STALL, MEMORY_STALL, INSTR_VECTOR, INSTR_LOAD, INSTR_STORE cycles
  - `EventPC`:   exact hardware PC samples correlated against disassembled ELF bundles -> real silicon PC hotspots!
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
BUILD_DIR = ROOT / "build" / "qwen4_traces"
RESULTS_DIR = ROOT / "results"
V4_CACHE = Path("/home/chihmin/.cache/qwen4-npu-prefill/qwen4_512_v4_elf")
Q4_CACHE = Path("/home/chihmin/.cache/qwen4-npu-prefill")
PEANO = os.environ.get(
    "PEANO_INSTALL_DIR",
    "/home/chihmin/src/Triton-XDNA/sandbox/lib/python3.13/site-packages/llvm-aie",
)

sys.path.insert(0, str(ROOT))
sys.path.insert(0, "/home/chihmin/src/qwen4-npu-prefill")


def _build_one_subproc(kind: str, trace_mode: str, trace_size: int, out_dir: Path, obj_info: dict):
    """Build traced xclbin + insts.bin + main_core_0_2.elf + input_with_addresses.mlir in a fresh subprocess."""
    code = r'''
import json, os, shutil, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np

kind, trace_mode, trace_size, out_dir, obj_info = (
    sys.argv[1], sys.argv[2], int(sys.argv[3]), Path(sys.argv[4]), json.loads(sys.argv[5])
)
sys.path.insert(0, "/home/chihmin/src/qwen4-npu-prefill")

import aie.iron as iron
from aie.dialects.aie import TraceMode
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import Buffer, CascadeFlow, CompileTime, In, Kernel, ObjectFifo, Out, Program, Runtime, Worker
from aie.iron.controlflow import range_
from aie.iron.device import Tile
from aie.iron.runtime import TaskGroup
from aie.utils.trace.events import CoreEvent, MemEvent
from ml_dtypes import bfloat16

def lin(total, off, n):
    words = n // 4
    for d2 in range(min(1023, words), 0, -1):
        if words % d2 != 0: continue
        rem = words // d2
        for d1 in range(min(1023, rem), 0, -1):
            if rem % d1 == 0:
                d0 = rem // d1
                if d0 <= 63:
                    return TensorAccessPattern((total,), offset=off, sizes=[1, d0, d1, d2 * 4], strides=[0, d1 * d2 * 4, d2 * 4, 1])
    raise ValueError(f"Cannot factor {words}")

def attach(prog, w0, egress_col):
    if trace_mode == "event_time":
        prog.enable_trace(
            trace_size=trace_size,
            workers=[w0],
            reuse_output_buffer=False,
            coretile_events=[
                CoreEvent.ACTIVE,
                CoreEvent.INSTR_VECTOR,
                CoreEvent.INSTR_LOAD,
                CoreEvent.INSTR_STORE,
                CoreEvent.LOCK_STALL,
                CoreEvent.MEMORY_STALL,
                CoreEvent.INSTR_LOCK_ACQUIRE_REQ,
                CoreEvent.INSTR_LOCK_RELEASE_REQ,
            ],
            coremem_events=[
                MemEvent.DMA_S2MM_0_FINISHED_BD,
                MemEvent.DMA_S2MM_1_FINISHED_BD,
                MemEvent.DMA_MM2S_0_FINISHED_BD,
                MemEvent.CONFLICT_DM_BANK_0,
                MemEvent.CONFLICT_DM_BANK_1,
                MemEvent.CONFLICT_DM_BANK_2,
                MemEvent.CONFLICT_DM_BANK_3,
                MemEvent.DMA_S2MM_0_STALLED_LOCK,
            ],
            egress_shim_col=egress_col,
            core_trace_mode=TraceMode.EventTime,
        )
    elif trace_mode == "event_pc":
        prog.enable_trace(
            trace_size=trace_size,
            workers=[w0],
            reuse_output_buffer=False,
            coretile_events=[
                CoreEvent.LOCK_STALL,
                CoreEvent.MEMORY_STALL,
                CoreEvent.INSTR_VECTOR,
                CoreEvent.INSTR_LOAD,
                CoreEvent.INSTR_STORE,
                CoreEvent.INSTR_LOCK_ACQUIRE_REQ,
                CoreEvent.INSTR_LOCK_RELEASE_REQ,
                CoreEvent.ACTIVE,
            ],
            coremem_events=None,
            egress_shim_col=egress_col,
            core_trace_mode=TraceMode.EventPC,
        )

def make_prog():
    u8 = np.dtype[np.uint8]
    bf = np.dtype[bfloat16]
    f32 = np.dtype[np.float32]

    if kind == "gdn_wy":
        NCOL, NROW, NCHUNKS, PASSES = 7, 4, 4, 1
        QK_B, VB_B, O_B, ST_N = 8192, 2304, 2048, 16384
        qk_ty, vb_ty, vbq_ty, o_ty, oq_ty, st_ty = (
            np.ndarray[(QK_B,), u8], np.ndarray[(VB_B,), u8], np.ndarray[(NROW * VB_B,), u8],
            np.ndarray[(O_B,), u8], np.ndarray[(NROW * O_B,), u8], np.ndarray[(ST_N,), bf],
        )
        k_gdn = Kernel("gdn_wy_chunk", obj_info["obj"], [qk_ty, vb_ty, o_ty, st_ty, np.int32])
        qk3 = [ObjectFifo(qk_ty, depth=2, name=f"qk3_{c}") for c in range(NCOL)]
        qk1 = [qk3[c].cons().forward(obj_type=qk_ty, depth=1, name=f"qk1_{c}", tile=Tile(c, 1)) for c in range(NCOL)]
        vb3 = [ObjectFifo(vbq_ty, depth=2, name=f"vb3_{c}") for c in range(NCOL)]
        vb1 = [vb3[c].cons().split([r * VB_B for r in range(NROW)], obj_types=[vb_ty] * NROW, names=[f"vb1_{c}_{r}" for r in range(NROW)], depths=[2] * NROW, tile=Tile(c, 1)) for c in range(NCOL)]
        o3  = [ObjectFifo(oq_ty, depth=2, name=f"o3_{c}") for c in range(NCOL)]
        o1  = [o3[c].prod().join([r * O_B for r in range(NROW)], obj_types=[o_ty] * NROW, names=[f"o1_{c}_{r}" for r in range(NROW)], depths=[2] * NROW, tile=Tile(c, 1)) for c in range(NCOL)]
        def body(qkf, vbf, of, st, k):
            for _ in range_(PASSES):
                q = qkf.acquire(1); v = vbf.acquire(1); o = of.acquire(1)
                k(q, v, o, st, 1)
                qkf.release(1); vbf.release(1); of.release(1)
                for _ in range_(NCHUNKS - 1):
                    q = qkf.acquire(1); v = vbf.acquire(1); o = of.acquire(1)
                    k(q, v, o, st, 0)
                    qkf.release(1); vbf.release(1); of.release(1)
        workers = []
        for c in range(NCOL):
            for r in range(NROW):
                st = Buffer(st_ty, name=f"st_{c}_{r}")
                workers.append(Worker(body, [qk1[c].cons(), vb1[c][r].cons(), o1[c][r].prod(), st, k_gdn], tile=Tile(c, 2 + r), stack_size=0x3400, dynamic_objfifo_lowering=True))
        qk_col, vb_col, o_col = PASSES * NCHUNKS * QK_B, PASSES * NCHUNKS * NROW * VB_B, PASSES * NCHUNKS * NROW * O_B
        qk_len, vb_len, o_len = NCOL * qk_col, NCOL * vb_col, NCOL * o_col
        def sequence(QKi, VBi, Oo, *hd):
            qkp, vbp, oc = hd[:NCOL], hd[NCOL:2*NCOL], hd[2*NCOL:]
            tg = TaskGroup()
            for c in range(NCOL):
                qkp[c].fill(QKi, lin(qk_len, c * qk_col, qk_col), group=tg)
                vbp[c].fill(VBi, lin(vb_len, c * vb_col, vb_col), group=tg)
            for c in range(NCOL):
                oc[c].drain(Oo, lin(o_len, c * o_col, o_col), wait=True, group=tg)
            tg.finish()
        hd = [f.prod(tile=Tile(c, 0)) for c, f in enumerate(qk3)] + [f.prod(tile=Tile(c, 0)) for c, f in enumerate(vb3)] + [f.cons(tile=Tile(c, 0)) for c, f in enumerate(o3)]
        rt = Runtime(sequence, [np.ndarray[(qk_len,), u8], np.ndarray[(vb_len,), u8], np.ndarray[(o_len,), u8]] + hd)
        prog = Program(iron.get_current_device(), rt, workers=workers)
        attach(prog, workers[(NCOL - 1) * NROW], 7)
        return prog.resolve_program()

    elif kind == "qsa_fa":
        NCOL, NROW, NTILES, NQBLKS = 7, 4, 16, 2
        KV_B, Q_B, O_B, ST_N = 18432, 2304, 4096, 2176
        kv_t, kv_a, q_ty, qq_ty, o_ty, oq_ty, st_ty = (
            np.ndarray[(KV_B,), u8], np.ndarray[(NTILES * KV_B,), u8], np.ndarray[(Q_B,), u8],
            np.ndarray[(NROW * Q_B,), u8], np.ndarray[(O_B,), u8], np.ndarray[(NROW * O_B,), u8],
            np.ndarray[(ST_N,), f32],
        )
        k_init = Kernel("fa_prefill_init", obj_info["obj"], [st_ty])
        k_tile = Kernel("fa_prefill_tile", obj_info["obj"], [kv_t, q_ty, st_ty, np.int32, np.int32])
        k_fin  = Kernel("fa_prefill_finalize", obj_info["obj"], [st_ty, o_ty])
        kv3 = [ObjectFifo(kv_a, depth=1, name=f"kv3_{c}") for c in range(NCOL)]
        kv1 = [kv3[c].cons().split([0], obj_types=[kv_t], names=[f"kv1_{c}"], depths=[1], tile=Tile(c, 1), repeat_counts=[NQBLKS])[0] for c in range(NCOL)]
        q3  = [ObjectFifo(qq_ty, depth=2, name=f"q3_{c}") for c in range(NCOL)]
        q1  = [q3[c].cons().split([r * Q_B for r in range(NROW)], obj_types=[q_ty] * NROW, names=[f"q1_{c}_{r}" for r in range(NROW)], depths=[2] * NROW, tile=Tile(c, 1)) for c in range(NCOL)]
        o3  = [ObjectFifo(oq_ty, depth=2, name=f"o3_{c}") for c in range(NCOL)]
        o1  = [o3[c].prod().join([r * O_B for r in range(NROW)], obj_types=[o_ty] * NROW, names=[f"o1_{c}_{r}" for r in range(NROW)], depths=[2] * NROW, tile=Tile(c, 1)) for c in range(NCOL)]
        def make_body(parity):
            def body(kvf, qf, of, st, ki, kt, kf):
                for p in range_(NQBLKS // 2):
                    qb_lo = 2 * p + parity
                    q = qf.acquire(1); ki(st)
                    for tb in range_(NTILES):
                        kv = kvf.acquire(1); kt(kv, q, st, qb_lo, tb); kvf.release(1)
                    o = of.acquire(1); kf(st, o); of.release(1); qf.release(1)
                    qb_hi = 63 - qb_lo
                    q = qf.acquire(1); ki(st)
                    for tb in range_(NTILES):
                        kv = kvf.acquire(1); kt(kv, q, st, qb_hi, tb); kvf.release(1)
                    o = of.acquire(1); kf(st, o); of.release(1); qf.release(1)
            return body
        workers = []
        for c in range(NCOL):
            for r in range(NROW):
                st = Buffer(st_ty, name=f"st_{c}_{r}")
                workers.append(Worker(make_body(r % 2), [kv1[c].cons(), q1[c][r].cons(), o1[c][r].prod(), st, k_init, k_tile, k_fin], tile=Tile(c, 2 + r), stack_size=0x1000, dynamic_objfifo_lowering=True))
        kv_hb = NTILES * KV_B; kv_len = 2 * kv_hb
        q_col = NQBLKS * NROW * Q_B; o_col = NQBLKS * NROW * O_B
        q_len = NCOL * q_col; o_len = NCOL * o_col
        def sequence(KVi, Qi, Oo, *hd):
            kvp, qp, oc = hd[:NCOL], hd[NCOL:2*NCOL], hd[2*NCOL:]
            tg = TaskGroup()
            for c in range(NCOL):
                kvh = 0 if c < 4 else 1
                kvp[c].fill(KVi, lin(kv_len, kvh * kv_hb, kv_hb), group=tg)
                qp[c].fill(Qi, lin(q_len, c * q_col, q_col), group=tg)
            for c in range(NCOL):
                oc[c].drain(Oo, lin(o_len, c * o_col, o_col), wait=True, group=tg)
            tg.finish()
        hd = [f.prod(tile=Tile(c, 0)) for c, f in enumerate(kv3)] + [f.prod(tile=Tile(c, 0)) for c, f in enumerate(q3)] + [f.cons(tile=Tile(c, 0)) for c, f in enumerate(o3)]
        rt = Runtime(sequence, [np.ndarray[(kv_len,), u8], np.ndarray[(q_len,), u8], np.ndarray[(o_len,), u8]] + hd)
        prog = Program(iron.get_current_device(), rt, workers=workers)
        attach(prog, workers[(NCOL - 1) * NROW], 7)
        return prog.resolve_program()

    elif kind == "dense_w8":
        # Exact Qwen4 dense_w8 KB=32 (CH=8, YS=2, P=2, NC=1, NW=8 -> 16 iters, egress on free S2MM col 0!)
        import dense_w8_design as D8D
        NCOL, NROW, RP, P, NC, NW, KB, CH, YS = 8, 4, 4, 2, 1, 8, 32, 8, 2
        A_OBJ, W_OBJ, Y_OBJ = D8D.sizes(KB)
        a_ty, aq_ty, w_ty, y_ty, i32 = np.ndarray[(A_OBJ,), u8], np.ndarray[(NROW * A_OBJ,), u8], np.ndarray[(W_OBJ,), u8], np.ndarray[(Y_OBJ,), u8], np.int32
        k_head = Kernel("w8_mac_h", obj_info["head"], [a_ty, w_ty, i32])
        k_body = Kernel("w8_mac",   obj_info["body"], [a_ty, w_ty, i32])
        k_tail = Kernel("w8_mac_t", obj_info["tail"], [a_ty, w_ty, y_ty])
        a3 = [ObjectFifo(aq_ty, depth=1, name=f"a3_{c}") for c in range(NCOL)]
        a1 = [a3[c].cons().split([r * A_OBJ for r in range(NROW)], obj_types=[a_ty] * NROW, names=[f"a1_{c}_{r}" for r in range(NROW)], depths=[1] * NROW, tile=Tile(c, 1)) for c in range(NCOL)]
        wc_ty = np.ndarray[(NW * W_OBJ,), u8]
        w3 = [ObjectFifo(wc_ty, depth=1, name=f"w3_{c}") for c in range(NCOL)]
        w1 = [w3[c].cons().split([0], obj_types=[w_ty], names=[f"w1_{c}"], depths=[2], tile=Tile(c, 1), repeat_counts=[P])[0] for c in range(NCOL)]
        RPJ = NROW // YS
        yh_ty = np.ndarray[(RPJ * Y_OBJ,), u8]
        y3s, y1 = [], {7: []}
        for h in range(YS):
            f = ObjectFifo(yh_ty, depth=2, name=f"y3_7_{h}")
            y3s.append((f, 7 - h))
            y1[7] += f.prod().join([r * Y_OBJ for r in range(RPJ)], obj_types=[y_ty] * RPJ, names=[f"y1_7_{h}_{r}" for r in range(RPJ)], depths=[2] * RPJ, tile=Tile(7 - h, 1))
        def make_body(role):
            def body(A, W, k):
                for _ in range_(NC * P):
                    a = A.acquire(1)
                    for _ in range_(NW):
                        w = W.acquire(1); k(a, w, role); W.release(1)
                    A.release(1)
            return body
        def tail(A, W, Y, k):
            for _ in range_(NC * P):
                a = A.acquire(1)
                for _ in range_(NW):
                    w = W.acquire(1); y = Y.acquire(1); k(a, w, y); Y.release(1); W.release(1)
                A.release(1)
        workers = []
        for r in range(NROW):
            row = []
            for c in range(NCOL):
                if c == 7:
                    wk = Worker(tail, [a1[c][r].cons(), w1[c].cons(), y1[c][r].prod(), k_tail], tile=Tile(c, 2 + r), stack_size=0x800, dynamic_objfifo_lowering=True)
                else:
                    wk = Worker(make_body(0 if c == 0 else 1), [a1[c][r].cons(), w1[c].cons(), k_head if c == 0 else k_body], tile=Tile(c, 2 + r), stack_size=0x800, dynamic_objfifo_lowering=True)
                row.append(wk)
            for w0, w_ in zip(row, row[1:]):
                CascadeFlow(w0, w_)
            workers += row
        acol = P * NROW * A_OBJ; a_len = NCOL * acol
        w_len = NCOL * NC * NW * W_OBJ
        ych = P * NW * RPJ * Y_OBJ; y_len = len(y3s) * ych
        def sequence(Ai, Wi, Yo, *hd):
            ap, wp, ycs = hd[:NCOL], hd[NCOL:2*NCOL], hd[2*NCOL:]
            tg = TaskGroup()
            for c in range(NCOL):
                wp[c].fill(Wi, lin(w_len, c * NW * W_OBJ, NW * W_OBJ), group=tg)
                ap[c].fill(Ai, lin(a_len, c * acol, acol), group=tg)
            for h, yc in enumerate(ycs):
                yc.drain(Yo, lin(y_len, h * ych, ych), wait=True, group=tg)
            tg.finish()
        hd = [f.prod(tile=Tile(c, 0)) for c, f in enumerate(a3)] + [f.prod(tile=Tile(c, 0)) for c, f in enumerate(w3)] + [f.cons(tile=Tile(col, 0)) for f, col in y3s]
        rt = Runtime(sequence, [np.ndarray[(a_len,), u8], np.ndarray[(w_len,), u8], np.ndarray[(y_len,), u8]] + hd)
        prog = Program(iron.get_current_device(), rt, workers=workers)
        attach(prog, workers[0], 0)
        return prog.resolve_program()

def design_traced(a: In, b: In, c: Out, tr: Out, *, tag: CompileTime[str]):
    return make_prog()

out_dir.mkdir(parents=True, exist_ok=True)
cwd = os.getcwd()
os.chdir(str(out_dir))
try:
    jit = iron.jit(design_traced, use_cache=False, aiecc_flags=["--reclaim-runtime-bds"])
    jit.specialize(tag=f"{kind}_{trace_mode}").compile(
        xclbin_path=str(out_dir / "final.xclbin"),
        inst_path=str(out_dir / "insts.bin"),
    )
finally:
    os.chdir(cwd)
for p in out_dir.rglob("input_with_addresses.mlir"):
    shutil.copy2(p, out_dir / "input_with_addresses.mlir"); break
target_elf = "elfs_main_core_0_2.elf" if kind == "dense_w8" else "elfs_main_core_6_2.elf"
for p in out_dir.rglob(target_elf):
    shutil.copy2(p, out_dir / "traced_core.elf"); break
print("BUILT_OK", out_dir)
'''
    if (out_dir / "final.xclbin").exists() and (out_dir / "traced_core.elf").exists() and (out_dir / "input_with_addresses.mlir").exists():
        print(f"  [cached] {out_dir.name}")
        return
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    res = subprocess.run(
        [sys.executable, "-c", code, kind, trace_mode, str(trace_size), str(out_dir), json.dumps(obj_info)],
        capture_output=True, text=True, env=dict(os.environ, PEANO_INSTALL_DIR=PEANO),
    )
    if res.returncode != 0:
        raise RuntimeError(f"Build {kind}_{trace_mode} failed:\n{(res.stdout + res.stderr)[-3500:]}")
    print(f"  [built] {out_dir.name} in {time.perf_counter() - t0:.1f}s")


def run_trace_and_parse(kind: str, trace_mode: str, bdir: Path, bo_sizes: Tuple[int, int, int], trace_size: int) -> dict:
    import pyxrt
    from aie.utils.trace.parse import parse_trace
    from elf_analyzer import build_pc_map
    from hw_trace_runner import parse_event_time_trace

    dev = pyxrt.device(0)
    xclbin = pyxrt.xclbin(str(bdir / "final.xclbin"))
    dev.register_xclbin(xclbin)
    ctx = pyxrt.hw_context(dev, xclbin.get_uuid())
    kern = pyxrt.kernel(ctx, "MLIR_AIE")
    insts = np.fromfile(str(bdir / "insts.bin"), dtype=np.uint32)

    bo_i = pyxrt.bo(dev, insts.nbytes, pyxrt.bo.flags.cacheable, kern.group_id(1))
    bo_i.write(insts.view(np.uint8), 0); bo_i.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)

    bos = []
    for idx, nb in enumerate(bo_sizes):
        b = pyxrt.bo(dev, nb, pyxrt.bo.flags.host_only, kern.group_id(3 + idx))
        b.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
        bos.append(b)
    bo_tr = pyxrt.bo(dev, trace_size, pyxrt.bo.flags.host_only, kern.group_id(6))
    tr_view = np.frombuffer(bo_tr.map(), dtype=np.uint32, count=trace_size // 4)

    def run_once():
        tr_view[:] = 0
        bo_tr.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
        r = kern(3, bo_i, len(insts), bos[0], bos[1], bos[2], bo_tr)
        assert r.wait() == pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED
        bo_tr.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)

    # 2 warmups (clear cold SMMU TLB faults!) then 1 clean capture
    run_once()
    run_once()
    t0 = time.perf_counter()
    run_once()
    wall_ms = (time.perf_counter() - t0) * 1e3
    trace_u32 = tr_view.copy()
    nz_words = int(np.count_nonzero(trace_u32))

    mlir_text = (bdir / "input_with_addresses.mlir").read_text()
    if trace_mode == "event_time":
        parsed = parse_event_time_trace(trace_u32, mlir_text)
        m = parsed["metrics"]
        print(
            f"  [EventTime {kind:8s}] nz={nz_words:6d} | wall={wall_ms:.3f}ms | span={m['core_span_cycles']:.0f} "
            f"| ACTIVE={m['core_active_cycles']:.0f} | LOCK={m['core_lock_stall_after_first_active']:.0f} "
            f"| MEM={m['core_memory_stall_cycles']:.0f} | VEC={m['core_instr_vector_cycles']:.0f}"
        )
        return dict(wall_ms=wall_ms, nz_words=nz_words, metrics=m)
    else:
        from hw_trace_runner import parse_event_pc_trace
        pc_res = parse_event_pc_trace(trace_u32, mlir_text, bdir / "traced_core.elf")
        print(
            f"  [EventPC   {kind:8s}] nz={nz_words:6d} | samples={pc_res['total_event_pc_samples']} "
            f"| totals={pc_res['totals_by_event']}"
        )
        for ev_k in ("top_active_pcs", "top_lock_stall_pcs", "top_memory_stall_pcs"):
            rows = pc_res.get(ev_k, [])
            if rows:
                print(f"    {ev_k}: " + ", ".join(f"{r['pc_hex']}({r['func'][:22]}:{r['pct']}%)" for r in rows[:4]))
        return dict(wall_ms=wall_ms, nz_words=nz_words, **pc_res)


def main():
    import build_merged_elf_v2 as BM2
    import dense_w8_design as D8D
    w8_c32 = BM2.build_compact_w8_objs(32)
    gdn_obj = str(V4_CACHE / "gdn_wy_v4.o")
    qsa_obj = str(Q4_CACHE / "merged_qsa_fa.o")

    A_O, W_O, Y_O = D8D.sizes(32)
    specs = [
        ("gdn_wy",   dict(obj=gdn_obj),  (7 * 1 * 4 * 8192, 7 * 1 * 4 * 4 * 2304, 7 * 1 * 4 * 4 * 2048), 2 * 1024 * 1024),
        ("qsa_fa",   dict(obj=qsa_obj),  (2 * 16 * 18432,   7 * 2 * 4 * 2304,     7 * 2 * 4 * 4096),     4 * 1024 * 1024),
        ("dense_w8", w8_c32,             (8 * 2 * 4 * A_O,  8 * 1 * 8 * W_O,      2 * 1 * 2 * 8 * 2 * Y_O), 2 * 1024 * 1024),
    ]

    summary = {}
    for kind, obj_info, bo_sz, tr_sz in specs:
        print(f"\n=== Tracing Real Qwen4 Kernel: {kind} ===")
        summary[kind] = {}
        for mode in ("event_time", "event_pc"):
            bdir = BUILD_DIR / f"{kind}_{mode}"
            _build_one_subproc(kind, mode, tr_sz, bdir, obj_info)
            summary[kind][mode] = run_trace_and_parse(kind, mode, bdir, bo_sz, tr_sz)

    out_path = RESULTS_DIR / "qwen4_hw_traces.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
