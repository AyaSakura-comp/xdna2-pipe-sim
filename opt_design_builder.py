"""
opt_design_builder.py — Flexible IRON Design Builder for Rewritten AIE2P GEMM Kernels.
Supports arbitrary (M_t, N_t, K_t, n_cols, n_rows, k_iters, b_int4, first_sym, acc_sym),
optional `depth_c=2` / bank separation, and synchronized 4-unit EventTime / EventPC tracing!

Run as subprocess:
    python3 opt_design_builder.py '<json_params>' OUT_DIR
"""

import json
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def _attach_trace(prog, trace_mode, trace_size, worker0, mem_tile0, shim_tile0, egress_col):
    if trace_mode == "none" or trace_size <= 0:
        return
    from aie.dialects.aie import TraceMode
    from aie.utils.trace.events import (
        CoreEvent,
        MemEvent,
        MemTileEvent,
        ShimTileEvent,
    )

    if trace_mode == "event_time":
        coretile_events = [
            CoreEvent.ACTIVE,
            CoreEvent.INSTR_VECTOR,
            CoreEvent.INSTR_LOAD,
            CoreEvent.INSTR_STORE,
            CoreEvent.LOCK_STALL,
            CoreEvent.MEMORY_STALL,
            CoreEvent.INSTR_LOCK_ACQUIRE_REQ,
            CoreEvent.INSTR_LOCK_RELEASE_REQ,
        ]
        coremem_events = [
            MemEvent.DMA_S2MM_0_START_TASK,
            MemEvent.DMA_S2MM_0_FINISHED_BD,
            MemEvent.DMA_S2MM_0_STALLED_LOCK,
            MemEvent.DMA_S2MM_1_FINISHED_BD,
            MemEvent.DMA_MM2S_0_START_TASK,
            MemEvent.DMA_MM2S_0_FINISHED_BD,
            MemEvent.CONFLICT_DM_BANK_0,
            MemEvent.CONFLICT_DM_BANK_1,
        ]
        memtile_events = [
            MemTileEvent.DMA_S2MM_SEL0_START_TASK,
            MemTileEvent.DMA_S2MM_SEL0_FINISHED_BD,
            MemTileEvent.DMA_S2MM_SEL0_STALLED_LOCK,
            MemTileEvent.DMA_MM2S_SEL0_START_TASK,
            MemTileEvent.DMA_MM2S_SEL0_FINISHED_BD,
            MemTileEvent.DMA_MM2S_SEL0_STREAM_BACKPRESSURE,
            MemTileEvent.DMA_MM2S_SEL0_STALLED_LOCK,
            MemTileEvent.CONFLICT_DM_BANK_0,
        ]
        shimtile_events = [
            ShimTileEvent.DMA_MM2S_0_START_TASK,
            ShimTileEvent.DMA_MM2S_0_FINISHED_BD,
            ShimTileEvent.DMA_MM2S_0_STREAM_BACKPRESSURE,
            ShimTileEvent.DMA_MM2S_1_START_TASK,
            ShimTileEvent.DMA_MM2S_1_FINISHED_BD,
            ShimTileEvent.DMA_S2MM_0_START_TASK,
            ShimTileEvent.DMA_S2MM_0_FINISHED_BD,
            ShimTileEvent.DMA_S2MM_0_MEMORY_BACKPRESSURE,
        ]
        prog.enable_trace(
            trace_size=trace_size,
            workers=[
                worker0,
                SimpleNamespace(tile=mem_tile0),
                SimpleNamespace(tile=shim_tile0),
            ],
            reuse_output_buffer=False,
            coretile_events=coretile_events,
            coremem_events=coremem_events,
            memtile_events=memtile_events,
            shimtile_events=shimtile_events,
            egress_shim_col=egress_col,
            core_trace_mode=TraceMode.EventTime,
        )
    elif trace_mode == "event_pc":
        coretile_events = [
            CoreEvent.LOCK_STALL,
            CoreEvent.MEMORY_STALL,
            CoreEvent.INSTR_VECTOR,
            CoreEvent.INSTR_LOAD,
            CoreEvent.INSTR_STORE,
            CoreEvent.INSTR_LOCK_ACQUIRE_REQ,
            CoreEvent.INSTR_LOCK_RELEASE_REQ,
            CoreEvent.ACTIVE,
        ]
        prog.enable_trace(
            trace_size=trace_size,
            workers=[worker0],
            reuse_output_buffer=False,
            coretile_events=coretile_events,
            coremem_events=None,
            egress_shim_col=egress_col,
            core_trace_mode=TraceMode.EventPC,
        )


def _build_opt_gemm(params):
    import aie.iron as iron
    from aie.helpers.taplib import TensorAccessPattern
    from aie.iron import Buffer, Kernel, ObjectFifo, Program, Runtime, Worker
    from aie.iron.controlflow import range_
    from aie.iron.device import Tile

    m_t = int(params["m_t"])
    n_t = int(params["n_t"])
    k_t = int(params["k_t"])
    k_iters = int(params["k_iters"])
    n_cols = int(params["n_cols"])
    n_rows = int(params["n_rows"])
    b_int4 = bool(params.get("b_int4", False))
    fifo_depth = int(params.get("fifo_depth", 2))
    obj_path = params["obj"]
    first_sym = params["first_sym"]
    acc_sym = params["acc_sym"]
    trace_mode = params.get("trace_mode", "none")
    trace_size = int(params.get("trace_size", 0))
    egress_col = int(params.get("egress_col", 7))
    swap_fifo_order = bool(params.get("swap_fifo_order", False))
    b_scratch_bytes = int(params.get("b_scratch_bytes", 0))
    b_scratch_bank = params.get("b_scratch_bank", None)

    a_bytes = m_t * k_t
    b_bytes = (k_t * n_t) // 2 if b_int4 else (k_t * n_t)
    c_elems = m_t * n_t

    a_ty = np.ndarray[(a_bytes,), np.dtype[np.int8]]
    b_ty = np.ndarray[(b_bytes,), np.dtype[np.uint8 if b_int4 else np.int8]]
    c_ty = np.ndarray[(c_elems,), np.dtype[np.int16]]
    c_col_ty = np.ndarray[(n_rows * c_elems,), np.dtype[np.int16]]

    if b_scratch_bytes > 0:
        s_ty = np.ndarray[(b_scratch_bytes,), np.dtype[np.int8]]
        k_first = Kernel(first_sym, obj_path, [a_ty, b_ty, c_ty, s_ty])
        k_acc = Kernel(acc_sym, obj_path, [a_ty, b_ty, c_ty, s_ty])
    else:
        s_ty = None
        k_first = Kernel(first_sym, obj_path, [a_ty, b_ty, c_ty])
        k_acc = Kernel(acc_sym, obj_path, [a_ty, b_ty, c_ty])

    shim_tiles = [Tile(c, 0) for c in range(n_cols)]
    mem_tiles = [Tile(c, 1) for c in range(n_cols)]
    core_tiles = [[Tile(c, 2 + r) for r in range(n_rows)] for c in range(n_cols)]

    # Note: for n_cols <= 7 and n_rows <= 3 (or 4 without trace), 2D broadcast:
    # A_r enters Shim(r, 0) -> MemTile(r, 1) -> broadcast horizontally to cols 0..n_cols-1 on row 2+r
    # B_c enters Shim(c, 0) -> MemTile(c, 1) -> broadcast vertically to rows 2..2+n_rows-1 on col c
    # C_c joins n_rows cores on col c -> MemTile(c, 1) -> Shim(c, 0)
    def _mk_a():
        a3_ = [ObjectFifo(a_ty, depth=fifo_depth, name=f"a3_{r}") for r in range(n_rows)]
        a1_ = [
            a3_[r].cons().forward(obj_type=a_ty, depth=fifo_depth, name=f"a1_{r}", tile=mem_tiles[r])
            for r in range(n_rows)
        ]
        return a3_, a1_

    def _mk_b():
        b3_ = [ObjectFifo(b_ty, depth=fifo_depth, name=f"b3_{c}") for c in range(n_cols)]
        b1_ = [
            b3_[c].cons().forward(obj_type=b_ty, depth=fifo_depth, name=f"b1_{c}", tile=mem_tiles[c])
            for c in range(n_cols)
        ]
        return b3_, b1_

    def _mk_c():
        c3_ = [ObjectFifo(c_col_ty, depth=1, name=f"c3_{c}") for c in range(n_cols)]
        c1_ = [
            c3_[c]
            .prod()
            .join(
                [r * c_elems for r in range(n_rows)],
                obj_types=[c_ty] * n_rows,
                names=[f"c1_{c}_{r}" for r in range(n_rows)],
                depths=[1] * n_rows,
                tile=mem_tiles[c],
            )
            for c in range(n_cols)
        ]
        return c3_, c1_

    if swap_fifo_order:
        # Allocate C first, then A, then B (or shift bank placement away from Bank 0 where static b_unp lives!)
        c3, c1 = _mk_c()
        b3, b1 = _mk_b()
        a3, a1 = _mk_a()
    else:
        a3, a1 = _mk_a()
        b3, b1 = _mk_b()
        c3, c1 = _mk_c()

    if b_scratch_bytes > 0:
        def worker_body_s(af, bf, cf, sb, kf, ka):
            c_buf = cf.acquire(1)
            a0 = af.acquire(1)
            b0 = bf.acquire(1)
            kf(a0, b0, c_buf, sb)
            af.release(1)
            bf.release(1)
            if k_iters > 1:
                for _ in range_(k_iters - 1):
                    a_buf = af.acquire(1)
                    b_buf = bf.acquire(1)
                    ka(a_buf, b_buf, c_buf, sb)
                    af.release(1)
                    bf.release(1)
            cf.release(1)

        workers = [
            Worker(
                worker_body_s,
                [
                    a1[r].cons(),
                    b1[c].cons(),
                    c1[c][r].prod(),
                    Buffer(
                        type=s_ty,
                        name=f"b_scratch_{c}_{r}",
                        tile=core_tiles[c][r],
                        mem_bank=b_scratch_bank,
                    ),
                    k_first,
                    k_acc,
                ],
                tile=core_tiles[c][r],
            )
            for c in range(n_cols)
            for r in range(n_rows)
        ]
    else:
        def worker_body(af, bf, cf, kf, ka):
            c_buf = cf.acquire(1)
            # Iter 0: first_k (uses m.mul directly -> skips zero_c completely!)
            a0 = af.acquire(1)
            b0 = bf.acquire(1)
            kf(a0, b0, c_buf)
            af.release(1)
            bf.release(1)
            # Iters 1..k_iters-1: accumulate into C
            if k_iters > 1:
                for _ in range_(k_iters - 1):
                    a_buf = af.acquire(1)
                    b_buf = bf.acquire(1)
                    ka(a_buf, b_buf, c_buf)
                    af.release(1)
                    bf.release(1)
            cf.release(1)

        workers = [
            Worker(
                worker_body,
                [a1[r].cons(), b1[c].cons(), c1[c][r].prod(), k_first, k_acc],
                tile=core_tiles[c][r],
            )
            for c in range(n_cols)
            for r in range(n_rows)
        ]

    a_row_len = k_iters * a_bytes
    b_col_len = k_iters * b_bytes
    c_col_len = n_rows * c_elems
    a_tot = n_rows * a_row_len
    b_tot = n_cols * b_col_len
    c_tot = n_cols * c_col_len

    def run_1d(length, offset, n):
        return TensorAccessPattern(
            (length,), offset=offset, sizes=[1, 1, 1, n], strides=[0, 0, 0, 1]
        )

    def sequence(A_ddr, B_ddr, C_ddr, *hd):
        a_h = hd[:n_rows]
        b_h = hd[n_rows : n_rows + n_cols]
        c_h = hd[n_rows + n_cols :]
        # Interleave A and B launches so col 0's B[0] starts right after A[0] (cuts startup stagger stall!)
        if params.get("interleave_ab_launch", False):
            for i in range(max(n_rows, n_cols)):
                if i < n_rows:
                    a_h[i].fill(A_ddr, run_1d(a_tot, i * a_row_len, a_row_len))
                if i < n_cols:
                    b_h[i].fill(B_ddr, run_1d(b_tot, i * b_col_len, b_col_len))
        else:
            for r in range(n_rows):
                a_h[r].fill(A_ddr, run_1d(a_tot, r * a_row_len, a_row_len))
            for c in range(n_cols):
                b_h[c].fill(B_ddr, run_1d(b_tot, c * b_col_len, b_col_len))
        for c in range(n_cols):
            c_h[c].drain(C_ddr, run_1d(c_tot, c * c_col_len, c_col_len), wait=True)

    hd = (
        [a3[r].prod(tile=shim_tiles[r]) for r in range(n_rows)]
        + [b3[c].prod(tile=shim_tiles[c]) for c in range(n_cols)]
        + [c3[c].cons(tile=shim_tiles[c]) for c in range(n_cols)]
    )
    a_ddr_ty = np.ndarray[(a_tot,), np.dtype[np.int8]]
    b_ddr_ty = np.ndarray[(b_tot,), np.dtype[np.uint8 if b_int4 else np.int8]]
    c_ddr_ty = np.ndarray[(c_tot,), np.dtype[np.int16]]
    rt = Runtime(sequence, [a_ddr_ty, b_ddr_ty, c_ddr_ty] + hd)

    prog = Program(iron.get_current_device(), rt, workers=workers)
    _attach_trace(
        prog, trace_mode, trace_size,
        workers[0],
        a1[0]._prod.endpoint.tile,
        a3[0]._prod.endpoint.tile,
        egress_col,
    )
    return prog.resolve_program()


def build(params, out_dir):
    import aie.iron as iron
    from aie.iron import CompileTime, In, Out

    trace_mode = params.get("trace_mode", "none")
    trace_size = int(params.get("trace_size", 0))

    if trace_mode != "none" and trace_size > 0:
        def design_traced(a_in: In, b_in: In, c_out: Out, trace_out: Out, *, tag: CompileTime[str]):
            return _build_opt_gemm(params)
        design_fn = design_traced
        n_args = 4
    else:
        def design_plain(a_in: In, b_in: In, c_out: Out, *, tag: CompileTime[str]):
            return _build_opt_gemm(params)
        design_fn = design_plain
        n_args = 3

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fn = iron.jit(design_fn, use_cache=False, aiecc_flags=["--reclaim-runtime-bds"])
    spec = fn.specialize(tag=params["tag"])
    (out / "design.mlir").write_text(spec.as_mlir(*([None] * n_args)))
    spec.compile(xclbin_path=str(out / "final.xclbin"), inst_path=str(out / "insts.bin"))

    prj_dir = out / "final.prj"
    if prj_dir.exists():
        iwa = prj_dir / "input_with_addresses.mlir"
        if iwa.exists():
            shutil.copy2(iwa, out / "input_with_addresses.mlir")
        for elf in sorted(prj_dir.rglob("*core_0_2*.elf")):
            shutil.copy2(elf, out / "main_core_0_2.elf")
            break
    print(f"BUILT {params['tag']} -> {out}")


if __name__ == "__main__":
    build(json.loads(sys.argv[1]), sys.argv[2])
