"""
design_builder.py — Builds all 5 XDNA2 (AIE2P) pipeline-regime IRON workloads
with optional synchronized multi-tile hardware tracing (EventTime across
ShimTile(0,0) + MemTile(0,1) + CoreMem(0,2) + CoreTile(0,2), OR EventPC on
CoreTile(0,2) for exact stall/instruction PC capture).

Run as a standalone subprocess (to keep mlir-aie isolated from Triton/mlir-air):
    python3 design_builder.py '{"workload": "W1_GEMM_COMPUTE", "trace_mode": "event_time", ...}' OUT_DIR

Workloads (all on cols 0..3 = 16 cores, trace egress on free col 7):
  1. W1_GEMM_COMPUTE   : 128x128x32 INT8 GEMM (4-acc pipelined), depth=2 ping-pong -> Compute-bound
  2. W2_GEMM_SINGLEBUF : Exact same kernel & shape, depth=1 single-buffer         -> Lock-Stall bound
  3. W3_GEMM_BAD_SCHED : Exact same shape, depth=2, 1-acc un-pipelined kernel     -> VLIW RAW-NOP bound
  4. W4_MOE_W4_UNPACK  : W4A8 on-the-fly INT4 unpack + MAC, depth=2               -> VLIW unpack/MV contention
  5. W5_ELEM_DMA_BOUND : Streaming bf16 y = x*w + w, TILE=2048 split, depth=2     -> DDR/Shim/Stream DMA-bound
"""

import json
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

NCOL = 4
NROW = 3  # 3 rows (rows 2..4) leaves 1 free South switchbox port per col for 2D broadcast + 4-unit trace routing
EGRESS_SHIM_COL = 7  # Completely unused by compute cols 0..3 -> zero trace contention


def _build_gemm_program(
    *,
    kernel_sym: str,
    obj_path: str,
    k_iters: int,
    fifo_depth: int,
    b_int4: bool,
    trace_mode: str,
    trace_size: int,
):
    import aie.iron as iron
    from aie.dialects.aie import TraceMode
    from aie.helpers.taplib import TensorAccessPattern
    from aie.iron import Kernel, ObjectFifo, Program, Runtime, Worker
    from aie.iron.controlflow import range_
    from aie.iron.device import Tile
    from aie.utils.trace.events import (
        CoreEvent,
        MemEvent,
        MemTileEvent,
        ShimTileEvent,
    )

    # Tile dimensions per core: C[128x128 int16] += A[128x32 int8] * B[32x128 int8/int4]
    A_BYTES = 128 * 32          # 4096 B
    B_BYTES = 2048 if b_int4 else (32 * 128)  # 2048 B (int4) or 4096 B (int8)
    C_ELEMS = 128 * 128         # 16384 int16 = 32768 B

    a_ty = np.ndarray[(A_BYTES,), np.dtype[np.int8]]
    b_ty = np.ndarray[(B_BYTES,), np.dtype[np.uint8 if b_int4 else np.int8]]
    c_ty = np.ndarray[(C_ELEMS,), np.dtype[np.int16]]
    c_quad_ty = np.ndarray[(NROW * C_ELEMS,), np.dtype[np.int16]]

    k_zero = Kernel("zero_c_i16", obj_path, [c_ty])
    k_gemm = Kernel(kernel_sym, obj_path, [a_ty, b_ty, c_ty])

    # Explicit placed tiles so we can attach Shim/MemTile/Core traces cleanly
    shim_tiles = [Tile(c, 0) for c in range(NCOL)]
    mem_tiles = [Tile(c, 1) for c in range(NCOL)]
    core_tiles = [[Tile(c, 2 + r) for r in range(NROW)] for c in range(NCOL)]

    # 2D broadcast mesh:
    # - A_r (for row r=0..3): Shim(r,0) -> MemTile(r,1) -> broadcast to cores (0..3, 2+r)
    # - B_c (for col c=0..3): Shim(c,0) -> MemTile(c,1) -> broadcast to cores (c, 2..5)
    # - C_c (for col c=0..3): 4 cores (c, 2..5) -> join in MemTile(c,1) -> Shim(c,0)
    a3 = [ObjectFifo(a_ty, depth=fifo_depth, name=f"a3_{r}") for r in range(NROW)]
    a1 = [
        a3[r].cons().forward(obj_type=a_ty, depth=fifo_depth, name=f"a1_{r}", tile=mem_tiles[r])
        for r in range(NROW)
    ]

    b3 = [ObjectFifo(b_ty, depth=fifo_depth, name=f"b3_{c}") for c in range(NCOL)]
    b1 = [
        b3[c].cons().forward(obj_type=b_ty, depth=fifo_depth, name=f"b1_{c}", tile=mem_tiles[c])
        for c in range(NCOL)
    ]

    c3 = [ObjectFifo(c_quad_ty, depth=1, name=f"c3_{c}") for c in range(NCOL)]
    c1 = [
        c3[c]
        .prod()
        .join(
            [r * C_ELEMS for r in range(NROW)],
            obj_types=[c_ty] * NROW,
            names=[f"c1_{c}_{r}" for r in range(NROW)],
            depths=[1] * NROW,
            tile=mem_tiles[c],
        )
        for c in range(NCOL)
    ]

    def worker_body(af, bf, cf, kz, kg):
        c_buf = cf.acquire(1)
        kz(c_buf)
        for _ in range_(k_iters):
            a_buf = af.acquire(1)
            b_buf = bf.acquire(1)
            kg(a_buf, b_buf, c_buf)
            af.release(1)
            bf.release(1)
        cf.release(1)

    workers = [
        Worker(
            worker_body,
            [a1[r].cons(), b1[c].cons(), c1[c][r].prod(), k_zero, k_gemm],
            tile=core_tiles[c][r],
        )
        for c in range(NCOL)
        for r in range(NROW)
    ]

    a_row_len = k_iters * A_BYTES
    b_col_len = k_iters * B_BYTES
    c_col_len = NROW * C_ELEMS
    a_tot = NROW * a_row_len
    b_tot = NCOL * b_col_len
    c_tot = NCOL * c_col_len

    def run_1d(length, offset, n):
        return TensorAccessPattern(
            (length,), offset=offset, sizes=[1, 1, 1, n], strides=[0, 0, 0, 1]
        )

    def sequence(A_ddr, B_ddr, C_ddr, *hd):
        a_h = hd[:NROW]
        b_h = hd[NROW : NROW + NCOL]
        c_h = hd[NROW + NCOL :]
        for r in range(NROW):
            a_h[r].fill(A_ddr, run_1d(a_tot, r * a_row_len, a_row_len))
        for c in range(NCOL):
            b_h[c].fill(B_ddr, run_1d(b_tot, c * b_col_len, b_col_len))
        for c in range(NCOL):
            c_h[c].drain(C_ddr, run_1d(c_tot, c * c_col_len, c_col_len), wait=True)

    hd = (
        [a3[r].prod(tile=shim_tiles[r]) for r in range(NROW)]
        + [b3[c].prod(tile=shim_tiles[c]) for c in range(NCOL)]
        + [c3[c].cons(tile=shim_tiles[c]) for c in range(NCOL)]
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
    )
    return prog.resolve_program()


def _build_elem_program(
    *,
    obj_path: str,
    iters: int,
    tile_elems: int,
    fifo_depth: int,
    trace_mode: str,
    trace_size: int,
):
    from ml_dtypes import bfloat16
    import aie.iron as iron
    from aie.helpers.taplib import TensorAccessPattern
    from aie.iron import Kernel, ObjectFifo, Program, Runtime, Worker
    from aie.iron.controlflow import range_
    from aie.iron.device import Tile

    bf = np.dtype[bfloat16]
    tile_ty = np.ndarray[(tile_elems,), bf]
    quad_ty = np.ndarray[(NROW * tile_elems,), bf]
    kernel = Kernel("elem_mul_add_bf16", obj_path, [tile_ty, tile_ty, tile_ty])

    shim_tiles = [Tile(c, 0) for c in range(NCOL)]
    mem_tiles = [Tile(c, 1) for c in range(NCOL)]
    core_tiles = [[Tile(c, 2 + r) for r in range(NROW)] for c in range(NCOL)]

    x3 = [ObjectFifo(quad_ty, depth=fifo_depth, name=f"x3_{c}") for c in range(NCOL)]
    x1 = [
        x3[c]
        .cons()
        .split(
            [r * tile_elems for r in range(NROW)],
            obj_types=[tile_ty] * NROW,
            names=[f"x1_{c}_{r}" for r in range(NROW)],
            depths=[fifo_depth] * NROW,
            tile=mem_tiles[c],
        )
        for c in range(NCOL)
    ]
    w3 = [ObjectFifo(tile_ty, depth=1, name=f"w3_{c}") for c in range(NCOL)]
    w1 = [
        w3[c].cons().forward(obj_type=tile_ty, depth=1, name=f"w1_{c}", tile=mem_tiles[c])
        for c in range(NCOL)
    ]
    y3 = [ObjectFifo(quad_ty, depth=fifo_depth, name=f"y3_{c}") for c in range(NCOL)]
    y1 = [
        y3[c]
        .prod()
        .join(
            [r * tile_elems for r in range(NROW)],
            obj_types=[tile_ty] * NROW,
            names=[f"y1_{c}_{r}" for r in range(NROW)],
            depths=[fifo_depth] * NROW,
            tile=mem_tiles[c],
        )
        for c in range(NCOL)
    ]

    def body(xf, wf, yf, k):
        w = wf.acquire(1)
        for _ in range_(iters):
            x = xf.acquire(1)
            y = yf.acquire(1)
            k(x, w, y)
            xf.release(1)
            yf.release(1)
        wf.release(1)

    workers = [
        Worker(
            body,
            [x1[c][r].cons(), w1[c].cons(), y1[c][r].prod(), kernel],
            tile=core_tiles[c][r],
        )
        for c in range(NCOL)
        for r in range(NROW)
    ]

    col_len = iters * NROW * tile_elems
    xy_tot = NCOL * col_len
    w_tot = NCOL * tile_elems

    def run_1d(length, offset, n):
        return TensorAccessPattern(
            (length,), offset=offset, sizes=[1, 1, 1, n], strides=[0, 0, 0, 1]
        )

    def sequence(X, W, Y, *hd):
        xs = hd[:NCOL]
        ws = hd[NCOL : 2 * NCOL]
        ys = hd[2 * NCOL :]
        for c in range(NCOL):
            ws[c].fill(W, run_1d(w_tot, c * tile_elems, tile_elems))
            xs[c].fill(X, run_1d(xy_tot, c * col_len, col_len))
        for c in range(NCOL):
            ys[c].drain(Y, run_1d(xy_tot, c * col_len, col_len), wait=True)

    hd = (
        [x3[c].prod(tile=shim_tiles[c]) for c in range(NCOL)]
        + [w3[c].prod(tile=shim_tiles[c]) for c in range(NCOL)]
        + [y3[c].cons(tile=shim_tiles[c]) for c in range(NCOL)]
    )
    rt = Runtime(
        sequence,
        [np.ndarray[(xy_tot,), bf], np.ndarray[(w_tot,), bf], np.ndarray[(xy_tot,), bf]] + hd,
    )
    prog = Program(iron.get_current_device(), rt, workers=workers)
    _attach_trace(
        prog, trace_mode, trace_size,
        workers[0],
        x1[0][0]._prod.endpoint.tile,
        x3[0]._prod.endpoint.tile,
    )
    return prog.resolve_program()


def _attach_trace(prog, trace_mode: str, trace_size: int, worker0, mem_tile0, shim_tile0):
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
        # Full 4-unit end-to-end synchronized pipeline trace on col 0:
        # CoreTile(0,2) + CoreMem(0,2) + MemTile(0,1) + ShimTile(0,0) -> egress Shim(7,0)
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
            egress_shim_col=EGRESS_SHIM_COL,
            core_trace_mode=TraceMode.EventTime,
        )
    elif trace_mode == "event_pc":
        # Hardware PC capture on CoreTile(0,2) for exact stall & instruction PC attribution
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
            egress_shim_col=EGRESS_SHIM_COL,
            core_trace_mode=TraceMode.EventPC,
        )
    else:
        raise ValueError(f"Unknown trace_mode: {trace_mode}")


def build(params: dict, out_dir: str):
    import aie.iron as iron
    from aie.iron import CompileTime, In, Out

    workload = params["workload"]
    trace_mode = params.get("trace_mode", "none")
    trace_size = int(params.get("trace_size", 0))
    obj_path = params["obj"]
    iters = int(params.get("iters", 16))
    tile_elems = int(params.get("tile_elems", 2048))

    def _make_prog():
        if workload == "W1_GEMM_COMPUTE":
            return _build_gemm_program(
                kernel_sym="gemm_i8_opt", obj_path=obj_path, k_iters=iters,
                fifo_depth=2, b_int4=False, trace_mode=trace_mode, trace_size=trace_size,
            )
        elif workload == "W2_GEMM_SINGLEBUF":
            return _build_gemm_program(
                kernel_sym="gemm_i8_opt", obj_path=obj_path, k_iters=iters,
                fifo_depth=1, b_int4=False, trace_mode=trace_mode, trace_size=trace_size,
            )
        elif workload == "W3_GEMM_BAD_SCHED":
            return _build_gemm_program(
                kernel_sym="gemm_i8_bad", obj_path=obj_path, k_iters=iters,
                fifo_depth=2, b_int4=False, trace_mode=trace_mode, trace_size=trace_size,
            )
        elif workload == "W4_MOE_W4_UNPACK":
            return _build_gemm_program(
                kernel_sym="gemm_w4_unpack", obj_path=obj_path, k_iters=iters,
                fifo_depth=2, b_int4=True, trace_mode=trace_mode, trace_size=trace_size,
            )
        elif workload == "W5_ELEM_DMA_BOUND":
            return _build_elem_program(
                obj_path=obj_path, iters=iters, tile_elems=tile_elems,
                fifo_depth=2, trace_mode=trace_mode, trace_size=trace_size,
            )
        else:
            raise ValueError(f"Unknown workload: {workload}")

    if trace_mode != "none" and trace_size > 0:
        def design_traced(
            a_in: In, b_in: In, c_out: Out, trace_out: Out,
            *, tag: CompileTime[str],
        ):
            return _make_prog()
        design_fn = design_traced
    else:
        def design_plain(
            a_in: In, b_in: In, c_out: Out,
            *, tag: CompileTime[str],
        ):
            return _make_prog()
        design_fn = design_plain

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fn = iron.jit(design_fn, use_cache=False, aiecc_flags=["--reclaim-runtime-bds"])
    spec = fn.specialize(tag=f"{workload}_{trace_mode}_{iters}")

    # Save top-level MLIR (contains aie.trace config needed by parse_trace)
    n_rt_args = 4 if (trace_mode != "none" and trace_size > 0) else 3
    mlir_text = spec.as_mlir(*([None] * n_rt_args))
    (out / "design.mlir").write_text(mlir_text)

    xclbin_path = out / "final.xclbin"
    inst_path = out / "insts.bin"
    spec.compile(xclbin_path=str(xclbin_path), inst_path=str(inst_path))

    # Locate input_with_addresses.mlir and core(0,2) ELF inside final.prj/
    prj_dir = out / "final.prj"
    if prj_dir.exists():
        iwa = prj_dir / "input_with_addresses.mlir"
        if iwa.exists():
            shutil.copy2(iwa, out / "input_with_addresses.mlir")
        for elf in sorted(prj_dir.rglob("*core_0_2*.elf")):
            shutil.copy2(elf, out / "main_core_0_2.elf")
            break
    print(f"BUILT {workload} ({trace_mode}, iters={iters}) -> {out}")


if __name__ == "__main__":
    build(json.loads(sys.argv[1]), sys.argv[2])
