"""
pipeline_sim.py — Cycle-Accurate Discrete-Event DMA-to-Engine-to-DMA Simulator
and 5-Stage Hierarchical Roofline Model for AMD XDNA2 (AIE2P / Strix Halo).

Models the full internal dataflow & instruction pipeline:
  Host DDR <-> Shim DMA (MM2S/S2MM) <-> AXI4-Stream Switch <-> MemTile L2 (512 KB)
           <-> AXI4-Stream Switch <-> Core Tile DMA (64 KB L1, 8 banks)
           <-> Semaphore Lock Handshake (acq/rel) <-> Core VLIW 7-Slot Exposed Pipeline

Directly consumes:
  - Verified AIE2P hardware & TableGen specs (spec_db.py)
  - Real compiled Peano ELF VLIW/ZLOOP analysis (elf_analyzer.py)
  - Real MLIR-AIE buffer/bank/lock/DMA topology (mlir_parser.py)
"""

from __future__ import annotations

import dataclasses
from typing import Dict, List, Optional, Tuple

from elf_analyzer import FunctionProfile
from spec_db import XDNA2ArchSpec


@dataclasses.dataclass
class OperandStream:
    """Describes one logical input or output FIFO feeding/draining a core."""
    name: str
    direction: str                 # "in" (DDR->Shim->MemTile->Core) or "out" (Core->MemTile->Shim->DDR)
    bytes_per_core_iter: int       # Bytes transferred per core per iteration (or once if stationary)
    mode: str = "split"            # "split" (4 cores x bytes on MemTile), "broadcast" (1x -> 4 cores), "direct" (no MemTile)
    depth_l2: int = 2              # MemTile ObjectFifo depth (1=single-buf, 2=ping-pong)
    depth_l1: int = 2              # Core L1 ObjectFifo depth (1=single-buf, 2=ping-pong)
    stationary: bool = False       # True if loaded once before loop and held for all iters
    every_n_iters: int = 1         # Transfer cadence (1 = every iter; K_iters = once per output tile!)
    banks_l1: Tuple[int, ...] = (0, 1)  # L1 SRAM bank IDs assigned to ping/pong buffers (from MLIR!)
    acq_pc: Optional[int] = None   # Core ELF PC of `acq` instruction for this operand
    lock_id: Optional[int] = None
    shim_task_order: int = 0       # Sequence order in runtime_sequence (for Shim uC config stagger)
    n_shim_streams: Optional[int] = None  # Number of Shim streams across array (defaults to wl.n_cols)


@dataclasses.dataclass
class WorkloadSimSpec:
    name: str
    n_cols: int                    # Active columns (1..8)
    n_rows_per_col: int            # Active cores per column (1..4)
    n_iters: int                   # Total core kernel invocations per launch
    macs_per_core_iter: int        # Productive MACs per core invocation (2*MAC = FLOPs/OPs)
    dtype: str                     # "int8", "bfp16", "bf16"
    operands: List[OperandStream]
    kernel_profile: FunctionProfile
    wrapper_cycles_per_iter: int = 16  # Outer-loop `main` lock/branch/call overhead per iter (from ELF `main`)
    epilogue_cycles: int = 0           # e.g. `zero_c_i16` wraparound active cycles inside core execution window
    wraparound_out_op: Optional[str] = None  # Output op acquired on `while(1)` wraparound before epilogue
    dual_load_operands: Optional[Tuple[str, str]] = None  # Pair of operands read by simultaneous vlda+vldb
    kernel_start_pc: int = 0
    wrapper_acq_pcs: Dict[str, int] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class TimelineSpan:
    track: str                     # e.g. "Shim_MM2S", "MemTile_S2MM", "CoreDMA_S2MM", "Core_ACTIVE", "Core_LOCK_STALL"
    label: str
    start_cyc: float
    end_cyc: float
    meta: dict = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class SimResult:
    name: str
    f_core_ghz: float
    total_cycles: float
    core_finish_cycles: float
    total_us_array: float
    total_us_e2e_xclbin: float
    # Core cycle breakdown (directly comparable to CoreEventAIE2P HW trace!)
    core_active_cycles: float
    core_vmac_cycles: float
    core_vec_cycles: float
    core_load_cycles: float
    core_store_cycles: float
    core_nop_cycles: float
    core_lock_stall_cycles: float
    core_startup_lock_stall: float
    core_steady_in_lock_stall: float
    core_steady_out_lock_stall: float
    core_mem_stall_cycles: float
    # DMA & pipeline metrics (directly comparable to Shim/MemTile/CoreMem HW traces!)
    pipeline_fill_cycles: float
    pipeline_drain_cycles: float
    shim_mm2s_active_cycles: float
    shim_s2mm_active_cycles: float
    core_dma_s2mm_active_cycles: float
    core_dma_mm2s_active_cycles: float
    total_ddr_read_bytes: int
    total_ddr_write_bytes: int
    # Throughput & 5-Stage Roofline
    achieved_tops: float
    achieved_ddr_read_gbs: float
    achieved_ddr_write_gbs: float
    achieved_ddr_total_gbs: float
    arithmetic_intensity_ops_per_byte: float
    roofline_stages: List[dict]
    primary_bottleneck: str
    secondary_bottleneck: str
    # Instruction-level & Lock-level bottleneck attribution
    stall_attributions: List[dict]
    instruction_hotspots: List[dict]
    vliw_slot_utilization: Dict[str, float]
    timeline: List[TimelineSpan]


def _ddr_stream_bytes_for_col(op: OperandStream, n_rows: int) -> int:
    if op.mode == "split":
        return op.bytes_per_core_iter * n_rows
    return op.bytes_per_core_iter  # broadcast or direct (1x into column!)


def compute_5stage_roofline(
    wl: WorkloadSimSpec,
    spec: XDNA2ArchSpec,
) -> Tuple[List[dict], str, str]:
    """
    Evaluate all 5 hardware stages of the XDNA2 DMA-to-Engine-to-DMA pipeline independently
    and rank them by cycle floor to identify exact Primary & Secondary bottlenecks.
    """
    n_cores = wl.n_cols * wl.n_rows_per_col
    total_macs = n_cores * wl.n_iters * wl.macs_per_core_iter
    total_ops = total_macs * 2.0  # 1 MAC = 2 ops (mul + add)

    # Exact DDR & Stream bytes across full array
    ddr_read_bytes = 0
    ddr_write_bytes = 0
    in_ops = [o for o in wl.operands if o.direction == "in"]
    out_ops = [o for o in wl.operands if o.direction == "out"]

    for o in in_ops:
        n_xfers = 1 if o.stationary else (wl.n_iters // max(1, o.every_n_iters))
        ddr_read_bytes += wl.n_cols * _ddr_stream_bytes_for_col(o, wl.n_rows_per_col) * n_xfers
    for o in out_ops:
        n_xfers = 1 if o.stationary else (wl.n_iters // max(1, o.every_n_iters))
        ddr_write_bytes += wl.n_cols * _ddr_stream_bytes_for_col(o, wl.n_rows_per_col) * n_xfers

    has_concurrent_rw = (ddr_read_bytes > 0 and ddr_write_bytes > 0)
    # R1: DDR / Shim Aggregate Roof
    if has_concurrent_rw:
        r1_read_cyc = ddr_read_bytes / spec.ddr_bytes_per_cyc_rw_each
        r1_write_cyc = ddr_write_bytes / spec.ddr_bytes_per_cyc_rw_each
        # Note: if write is tiny (e.g. GEMM output once per K-loop), read isn't throttled all the time!
        write_frac = min(1.0, ddr_write_bytes / max(1, ddr_read_bytes))
        eff_read_bpc = spec.ddr_bytes_per_cyc_read * (1.0 - write_frac) + spec.ddr_bytes_per_cyc_rw_each * write_frac
        eff_write_bpc = spec.ddr_bytes_per_cyc_write * (1.0 - min(1.0, ddr_read_bytes / max(1, ddr_write_bytes))) + spec.ddr_bytes_per_cyc_rw_each * min(1.0, ddr_read_bytes / max(1, ddr_write_bytes))
        r1_cyc = max(ddr_read_bytes / eff_read_bpc, ddr_write_bytes / eff_write_bpc)
    else:
        r1_cyc = max(
            ddr_read_bytes / spec.ddr_bytes_per_cyc_read,
            ddr_write_bytes / spec.ddr_bytes_per_cyc_write,
        )

    # R2: AXI4-Stream Per-Link Roof (4 B/cycle per 32-bit stream link, max over any single stream!)
    max_stream_cyc = 0.0
    worst_stream = "none"
    for o in wl.operands:
        n_xfers = 1 if o.stationary else (wl.n_iters // max(1, o.every_n_iters))
        # Shim -> MemTile link carries full column stream!
        col_bytes = _ddr_stream_bytes_for_col(o, wl.n_rows_per_col) * n_xfers
        cyc_shim_link = col_bytes / spec.shim_single_stream_bytes_per_cyc
        if cyc_shim_link > max_stream_cyc:
            max_stream_cyc = cyc_shim_link
            worst_stream = f"Shim<->MemTile({o.name}, {o.mode})"
        # MemTile -> Core link carries 1 core's bytes!
        core_bytes = o.bytes_per_core_iter * n_xfers
        cyc_core_link = core_bytes / spec.core_dma_bytes_per_cyc
        if cyc_core_link > max_stream_cyc:
            max_stream_cyc = cyc_core_link
            worst_stream = f"MemTile<->Core({o.name})"
    r2_cyc = max_stream_cyc

    # R3: Core L1 DMA + Lock Ping-Pong Roof
    # If any active streaming operand has depth_l1 == 1, DMA and Core CANNOT overlap on that operand!
    kp = wl.kernel_profile
    core_exec_per_iter = kp.est_active_cycles + wl.wrapper_cycles_per_iter
    # Only flag single-buffer serialization when a STREAMING operand (transmitted multiple times per launch!) has depth=1!
    has_single_buf_in = any((not o.stationary) and o.depth_l1 == 1 and o.every_n_iters < wl.n_iters for o in in_ops)
    has_single_buf_out = any((not o.stationary) and o.depth_l1 == 1 and o.every_n_iters < wl.n_iters for o in out_ops)
    dma_in_per_iter = sum(
        (o.bytes_per_core_iter / spec.core_dma_bytes_per_cyc) / max(1, o.every_n_iters)
        for o in in_ops if not o.stationary
    )
    dma_out_per_iter = sum(
        (o.bytes_per_core_iter / spec.core_dma_bytes_per_cyc) / max(1, o.every_n_iters)
        for o in out_ops if not o.stationary
    )
    if has_single_buf_in or has_single_buf_out:
        # Non-overlapped serialized lock handshake!
        ser_cyc_iter = core_exec_per_iter + (dma_in_per_iter if has_single_buf_in else 0.0) + (dma_out_per_iter if has_single_buf_out else 0.0) + spec.lat_lock_handoff_cyc * 2
        r3_cyc = wl.n_iters * ser_cyc_iter
        r3_detail = "SINGLE-BUFFER (depth=1) serializes Core + DMA!"
    else:
        r3_cyc = wl.n_iters * max(dma_in_per_iter, dma_out_per_iter)
        r3_detail = "Double-buffered (depth>=2) ping-pong overlap"

    # R4: Core VLIW Compiled Schedule Roof (actual Peano ELF active cycles per core!)
    r4_cyc = wl.n_iters * core_exec_per_iter
    vmac_eff = 100.0 * kp.est_vmac_cycles / max(1, kp.est_active_cycles)
    nop_pct = 100.0 * kp.est_nop_cycles / max(1, kp.est_active_cycles)

    # R5: Ideal Hardware MAC Engine Roof (512 MACs/cycle/core for int8/bfp16, 64 for bf16 vec)
    macs_per_cyc = (
        spec.macs_per_cycle_int8 if wl.dtype in ("int8", "w4a8")
        else (spec.macs_per_cycle_bfp16 if wl.dtype == "bfp16" else spec.macs_per_cycle_bf16_vec)
    )
    r5_cyc = (wl.n_iters * wl.macs_per_core_iter) / max(1, macs_per_cyc)

    stages = [
        {
            "stage": "R1_DDR_SHIM_AGGREGATE",
            "cycle_floor": round(r1_cyc, 1),
            "roof_desc": f"DDR<->Shim aggregate ({spec.peak_gbs_read:.1f} GB/s R, {spec.ddr_bytes_per_cyc_rw_each*spec.f_core_ghz:.1f}+{spec.ddr_bytes_per_cyc_rw_each*spec.f_core_ghz:.1f} GB/s R+W)",
            "detail": f"R={ddr_read_bytes/1e3:.1f} KB, W={ddr_write_bytes/1e3:.1f} KB across {wl.n_cols} cols",
        },
        {
            "stage": "R2_AXI4_STREAM_LINK",
            "cycle_floor": round(r2_cyc, 1),
            "roof_desc": f"32-bit AXI4-Stream link ({spec.shim_single_stream_bytes_per_cyc:.0f} B/cyc = {spec.peak_gbs_stream_link:.1f} GB/s)",
            "detail": f"Tightest stream: {worst_stream}",
        },
        {
            "stage": "R3_CORE_DMA_LOCK_HANDSHAKE",
            "cycle_floor": round(r3_cyc, 1),
            "roof_desc": "Core Tile DMA (4 B/cyc) + L1 Lock Ping-Pong",
            "detail": r3_detail,
        },
        {
            "stage": "R4_CORE_VLIW_SCHEDULE",
            "cycle_floor": round(r4_cyc, 1),
            "roof_desc": "Compiled Peano ELF VLIW 7-Slot Schedule",
            "detail": f"{kp.est_active_cycles}+{wl.wrapper_cycles_per_iter} cyc/iter (VMAC={vmac_eff:.1f}%, NOP={nop_pct:.1f}%)",
        },
        {
            "stage": "R5_PEAK_MAC_ENGINE",
            "cycle_floor": round(r5_cyc, 1),
            "roof_desc": f"Ideal AIE2P MAC Engine ({macs_per_cyc} MACs/cyc/core x {n_cores} cores)",
            "detail": f"{total_ops/1e6:.2f} M ops ({wl.dtype})",
        },
    ]

    ranked = sorted(stages, key=lambda x: -x["cycle_floor"])
    # Distinguish VLIW schedule bottleneck vs Peak MAC bottleneck cleanly!
    primary = ranked[0]["stage"]
    secondary = ranked[1]["stage"]
    if primary == "R4_CORE_VLIW_SCHEDULE" and r5_cyc >= 0.72 * r4_cyc:
        primary = "R5_PEAK_MAC_ENGINE (Compute/VMAC-Bound)"
    elif primary == "R4_CORE_VLIW_SCHEDULE":
        if kp.est_nop_cycles >= 0.20 * max(1, kp.est_active_cycles):
            primary = "R4_CORE_VLIW_EXPOSED_RAW_BUBBLES"
        elif kp.est_unpack_cycles >= 0.20 * max(1, kp.est_active_cycles):
            primary = "R4_CORE_VLIW_UNPACK_SLOT_CONTENTION"
        else:
            primary = "R4_CORE_VLIW_SCHEDULE_OVERHEAD"
    return stages, primary, secondary


def simulate_workload(
    wl: WorkloadSimSpec,
    spec: Optional[XDNA2ArchSpec] = None,
    record_timeline_iters: int = 12,
) -> SimResult:
    """
    Run cycle-accurate discrete-event simulation of one representative column/core
    (accounting for array-wide DDR/Shim contention across all `wl.n_cols` columns!)
    from DDR -> Shim MM2S -> MemTile -> Core DMA -> Lock -> Core VLIW -> Core DMA -> MemTile -> Shim S2MM -> DDR.
    """
    if spec is None:
        spec = XDNA2ArchSpec()

    n_cores = wl.n_cols * wl.n_rows_per_col
    kp = wl.kernel_profile
    in_ops = [o for o in wl.operands if o.direction == "in"]
    out_ops = [o for o in wl.operands if o.direction == "out"]

    # Calculate array-wide DDR bytes and concurrent active Shim channels
    tot_ddr_r = sum(
        wl.n_cols * _ddr_stream_bytes_for_col(o, wl.n_rows_per_col) * (1 if o.stationary else wl.n_iters // max(1, o.every_n_iters))
        for o in in_ops
    )
    tot_ddr_w = sum(
        wl.n_cols * _ddr_stream_bytes_for_col(o, wl.n_rows_per_col) * (1 if o.stationary else wl.n_iters // max(1, o.every_n_iters))
        for o in out_ops
    )

    # Number of concurrent streaming MM2S/S2MM shim channels across the whole array
    n_stream_in_total = max(1, sum((o.n_shim_streams or wl.n_cols) for o in in_ops if not o.stationary))
    n_stream_out_total = sum(
        (o.n_shim_streams or wl.n_cols) for o in out_ops if (not o.stationary) and o.every_n_iters < wl.n_iters
    )
    has_rw_overlap = (tot_ddr_r > 0 and tot_ddr_w > 0 and n_stream_out_total > 0)
    write_ratio = min(1.0, tot_ddr_w / max(1, tot_ddr_r))

    # Effective DDR B/cyc per Shim channel under array-wide contention
    ddr_r_cap = (
        spec.ddr_bytes_per_cyc_read * (1.0 - write_ratio) + spec.ddr_bytes_per_cyc_rw_each * write_ratio
        if has_rw_overlap else spec.ddr_bytes_per_cyc_read
    )
    ddr_w_cap = (
        spec.ddr_bytes_per_cyc_write * (1.0 - min(1.0, tot_ddr_r / max(1, tot_ddr_w))) + spec.ddr_bytes_per_cyc_rw_each * min(1.0, tot_ddr_r / max(1, tot_ddr_w))
        if has_rw_overlap else spec.ddr_bytes_per_cyc_write
    )
    shim_r_bpc_per_ch = min(spec.shim_single_stream_bytes_per_cyc, ddr_r_cap / max(1, n_stream_in_total))
    shim_w_bpc_per_ch = min(spec.shim_single_stream_bytes_per_cyc, ddr_w_cap / max(1, n_stream_out_total if n_stream_out_total > 0 else wl.n_cols))

    # Byte-demand-weighted fair DDR sharing per input operand (crucial for asymmetric W4A8 A=12KB vs B_i4=6KB!):
    # Each streaming operand receives DDR bandwidth proportional to its per-iteration byte volume,
    # capped at the single-link 64-bit stream rate (8 B/cyc).
    tot_in_bytes_per_iter = sum(
        (o.n_shim_streams or wl.n_cols) * _ddr_stream_bytes_for_col(o, wl.n_rows_per_col) / max(1, o.every_n_iters)
        for o in in_ops if not o.stationary
    )
    shim_r_bpc_by_op: Dict[str, float] = {}
    for o in in_ops:
        if o.stationary or tot_in_bytes_per_iter <= 0:
            shim_r_bpc_by_op[o.name] = shim_r_bpc_per_ch
        else:
            op_col_b = _ddr_stream_bytes_for_col(o, wl.n_rows_per_col) / max(1, o.every_n_iters)
            shim_r_bpc_by_op[o.name] = min(
                spec.shim_single_stream_bytes_per_cyc,
                ddr_r_cap * (op_col_b / tot_in_bytes_per_iter),
            )

    # Track per-operand FIFO state across iterations:
    #   shim_free_t[op]    : when Shim channel finishes previous BD
    #   mt_s2mm_free_t[op] : when MemTile S2MM finishes previous BD
    #   mt_slot_free[op]   : ring buffer of timestamps when each L2 slot becomes free (prod_lock released)
    #   mt_mm2s_free_t[op] : when MemTile MM2S finishes previous BD
    #   l1_slot_free[op]   : ring buffer of timestamps when each L1 slot becomes free (core released prod_lock)
    #   core_dma_s2mm_free : when Core S2MM channel finishes previous BD
    shim_free: Dict[str, float] = {o.name: 0.0 for o in wl.operands}
    mt_s2mm_free: Dict[str, float] = {o.name: 0.0 for o in wl.operands}
    mt_mm2s_free: Dict[str, float] = {o.name: 0.0 for o in wl.operands}
    core_dma_free: Dict[str, float] = {o.name: 0.0 for o in wl.operands}
    mt_slot_free: Dict[str, List[float]] = {o.name: [0.0] * max(1, o.depth_l2) for o in wl.operands}
    l1_slot_free: Dict[str, List[float]] = {o.name: [0.0] * max(1, o.depth_l1) for o in wl.operands}

    # For output path (Core -> CoreDMA MM2S -> MemTile S2MM -> MemTile MM2S -> Shim S2MM -> DDR)
    out_l1_slot_free: Dict[str, List[float]] = {o.name: [0.0] * max(1, o.depth_l1) for o in out_ops}
    out_mt_slot_free: Dict[str, List[float]] = {o.name: [0.0] * max(1, o.depth_l2) for o in out_ops}
    out_core_mm2s_free: Dict[str, float] = {o.name: 0.0 for o in out_ops}
    out_mt_mm2s_free: Dict[str, float] = {o.name: 0.0 for o in out_ops}
    out_shim_s2mm_free: Dict[str, float] = {o.name: 0.0 for o in out_ops}

    # Record active Core DMA intervals `(start, end, bank_id, op_name)` for bank-conflict modeling!
    core_dma_intervals: List[Tuple[float, float, int, str]] = []
    timeline: List[TimelineSpan] = []

    # 1. Pre-load stationary operands (iter 0 setup before main loop)
    t_core = 0.0
    shim_mm2s_busy = 0.0
    shim_s2mm_busy = 0.0
    core_dma_s2mm_busy = 0.0
    core_dma_mm2s_busy = 0.0

    # Track per-operand transfer counters
    in_xfer_idx: Dict[str, int] = {o.name: 0 for o in in_ops}
    out_xfer_idx: Dict[str, int] = {o.name: 0 for o in out_ops}
    in_ready_time: Dict[str, float] = {o.name: 0.0 for o in in_ops}
    in_causal_stage: Dict[str, str] = {o.name: "SHIM_MM2S" for o in in_ops}

    def schedule_input_transfer(o: OperandStream, iter_k: int) -> Tuple[float, str, int]:
        """Advance input operand `o` through Shim -> MemTile -> Core DMA; return (l1_ready_t, cause, l1_bank)."""
        nonlocal shim_mm2s_busy, core_dma_s2mm_busy
        xidx = in_xfer_idx[o.name]
        in_xfer_idx[o.name] += 1
        col_bytes = _ddr_stream_bytes_for_col(o, wl.n_rows_per_col)
        core_bytes = o.bytes_per_core_iter
        l2_slot = xidx % max(1, o.depth_l2)
        l1_slot = xidx % max(1, o.depth_l1)
        l1_bank = o.banks_l1[l1_slot % len(o.banks_l1)]

        # Stage 1: Shim MM2S -> MemTile S2MM
        t_shim_start = max(shim_free[o.name], mt_slot_free[o.name][l2_slot])
        if xidx == 0:
            t_shim_start += spec.lat_shim_ddr_setup_cyc + o.shim_task_order * spec.lat_shim_task_stagger_cyc
        else:
            t_shim_start += spec.lat_dma_bd_switch_cyc
        shim_dur = col_bytes / shim_r_bpc_by_op.get(o.name, shim_r_bpc_per_ch)
        t_shim_end = t_shim_start + shim_dur
        shim_free[o.name] = t_shim_end
        shim_mm2s_busy += shim_dur

        if o.mode == "direct":
            # Bypass MemTile directly to Core DMA S2MM!
            t_c_start = max(t_shim_start + spec.lat_stream_hop_cyc, core_dma_free[o.name], l1_slot_free[o.name][l1_slot])
            c_dur = max(core_bytes / spec.core_dma_bytes_per_cyc, shim_dur)
            t_c_end = t_c_start + c_dur
            core_dma_free[o.name] = t_c_end
            core_dma_s2mm_busy += c_dur
            core_dma_intervals.append((t_c_start, t_c_end, l1_bank, o.name))
            t_ready = t_c_end + spec.lat_lock_handoff_cyc
            cause = "SHIM_DDR_CAP" if shim_r_bpc_per_ch < spec.shim_single_stream_bytes_per_cyc else "STREAM_4B_CAP"
            if xidx < record_timeline_iters:
                timeline.append(TimelineSpan(f"Shim_MM2S_{o.name}", f"{o.name}[{xidx}]", t_shim_start, t_shim_end))
                timeline.append(TimelineSpan(f"CoreDMA_S2MM_{o.name}", f"{o.name}[{xidx}]", t_c_start, t_c_end))
            return t_ready, cause, l1_bank

        # Stage 2: MemTile S2MM completes (stream cut-through from Shim -> MemTile!)
        t_mt_s2mm_start = max(t_shim_start + spec.lat_stream_hop_cyc, mt_s2mm_free[o.name])
        t_mt_s2mm_end = max(t_shim_end + spec.lat_stream_hop_cyc, t_mt_s2mm_start + col_bytes / spec.memtile_stream_bytes_per_cyc)
        mt_s2mm_free[o.name] = t_mt_s2mm_end
        t_mt_ready = t_mt_s2mm_end + spec.lat_lock_handoff_cyc

        # Stage 3: MemTile MM2S -> Core Tile DMA S2MM
        # Note: in `split` mode, MemTile has 4 parallel MM2S channels (1 per core row) streaming simultaneously!
        # In `broadcast` mode, 1 MemTile MM2S broadcasts simultaneously to all 4 cores!
        # Either way, a single core receives `core_bytes` at `core_dma_bytes_per_cyc` (4 B/cyc)!
        t_mt_mm2s_start = max(t_mt_ready, mt_mm2s_free[o.name], l1_slot_free[o.name][l1_slot])
        core_dma_dur = core_bytes / spec.core_dma_bytes_per_cyc
        t_mt_mm2s_end = t_mt_mm2s_start + core_dma_dur
        mt_mm2s_free[o.name] = t_mt_mm2s_end + spec.lat_dma_bd_switch_cyc
        # MemTile L2 slot is freed when MemTile MM2S completes (releasing l2_prod_lock)!
        mt_slot_free[o.name][l2_slot] = t_mt_mm2s_end + spec.lat_lock_handoff_cyc

        t_cdma_start = max(t_mt_mm2s_start + spec.lat_stream_hop_cyc, core_dma_free[o.name])
        t_cdma_end = t_mt_mm2s_end + spec.lat_stream_hop_cyc
        core_dma_free[o.name] = t_cdma_end
        core_dma_s2mm_busy += (t_cdma_end - t_cdma_start)
        core_dma_intervals.append((t_cdma_start, t_cdma_end, l1_bank, o.name))
        t_l1_ready = t_cdma_end + spec.lat_lock_handoff_cyc

        # Causal attribution for why t_l1_ready happened when it did
        if o.depth_l1 == 1 and l1_slot_free[o.name][l1_slot] >= t_mt_ready and xidx > 0:
            cause = f"SINGLE_BUFFER_L1_DEPTH1({o.name})"
        elif shim_r_bpc_by_op.get(o.name, shim_r_bpc_per_ch) < spec.shim_single_stream_bytes_per_cyc * 0.95:
            cause = f"SHIM_DDR_SATURATION({o.name}, {shim_r_bpc_by_op.get(o.name, shim_r_bpc_per_ch):.2f}B/cyc)"
        elif o.mode == "split" and col_bytes > core_bytes:
            cause = f"SHIM_TO_MEMTILE_SPLIT_STREAM({o.name}, 4B/cyc)"
        else:
            cause = f"CORE_STREAM_4B_CAP({o.name})"

        if xidx < record_timeline_iters:
            timeline.append(TimelineSpan(f"Shim_MM2S_{o.name}", f"{o.name}[{xidx}]", t_shim_start, t_shim_end))
            timeline.append(TimelineSpan(f"MemTile_L2_{o.name}", f"{o.name}[{xidx}]", t_mt_s2mm_start, t_mt_mm2s_end))
            timeline.append(TimelineSpan(f"CoreDMA_S2MM_{o.name}", f"{o.name}[{xidx}]", t_cdma_start, t_cdma_end))

        return t_l1_ready, cause, l1_bank

    def schedule_output_transfer(o: OperandStream, t_core_rel: float) -> Tuple[float, int]:
        """Advance output operand `o` from Core L1 -> CoreDMA MM2S -> MemTile -> Shim S2MM -> DDR."""
        nonlocal shim_s2mm_busy, core_dma_mm2s_busy
        xidx = out_xfer_idx[o.name]
        out_xfer_idx[o.name] += 1
        col_bytes = _ddr_stream_bytes_for_col(o, wl.n_rows_per_col)
        core_bytes = o.bytes_per_core_iter
        l1_slot = xidx % max(1, o.depth_l1)
        l2_slot = xidx % max(1, o.depth_l2)
        l1_bank = o.banks_l1[l1_slot % len(o.banks_l1)]

        # CoreDMA MM2S -> MemTile S2MM
        t_cm_start = max(t_core_rel + spec.lat_lock_handoff_cyc, out_core_mm2s_free[o.name], out_mt_slot_free[o.name][l2_slot])
        cm_dur = core_bytes / spec.core_dma_bytes_per_cyc
        t_cm_end = t_cm_start + cm_dur
        out_core_mm2s_free[o.name] = t_cm_end + spec.lat_dma_bd_switch_cyc
        core_dma_mm2s_busy += cm_dur
        core_dma_intervals.append((t_cm_start, t_cm_end, l1_bank, o.name))
        # Core L1 output slot becomes free for Core `acq(out_prod_lock)` once CoreDMA MM2S finishes!
        out_l1_slot_free[o.name][l1_slot] = t_cm_end + spec.lat_lock_handoff_cyc

        # MemTile Join MM2S -> Shim S2MM -> DDR
        t_mt_out_ready = t_cm_end + spec.lat_stream_hop_cyc + spec.lat_lock_handoff_cyc
        t_sh_start = max(t_mt_out_ready, out_mt_mm2s_free[o.name], out_shim_s2mm_free[o.name])
        sh_dur = col_bytes / shim_w_bpc_per_ch
        t_sh_end = t_sh_start + sh_dur
        out_mt_mm2s_free[o.name] = t_sh_end + spec.lat_dma_bd_switch_cyc
        out_shim_s2mm_free[o.name] = t_sh_end + spec.lat_dma_bd_switch_cyc
        out_mt_slot_free[o.name][l2_slot] = t_sh_end + spec.lat_lock_handoff_cyc
        shim_s2mm_busy += sh_dur

        if xidx < record_timeline_iters:
            timeline.append(TimelineSpan(f"CoreDMA_MM2S_{o.name}", f"{o.name}[{xidx}]", t_cm_start, t_cm_end))
            timeline.append(TimelineSpan(f"Shim_S2MM_{o.name}", f"{o.name}[{xidx}]", t_sh_start, t_sh_end))

        return t_sh_end, l1_bank

    # Core execution loop over `wl.n_iters` iterations
    startup_lock_stall = 0.0
    steady_in_lock_stall = 0.0
    steady_out_lock_stall = 0.0
    total_mem_stall = 0.0
    total_active = 0.0
    stall_by_cause: Dict[Tuple[str, str], dict] = {}

    # Pre-schedule stationary inputs once at t=0
    active_core_banks: Dict[str, int] = {}
    for o in in_ops:
        if o.stationary:
            tr, cause, bnk = schedule_input_transfer(o, 0)
            in_ready_time[o.name] = tr
            in_causal_stage[o.name] = cause
            active_core_banks[o.name] = bnk

    t_first_core_active: Optional[float] = None
    t_last_core_done = 0.0
    t_last_ddr_done = 0.0

    # Pre-queue ping-pong input transfers ahead of core by `depth_l1`!
    # We schedule each streaming input transfer just-in-time on its producer side:
    # on iter `k`, Core consumes xfer `x = k // every_n_iters`, and releases L1 slot `x % depth_l1`
    # when iter `k` finishes -> enabling DMA to start xfer `x + depth_l1`!
    pending_in_ready: Dict[Tuple[str, int], Tuple[float, str, int]] = {}
    for o in in_ops:
        if not o.stationary:
            # Initially, `depth_l1` L1 slots are free at t=0, so DMA immediately launches first `depth_l1` transfers!
            max_xfers = wl.n_iters // max(1, o.every_n_iters)
            for pref in range(min(o.depth_l1, max_xfers)):
                pending_in_ready[(o.name, pref)] = schedule_input_transfer(o, pref * o.every_n_iters)

    core_exec_cyc = float(kp.est_active_cycles + wl.wrapper_cycles_per_iter)

    for k in range(wl.n_iters):
        # A. Core acquires all required inputs for iteration `k`
        wait_in_end = t_core
        worst_in_op: Optional[OperandStream] = None
        worst_in_cause = ""
        for o in in_ops:
            if o.stationary:
                if k == 0 and in_ready_time[o.name] > wait_in_end:
                    wait_in_end = in_ready_time[o.name]
                    worst_in_op = o
                    worst_in_cause = in_causal_stage[o.name]
            elif k % max(1, o.every_n_iters) == 0:
                xidx = k // max(1, o.every_n_iters)
                if (o.name, xidx) not in pending_in_ready:
                    pending_in_ready[(o.name, xidx)] = schedule_input_transfer(o, k)
                tr, cause, bnk = pending_in_ready[(o.name, xidx)]
                active_core_banks[o.name] = bnk
                if tr > wait_in_end:
                    wait_in_end = tr
                    worst_in_op = o
                    worst_in_cause = cause

        if wait_in_end > t_core:
            wcyc = wait_in_end - t_core
            if k == 0:
                startup_lock_stall += wcyc
            else:
                steady_in_lock_stall += wcyc
            if worst_in_op is not None:
                pc = worst_in_op.acq_pc or wl.wrapper_acq_pcs.get(worst_in_op.name, 0)
                key = (f"acq({worst_in_op.name})@0x{pc:x}", worst_in_cause)
                rec = stall_by_cause.setdefault(key, {
                    "pc": f"0x{pc:x}",
                    "instruction": f"acq #{worst_in_op.lock_id if worst_in_op.lock_id is not None else '?'} ({worst_in_op.name})",
                    "cause": worst_in_cause,
                    "cycles": 0.0,
                    "count": 0,
                })
                rec["cycles"] += wcyc
                rec["count"] += 1
            if k < record_timeline_iters:
                timeline.append(TimelineSpan("Core_LOCK_STALL", f"wait:{worst_in_op.name if worst_in_op else 'in'}", t_core, wait_in_end))
            t_core = wait_in_end

        # B. Core acquires output buffer slot if producing output on iteration `k`
        wait_out_end = t_core
        worst_out_op: Optional[OperandStream] = None
        for o in out_ops:
            if (k + 1) % max(1, o.every_n_iters) == 0:
                xidx = k // max(1, o.every_n_iters)
                l1_slot = xidx % max(1, o.depth_l1)
                active_core_banks[o.name] = o.banks_l1[l1_slot % len(o.banks_l1)]
                t_free = out_l1_slot_free[o.name][l1_slot]
                if t_free > wait_out_end:
                    wait_out_end = t_free
                    worst_out_op = o

        if wait_out_end > t_core:
            wcyc = wait_out_end - t_core
            steady_out_lock_stall += wcyc
            if worst_out_op is not None:
                pc = worst_out_op.acq_pc or wl.wrapper_acq_pcs.get(worst_out_op.name, 0)
                key = (f"acq({worst_out_op.name}_out)@0x{pc:x}", f"OUTPUT_S2MM_BACKPRESSURE({worst_out_op.name})")
                rec = stall_by_cause.setdefault(key, {
                    "pc": f"0x{pc:x}",
                    "instruction": f"acq #{worst_out_op.lock_id if worst_out_op.lock_id is not None else '?'} ({worst_out_op.name} out)",
                    "cause": f"OUTPUT_S2MM_BACKPRESSURE({worst_out_op.name})",
                    "cycles": 0.0,
                    "count": 0,
                })
                rec["cycles"] += wcyc
                rec["count"] += 1
            if k < record_timeline_iters:
                timeline.append(TimelineSpan("Core_LOCK_STALL", f"out_bp:{worst_out_op.name if worst_out_op else 'out'}", t_core, wait_out_end))
            t_core = wait_out_end

        # C. Core executes VLIW kernel (exact active cycles from Peano ELF!)
        if t_first_core_active is None:
            t_first_core_active = t_core
        t_exec_s = t_core
        t_exec_e = t_core + core_exec_cyc

        # Check SRAM bank conflicts:
        # (a) Deterministic AIE2P dual-load `vlda + vldb` same-`mem_bank` conflict!
        mem_stall_iter = 0.0
        if (
            wl.dual_load_operands is not None
            and kp.est_dual_load_cycles > 0
            and spec.core_dual_load_same_bank_stall > 0
        ):
            op1, op2 = wl.dual_load_operands
            b1 = active_core_banks.get(op1)
            b2 = active_core_banks.get(op2)
            # Stationary/persistent output operand bank fallback if not yet in active_core_banks
            if b1 is None:
                for oo in wl.operands:
                    if oo.name == op1 and oo.banks_l1:
                        b1 = oo.banks_l1[0]
            if b2 is None:
                for oo in wl.operands:
                    if oo.name == op2 and oo.banks_l1:
                        b2 = oo.banks_l1[0]
            if b1 is not None and b2 is not None and b1 == b2:
                bank_pen = kp.est_dual_load_cycles * spec.core_dual_load_same_bank_stall
                mem_stall_iter += bank_pen
                dl_pc = kp.dual_load_pcs[0][0] if kp.dual_load_pcs else wl.kernel_start_pc
                dl_asm = kp.dual_load_pcs[0][2] if kp.dual_load_pcs else "vlda + vldb"
                key = (f"dual_load@0x{dl_pc:x}", f"L1_MEM_BANK_CONFLICT({op1} & {op2} both in bank {b1})")
                rec = stall_by_cause.setdefault(key, {
                    "pc": f"0x{dl_pc:x}",
                    "instruction": dl_asm[:64],
                    "cause": f"L1_MEM_BANK_CONFLICT({op1} & {op2} both in bank {b1})",
                    "cycles": 0.0,
                    "count": 0,
                })
                rec["cycles"] += bank_pen
                rec["count"] += kp.est_dual_load_cycles

        # (a2) Deterministic simultaneous vlda.ups + vst.srs read+write hazard on C's L1 bank!
        if getattr(kp, "est_ld_st_same_cycles", 0) > 0 and spec.core_dual_load_same_bank_stall > 0:
            ld_st_pen = kp.est_ld_st_same_cycles * spec.core_dual_load_same_bank_stall
            mem_stall_iter += ld_st_pen
            key = (f"vlda_vst@0x{wl.kernel_start_pc:x}", "L1_SAME_BANK_READ_WRITE(vlda.ups + vst.srs on C)")
            rec = stall_by_cause.setdefault(key, {
                "pc": f"0x{wl.kernel_start_pc:x}",
                "instruction": "vlda.ups.2x [C]; vst.srs.2x [C]",
                "cause": "L1_SAME_BANK_READ_WRITE(vlda.ups + vst.srs on C)",
                "cycles": 0.0,
                "count": 0,
            })
            rec["cycles"] += ld_st_pen
            rec["count"] += kp.est_ld_st_same_cycles

        # (b) Core load/store vs concurrent Core Tile DMA transfer on same bank
        # Note: ONLY fires when DMA writes into the SAME `mem_bank` that the Core is currently reading/writing!
        # (Zero when ping & pong buffers live in different banks like [3, 0]; fires when ping & pong share a bank like [2, 2]!)
        load_store_density = (kp.est_load_cycles + kp.est_store_cycles) / max(1.0, core_exec_cyc)
        core_banks_set = set(active_core_banks.values())
        for ds, de, dbank, dname in core_dma_intervals[-8:]:
            ov = min(t_exec_e, de) - max(t_exec_s, ds)
            if ov > 0 and dbank in core_banks_set:
                mem_stall_iter += ov * min(1.0, load_store_density) * spec.bank_conflict_prob_same_bank
        t_exec_e += mem_stall_iter
        total_mem_stall += mem_stall_iter
        total_active += core_exec_cyc

        if k < record_timeline_iters:
            timeline.append(TimelineSpan("Core_ACTIVE", f"iter{k}", t_exec_s, t_exec_e))

        t_core = t_exec_e
        t_last_core_done = t_core

        # D. Core releases input locks -> unlocks next ping-pong DMA transfer `xidx + depth_l1`!
        for o in in_ops:
            if not o.stationary and (k + 1) % max(1, o.every_n_iters) == 0:
                xidx = k // max(1, o.every_n_iters)
                l1_slot = xidx % max(1, o.depth_l1)
                l1_slot_free[o.name][l1_slot] = t_core + spec.lat_lock_handoff_cyc
                nxt = xidx + o.depth_l1
                max_xfers = wl.n_iters // max(1, o.every_n_iters)
                if nxt < max_xfers and (o.name, nxt) not in pending_in_ready:
                    pending_in_ready[(o.name, nxt)] = schedule_input_transfer(o, nxt * o.every_n_iters)

        # E. Core releases output locks -> starts CoreDMA MM2S -> MemTile -> Shim S2MM -> DDR!
        for o in out_ops:
            if (k + 1) % max(1, o.every_n_iters) == 0:
                t_ddr_end, _ = schedule_output_transfer(o, t_core)
                if t_ddr_end > t_last_ddr_done:
                    t_last_ddr_done = t_ddr_end

    # F. IRON persistent-core `while(1)` wraparound (acquires output slot for next launch + runs epilogue e.g. zero_c)
    if wl.wraparound_out_op is not None:
        wop = next((o for o in out_ops if o.name == wl.wraparound_out_op), None)
        if wop is not None:
            t_free = out_l1_slot_free[wop.name][0]
            if t_free > t_core:
                wcyc = t_free - t_core
                steady_out_lock_stall += wcyc
                pc = wop.acq_pc or wl.wrapper_acq_pcs.get(wop.name, 0)
                key = (f"acq({wop.name}_wrap)@0x{pc:x}", f"OUTPUT_DRAIN_WRAPAROUND({wop.name}, depth={wop.depth_l1})")
                rec = stall_by_cause.setdefault(key, {
                    "pc": f"0x{pc:x}",
                    "instruction": f"acq #{wop.lock_id if wop.lock_id is not None else 0} ({wop.name} wraparound)",
                    "cause": f"OUTPUT_DRAIN_WRAPAROUND({wop.name}, depth={wop.depth_l1})",
                    "cycles": 0.0,
                    "count": 0,
                })
                rec["cycles"] += wcyc
                rec["count"] += 1
                timeline.append(TimelineSpan("Core_LOCK_STALL", f"drain:{wop.name}", t_core, t_free))
                t_core = t_free
    if wl.epilogue_cycles > 0:
        timeline.append(TimelineSpan("Core_ACTIVE", "zero_c_wrap", t_core, t_core + wl.epilogue_cycles))
        total_active += wl.epilogue_cycles
        t_core += wl.epilogue_cycles
        t_last_core_done = t_core

    total_cycles = max(t_last_core_done, t_last_ddr_done)
    pipeline_fill = t_first_core_active if t_first_core_active is not None else 0.0
    pipeline_drain = max(0.0, total_cycles - t_last_core_done)
    total_lock_stall = startup_lock_stall + steady_in_lock_stall + steady_out_lock_stall

    # Scale per-iteration ELF counters to full launch
    vmac_tot = float(kp.est_vmac_cycles * wl.n_iters)
    vec_tot = float(kp.est_vec_cycles * wl.n_iters)
    load_tot = float(kp.est_load_cycles * wl.n_iters)
    store_tot = float(kp.est_store_cycles * wl.n_iters)
    nop_tot = float(kp.est_nop_cycles * wl.n_iters)

    total_us_array = total_cycles / (spec.f_core_ghz * 1e3)  # cycles / (GHz * 1000) = us!
    total_us_e2e = total_us_array + spec.host_launch_us_xclbin

    total_ops = n_cores * wl.n_iters * wl.macs_per_core_iter * 2.0
    achieved_tops = (total_ops / (total_us_array * 1e-6)) / 1e12 if total_us_array > 0 else 0.0
    achieved_r_gbs = (tot_ddr_r / (total_us_array * 1e-6)) / 1e9 if total_us_array > 0 else 0.0
    achieved_w_gbs = (tot_ddr_w / (total_us_array * 1e-6)) / 1e9 if total_us_array > 0 else 0.0
    ai = total_ops / max(1, tot_ddr_r + tot_ddr_w)

    stages, primary, secondary = compute_5stage_roofline(wl, spec)
    stall_list = sorted(stall_by_cause.values(), key=lambda x: -x["cycles"])
    for s in stall_list:
        s["pct_of_total"] = 100.0 * s["cycles"] / max(1.0, total_cycles)

    # Scale instruction hotspots to full launch %
    inst_hot = []
    for h in kp.pc_hotspots[:10]:
        tot_h = h["cycles"] * wl.n_iters
        inst_hot.append({
            **h,
            "total_cycles": tot_h,
            "pct_of_launch": 100.0 * tot_h / max(1.0, total_cycles),
        })

    return SimResult(
        name=wl.name,
        f_core_ghz=spec.f_core_ghz,
        total_cycles=total_cycles,
        core_finish_cycles=t_last_core_done,
        total_us_array=total_us_array,
        total_us_e2e_xclbin=total_us_e2e,
        core_active_cycles=total_active,
        core_vmac_cycles=vmac_tot,
        core_vec_cycles=vec_tot,
        core_load_cycles=load_tot,
        core_store_cycles=store_tot,
        core_nop_cycles=nop_tot,
        core_lock_stall_cycles=total_lock_stall,
        core_startup_lock_stall=startup_lock_stall,
        core_steady_in_lock_stall=steady_in_lock_stall,
        core_steady_out_lock_stall=steady_out_lock_stall,
        core_mem_stall_cycles=total_mem_stall,
        pipeline_fill_cycles=pipeline_fill,
        pipeline_drain_cycles=pipeline_drain,
        shim_mm2s_active_cycles=shim_mm2s_busy,
        shim_s2mm_active_cycles=shim_s2mm_busy,
        core_dma_s2mm_active_cycles=core_dma_s2mm_busy,
        core_dma_mm2s_active_cycles=core_dma_mm2s_busy,
        total_ddr_read_bytes=tot_ddr_r,
        total_ddr_write_bytes=tot_ddr_w,
        achieved_tops=achieved_tops,
        achieved_ddr_read_gbs=achieved_r_gbs,
        achieved_ddr_write_gbs=achieved_w_gbs,
        achieved_ddr_total_gbs=achieved_r_gbs + achieved_w_gbs,
        arithmetic_intensity_ops_per_byte=ai,
        roofline_stages=stages,
        primary_bottleneck=primary,
        secondary_bottleneck=secondary,
        stall_attributions=stall_list,
        instruction_hotspots=inst_hot,
        vliw_slot_utilization=kp.slot_utilization,
        timeline=timeline,
    )
