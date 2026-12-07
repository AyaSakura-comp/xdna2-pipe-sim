#!/usr/bin/env python3
"""
cli.py — Standalone CLI for the AMD XDNA2 (AIE2P / Strix Halo) DMA-to-Engine-to-DMA
Microarchitectural Pipeline Simulator, 5-Stage Roofline & Per-PC Bottleneck Locator.

Examples:
  # Analyze any compiled IRON/MLIR-AIE design + linked Peano core ELF:
  python3 cli.py \
    --mlir /home/chihmin/src/xdna2-pipe-sim/build/W3_GEMM_BAD_SCHED_event_time/input_with_addresses.mlir \
    --elf  /home/chihmin/src/xdna2-pipe-sim/build/W3_GEMM_BAD_SCHED_event_time/main_core_0_2.elf \
    --kernel gemm_i8_bad --iters 16 --macs 524288 --dtype int8 \
    --event-time /home/chihmin/src/xdna2-pipe-sim/results/W3_GEMM_BAD_SCHED_event_time.json \
    --event-pc   /home/chihmin/src/xdna2-pipe-sim/results/W3_GEMM_BAD_SCHED_event_pc.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from elf_analyzer import analyze_elf, build_pc_map
from mlir_parser import parse_mlir_dataflow
from pipeline_sim import OperandStream, WorkloadSimSpec, simulate_workload
from spec_db import XDNA2ArchSpec, calibrated_strix_halo_spec


def _infer_operands_from_mlir(g, tile=(0, 2), n_iters=16):
    """Automatically infer Core(0,2) input/output OperandStreams directly from MLIR DMA BDs & L1 banks."""
    t_bufs = {b.sym_name: b for b in g.tile_buffers(tile)}
    t_chs = [c for c in g.dma_channels if c.tile == tile]
    ops = []
    for idx, ch in enumerate(t_chs):
        if not ch.bds:
            continue
        b0 = ch.bds[0]
        banks = tuple(b["bank"] for b in ch.bds if b["bank"] >= 0) or (0,)
        nbytes = int(b0["bytes"])
        depth = max(1, ch.fifo_depth)
        direction = "in" if ch.direction == "S2MM" else "out"
        name = b0["buf"].split("_")[0] or f"{direction}{ch.channel}"
        # Heuristic: large single-buffered output (>=16KB, depth=1) drains once at end of K-loop
        every = n_iters if (direction == "out" and depth == 1 and nbytes >= 16384) else 1
        mode = "split" if direction == "out" else "broadcast"
        ops.append(OperandStream(
            name=name,
            direction=direction,
            bytes_per_core_iter=nbytes,
            mode=mode,
            depth_l2=depth,
            depth_l1=depth,
            stationary=False,
            every_n_iters=every,
            banks_l1=banks,
            lock_id=b0.get("rel_lock") if direction == "in" else b0.get("acq_lock"),
            shim_task_order=idx * 3,
        ))
    return ops


def main():
    ap = argparse.ArgumentParser(description="XDNA2 (AIE2P) DMA-to-Engine Pipeline Simulator & Per-PC Bottleneck Locator")
    ap.add_argument("--mlir", required=True, help="Path to compiled input_with_addresses.mlir")
    ap.add_argument("--elf", required=True, help="Path to linked Peano core ELF (e.g., main_core_0_2.elf)")
    ap.add_argument("--kernel", required=True, help="Kernel function symbol name in ELF")
    ap.add_argument("--iters", type=int, default=16, help="Core kernel invocations per launch")
    ap.add_argument("--macs", type=int, default=524288, help="Productive MACs per core invocation")
    ap.add_argument("--dtype", choices=("int8", "w4a8", "bfp16", "bf16"), default="int8")
    ap.add_argument("--uncalibrated", action="store_true", help="Use AM027-Ref textbook prior instead of silicon-calibrated Strix Halo spec")
    ap.add_argument("--event-time", default=None, help="Optional parsed EventTime JSON for Sim vs HW alignment")
    ap.add_argument("--event-pc", default=None, help="Optional parsed EventPC JSON for HW stall-PC cross-check")
    ap.add_argument("--json-out", default=None, help="Write structured JSON report to this path")
    args = ap.parse_args()

    spec = XDNA2ArchSpec() if args.uncalibrated else calibrated_strix_halo_spec()
    mlir_path = Path(args.mlir)
    elf_path = Path(args.elf)

    g = parse_mlir_dataflow(mlir_path)
    profs = analyze_elf(elf_path, spec=spec)
    if args.kernel not in profs:
        sys.exit(f"Kernel '{args.kernel}' not found in ELF. Available: {list(profs.keys())}")
    kp = profs[args.kernel]
    main_p = profs.get("main")
    zero_p = profs.get("zero_c_i16")

    ops = _infer_operands_from_mlir(g, tile=(0, 2), n_iters=args.iters)
    # Match real `acq` PCs in `main` ELF to each inferred operand via lock_id!
    if main_p:
        acq_by_lid = {}
        for pc, kind, lid in main_p.est_lock_ops:
            if kind == "acq" and lid not in acq_by_lid:
                acq_by_lid[lid] = pc
        for o in ops:
            if o.lock_id is not None and o.lock_id in acq_by_lid:
                o.acq_pc = acq_by_lid[o.lock_id]
            elif o.direction == "out" and 0 in acq_by_lid:
                o.acq_pc = acq_by_lid[0]
    in_names = [o.name for o in ops if o.direction == "in"]
    dual_pair = (in_names[0], in_names[1]) if (len(in_names) >= 2 and kp.est_dual_load_cycles > 0) else None
    wrap_out = next((o.name for o in ops if o.direction == "out" and o.every_n_iters >= args.iters), None)

    n_cols = len({t[0] for t in g.core_tiles}) or 4
    n_rows = len({t[1] for t in g.core_tiles}) or 3
    wrapper_per_iter = round((main_p.est_active_cycles - 10) / max(1, args.iters)) if main_p else 16

    wl = WorkloadSimSpec(
        name=args.kernel,
        n_cols=n_cols,
        n_rows_per_col=n_rows,
        n_iters=args.iters,
        macs_per_core_iter=args.macs,
        dtype=args.dtype,
        operands=ops,
        kernel_profile=kp,
        wrapper_cycles_per_iter=wrapper_per_iter,
        epilogue_cycles=zero_p.est_active_cycles if zero_p else 0,
        wraparound_out_op=wrap_out,
        dual_load_operands=dual_pair,
        kernel_start_pc=kp.start_pc,
    )
    res = simulate_workload(wl, spec=spec)

    print(f"=== XDNA2 (AIE2P) Pipeline Simulation Report: {args.kernel} ===")
    print(f"Arch Spec  : {spec.name} (f={spec.f_core_ghz:.3f} GHz, stream={spec.shim_single_stream_bytes_per_cyc:.0f} B/cyc)")
    print(f"Topology   : {n_cols} cols x {n_rows} rows = {n_cols * n_rows} cores | {args.iters} iters/core")
    print(f"Primary BN : {res.primary_bottleneck}")
    print(f"Secondary  : {res.secondary_bottleneck}")
    print(f"\n[Cycle Breakdown]")
    print(f"  Core Finish Cycles : {res.core_finish_cycles:,.0f} cyc ({res.core_finish_cycles/(spec.f_core_ghz*1e3):.1f} us)")
    print(f"  Core ACTIVE        : {res.core_active_cycles:,.0f} cyc (VMAC={res.core_vmac_cycles:,.0f}, NOP={res.core_nop_cycles:,.0f})")
    print(f"  Core LOCK_STALL    : {res.core_lock_stall_cycles:,.0f} cyc (startup={res.core_startup_lock_stall:,.0f}, steady_in={res.core_steady_in_lock_stall:,.0f}, out/wrap={res.core_steady_out_lock_stall:,.0f})")
    print(f"  Core MEMORY_STALL  : {res.core_mem_stall_cycles:,.0f} cyc (dual_loads/iter={kp.est_dual_load_cycles})")
    print(f"  Throughput         : {res.achieved_tops:.3f} TOPS | AI={res.arithmetic_intensity_ops_per_byte:.1f} OPs/B | DDR={res.achieved_ddr_total_gbs:.1f} GB/s")

    print(f"\n[5-Stage Hierarchical Roofline]")
    for st in res.roofline_stages:
        print(f"  {st['stage']:<28s} | floor={st['cycle_floor']:8.0f} cyc | {st['detail']}")

    print(f"\n[VLIW 7-Slot Utilization ({args.kernel})]")
    print("  " + "  ".join(f"{k}={v:4.1f}%" for k, v in res.vliw_slot_utilization.items()))

    if res.stall_attributions:
        print(f"\n[Pinpointed Stall PCs (Locks & L1 Bank Conflicts)]")
        for s in res.stall_attributions[:6]:
            print(f"  PC {s['pc']:<6s} | {s['cycles']:8.0f} cyc ({s['pct_of_total']:4.1f}%) | {s['cause']} | {s['instruction']}")

    if res.instruction_hotspots:
        print(f"\n[Top Non-VMAC Instruction Hotspots ({args.kernel})]")
        for h in res.instruction_hotspots[:6]:
            print(f"  PC {h['pc']:<6s} | {h['total_cycles']:8.0f} cyc ({h['pct_of_launch']:4.1f}%) | {h['reason']:<38s} | {h['asm'][:55]}")

    if args.event_time:
        et = json.loads(Path(args.event_time).read_text())["metrics"]
        err_e2e = 100.0 * (res.core_finish_cycles - et["e2e_cycles"]) / max(1.0, et["e2e_cycles"])
        err_act = 100.0 * (res.core_active_cycles - et["core_active_cycles"]) / max(1.0, et["core_active_cycles"])
        print(f"\n[HW EventTime Trace Alignment]")
        print(f"  E2E Cycles   : HW={et['e2e_cycles']:,.0f} vs Sim={res.core_finish_cycles:,.0f} ({err_e2e:+.2f}%)")
        print(f"  Core ACTIVE  : HW={et['core_active_cycles']:,.0f} vs Sim={res.core_active_cycles:,.0f} ({err_act:+.2f}%)")
        print(f"  LOCK_STALL   : HW={et['core_lock_stall_in_window']:,.0f} vs Sim={res.core_lock_stall_cycles:,.0f}")
        print(f"  MEMORY_STALL : HW={et['core_memory_stall_cycles']:,.0f} vs Sim={res.core_mem_stall_cycles:,.0f}")

    if args.event_pc:
        epc = json.loads(Path(args.event_pc).read_text())
        print(f"\n[HW EventPC Exact Silicon Stall PCs]")
        for label, key in [("LOCK_STALL", "top_lock_stall_pcs"), ("MEMORY_STALL", "top_memory_stall_pcs"), ("INSTR_VECTOR", "top_instr_vector_pcs")]:
            rows = epc.get(key, [])[:3]
            if rows:
                print(f"  {label}:")
                for r in rows:
                    print(f"    HW PC {r['pc_hex']:<6s} ({r['cycles']:6d} cyc, {r['pct']:5.1f}%) -> {r['func']} | {r['asm'][:55]}")

    if args.json_out:
        out_obj = {
            "primary_bottleneck": res.primary_bottleneck,
            "secondary_bottleneck": res.secondary_bottleneck,
            "core_finish_cycles": res.core_finish_cycles,
            "core_active_cycles": res.core_active_cycles,
            "core_lock_stall_cycles": res.core_lock_stall_cycles,
            "core_mem_stall_cycles": res.core_mem_stall_cycles,
            "roofline_stages": res.roofline_stages,
            "stall_attributions": res.stall_attributions,
            "instruction_hotspots": res.instruction_hotspots,
        }
        Path(args.json_out).write_text(json.dumps(out_obj, indent=2))


if __name__ == "__main__":
    main()
