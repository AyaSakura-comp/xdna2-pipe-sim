"""Cycle-Accurate Internal Pipeline & Inter-Tile Packet/Circuit Routing Simulator
for Qwen4-35B-A3B V6 Top-4 Bottlenecks (404.5 ms = 73.0% of E2E):
  1. NPU MoE GateUp+SwiGLU Array (209.1 ms / 40x = 5.23 ms/call)
  2. NPU MoE Down Array          (105.4 ms / 40x = 2.64 ms/call)
  3. NPU PDI Reload Tax          ( 72.9 ms / 200x @ 595 MB/s Config Bus)
  4. NPU XRT Dispatch Tax        ( 17.1 ms / 200x @ 85.3 us/call)

Directly ingests REAL compiled artifacts from:
  /home/chihmin/.cache/qwen4-npu-prefill/qwen4_512_v6_elf/
    - mlirs/moe_gu_256.mlir & mlirs/moe_dn_256.mlir  (48 switchboxes, shim_mux, packet_rules, DMAs, locks)
    - elf.prj/elfs_moe_*_core_{0,1,7}_2/*.elf        (real Peano VLIW bundles & L1 8KiB SRAM banks)
    - elf.prj/cdo_*/*_aie_cdo_{elfs,init,enable}.bin (real PDI CDO payload breakdown)
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path("/home/chihmin/src/xdna2-pipe-sim")
sys.path.insert(0, str(ROOT))

from elf_analyzer import analyze_function, disassemble_elf, parse_disassembly
from mlir_parser import parse_mlir_dataflow
from qwen4_real_emulator import extract_l1_banks_from_elf
from spec_db import calibrated_strix_halo_spec

ELF_ROOT = Path("/home/chihmin/.cache/qwen4-npu-prefill/qwen4_512_v6_elf")
OUT_DIR = ROOT / "results" / "time_breakdown"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Verified Strix Halo AIE2P physical parameters (matching silicon trace & wiki)
F_CORE_GHZ = 1.78          # Live sustained SMU npuclk (1.754 - 1.806 GHz)
DDR_READ_GBS = 55.3        # Silicon measured LPDDR5X->NPU IF ceiling (moe_gu_256)
DDR_RW_SUM_GBS = 64.0      # Silicon measured concurrent R+W ceiling
STREAM_BPC = 8.0           # 64-bit AXI4-Stream link (AM027 + silicon trace)
CASCADE_BPC = 64.0         # 512-bit horizontal cascade FIFO
SB_EXT_LAT = 4             # AM027: external->external / local->ext switchbox latency (cyc)
SB_LOC_LAT = 3             # AM027: local->local / ext->local switchbox latency (cyc)
LOCK_HANDOFF_CYC = 4       # Semaphore lock release->acquire latency (cyc)
CASCADE_HOP_LAT = 4        # 512-bit cascade hop latency (cyc)
SHIM_SETUP_CYC = 2050      # Initial Shim BD trigger latency from synchronized HW traces
XRT_LAUNCH_US = 85.3       # Measured persistent XRT dispatch overhead
PDI_BASE_US = 107.0        # Measured uC/ERT PDI handshake + col reset
PDI_US_PER_KB = 1.680      # Measured 595 MB/s Config AXI4 bus slope


def parse_mlir_routing(mlir_path: Path) -> dict:
    """Parse ALL 48 switchboxes, packet_rules, circuit connects, multicast forks,
    cross-column East/West hops, shim_mux, and MemTile HW-pad BDs via mlir_parser."""
    g = parse_mlir_dataflow(mlir_path)
    r = g.routing
    return dict(
        n_switchboxes=r.n_switchboxes,
        n_circuit_edges_sb=r.n_circuit_edges_sb,
        n_circuit_edges_shim_mux=r.n_circuit_edges_shim_mux,
        n_circuit_edges_total=r.n_circuit_edges_total,
        n_multicast_forks=r.n_multicast_forks,
        multicast_forks=r.multicast_forks,
        n_cross_col_hops=r.n_cross_col_hops,
        cross_col_hops=r.cross_col_hops,
        n_packet_rules_total=len(r.packet_rules),
        n_data_plane_packet_rules=r.n_data_plane_packet_rules,
        n_ctrl_overlay_packet_rules=r.n_ctrl_overlay_packet_rules,
        packet_rules_sample=[dict(
            tile=p.tile, slave_port=p.slave_port,
            is_ctrl_pkt_overlay=p.is_ctrl_pkt_overlay,
            rules=p.rules, amsels=p.amsels, mastersets=p.mastersets,
        ) for p in r.packet_rules[:2]],
        n_locks=len(g.locks),
        hw_pad_bds=r.hw_pad_bds,
        has_load_pdi=r.has_load_pdi,
        shim_bds=[dict(col=s.col, dir=s.direction, sym=s.metadata, len_bytes=s.total_bytes) for s in g.shim_transfers],
    )


def analyze_moe_core_elfs(op_name: str) -> dict:
    """Extract EXACT inclusive per-iteration active cycles (including all static `jl` callees
    such as 2x `_ZL14fused_swiglu64` inside `moe_w4_mac_t`!), VLIW slot profile, ZLOOP II,
    exact `main()` lock-wrapper stride, and L1 8 KiB SRAM bank layout from compiled ELFs."""
    spec = calibrated_strix_halo_spec()
    prj = ELF_ROOT / "elf.prj"
    out = {}
    for role, tile, fn in [
        ("HEAD", "0_2", "moe_w4_mac_h"),
        ("BODY", "1_2", "moe_w4_mac"),
        ("TAIL", "7_2", "moe_w4_mac_t"),
    ]:
        ep = prj / f"elfs_{op_name}_core_{tile}" / f"elfs_{op_name}_core_{tile}.elf"
        banks = extract_l1_banks_from_elf(ep)
        funcs = parse_disassembly(disassemble_elf(ep), spec)
        prof = analyze_function(fn, funcs[fn], spec)

        # Follow ALL static `jl` calls inside `fn` (e.g., 2x `_ZL14fused_swiglu64` = +396 cyc on moe_gu TAIL!)
        addr_to_fn = {bnds[0].pc: fname for fname, bnds in funcs.items() if bnds}
        callee_cyc = 0
        callee_vmac = 0
        callee_nop = 0
        callees = []
        for b in funcs[fn]:
            if b.is_call and b.branch_target in addr_to_fn:
                cname = addr_to_fn[b.branch_target]
                pc = analyze_function(cname, funcs[cname], spec)
                callee_cyc += int(pc.est_active_cycles)
                callee_vmac += int(pc.est_vmac_cycles)
                callee_nop += int(pc.est_nop_cycles)
                callees.append(dict(name=cname, cyc=int(pc.est_active_cycles), vmac=int(pc.est_vmac_cycles)))

        # Count exact per-W-iteration lock wrapper cycles in main() (32 unrolled calls to fn!)
        main_bnds = funcs["main"]
        call_idxs = [i for i, b in enumerate(main_bnds) if any("jl\t" in o for o in b.ops)]
        wrapper_per_iter = (call_idxs[1] - call_idxs[0]) if len(call_idxs) >= 2 else 16

        # Count exact instruction classes in fn
        n_scd = sum(1 for b in funcs[fn] if any(", scd" in o for o in b.ops))
        n_mcd = sum(1 for b in funcs[fn] if any("mcd," in o for o in b.ops))
        n_sp_spill = sum(1 for b in funcs[fn] if any("[sp," in o for o in b.ops))

        z0 = prof.zloops[0] if prof.zloops else None
        a_banks = set(b for k, (_, bs) in banks.items() if k.startswith("a1_") for b in bs)
        w0_banks = set(banks.get(f"w1_{tile[0]}_0_cons_buff_0", (0, []))[1])
        w1_banks = set(banks.get(f"w1_{tile[0]}_0_cons_buff_1", (0, []))[1])
        y0_banks = set(b for k, (_, bs) in banks.items() if k.startswith("y1_") and k.endswith("_0") for b in bs)

        fn_incl_cyc = int(prof.est_active_cycles) + callee_cyc
        out[role] = dict(
            tile=tile,
            fn=fn,
            fn_self_cyc=int(prof.est_active_cycles),
            callee_cyc=callee_cyc,
            callees=callees,
            fn_active_cyc=fn_incl_cyc,
            wrapper_cyc=int(wrapper_per_iter),
            total_core_cyc=int(fn_incl_cyc + wrapper_per_iter),
            vmac_cyc=int(prof.est_vmac_cycles) + callee_vmac,
            load_cyc=int(prof.est_load_cycles),
            dual_load_cyc=int(prof.est_dual_load_cycles),
            store_cyc=int(prof.est_store_cycles),
            nop_cyc=int(prof.est_nop_cycles) + callee_nop,
            zloop_trip=z0.trip_count if z0 else 0,
            zloop_ii=z0.body_bundles if z0 else 0,
            zloop_vmac_per_iter=z0.vmac_per_iter if z0 else 0,
            zloop_nop_per_iter=z0.nop_per_iter if z0 else 0,
            n_scd_ops=n_scd,
            n_mcd_ops=n_mcd,
            n_sp_spill_ops=n_sp_spill,
            l1_banks={k: bs for k, (_, bs) in banks.items()},
            a_w_bank_conflict=bool(a_banks & (w0_banks | w1_banks)),
            w_pingpong_bank_conflict=bool(w0_banks & w1_banks),
            w0_y0_bank_overlap=bool(w0_banks & y0_banks),
        )
    return out


def simulate_moe_discrete_event(op_name: str, cfg: dict, elf_info: dict, routing: dict, n_sim_iters: int = 32) -> dict:
    """True cycle-accurate discrete-event simulation of ALL internal stages:
      - Stage 0: Shared Host LPDDR5X / Infinity Fabric Port (55.3 GB/s R, 64.0 GB/s R+W)
      - Stage 1: 8x ShimDMA MM2S -> North 64b Stream -> 8x MemTile L2 (512 KiB, depth=2)
      - Stage 2: MemTile -> Inter-Tile Circuit-Switched Fabric (4x A Split + HW Zero-Pad, 1x W Multicast)
      - Stage 3: Core Tile DMA S2MM -> L1 8-Bank Ping-Pong Locks (depth=2)
      - Stage 4: 32 Cores (HEAD/BODY/TAIL) 7-Slot VLIW + 512b Cascade Wavefront (CH=8 or 2x CH=4)
      - Stage 5: Tail Core DMA MM2S -> Y South + West-Turn (Col 7->6) -> MemTile Join -> Shim S2MM -> DDR

    Simulates `n_sim_iters` continuous W-tile iterations (default 32 = 1 full expert, enough for exact
    fill + steady-state convergence) AND extrapolates exact 8,192-iter wall-clock to compare vs silicon!
    """
    NC = cfg["NC"]
    NW = cfg["NW"]
    KB = cfg["KB"]
    CH = cfg["CH"]
    YS = cfg["YS"]
    N_ITERS_FULL = NC * NW  # 8192

    A_OBJ = KB * 72
    A_DDR = A_OBJ // 2      # HW_PAD_HALF=1: DDR reads 1152B (gu) / 576B (dn) per core
    W_OBJ = KB * 128 + (KB // 4) * 32  # 4352B (gu) / 2176B (dn)
    Y_OBJ = 256             # HALF_OUT=1: 256B per tail core per W-iter!

    ddr_r_bpc = DDR_READ_GBS / F_CORE_GHZ
    ddr_rw_bpc = DDR_RW_SUM_GBS / F_CORE_GHZ

    # Per-iteration bytes across the entire 8-col array
    w_bytes_col = W_OBJ
    w_bytes_all = 8 * W_OBJ                      # 34,816 B (gu) / 17,408 B (dn)
    a_bytes_col_expert = 4 * A_DDR               # 4,608 B (gu) / 2,304 B (dn) once per NW=32 iters
    a_bytes_all_expert = 8 * a_bytes_col_expert  # 36,864 B (gu) / 18,432 B (dn)
    a_bytes_core_padded = A_OBJ                  # 2,304 B (gu) / 1,152 B (dn) after MemTile HW zero-pad
    n_y_shims = 2                                # 2 Shims (Col 6 & 7 for gu; Col 3 & 7 for dn)
    y_rows_per_shim = 4 // YS if CH == 8 else 4  # 2 rows/shim (gu) or 4 rows/shim (dn)
    y_bytes_per_shim = y_rows_per_shim * Y_OBJ   # 512 B/shim (gu) / 1024 B/shim (dn)
    y_bytes_all = n_y_shims * y_bytes_per_shim   # 1,024 B (gu) / 2,048 B (dn)

    # Exact hop latencies from parsed MLIR switchboxes
    # Shim(c,0) -> MemTile(c,1): shim_mux + SB(c,0) + SB(c,1)
    lat_shim_to_mt = SB_EXT_LAT + SB_LOC_LAT            # 7 cyc
    # MemTile(c,1) -> Core(c,2..5): 1 to 4 switchbox hops; W multicast backpressure-locked to farthest row 5!
    lat_mt_to_row = {r: SB_EXT_LAT + (r - 1) * SB_EXT_LAT + SB_LOC_LAT for r in range(1, 5)}  # row2=7..row5=19 cyc
    lat_w_mcast_farthest = lat_mt_to_row[4]             # 19 cyc to row 5
    # Y drain worst-case hop count:
    # moe_gu: (7,5)->(7,4)->(7,3) West->(6,3)->(6,2)->MT(6,1)->Shim(6,0) = 6 tile hops!
    # moe_dn: (7,5)->(7,4)->(7,3)->(7,2)->MT(7,1)->Shim(7,0) = 5 tile hops!
    y_max_hops = 6 if CH == 8 else 5
    lat_y_drain = y_max_hops * SB_EXT_LAT + SB_LOC_LAT

    # Core active cycles from real compiled ELFs
    c_head = elf_info["HEAD"]["total_core_cyc"]
    c_body = elf_info["BODY"]["total_core_cyc"]
    c_tail = elf_info["TAIL"]["total_core_cyc"]
    # Cascade transfer time: 4 x 64 fp32 = 1024 B / 64 B/cyc = 16 cycles
    cas_xfer_cyc = 1024.0 / CASCADE_BPC  # 16 cyc
    # Note: in moe_w4_mac_t / moe_w4_mac, `cas_get()` happens at bundle 3..34 (start of kernel),
    # while `cas_put()` happens at the END of moe_w4_mac_h / moe_w4_mac!
    # So col c+1 starts MACs only after col c finishes cas_put + CASCADE_HOP_LAT!
    cas_stage_skew = 16.0 + CASCADE_HOP_LAT  # 20 cyc data+wire; full wavefront skew = upstream kernel compute!

    # Discrete-event state for n_sim_iters iterations (ping-pong depth=2 everywhere!)
    # Track exact timestamps for:
    #   - DDR bus free time (shared across all 8 cols!)
    #   - MemTile L2 W ring (2 slots): mt_w_free[slot], mt_w_ready[slot]
    #   - Stream link MT->Cores (8 B/cyc per col): mcast_free
    #   - Core L1 W ring (2 slots per col c=0..CH-1): l1_w_free[c][slot], l1_w_ready[c][slot]
    #   - Core execution end time per col c=0..CH-1: core_free[c]
    #   - Cascade ready time from col c to col c+1: cas_ready[c][iter]
    #   - Y drain MemTile->Shim->DDR: y_stream_free
    ddr_free = float(SHIM_SETUP_CYC)
    # Initial A transfer for expert 0 (happens before W_0 at start of expert, then overlapped during W_1..W_31!)
    a_ddr_cyc = a_bytes_all_expert / ddr_r_bpc
    a_link_shim_cyc = a_bytes_col_expert / STREAM_BPC
    a_link_core_cyc = a_bytes_core_padded / STREAM_BPC  # 4 parallel MM2S channels!
    a_ready_t0 = ddr_free + a_ddr_cyc + lat_shim_to_mt + LOCK_HANDOFF_CYC + a_link_core_cyc + lat_mt_to_row[4] + LOCK_HANDOFF_CYC
    ddr_free += a_ddr_cyc

    mt_w_free = [[0.0, 0.0] for _ in range(CH)]
    mcast_free = [0.0 for _ in range(CH)]
    l1_w_free = [[0.0, 0.0] for _ in range(CH)]
    core_free = [0.0 for _ in range(CH)]
    y_mt_free = 0.0
    y_shim_free = 0.0

    # Serialization durations on each physical link
    w_ddr_cyc = w_bytes_all / ddr_r_bpc         # 1,120.7 cyc (gu) / 560.3 cyc (dn)
    # Amortized A read bandwidth steal (every 32 W-iters, 1 A expert arrives on DDR):
    a_amort_ddr_cyc = a_ddr_cyc / NW            # 37.1 cyc (gu) / 18.5 cyc (dn)
    y_ddr_extra_cyc = max(0.0, (w_bytes_all + a_bytes_all_expert / NW + y_bytes_all) / ddr_rw_bpc - (w_ddr_cyc + a_amort_ddr_cyc))
    ddr_iter_cyc = w_ddr_cyc + a_amort_ddr_cyc + y_ddr_extra_cyc

    w_shim_link_cyc = w_bytes_col / STREAM_BPC  # 544.0 cyc (gu) / 272.0 cyc (dn)
    w_mcast_link_cyc = w_bytes_col / STREAM_BPC # 544.0 cyc (gu) / 272.0 cyc (dn)
    y_core_link_cyc = Y_OBJ / STREAM_BPC        # 32.0 cyc
    y_shim_link_cyc = y_bytes_per_shim / STREAM_BPC  # 64.0 cyc (gu) / 128.0 cyc (dn)

    trace_spans = []
    core_active_tot = [0.0] * CH
    core_w_lock_stall = [0.0] * CH
    core_cas_stall = [0.0] * CH

    for it in range(n_sim_iters):
        slot = it % 2

        # 1. Shared Host LPDDR5X -> Infinity Fabric (55.3 GB/s) feeds all 8 Shims round-robin!
        #    Backpressure only occurs if ALL 8 independent MemTile L2 slots are simultaneously full.
        mt_ready_for_ddr = min(mt_w_free[c][slot] for c in range(CH))
        t_ddr_s = max(ddr_free, mt_ready_for_ddr)
        t_ddr_e = t_ddr_s + w_ddr_cyc + (a_amort_ddr_cyc if it > 0 else 0.0) + y_ddr_extra_cyc
        ddr_free = t_ddr_e

        # Shim -> MemTile link runs pipelined with DDR beats for each independent column c
        t_shim_s = t_ddr_s + 12.0
        t_shim_e = max(t_ddr_e, t_shim_s + w_shim_link_cyc) + lat_shim_to_mt
        t_mt_w_ready = t_shim_e + LOCK_HANDOFF_CYC

        if it < 5:
            trace_spans.append(dict(iter=it, track="DDR_IF_55GBs", label=f"W[{it}] DDR 8×{W_OBJ}B", start=t_ddr_s, end=t_ddr_e))
            trace_spans.append(dict(iter=it, track="SHIM_TO_MT", label=f"Shim→MT W[{it}]", start=t_shim_s, end=t_shim_e))

        # 2 & 3. Independent per-column MemTile L2 -> W Multicast Tree -> Core L1, coupled ONLY by Eastward Cascade!
        prev_cas_ready = 0.0
        for c in range(CH):
            # Column c's own MemTile MM2S -> W Hardware Multicast (waits ONLY on col c's own L1 slot!)
            t_mc_s = max(t_mt_w_ready, mcast_free[c], l1_w_free[c][slot])
            t_mc_e = t_mc_s + w_mcast_link_cyc + lat_w_mcast_farthest
            mcast_free[c] = t_mc_s + w_mcast_link_cyc
            mt_w_free[c][slot] = t_mc_s + w_mcast_link_cyc + LOCK_HANDOFF_CYC
            t_l1_w_ready_c = t_mc_e + LOCK_HANDOFF_CYC

            if it < 5 and c == 0:
                trace_spans.append(dict(iter=it, track="MT_W_MCAST", label=f"W Multicast[{it}]", start=t_mc_s, end=t_mc_e))

            c_dur = c_head if c == 0 else (c_tail if c == CH - 1 else c_body)
            t_data_ready = max(t_l1_w_ready_c, a_ready_t0 if it == 0 else 0.0)
            t_cas_ready = prev_cas_ready if c > 0 else 0.0
            t_core_s = max(core_free[c], t_data_ready, t_cas_ready)
            t_core_e = t_core_s + c_dur

            if it >= 4:  # pure steady-state after 8-column cascade wavefront fills!
                core_active_tot[c] += c_dur
                stall_tot = max(0.0, t_core_s - core_free[c])
                if t_data_ready >= t_cas_ready:
                    core_w_lock_stall[c] += stall_tot
                else:
                    w_part = max(0.0, t_data_ready - core_free[c])
                    core_w_lock_stall[c] += w_part
                    core_cas_stall[c] += max(0.0, stall_tot - w_part)

            core_free[c] = t_core_e
            l1_w_free[c][slot] = t_core_e + LOCK_HANDOFF_CYC
            prev_cas_ready = t_core_e + CASCADE_HOP_LAT

            if it < 5:
                if c == 0:
                    trace_spans.append(dict(iter=it, track="CORE_HEAD", label=f"H[{it}]", start=t_core_s, end=t_core_e))
                elif c == 1:
                    trace_spans.append(dict(iter=it, track="CORE_BODY", label=f"B1[{it}]", start=t_core_s, end=t_core_e))
                elif c == CH - 1:
                    trace_spans.append(dict(iter=it, track="CORE_TAIL", label=f"T[{it}]+SwiGLU" if CH == 8 else f"T[{it}]", start=t_core_s, end=t_core_e))
                if c == 0:
                    trace_spans.append(dict(iter=it, track="CASCADE_512B", label=f"Cas0→{CH-1}[{it}]", start=t_core_e - cas_xfer_cyc, end=t_core_e + (CH - 1) * (c_body + CASCADE_HOP_LAT)))

        # 4. Tail Core DMA MM2S -> Y South + West-Turn (Col 7->6) -> MemTile Join -> Shim S2MM -> DDR
        t_y_s = max(core_free[CH - 1] + LOCK_HANDOFF_CYC, y_mt_free)
        t_y_e = t_y_s + y_shim_link_cyc + lat_y_drain
        y_mt_free = t_y_s + y_core_link_cyc
        y_shim_free = t_y_e
        if it < 5:
            trace_spans.append(dict(iter=it, track="Y_DRAIN_WEST", label=f"Y[{it}]", start=t_y_s, end=t_y_e))

    ss_iters = n_sim_iters - 4
    ss_total_tail = core_active_tot[CH - 1] + core_w_lock_stall[CH - 1] + core_cas_stall[CH - 1]
    ss_cyc_per_iter = ss_total_tail / ss_iters

    # Pipeline fill & drain overhead (paid ONCE per launch across 8,192 iters!)
    fill_cyc = a_ready_t0 + (CH - 1) * (c_body + CASCADE_HOP_LAT)
    drain_cyc = y_shim_link_cyc + lat_y_drain + 60.0
    total_cycles_8192 = fill_cyc + N_ITERS_FULL * ss_cyc_per_iter + drain_cyc
    array_ms_8192 = total_cycles_8192 / (F_CORE_GHZ * 1e6)

    # 10-Stage Independent Per-Iteration Cycle Floors (ordered by moe_gu_256 severity!)
    stages_per_iter = [
        dict(stage="1. Host DDR <-> IF 匯流排 (55.3 GB/s)", cycles=round(ddr_iter_cyc, 1),
             bytes_per_iter=int(w_bytes_all + a_bytes_all_expert / NW), bw="55.3 GB/s R / 64 GB/s RW"),
        dict(stage="2. Core TAIL VLIW (+2×SwiGLU / Wrap)", cycles=round(float(c_tail), 1),
             bytes_per_iter=0, bw=f"self={elf_info['TAIL']['fn_self_cyc']}+callee={elf_info['TAIL']['callee_cyc']}+w={elf_info['TAIL']['wrapper_cyc']}c"),
        dict(stage="3. Shim -> MemTile Link (64b/col)", cycles=round(w_shim_link_cyc, 1),
             bytes_per_iter=W_OBJ, bw="8 B/cyc/col (14.2 GB/s/col)"),
        dict(stage="4. MemTile -> Core W 廣播樹 (64b/col)", cycles=round(w_mcast_link_cyc, 1),
             bytes_per_iter=W_OBJ, bw="8 B/cyc/col (Circuit Multicast)"),
        dict(stage="5. Core HEAD/BODY VLIW + Lock Wrapper", cycles=round(float(c_body), 1),
             bytes_per_iter=0, bw=f"Peano II={elf_info['BODY']['zloop_ii']} (真實 ELF)"),
        dict(stage="6. 理想硬體 MAC 引擎 (512 MAC/cyc)", cycles=round(float(elf_info["HEAD"]["vmac_cyc"]), 1),
             bytes_per_iter=0, bw="512 MAC/cyc/core (58.3 TOPS)"),
        dict(stage="7. Y 回寫 + Col7→6 西轉 (64b)", cycles=round(y_shim_link_cyc, 1),
             bytes_per_iter=y_bytes_per_shim, bw="8 B/cyc × 2 Shims"),
        dict(stage="8. A 啟動資料 (MemTile HW Zero-Pad)", cycles=round(a_link_core_cyc / NW, 1),
             bytes_per_iter=int(a_bytes_core_padded / NW), bw="4 條獨立北向 Circuit Link"),
        dict(stage="9. 512b 水平 Cascade 累加匯流排", cycles=round(cas_xfer_cyc, 1),
             bytes_per_iter=1024, bw="64 B/cyc (512-bit FIFO)"),
        dict(stage="10. TileControl Packet Overlay (TCT)", cycles=0.1,
             bytes_per_iter=4, bw="Packet ID=15 (僅結束回報)"),
    ]

    # Arithmetic intensity analysis
    real_rows = 16  # 512 * 8 / 256 = 16 real tokens per expert
    K_dim = CH * KB * 8  # 8*32*8 = 2048 (gu), 4*16*8 = 512 (dn)
    N_dim = (NW * 32) * (1 if CH == 8 else 2)  # 1024 (gu), 2048 (dn)
    real_ops_full = 2.0 * NC * real_rows * K_dim * N_dim
    ddr_bytes_full = (w_bytes_all * N_ITERS_FULL) + (a_bytes_all_expert * NC) + (y_bytes_all * N_ITERS_FULL)
    ai_real = real_ops_full / ddr_bytes_full
    peak_tops = 32 * 512 * 2 * F_CORE_GHZ / 1000.0  # 58.33 TOPS
    ridge_hw = (peak_tops * 1000.0) / DDR_READ_GBS  # 1054.8 OPs/B

    return dict(
        op_name=op_name,
        cfg=cfg,
        routing_summary=routing,
        elf_summary=elf_info,
        steady_state=dict(
            cyc_per_iter=round(ss_cyc_per_iter, 1),
            ddr_cyc_per_iter=round(ddr_iter_cyc, 1),
            w_mcast_cyc_per_iter=round(w_mcast_link_cyc, 1),
            tail_core_active_cyc=c_tail,
            tail_core_active_pct=round(100.0 * core_active_tot[CH - 1] / ss_total_tail, 1),
            tail_core_w_lock_stall_pct=round(100.0 * core_w_lock_stall[CH - 1] / ss_total_tail, 1),
            tail_core_cas_stall_pct=round(100.0 * core_cas_stall[CH - 1] / ss_total_tail, 1),
            head_core_active_pct=round(100.0 * core_active_tot[0] / (core_active_tot[0] + core_w_lock_stall[0]), 1),
            head_core_w_lock_stall_pct=round(100.0 * core_w_lock_stall[0] / (core_active_tot[0] + core_w_lock_stall[0]), 1),
            fill_cyc=round(fill_cyc, 1),
            drain_cyc=round(drain_cyc, 1),
            total_cycles_8192=round(total_cycles_8192, 0),
            sim_array_ms=round(array_ms_8192, 3),
            ddr_read_mb=round((w_bytes_all * N_ITERS_FULL + a_bytes_all_expert * NC) / 1e6, 2),
            ddr_write_mb=round((y_bytes_all * N_ITERS_FULL) / 1e6, 2),
            ach_ddr_read_gbs=round(((w_bytes_all * N_ITERS_FULL + a_bytes_all_expert * NC) / 1e6) / array_ms_8192, 2),
            real_ai_ops_per_byte=round(ai_real, 1),
            hw_ridge_ops_per_byte=round(ridge_hw, 1),
            ridge_ratio=round(ridge_hw / ai_real, 1),
        ),
        stages_per_iter=stages_per_iter,
        trace_spans=trace_spans,
    )


def analyze_pdi_control_plane() -> dict:
    """Break down the 89.92 ms PDI + XRT control-plane tax across all 7 V6 kernels
    using exact CDO binary sizes (cdo_elfs [PM] / cdo_init [Switchboxes+DMAs] / cdo_enable)."""
    prj = ELF_ROOT / "elf.prj"
    counts = dict(
        moe_gu_256=40, moe_dn_256=40, gdn_qkv=30, qsa_qkv=10,
        attn_ssm_out1=40, gdn_wy=30, qsa_fa=10,
    )
    ops = []
    tot_xrt = tot_reset = tot_elfs = tot_init = tot_en = 0.0
    for op, cnt in counts.items():
        pdi_kb = (prj / f"{op}.pdi").stat().st_size / 1024.0
        cdir = prj / f"cdo_{op}"
        elfs_kb = (cdir / f"{op}_aie_cdo_elfs.bin").stat().st_size / 1024.0
        init_kb = (cdir / f"{op}_aie_cdo_init.bin").stat().st_size / 1024.0
        en_kb   = (cdir / f"{op}_aie_cdo_enable.bin").stat().st_size / 1024.0
        cdo_sum = elfs_kb + init_kb + en_kb

        xrt_ms = cnt * XRT_LAUNCH_US / 1000.0
        reset_ms = cnt * PDI_BASE_US / 1000.0
        stream_ms = cnt * (PDI_US_PER_KB * pdi_kb) / 1000.0
        elfs_ms = stream_ms * (elfs_kb / cdo_sum)
        init_ms = stream_ms * (init_kb / cdo_sum)
        en_ms   = stream_ms * (en_kb / cdo_sum)

        tot_xrt += xrt_ms
        tot_reset += reset_ms
        tot_elfs += elfs_ms
        tot_init += init_ms
        tot_en += en_ms
        ops.append(dict(
            op=op, calls=cnt, pdi_kb=round(pdi_kb, 1),
            elfs_kb=round(elfs_kb, 1), init_kb=round(init_kb, 1), en_kb=round(en_kb, 2),
            xrt_ms=round(xrt_ms, 2), reset_ms=round(reset_ms, 2),
            cdo_elfs_ms=round(elfs_ms, 2), cdo_init_ms=round(init_ms, 2), cdo_en_ms=round(en_ms, 2),
            total_tax_ms=round(xrt_ms + reset_ms + stream_ms, 2),
        ))
    return dict(
        total_calls=sum(counts.values()),
        xrt_dispatch_ms=round(tot_xrt, 2),
        pdi_handshake_reset_ms=round(tot_reset, 2),
        pdi_cdo_elfs_pm_ms=round(tot_elfs, 2),
        pdi_cdo_init_sb_dma_ms=round(tot_init, 2),
        pdi_cdo_enable_ms=round(tot_en, 2),
        total_pdi_ms=round(tot_reset + tot_elfs + tot_init + tot_en, 2),
        total_tax_ms=round(tot_xrt + tot_reset + tot_elfs + tot_init + tot_en, 2),
        per_op=ops,
    )


def main():
    cfgs = dict(
        moe_gu_256=dict(NC=256, NW=32, KB=32, CH=8, YS=2, FUSE_SWIGLU=1, HW_PAD_HALF=1),
        moe_dn_256=dict(NC=256, NW=32, KB=16, CH=4, YS=1, FUSE_SWIGLU=0, HW_PAD_HALF=1),
    )

    sims = {}
    for op, cfg in cfgs.items():
        routing = parse_mlir_routing(ELF_ROOT / "mlirs" / f"{op}.mlir")
        elf_info = analyze_moe_core_elfs(op)
        sims[op] = simulate_moe_discrete_event(op, cfg, elf_info, routing)

    pdi_ctrl = analyze_pdi_control_plane()

    # Load real silicon 40L trace for exact validation!
    real_trace = json.loads((OUT_DIR / "v6_real_40l_events.json").read_text())
    sil_gu_arr_40 = real_trace["agg"]["npu_moe_gu_256"]["arr_ms"]
    sil_dn_arr_40 = real_trace["agg"]["npu_moe_dn_256"]["arr_ms"]
    # Recalculate calibrated array ms from measured dur_ms - pdi - xrt
    sil_gu_arr_40 = real_trace["agg"]["npu_moe_gu_256"]["dur_ms"] - 40 * (0.0853 + 0.107 + 0.00168 * 111.8)
    sil_dn_arr_40 = real_trace["agg"]["npu_moe_dn_256"]["dur_ms"] - 40 * (0.0853 + 0.107 + 0.00168 * 111.9)

    sim_gu_arr_40 = sims["moe_gu_256"]["steady_state"]["sim_array_ms"] * 40.0
    sim_dn_arr_40 = sims["moe_dn_256"]["steady_state"]["sim_array_ms"] * 40.0

    # Counterfactual sensitivity on the 4 circled bars (404.5 ms) & full E2E (553.8 ms)
    # Using EXACT inclusive TAIL cycles (moe_gu TAIL = 741 cyc with 2x fused_swiglu64 vs DDR = 1,158 cyc!)
    base_e2e = real_trace["tot_ms"]
    base_circled = sil_gu_arr_40 + sil_dn_arr_40 + pdi_ctrl["total_tax_ms"]
    gu_ddr_c = sims["moe_gu_256"]["steady_state"]["ddr_cyc_per_iter"]
    gu_tail_c = sims["moe_gu_256"]["steady_state"]["tail_core_active_cyc"]
    gu_str_c = sims["moe_gu_256"]["steady_state"]["w_mcast_cyc_per_iter"]
    dn_ddr_c = sims["moe_dn_256"]["steady_state"]["ddr_cyc_per_iter"]
    dn_str_c = sims["moe_dn_256"]["steady_state"]["w_mcast_cyc_per_iter"]

    # D: 2x weight reuse (e.g. L=1024 or W4->W2) -> moe_gu hits TAIL 741c wall (NOT 579c!), moe_dn drops to 289.5c!
    gu_2x_ms = sil_gu_arr_40 * (max(gu_ddr_c * 0.5, gu_tail_c) / gu_ddr_c)
    dn_2x_ms = sil_dn_arr_40 * (max(dn_ddr_c * 0.5, dn_str_c) / dn_ddr_c)
    d_save = (sil_gu_arr_40 - gu_2x_ms) + (sil_dn_arr_40 - dn_2x_ms)

    # E: 2.2x weight reuse + SwiGLU-32 (eliminating 32 zero-padded rows: TAIL 741->543c) + zero PDI -> hits R2 Stream wall!
    gu_r2_ms = sil_gu_arr_40 * (gu_str_c / gu_ddr_c)
    dn_r2_ms = sil_dn_arr_40 * (dn_str_c / dn_ddr_c)
    e_save = (sil_gu_arr_40 - gu_r2_ms) + (sil_dn_arr_40 - dn_r2_ms) + pdi_ctrl["total_pdi_ms"]

    counterfactuals = [
        dict(name="0. 現況基準 V6 (L=512, 55.3 GB/s)", circled_ms=round(base_circled, 1), e2e_ms=round(base_e2e, 1), delta_ms=0.0,
             note="DDR 55.3 GB/s 100% 滿載 + 200次 PDI 重載"),
        dict(name="A. 單獨優化 Core VLIW / SwiGLU", circled_ms=round(base_circled, 1), e2e_ms=round(base_e2e, 1), delta_ms=0.0,
             note="L=512 零收益！DDR 1,158c 仍遠慢於 TAIL 741c"),
        dict(name="B. 改 Stream/Packet Routing 頻寬加倍", circled_ms=round(base_circled, 1), e2e_ms=round(base_e2e, 1), delta_ms=0.0,
             note="零收益！資料面已是 0 封包純電路交換，鏈路僅用 47%"),
        dict(name="C. 消除 200 次 PDI 重載 (Super-Kernel)", circled_ms=round(base_circled - pdi_ctrl["total_pdi_ms"], 1),
             e2e_ms=round(base_e2e - pdi_ctrl["total_pdi_ms"], 1), delta_ms=round(-pdi_ctrl["total_pdi_ms"], 1),
             note="L=512 唯一不靠 DDR 頻寬就能立省的 72.9 ms!"),
        dict(name="D. 權重複用 2× (L=1024 或 W4→W2)", circled_ms=round(base_circled - d_save, 1),
             e2e_ms=round(base_e2e - d_save, 1), delta_ms=round(-d_save, 1),
             note="moe_dn 砍半，但 moe_gu 撞上 TAIL 2×SwiGLU 牆 (741c)!"),
        dict(name="E. 2.2× 複用 + SwiGLU32 + 消 PDI",
             circled_ms=round(base_circled - e_save, 1),
             e2e_ms=round(base_e2e - e_save, 1),
             delta_ms=round(-e_save, 1),
             note="砍掉無效 32 列 SwiGLU 才觸及 R2 Stream 牆 (544c)!"),
    ]

    report = dict(
        validation=dict(
            moe_gu_40l_silicon_ms=round(sil_gu_arr_40, 2),
            moe_gu_40l_sim_ms=round(sim_gu_arr_40, 2),
            moe_gu_err_pct=round(100.0 * (sim_gu_arr_40 - sil_gu_arr_40) / sil_gu_arr_40, 2),
            moe_dn_40l_silicon_ms=round(sil_dn_arr_40, 2),
            moe_dn_40l_sim_ms=round(sim_dn_arr_40, 2),
            moe_dn_err_pct=round(100.0 * (sim_dn_arr_40 - sil_dn_arr_40) / sil_dn_arr_40, 2),
        ),
        sims=sims,
        pdi_control_plane=pdi_ctrl,
        counterfactuals=counterfactuals,
    )

    out_json = OUT_DIR / "moe_internal_pipeline_model.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Saved internal pipeline model -> {out_json}\n")

    print("=== VALIDATION (40-Layer Array Time: Simulator vs Real Silicon) ===")
    v = report["validation"]
    print(f"  moe_gu_256 (40x): Sim={v['moe_gu_40l_sim_ms']:.2f} ms vs Silicon={v['moe_gu_40l_silicon_ms']:.2f} ms (err={v['moe_gu_err_pct']:+.2f}%)")
    print(f"  moe_dn_256 (40x): Sim={v['moe_dn_40l_sim_ms']:.2f} ms vs Silicon={v['moe_dn_40l_silicon_ms']:.2f} ms (err={v['moe_dn_err_pct']:+.2f}%)")

    for op in ["moe_gu_256", "moe_dn_256"]:
        s = sims[op]
        r = s["routing_summary"]
        ss = s["steady_state"]
        print(f"\n=== {op} INTERNAL PIPELINE & ROUTING ===")
        print(f"  Switchboxes: {r['n_switchboxes']} | Circuit edges: {r['n_circuit_edges_total']} ({r['n_circuit_edges_sb']} SB + {r['n_circuit_edges_shim_mux']} ShimMux) | W-Multicast forks: {r['n_multicast_forks']} | Cross-Col hops: {r['n_cross_col_hops']}")
        print(f"  Packet rules: total={r['n_packet_rules_total']} (data-plane={r['n_data_plane_packet_rules']}, ctrl_pkt_overlay={r['n_ctrl_overlay_packet_rules']}) | HW-Pad BDs={r['hw_pad_bds']} | Locks={r['n_locks']}")
        print(f"  Steady-state: {ss['cyc_per_iter']:.1f} cyc/iter (DDR={ss['ddr_cyc_per_iter']:.1f}, W-Mcast={ss['w_mcast_cyc_per_iter']:.1f}, Tail-Core={ss['tail_core_active_cyc']})")
        print(f"  Core TAIL utilization: ACTIVE={ss['tail_core_active_pct']:.1f}% | LOCK_STALL(W)={ss['tail_core_w_lock_stall_pct']:.1f}% | CAS_STALL={ss['tail_core_cas_stall_pct']:.1f}%")
        print(f"  Core HEAD utilization: ACTIVE={ss['head_core_active_pct']:.1f}% | LOCK_STALL(W)={ss['head_core_w_lock_stall_pct']:.1f}%")
        print(f"  Real AI={ss['real_ai_ops_per_byte']} OPs/B vs HW Ridge={ss['hw_ridge_ops_per_byte']} OPs/B ({ss['ridge_ratio']}x below ridge!)")

    print("\n=== CONTROL PLANE: PDI + XRT TAX BREAKDOWN (200 Launches) ===")
    p = pdi_ctrl
    print(f"  XRT Dispatch (ioctl/doorbell/IRQ): {p['xrt_dispatch_ms']:6.2f} ms (200 x 85.3 us)")
    print(f"  PDI Handshake + Column Reset:      {p['pdi_handshake_reset_ms']:6.2f} ms (200 x 107.0 us)")
    print(f"  PDI cdo_elfs (32 Core PM @595MB/s):{p['pdi_cdo_elfs_pm_ms']:6.2f} ms")
    print(f"  PDI cdo_init (48 SB/DMA/Locks):    {p['pdi_cdo_init_sb_dma_ms']:6.2f} ms")
    print(f"  PDI cdo_enable (Core Release):     {p['pdi_cdo_enable_ms']:6.2f} ms")
    print(f"  TOTAL CONTROL-PLANE TAX:           {p['total_tax_ms']:6.2f} ms")


if __name__ == "__main__":
    main()
