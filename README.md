# XDNA2 (`AIE2P`) Microarchitectural DMA-to-Engine Pipeline Simulator & Full-System LLM Roofline Emulator

A silicon-calibrated **DMA → MemTile → AXI4-Stream → L1 SRAM Bank → 7-Slot VLIW Core → Cascade → DMA** discrete-event pipeline simulator, per-PC Peano ELF instruction analyzer, `EventTime` + `EventPC` hardware trace aligner, and 32-thread parallel full-model emulator for **AMD XDNA2 (`AIE2P` / Ryzen AI MAX+ 395 Strix Halo, 8×4 array)**.

Companion to [`rdna35-roofline-estimator`](https://github.com/AyaSakura-comp/rdna35-roofline-estimator) and [`xdna2-llm-wiki`](https://github.com/AyaSakura-comp/xdna2-llm-wiki).

![Qwen4-35B-A3B V4 -> V5 -> V6 Roofline Closure](results/qwen4_v6_roofline_closure.png)

---

## Highlights & Silicon Alignment

### 1. Microkernel Cycle Alignment (`EventTime` + `EventPC`, 13 Workloads)
- **5 Core Diagnostic Workloads (`W1–W5`)**: **`0.97%` Total Cycle MAPE** across compute-bound GEMM (`W1`), single-buffered DMA lock-stall (`W2`), bad-schedule dual-load L1 bank conflict (`W3`), MoE W4A8 unpack (`W4`), and elementwise DMA-bound (`W5`).
- **All 13 Calibrated + Co-Design Optimization Workloads**: **`0.49%` ACTIVE Cycle MAPE** and **`3.31%` Total Cycle MAPE**.
- **Pinpoints exact stalling instructions (`EventPC`)**: correlates Peano disassembled VLIW bundles against real AIE2P hardware `EventPC` samples (`LOCK_STALL`, `MEMORY_STALL`, `ACTIVE`, `INSTR_VECTOR`, `INSTR_LOAD`, `INSTR_STORE`) and physical 8 KiB L1 SRAM bank layouts extracted via `llvm-nm`.

![XDNA2 Simulator vs Hardware Alignment](results/xdna2_sim_vs_hw_alignment.png)

### 2. Zero-Fudge-Factor Full-Model Emulation: Real 40-Layer Qwen4-35B-A3B (`L=512`)
Directly ingests real compiled Peano Core ELFs (`core_0_2`, `core_1_2`, `core_7_2`), physical L1 bank maps, and real `.pdi` binaries across all **9 production NPU operators** (running in **`60–79 ms`** across 32 CPU threads with one unified Strix Halo physical spec):

| Build Generation | Per-Op MAPE (9 ops) | 40L NPU ELF (Emulator) | 40L NPU ELF (Silicon @ 1.80 GHz) | 40L Error | Pure Array (Zero-PDI) | 40L E2E (`hetero`) |
|---|---:|---:|---:|---:|---:|---:|
| **V4** (Baseline) | `1.95%` | `498.24 ms` | `497.22 ms` | **`+0.20%`** | `405.91 ms` (`1,261 tok/s`) | `595.6 ms` (`860 tok/s`) |
| **V5** (VLIW + `kv1 d=2`) | `3.37%` | `484.96 ms` | `479.04 ms` | **`+1.24%`** | `393.29 ms` (`1,302 tok/s`) | `586.7 ms` (`873 tok/s`) |
| **V6** (2-FIFO bfp + Causal Skip + `A_RES`) | **`2.56%`** | **`468.47 ms`** | **`470.01 ms`** | **`-0.33%`** | **`378.55 ms` (`1,353 tok/s`)** | **`557.5–560.2 ms` (`914–918 tok/s`)** |
| **Physical Hardware Roofline** | — | — | `460.3 ms` *(Full-ELF)* | `V6 = 98.3%` | `381.0 ms` *(~99%)* | `~530 ms` *(~95%)* |

### 3. Emulator- & Trace-Guided Silicon Speedups Proven via `EventTime`
- **`gdn_wy` (30 layers, Chunked-WY Gated DeltaNet)**:
  - `double-bfp16ebs8` L1 state (`32 → 18 KiB`) unlocked `qk1 depth=2` ping-pong + persistent 2-FIFO streaming (`lf0`/`lf1`/`sf`) + diagonal `bfp16` matrix Step 7.
  - Silicon `EventTime` (4 chunks, `Tile(6,2)`): **`82,262` (V4) → `57,388` (V5) → `33,509` cycles (V6, `2.45×` fewer cycles)**; **`LOCK_STALL`: `3,085 → 20 cycles` (`0.06%`)**.
  - Standalone xclbin: **`0.824 → 0.380 ms`** (`2.17×`, `91.3%` of DDR roof); Full-ELF: **`1.524 → 1.048 ms`**.
- **`qsa_fa` (10 layers, Causal GQA FlashAttention)**:
  - 8-BD cyclic causal MemTile DMA ring skips **43.75%** of future KV tiles (`1,024 → 576` tiles) + single dynamic Worker loop shrinks `qsa_fa.pdi` **`288.7 → 177.6 KB`**.
  - Silicon `EventTime` (1 pair): **`230,682` (V4) → `137,451` (V5) → `106,440` cycles (V6, `2.17×` fewer cycles)**.
  - Standalone xclbin: **`1.357 → 0.492 ms`** (`2.76×`, `98.1%` of causal MemTile DMA roof); Full-ELF: **`1.967 → 0.945 ms`** (`2.08×`).

### 4. Internal Inter-Tile Routing, Packet-Overlay, Control-Plane PDI & 40L Event Time Breakdown
- **Lowered Switchbox & Packet-Routing Extraction (`mlir_parser.py`, `sim_moe_internal_pipeline.py`)**:
  - Directly parses all **48 lowered `aie.switchbox`** + `aie.shim_mux` blocks, circuit-switched `aie.connect` edges (`246` on `moe_gu_256`, `258` on `moe_dn_256`), hardware multicast forks (`24` W-broadcast forks across 8 cols), cross-column East/West hops (`4` West-Turn hops `Col 7→6` on `moe_gu_256`), MemTile `const_pad_after=36` HW zero-padding BDs (`64`), `aiex.npu.load_pdi` runtime sequences, and `aie.packet_rules` / `aie.amsel` / `aie.masterset`.
  - Confirms **0 data-plane packet-switched rules** on MoE/Dense streams (100% deterministic circuit-switched + hardware multicast + 512-bit cascade); packet switching is used **exclusively** for the 8 Shim `TileControl:0 → South:0` (`ID=15, amsel<5>(3)`, `{aie.is_ctrl_pkt_overlay}`) completion token overlays.
- **Exact Inclusive ELF Call-Graph & Per-Column Stall Attribution (`qwen4_real_emulator.py`, `sim_moe_internal_pipeline.py`)**:
  - Extracts real `main()` lock-wrapper strides (`8 cyc` HEAD/BODY, `16 cyc` TAIL) and follows static `jl` callees (capturing `2 × _ZL14fused_swiglu64 = +396 cyc` on `moe_gu_256` `TAIL core_7_2`, raising true TAIL active cycles to **`741 cyc`** — making **`R4_TAIL_FUSED_SWIGLU` (`741c`) the #2 bottleneck ahead of `R2_STREAM` (`544c`)** behind `R1_DDR` (`1,158c`)!).
  - Models per-column independent MemTile L2 + W Multicast feeding the 8-col cascade wavefront (`+1.96%` `moe_gu` / `+1.22%` `moe_dn` vs real silicon), showing how Host DDR starvation manifests as **`75.9% W LOCK_STALL` on Col 0 (HEAD)** and propagates East as **`75.3% / 36.0% CASCADE_STALL` on Col 1–7 (BODY/TAIL)**.
- **Control-Plane PDI CDO Breakdown (`89.92 ms` across 200 Full-ELF launches)**:
  - Decomposes real `cdo_elfs.bin` (**`37.03 ms`**, 32-core 16 KiB PM over `595 MB/s` config bus), uC column reset handshake (`21.40 ms`), Host XRT dispatch (`17.06 ms`), `cdo_init.bin` (`14.22 ms`, 48 switchboxes/DMAs/locks), and `cdo_enable.bin` (`0.21 ms`).

![MoE 8x6 Tile Routing & Control-Plane PDI Architecture](results/time_breakdown/moe_tile_routing_and_pdi_architecture.png)
![MoE Cycle-Accurate Internal Pipeline & Bottleneck Sensitivity](results/time_breakdown/moe_cycle_accurate_pipeline_gantt.png)

### 5. Breaking `2,000+ tok/s` on 100% Pure AMD XDNA2 NPU-Only (`V9`, Zero GPU, All 14 Compute Ops on NPU)
At `L = 512`, pure XDNA2 NPU prefill hits a hard physics bandwidth wall at **`1,687 tok/s`** (`17.113 GB` MoE W4 weights / `56.4 GB/s` NPU Infinity Fabric read port = `303.4 ms`). By lifting arithmetic intensity and eliminating all microarchitectural bottlenecks across **14 FP32-verified pure-NPU kernels** (0% GPU, cold 8-bank DRAM weights, `npuclk = 1.81 GHz`, `60–70 W` socket power):
- **RP-Tiled MoE W4 + 0-`inv` Vector Chebyshev Minimax SwiGLU (`moe_w4_core_v8.cc`)**: `RP = 2/4` (`M_tile = 64/128` real tokens/expert, zero padding) cuts `vldb.unpack` per row-block in half, adds post-MAC parallel cascade, uses `YS = 2` 4-shim write on `moe_dn`, and replaces 64-lane scalar `aie::inv` with 100% vector `1/(1+t)` minimax (`cos = 0.999996` vs FP32, `-410 cyc/iter`).
- **`B = 4` Single-BF16-O Causal GQA FlashAttention (`qsa_fa_core_v7.cc`)**: Shrinks `st` from `8,704 → 4,608 B` (`min_cos = 0.999657` across all 16 Q heads), unlocking 4 concurrent Q-blocks in L1 (`4×` less KV DDR & stream) + 4-accumulator linear-pointer O-update (`2.6×` faster).
- **Hand-Scheduled 85%-VMAC `ASM W8` (`gen_qwen4_w8_asm.py`, `cos = 0.999999`) + Zero-Spill Compact `v7b`** across all 7 Dense W8 projections (`P = 8/16` MemTile `W` replay).
- **Full-Duplex Pure-NPU Non-GEMM Kernels (`elem_core_v9.cc`)**: Fused `resid_rmsnorm` (`sum_cos = 0.999997`, `norm_cos = 0.999992`), channel-sharded causal `conv1d_k4` + vector SiLU (`cos = 0.999827`, `62.2 ms / 30L`), and 0-`inv` vector `swiglu` (`cos = 0.999977`, `21.3 ms / 40L`).

| V9 Pure XDNA2 NPU-Only Mode (40 Layers, 0% GPU, Cold 8-Bank Weights) | Seq Len `L` | Median Latency | **Throughput** | Socket Power |
|---|---:|---:|---:|---:|
| **`v9_pure_npu_11ops_2048`** (All 11 Matrix/MoE/HC/GDN/QSA/Router/ShExp on NPU) | `2,048` | `897.20 ms` | **`2,282.7 tok/s`** | `67.9 W` |
| **`v9_pure_npu_11ops_4096`** (All 11 Matrix/MoE/HC/GDN/QSA/Router/ShExp on NPU) | `4,096` | `1,470.02 ms` | **`2,786.4 tok/s`** | `59.6 W` |
| **`v9_pure_npu_14ops_all_compute_4096`** (All 14 Compute Ops on NPU, 0 CPU compute) | `4,096` | `1,875.15 ms` | **`2,184.4 tok/s`** | `69.5 W` |
| **`v9_pure_npu_full_e2e_4096`** (All 14 NPU Ops + Exact-DAG Gather/Scatter + `bo.sync`) | `4,096` | `2,000.11 ms` | **`2,047.9 tok/s`** | `64.3 W` |

![Qwen4-35B-A3B Pure NPU-Only Trajectory](results/time_breakdown/qwen4_v9_pure_npu_trajectory.png)
![Qwen4-35B-A3B V9 Pure NPU-Only L=4096 Breakdown](results/time_breakdown/qwen4_v9_pure_npu_4096_breakdown.png)

---

## Calibrated Strix Halo XDNA2 (`AIE2P`) Physical Spec (`spec_db.py`, `qwen4_real_emulator.py`)

| Subsystem | Parameter | Silicon-Calibrated Value | Notes |
|---|---|---:|---|
| **Array Clock** | Sustained H-clock (DPM7) | **`1.78–1.80 GHz`** | Measured live via SMU (`npuclk_mhz`) |
| **DDR ↔ Shim** | Aggregate Read / R+W Sum | **`55.3 GB/s`** / **`60.8–64.0 GB/s`** | Infinity Fabric / NPU AXI port @ `fclk=2.0 GHz` |
| **On-Chip Links** | AXI4-Stream / TileDMA / MemTileDMA | **`8.0 B/cyc`** (64-bit) | Verified on synchronized 4-unit `EventTime` traces |
| **Cascade** | Horizontal neighbor cascade | **`64.0 B/cyc`** (512-bit, `4 cyc` hop) | Models pre-MAC wavefront vs post-MAC parallel cascade |
| **L1 SRAM Banks** | Physical bank layout | **`8 × 8 KiB = 64 KiB/tile`** | Extracted from linked ELF (`0x70000..0x7FFFF`); flags dual-load same-bank `+1 cyc` stalls |
| **Pipeline Latencies** | Shim setup / Stream hop / Lock handoff | **`2,050`** / **`30`** / **`4` cycles** | Measured from hardware trace alignment |
| **Full-ELF PDI Tax** | `--expand-load-pdis` config DMA law | **`85.3 + 107.0 + 1.680 × pdi_kb` µs** | Measured `595 MB/s` uC `blockwrite` DMA (`R² = 0.9998`) |

---

## Repository Layout

```text
xdna2-pipe-sim/
├── spec_db.py                      # Official AM027/AIE2P + silicon-calibrated Strix Halo spec database
├── elf_analyzer.py                 # Peano AIE2P 7-slot VLIW disassembler, ZLOOP & SW-loop cycle/NOP/spill analyzer
├── mlir_parser.py                  # IRON/MLIR-AIE lowered dataflow, DMA BD, lock & L1 bank extractor
├── pipeline_sim.py                 # 5-stage (R1 DDR, R2 Stream, R3 L1/Lock, R4 VLIW, R5 MAC) discrete-event simulator
├── cli.py                          # Standalone CLI for analyzing any MLIR + ELF (+ optional EventTime/EventPC)
├── hw_trace_runner.py              # AIE2P EventTime & EventPC hardware trace builder, runner & packet decoder
├── design_builder.py               # W1–W5 calibration workload IRON design builder
├── align_and_plot.py               # Calibration alignment & 4-panel Sim-vs-HW validation plotter
├── parallel_sweep.py               # 32-thread parallel tile/schedule co-design sweep engine
├── opt_design_builder.py           # Multi-round co-design candidate IRON builder
├── opt_iter_runner.py              # Iterative co-design silicon verification runner
├── qwen4_real_emulator.py          # 32-thread real-case 40-layer Qwen4-35B-A3B full-system NPU emulator (V4/V5/V6)
├── qwen4_hw_trace.py               # Real production Qwen4 kernel EventTime + EventPC silicon tracer
├── bench_qwen4_isolated.py         # Isolated per-op Full-ELF vs xclbin PDI-tax benchmark harness
├── plot_codesign_summary.py        # Co-design trajectory plotter
├── plot_qwen4_emulation_report.py  # Qwen4 emulation parity & sequence-scaling report plotter
├── plot_qwen4_v6_roofline.py       # 4-panel V4 -> V5 -> V6 -> Hardware Roofline closure plotter
├── sim_moe_internal_pipeline.py    # Cycle-accurate 48-tile routing, multicast, cascade & PDI CDO simulator
├── plot_moe_internal_pipeline.py   # 8x6 tile routing topology, PDI CDO breakdown & cycle-level Gantt plotter
├── plot_v6_micro_gantt.py          # Real-timestamp 40-layer & 2-layer hardware-track Gantt plotter
├── kernels/                        # AIE2P C++ calibration & co-design candidate microkernels (v1..v13)
└── results/                        # Silicon calibration summaries, V4/V5/V6 A/B JSONs, EventTime metrics, time breakdowns & PNG charts
```

---

## Quick Start

### 1. Inspect a Compiled IRON MLIR + Peano Core ELF via CLI
```bash
python3 cli.py \
  --mlir path/to/input_with_addresses.mlir \
  --elf  path/to/main_core_0_2.elf \
  --kernel my_gemm_kernel \
  --iters 16 --macs 524288 --dtype int8
```
Pass `--event-time` and `--event-pc` JSON files (captured via `hw_trace_runner.py`) to cross-check simulated stage cycles and per-PC stall hotspots against real silicon counters.

### 2. Run 32-Thread Real-Case Qwen4-35B-A3B Full-System Emulation
```bash
python3 qwen4_real_emulator.py
```
Requires Peano `llvm-objdump` / `llvm-nm` (`PEANO_INSTALL_DIR`) and compiled Qwen4 ELF directories (or inspect the bundled silicon & emulator alignment snapshots in [`results/`](results/)).

### 3. Re-generate the Roofline Closure & Alignment Charts
```bash
python3 plot_qwen4_v6_roofline.py
```
Works out of the box using the bundled JSON snapshots in `results/` (only requires `numpy` and `matplotlib`).

---

## Co-Design Optimization Trajectory (Microkernel Exploration)

![Co-Design Optimization Trajectory](results/xdna2_codesign_optimization_trajectory.png)

---

## License

MIT License — see [LICENSE](LICENSE).
