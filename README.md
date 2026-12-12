# XDNA2 (`AIE2P`) Microarchitectural DMA-to-Engine Pipeline Simulator & Full-System LLM Roofline Emulator

A silicon-calibrated **DMA → MemTile → AXI4-Stream → L1 SRAM Bank → 7-Slot VLIW Core → Cascade → DMA** discrete-event pipeline simulator, per-PC Peano ELF instruction analyzer, `EventTime` + `EventPC` hardware trace aligner, and 32-thread parallel full-model emulator for **AMD XDNA2 (`AIE2P` / Ryzen AI MAX+ 395 Strix Halo, 8×4 array)**.

Companion to [`qwen4-npu-prefill`](https://github.com/AyaSakura-comp/qwen4-npu-prefill), [`rdna35-roofline-estimator`](https://github.com/AyaSakura-comp/rdna35-roofline-estimator), and [`xdna2-llm-wiki`](https://github.com/AyaSakura-comp/xdna2-llm-wiki).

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

### 6. Breaking `3,500+ tok/s` Continuous `L = 20,480` on 100% Pure AMD XDNA2 NPU-Only (`V14`, Zero GPU, `-0.13% / +0.87%` Real-ELF Parity!)
Through closed-loop `/xdna-opt` profiling, Peano ISA/VLIW redesign, IRON dataflow co-design, and continuous simulator re-calibration across **17 real compiled V14 kernels** merged into a single persistent ELF (`qwen4_20480_v14.elf`, `0% GPU`, cold 8-bank DRAM weights, `npuclk = 1.81 GHz`, `fclk = 2.0 GHz`, `54.6–70.1 W` socket power):

- **QSA FlashAttention V11 (`B=6, II=6`, `qsa_fa`, `-1,957 ms`, `2.41×`)**: Hand-scheduled `pair_kq_gemm_asm` + `softmax_pair_bf16_asm` + `pair_pv_update_asm` with single-launch `NHEX=214` (full `L=20,480`) keeping the `23.67 MB` 2-KV-head GQA cache 100% resident in Strix Halo's **32 MiB MALL** (`1,388 ms / 10L`, `min_cos = 0.99965`).
- **Shared-L1 Ping-Pong Fused Hyper-Connections (`hc_fused` V14C + `hc_down_red` V14 `V64b`, `-1,844 ms`, `2.79×`)**: Adjacent-tile Shared-L1 `ObjectFifo(depth=2)` runs Col 0/1 ∥ Col 2 ∥ Col 3 concurrently at 100% LPDDR5X full-duplex (`78 GB/s`), paired with zero-spill `V64b` 8-col cascade reduce (`58.2 GB/s` Read, `cos = 0.99988`).
- **RP=10 Routed MoE W4 + Zero-QEY `A1_DEPTH=2` Dense W8 (`moe_gu/dn`, `gdn/qsa_qkv`, `out1`, `shexp`, `-2,033 ms`)**: Single-launch `P=80` / `P=2` eliminates 5× PDI reloads; bank-disjoint Zero-QEY ASM eliminates all load-FIFO stalls; `OUT_BFP=1` keeps inter-op activations in native `bfp16ebs8`.
- **Matrix-Engine Neumann GDN WY + 100%-VMAC `update_state_bfp_asm` (`gdn_wy`, `-199 ms`, `1.74×`)**: Replaces scalar inversion with `(I - L)(I + L²)(I + L⁴)` matrix doubling + 5-accumulator `II = 6` `update_state_bfp_asm` (`267.4 ms / 30L`, `min_cos = 0.99962`).
- **Direct BFP16EBS8 Elementwise (`conv1d_k4_bfp`, `swiglu_bfp`, `-152 ms`, `1.95×`)**: 1-cycle `mul_8x8_8x8T(x, ID8X8)` hardware decode drives `conv1d_k4_bfp` to `78–79 GB/s` full-duplex (`160.3 ms / 30L`, `cos = 0.99979`).
- **Two-Half Double-Buffered MoE (`P=1`) + Post-MoE `hc_fused_p40` Overlap (`-734 ms`, `6.83×` host glue reduction)**: Hardware-verified NT-store (`_mm512_stream_si512` + `_mm_sfence()`) zero-sync coherence + pre-run `bo.sync(from_dev)` + pinned 16-core Zen 5 OpenMP hides 100% of Half-1 gather, 100% of `bo.sync`, and 100% of Half-0 + Half-1 scatter-reduce behind NPU compute (only `162.8 ms` / `2.8%` total E2E overhead!).

| Continuous `L = 20,480` Pure XDNA2 NPU-Only (40L, 0% GPU) | Real Silicon Wall | **Silicon TPS** | Real-ELF Sim (`qwen4_v14_emulator.py`) | Total Err | Bucket MAPE | SMU (`npuclk / socket_w / gfx%`) |
|---|---:|---:|---:|---:|---:|---|
| **V9 All-Compute** (5× 4K, 14 Ops) | `12,068.4 ms` | `1,697.0 tok/s` | `12,174.1 ms` | `+0.88%` | `2.65%` | `1810 MHz / 66.6 W / 1.0%` |
| **V9 Full-E2E** (5× 4K + Glue/Sync) | `12,661.7 ms` | `1,617.5 tok/s` | — | — | — | `1810 MHz / 70.0 W / 1.0%` |
| **V14 All-Compute** (13 Ops, Single-ELF) | **`5,579.3 ms`** | **`3,670.7 tok/s`** (`2.16×`) | **`5,571.9 ms`** | **`-0.13%`** | **`2.60%`** | `1810 MHz / 54.6–61.0 W / 1.0%` |
| **V14 Full-E2E** (17 ELFs + 2-Half Overlap) | **`5,742.1 ms`** | **`3,566.7 tok/s`** (`2.21×`) | **`5,792.3 ms`** | **`+0.87%`** | **`1.08%`** | `1810 MHz / 66.9–70.1 W / 1.0%` |

![Qwen4-35B-A3B V14 Continuous 20K 3500+ TPS Trajectory & Waterfall](results/qwen4_v14_3500tps_trajectory.png)
![Qwen4-35B-A3B V14 Breakdown & Calibrated Real-ELF Simulator Parity](results/qwen4_v14_breakdown_and_sim_parity.png)

### 7. Pushing Toward `4,000 tok/s` Continuous `L = 20,480` Pure AMD XDNA2 NPU-Only (`V15`, Zero GPU, `-0.40%` Err / `0.87%` MAPE!)
Continuing the closed-loop `/xdna-opt` cycle across **all 4 remaining compute-bound subsystems** (0% GPU, `gfx_act_pct = 1.0%`, cold 8-bank DRAM weights, `qwen4_20480_v15.elf` 17-kernel merged ELF):

- **QSA FlashAttention V12 (`fa_hex_noncausal_asm`, `-238.8 ms`)**: Stackless 3-pair register-resident ASM fast path (`99.1%` of KV tiles) eliminates `s_buf`/`pa_a`/`pa_b` L1 traffic with direct FP32 `dm0..dm3` softmax + overlapped `II=6` PV & `dm4` `l_update` (`1,397.7 → 1,158.9 ms / 10L`, `min_head_cos = 0.999705, nan = 0`).
- **MoE W4 V15b (`II=20` 4-Stage Rotating SwiGLU + `fill@4`, `-74.2 ms` `moe_gu`, `-14.8 ms` `moe_dn`)**: Moving constants to `lfl0/lfh0/lfl1/lfh1` + permanent `dm4=c0_f32` achieves `LDA ∩ LDB = ∅` (0 dual-load conflicts inside SwiGLU, `zloop=(80, 4)`), shrinking `moe_gu` `846.6 → 772.4 ms` (`min_cos >= 0.999981, nan = 0`).
- **Dense W8 V15 (`fill@4, fill_dist=8, fill_ov=0, ov=5`, `-36 ms` across 5 projections)**: Zero-FIFO-stall inner loop (`-13 cyc/pair`) across `gdn_qkv`, `qsa_qkv`, `attn_ssm_out1`, `shexp_rtr_gu`, `shexp_down` (`cos >= 0.999981`).
- **GDN WY V15 Fully-Fused Pure-ASM (`98.54%` of `R1_DDR` Ceiling)**: Fused `matmul_state_sub_trans_bfp_asm` + `matmul_state_out_asm` (compact 16-cycle ZOL `lc=3`, `r24/r25: 0→64→0`) + `gemm_16_mat_bfp16_asm` + `gemm_16_mat_f32_8_asm` + pre-folded `SCALE_F` reaches `7.750 ms/L` vs `SKIP_MAC` `R1_DDR` hardware floor `7.637 ms/L` (`68.65 GB/s`, `min_cos = 0.999595`, `text = 16,320 B <= 16,384 B`, `SPILL = 0`).
- **V15 Real-ELF Simulator (`qwen4_v15_emulator.py`, `692 ms` runtime, ZERO fudge factors)**: Adds zero-free-parameter **LPDDR5X asymmetric R/W convex hull** (`alpha_rw = 0.418, alpha_wr = 0.180`, matching `gdn_wy` `SKIP_MAC` floor to `1.0%`), **ELF symbol-table L1 `4 × 16 KiB` bank collision extraction** (`nm -n`), and **exact `jnz` trampoline-loop CFG evaluation** — achieving **`-0.33%` err / `1.25%` MAPE** on All-Compute and **`-0.40%` err / `0.87%` MAPE** on Full-E2E!

| Continuous `L = 20,480` Pure XDNA2 NPU-Only (40L, 0% GPU) | Real Silicon Wall | **Silicon TPS** | Real-ELF Sim (`qwen4_v15_emulator.py`) | Total Err | Bucket MAPE | SMU (`npuclk / socket_w / gfx%`) |
|---|---:|---:|---:|---:|---:|---|
| **V14 All-Compute** (13 Ops, Single-ELF) | `5,579.3 ms` | `3,670.7 tok/s` | `5,571.9 ms` *(v14)* | `-0.13%` | `2.60%` | `1810 MHz / 54.6–61.0 W / 1.0%` |
| **V14 Full-E2E** (17 ELFs + 2-Half Overlap) | `5,742.1 ms` | `3,566.7 tok/s` | `5,792.3 ms` *(v14)* | `+0.87%` | `1.08%` | `1810 MHz / 66.9–70.1 W / 1.0%` |
| **V15 All-Compute** (13 Ops, Single-ELF) | **`5,215.0 ms`** | **`3,927.1 tok/s`** (`2.31×` vs V9) | **`5,198.0 ms`** | **`-0.33%`** | **`1.25%`** | `1788–1810 MHz / 64.5 W / 1.0%` |
| **V15 Full-E2E** (17 ELFs + 2-Half Overlap) | **`5,373.7 ms`** | **`3,811.2 tok/s`** (`2.36×` vs V9) | **`5,351.9 ms`** | **`-0.40%`** | **`0.87%`** | `1810 MHz / 76.0 W / 1.0%` |

![Qwen4-35B-A3B V15 Continuous 20K 3900+ TPS Trajectory & Waterfall](results/qwen4_v15_3900tps_trajectory.png)
![Qwen4-35B-A3B V15 Breakdown & Calibrated Real-ELF Simulator Parity](results/qwen4_v15_breakdown_and_sim_parity.png)

### 8. Live Production `llama-server` Full-Trunk 100% Pure-NPU Prefill (`V16 Pass 4D`, `2,107.7 tok/s` Live HTTP E2E / `2,255.6 tok/s` Trunk, `0% GPU` Prefill + `109.5 tok/s` GPU MTP-3 Decode, `-0.17%` Err / `0.95%` MAPE!)
Bringing the full V15 pure-NPU kernel stack directly into live `llama.cpp` (`llama.cpp-qwen4-npu-gpu`, `LLAMA_XDNA_FULL_PREFILL=1`, **60 multi-length pure-NPU kernels merged in `qwen4_llama_prefill_v16.elf`**) with **0% GPU prefill** (`gfx_act_med = 1.0%`, `npuclk = 1,786–1,806 MHz`, `socket_w = 105 W`) and **100% untouched RDNA 3.5 GPU MTP-3 Decode** (`109.5 tok/s`, `acc 170/252 = 67.5%`):

- **V14.1 Full-FP32 Post-`vexp2` Bitwise-Masked QSA FlashAttention ASM (`qsa_fa_h224`, `-343 ms` NPU)**: Compacts `fa_hex_noncausal_masked_asm` to `1,508c / KV-tile` (`16,000 B <= 16,384 B`) using `vsel.16` post-`vexp2` bit-masking (`z_x6` avoiding AIE2P `x0..x3`/`ex0..ex3` aliasing — `100.00%` bit-identical to V12, `DENSE_CAUSAL = 0.999695`, `QSA_4POOL_SPARSE = 0.999753`, `0 NaN` across 6 huge-logit torture tests), cutting 10L QSA NPU from `1,570.2 → 1,226.9 ms`.
- **Stage C 10-Tier Dynamic Capacity-Bucketed MoE W4 + Architecture Z Lossless BF16 (`moe_gu/dn`, `-591 ms` vs Pass 2)**: 20 dynamic MoE ELFs (`b8p8..b64rp2`, `417` dispatches/40L) overlapped asynchronously with 16T Zen 5 `gather_moe_gu_nc` and **Architecture Z lossless native AVX-512 BF16** (`_mm512_cvtne2ps_pbh`, exact BFP16EBS8 exponent+mantissa match, zero atomic scatter, pure-NT `_mm512_stream_si512` with ZERO `clflushopt` on CPU-only `moe_y_flat`).
- **FP16 `res_hc` + Layer-39 Direct FP32 Flush + Split-NT / Pipelined `clflushopt` Coherence (`hc`, `-545 ms`)**: Halves 80× Hyper-Connection DRAM traffic (`346 MB` FP16 vs `693 MB` FP32) while flushing Layer 39 directly in FP32 to `ple_normed`, smashing **both** WikiText2 accuracy gates (**`8×512 PPL = 7.5120 <= 7.55`**, **`1×8192 PPL = 7.8646 <= 7.90`** — best PPL of the entire project!). Separating `_mm512_stream_si512` and `_mm_clflushopt` into two loops eliminates Zen 5 WC-buffer serialization while honoring Strix Halo's mandatory `amdxdna` `host_only` BO coherence law (`-147 ms` trunk!).
- **8T Parallel `madvise` PLE Prefetch (`emb+ple`, `1,565 → 96.3 ms`, `16.3×`) + Run-Coalesced SDMA KV Write + AVX-512 FP16 QSA Indexer (`qsa_idx`, `996 → 386 ms`, `2.58×`)**.
- **V16 Real-ELF Live-Server Simulator (`qwen4_v16_llama_emulator.py`, `1.5 s`, 30 Active ELFs / 60 Merged)**: Inherits V15 Laws #1–#5 and adds V16 Stateful `gdn_wy_step` wrapper cycles, V14.1 sparse mask broadcast sync skew (`k_eff = 1.80`), Zen 5 `clflushopt` 198 MB W→R turnaround on `w8_hc_down_p84`, `16T` `invalidate_from_device`, and the live `llama-server` MTP-3 drafter envelope — achieving **`0.95%` 14-subsystem MAPE**, **`-0.18%` internal trunk error**, and **`-0.17%` live HTTP E2E error**!

| Live `llama-server` Qwen4-35B-A3B (`L = 21,154`, `0% GPU` Prefill) | Internal Trunk (`prof`) | **Live HTTP E2E (`prod`)** | 4K HTTP (`prod`) | 21K GPU MTP-3 Dec | WikiText2 PPL (`8×512 / 1×8192`) |
|---|---:|---:|---:|---:|---|
| **V15 Single-Op Baseline** (`ub=4096, ops=moe,dense`) | — | `18,049 ms` (**`1,172.5 tok/s`**) | `1,184.0 tok/s` | `101.8 tok/s` | — |
| **V16 Iter 0** (First Full-Trunk Pure-NPU) | `42,174.9 ms` (`501.6 tok/s`) | — | — | `98.1 tok/s` | — |
| **V16 Pass 2** (Stage B+C, QSA V13, 8-Tier MoE) | `13,697.2 ms` (`1,544.4 tok/s`) | — | — | `103.5 tok/s` | — |
| **V16 Pass 3** (Async MoE-DN + AVX-512 HC + SDMA KV) | `12,716.8 ms` (`1,663.5 tok/s`) | `13,373.7 ms` (`1,582.4 tok/s`) | `1,420.9 tok/s` | `109.6 tok/s` | `7.547 / 7.868` |
| **V16 Pass 4B** (8T `madvise` PLE + QSA Idx SIMD) | `11,471.3 ms` (`1,844.1 tok/s`) | `11,982.1 ms` (`1,766.1 tok/s`) | `1,575.8 tok/s` | `103.5 tok/s` | `7.552 / 7.859` |
| **V16 Pass 4C** (V14.1 QSA ASM + Arch-Z BF16 + 10-Tier MoE) | `9,525.6 ms` (`2,220.7 tok/s`) | `10,161.8 ms` (`2,082.5 tok/s`) | **`1,688.4 tok/s`** | `106.2 tok/s` | **`7.512 / 7.865`** |
| **V16 Pass 4D Final** (+ Split-NT/`clflushopt` + L1D `hc_prep`) | **`9,378.2 ms` (`2,255.6 tok/s`)** | **`10,040.3 ms` (`2,107.7 tok/s`, `1.80×`)** | `1,639.6 tok/s` | **`109.5 tok/s`** | **`7.512 / 7.865` (PASS!)** |
| **V16 Real-ELF Simulator** (`qwen4_v16_llama_emulator.py`) | **`9,361.6 ms` (`-0.18%`, `0.95%` MAPE)** | **`10,023.6 ms` (`2,111.2 tok/s`, `-0.17%`)** | — | — | 30 Active ELFs / 60 Merged |

![Qwen4-35B-A3B V16 Live llama-server Progression & Waterfall](results/qwen4_v16_llama_progression_waterfall.png)
![Qwen4-35B-A3B V16 Live llama-server X-Ray Breakdown & Real-ELF Parity](results/qwen4_v16_llama_breakdown_and_sim_parity.png)

### 9. V17: why live MoE was ~1 s slower than the standalone kernels (host-only fix, `+3.1%` live 21K)

Live MoE took `2,346 ms` per 21K prefill vs `1,301 ms` for the V15 standalone MoE. Per-bucket traces from the live server
(`LLAMA_XDNA_MOE_TRACE=1`, every launch and host step of 40 layers) show that routing skew is **not** the cause: forcing
perfectly balanced routing in the same server was slower (`2,406 ms`). The standalone number assumes exactly 320
tokens per expert per half, so it runs 160 full launches with no padding. Live routing gives 416 launches per prefill,
each paying a fixed `~1.1 ms` (GU + DN), 22% padded token slots, output invalidates, and host steps that Phase B cannot hide.

Fix without new kernels (`llama.cpp-xdna-npu`, defaults `LLAMA_XDNA_MOE_SCHED=1`, `LLAMA_XDNA_MOE_PLAN=3`):
- `sched 1`: the GU->DN repack runs in Phase A, where the CPU has slack behind the MAC-bound GU launches.
- `plan 3`: experts are split into full X-token chunks (X in 640/960/1920/2560), a DP picks tiers among the 10 existing
  MoE kernels with the fitted NPU cost, and the launch order starts with the cheapest bucket so its prep hides behind `w8_shexp_dn`.

Same server, same window, 3 passes per config in a Latin square, 21,162 tokens. The sampled hash of `moe_y_flat`
(32 of 2,048 values of every (token, expert) row, all 40 layers) is identical in every pass:

| Config | Live HTTP 21K | Trunk | MoE phases | Launches | MoE model |
|---|---:|---:|---:|---:|---:|
| V16 | `10,078 ms` (`2,100 tok/s`) | `9,509 ms` | `2,346 ms` | 416 | `2,327 ms` |
| V17 plan 2 | `9,890 ms` (`2,140 tok/s`) | `9,327 ms` | `2,083 ms` | 293 | `2,077 ms` |
| **V17 plan 3 (default)** | **`9,775 ms` (`2,166 tok/s`)** | **`9,204 ms`** | **`2,098 ms`** | 293 | `2,106 ms` |

`qwen4_moe_live_model.py` is the per-bucket model behind these numbers. An NPU launch costs
`fixed + NC x max(cap x t_tok + t_exp, t_w + a x cap x t_tok)`, with fixed GU 0.576 / DN 0.548 ms. The host steps are linear in
slots, tokens and experts, overlap contention is measured (CPU x1.04, DN x1.03, GU x1.00), and the first bucket's prep is hidden behind
`w8_shexp_dn` (1.675 ms). It was fitted on V16 overlapped and serialized traces. Its MoE error is `0.90%` MAPE over 18 live passes (worst `-4.0%`),
and `-1.0..-3.9%` on the V15 NC=256 kernels it was not fitted on. `qwen4_v16_llama_emulator.py` uses it when given a trace and
predicts the V17 trunk change as `-222 ms` against `-305 ms` measured. The emulator matches the MoE part (`-222 / -248 ms`); the rest
of the measured change is pass-to-pass noise in other phases (HTTP SD `110-250 ms` per config).

What is left between live V17 MoE (`2,098 ms`) and the standalone `1,301 ms`: launch fixed cost `452 ms` (vs `167`),
padding `221 ms`, invalidates `138 ms` and exposed host steps `151 ms`. These model estimates need new kernels and were
not measured: kernels that skip padded rows save `~110 ms`; adding NC 128/256 tiers and one fused GU+DN launch per bucket
brings MoE to `~1,840 ms`.

![Qwen4-35B-A3B V17 MoE gap decomposition & per-bucket model error](results/qwen4_v17_moe_gap.png)

### 10. Live roofline with the overheads that cannot be avoided (`qwen4_live_roofline.py`)

The old target (`3,811 tok/s`, V15 standalone) is not a ceiling for the live server. It used synthetic uniform routing
and left out work that only the live server does: the MTP drafter layer, embedding + PLE, the head and the QSA indexer.
`qwen4_live_roofline.py` prices the whole 21,162-token prefill under one target design (every op on the NPU, the drafter
layer included) and splits it into tiers:

| Tier | Assumes | 21K prefill | tok/s |
|---|---|---:|---:|
| T0 physics floor | every kernel at max(MAC peak, LPDDR5X roof) on its essential bytes | `3,849 ms` | `5,498` |
| T1 + unavoidable | T0 + the overheads below, at T0 kernel speed | `4,487 ms` | `4,716` |
| **T2 demonstrated** | kernels at the best speed measured on this silicon (V15 kernels, live kernels, fitted MoE law) + unavoidable | **`6,023 ms`** | **`3,513`** |
| old roofline | V15 standalone E2E, scaled to 21,162 tokens | `5,553 ms` | `3,811` |
| T3 measured | live V17, 3 passes | `9,775 ms` | `2,165` |
| T3 measured (V18, section 11) | live V18, 5 passes | `9,224 ms` | `2,294` |

Unavoidable means only the host can do it, or the array needs it:
- **U1 runs** (`302 ms` at T2): one run per kernel per layer, `55 us` XRT + `107 us` + `1.68 us/KB` PDI + `80 us` completion.
  This fits the measured MoE launch cost (`0.571` vs `0.576 ms` GU, `0.554` vs `0.548 ms` DN). The largest kernels each fill
  the 16 KiB program memory, so every op switch reloads it.
- **U2 padding** (`19 ms`): each expert's rows padded to the 32-row tile, 2.3% of the 169,264 routed rows per layer.
- **U3 gather** (`1 ms`): routing (softmax, top-8, counting sort) and copying token rows into expert order. The shim DMA has
  no index lists. Hidden behind `swiglu` + `shexp_dn` and the first GU run.
- **U4 combine** (`123 ms` + `100 ms` of extra runs): DN rows back to token order with the 8-way weighted sum on the host,
  `8.2 ms` of CPU per layer at the V15 rate. The best schedule (GU in 2 expert chunks, next HC in 3 token chunks) leaves
  `3.1 ms` per layer exposed.
- **U5 host** (`31 ms`): embedding + PLE token lookups (`29 ms` measured) and the first-token tail (`2 ms`, estimate).

The total is `581 ms` at T2 and `641 ms` at T1, because faster kernels hide less host work. For each layer, the MoE boundary
model picks the better of expert-chunked GU (A) and token-chunked MoE (B, the V15 two-half schedule). While they overlap,
CPU and NPU share `109 GB/s` (measured in section 11; it was a `108 GB/s` estimate). With V15's own schedule and uniform routing, the model gives `140 ms` against `158.6 ms`
measured in the V15 E2E run (`-11.8%`).

Kernel headroom (T2 - T1 = `1,536 ms`), avoidable with better kernels:
- QSA FA `588 ms` (`57.6%` VMAC);
- MoE `373 ms`;
- GDN `359 ms` (`gdn_wy` reads bf16 plus one extra input, about twice the essential bytes);
- HC `106 ms`.

Integration gap (T3 - T2 = `3,749 ms` at V17; `3,200 ms` at V18 after section 11: HC `863 ms`, MoE `726 ms`), avoidable
without better kernels (but most of it needs new or fused NPU kernels, not only host changes):

| Subsystem | Gap | What is causing it |
|---|---:|---|
| HC | `1,263 ms` | host RMSNorm/mix/residual, and two NPU passes with 198 MB intermediates instead of the fused kernel |
| MoE | `789 ms` | bucket-ladder launches, padding, CPU weight copies, repack, BF16 staging |
| GDN | `455 ms` | conv1d and gated norm on the CPU; `gdn_wy` at 10.7 vs 8.0 ms |
| QSA | `394 ms` | indexer, top-k, pack and unpack on the CPU |
| MTP drafter | `324 ms` | runs on the GPU today |
| Shared expert + router | `276 ms` | router GEMM, top-8 and SwiGLU on the CPU |
| Per-layer glue | `110 ms` | |
| Head | `42 ms` | |
| Embedding + PLE | `37 ms` | |

T2 is `474 ms` slower than the old roofline, all from work the live server must do:
- drafter `+247 ms`;
- MoE with real routing `+189 ms`;
- embedding + PLE `+60 ms`;
- QSA indexer and real masks `+48 ms`;
- head `+13 ms`.

Estimated inputs and how much they move T2:
- routing per layer: `1.5 ms`; at 0.5 ms → `-1 ms`, at 3.0 ms → `+55 ms`;
- shared DDR bandwidth: measured `109 GB/s` (section 11, `114` in a second window); at 104 → `+15 ms`, at 119 → `-7 ms`;
- completion cost per run: `80 us`; at 0 → `-49 ms`, at 160 → `+49 ms`;
- NPU indexer + top-k: `1.5 ms` per layer; there is no kernel yet.

Checks:
- T2 <= measured in all 9 subsystems;
- the U1 law matches the MoE fit;
- U3 + U4 at V15's schedule is within 12% of V15.

The MTP drafter catch-up (blk.40 over the whole prompt, `common/speculative.cpp`) runs on the GPU today, about `0.55 s`
of the 21K prompt time. "0% GPU" holds for the 40-layer trunk only.

![Qwen4-35B-A3B live 21K roofline tiers and per-subsystem split](results/qwen4_live_roofline_21k.png)

---

### 11. V18: HC in 3 token chunks + BFP16 staged MoE rows (host-only, live 21K `-630 ms`, bit-exact)

Two host-side changes in `src/xdna-full-prefill-qwen4.cpp` (llama.cpp-xdna-npu), on by default:

- **HC pipeline** (`LLAMA_XDNA_HC_PIPE`): the five HC steps (CPU prep -> NPU `w8_hc_down` -> CPU mid -> NPU `w8_hc_up` ->
  CPU post) ran in series over all tokens, so the NPU idled during the CPU steps and the CPU idled during the NPU runs.
  The tokens are now cut into 3 chunks of 32 passes on the existing P = 32 kernels, and the CPU steps of one chunk run
  while the NPU runs another chunk (one NPU run in flight). Per-token math is unchanged.
- **BFP16 staged rows** (`LLAMA_XDNA_MOE_FLAT_BFP`): the MoE DN rows waiting for the combine stay in the NPU's BFP16 blocks
  (2,304 B per row) instead of BF16 (4,096 B). BFP16 -> BF16 is exact, so the combine sees the same values.

A/B on one live server (control file switches the mode per request, interleaved, quiet machine gate, 12-11):

| Arm (21K, 5 runs each, w4) | HTTP prefill | trunk | HC | MoE |
|---|---:|---:|---:|---:|
| sequential (V17) | `9,854 ms` (`2,148 tok/s`) | `9,284` | `2,660` | `2,096` |
| BFP16 rows | `9,701` | `9,135` | `2,557` | `2,080` |
| HC pipeline | `9,283` | `8,714` | `2,116` | `2,095` |
| **both (V18 default)** | **`9,224 ms` (`2,294 tok/s`)** | **`8,655`** | **`2,085`** | **`2,078`** |

The trunk output hash (all rows of the final hidden state) is the same in every run of every arm, at 21K and at 4K.
A first window (w3) gave `-650 ms` for both changes. About 1 run in 5 has a `+125..145 ms` stall in either mode
(sequential: inside the `hc_down` wait; pipeline: outside the timed steps); it is not modeled yet.

Calibration (`qwen4_hc_pipeline_model.py`, `qwen4_v16_llama_emulator.py`, `qwen4_moe_live_model.py`):
- **Shared DDR**: the pipeline model shares DRAM between a CPU step and an NPU run up to `max(S, faster solo demand)`.
  Fitted on the pipeline arm: `S = 109 GB/s` (w4), `114 GB/s` (w3). The pipeline + BFP16 arm, out of sample: `+0.9%`.
  Per step the split is off (prep `+10%`, post `-9%`): post slows more than its bandwidth share says.
- **HC host steps**: fixed + per-token law per step from the V17 profile (two sizes). The old V16 P4D laws put the
  res_hc read-modify-write in post (it is in prep) and were `7%` low on the V17 HC total. The `+1.55 ms` W->R
  turnaround of `hc_down` (V16 law #6) is gone in the no-stall runs.
- **MoE combine read** (`results/v18_runs/comb_mb.cpp`, 16 threads, rows from DRAM): BF16 rows `106.3 GB/s` (DDR bound),
  BFP16 rows `88.3 GB/s` (decode-limited). So BFP16 saves `2.1 ms` per combine instead of the `2.9 ms` the bytes suggest.
- **MoE unpack**: only `11%` of the per-row unpack cost grows with the row size (the rest reads the DN output);
  measured MoE `-17.6 ms`, model `-17.7 ms`.
- Emulator vs the no-stall runs of all four arms: trunk `+0.4%`, `+0.9%`, `+0.7%`, `+0.9%`; HC `-0.3..+0.8%`;
  MoE `+0.5%`.

![HC steps per arm, measured vs simulated](results/qwen4_hc_pipe_ab.png)

### 12. HC post on the NPU: `hc_upgm` (V18 ELF, modes 2 / 3; live 21K `-616 ms`, not default: sigmoid accuracy)

`post` is the last HC step: `mixed = 0.25 * sum_s xn_s * sigmoid(gate_s)` over the 4 streams, written as the next op's
BFP16 dense A plus a BF16 copy (router / GDN) and a token-major copy (MoE gather). V16 ran it on the CPU (`~960 ms` per
21K prefill) because `w8_hc_up` was the generic 3-buffer W8 GEMM, and the gated mean needs a 4th input (`xn`, the
BFP16 `hcd_a`) plus an element-wise epilogue. New kernels (qwen4-npu-prefill):

- `hc_upgm` (`hc_upgm_design.py`, `hc_upgm_core.cc`): per row and pair, the GEMM core runs `w8_mac_h` (K = 256) and
  sends fp32 gates over the cascade to a post core that computes the gated mean and writes BFP16 `cur_a`. `W_up` rows are
  permuted so the 4 streams of the same 32 dims arrive back to back.
- `w8_hc_down2` (`hc_down2_design.py`): `hcd_a` moves to a pass-major layout `[c 8][P][rcore 4][rp 4][s 4][4608 B]`.
  The old `[s][c][P]` order needs a `49.5 MB` stream stride, above the shim BD limit of `2^20` words. Bit-exact with
  `w8_hc_down`.
- llama.cpp: mode 2 = sequential at P = 84; mode 3 = 3 chunks x 28 passes, event-driven (`LLAMA_XDNA_HC_PIPE=2/3`,
  only when the ELF has the kernels; default stays mode 1 with the V16 ELF).

Live A/B (lean test server: 32K ctx, no mmproj, no decode shadow; interleaved, 4 x 21K per arm, 12-12, window w2):

| Arm | HTTP prefill | trunk | HC | prep | dn | mid | up | post |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mode 1 (V18, post on CPU) | `9,428 ms` (`2,245 tok/s`) | `8,827` | `2,165` | `987` | `27` | `58` | `115` | `963` |
| mode 2 (post on NPU, sequential) | `9,178` | `8,617` | `2,017` | `943` | `380` | `58` | `458` | `179` |
| **mode 3 (post on NPU, 3 chunks)** | **`8,812 ms` (`2,402 tok/s`)** | **`8,246`** | **`1,640`** | `1,103` | `74` | `54` | `188` | `194` |

Mode 2 and mode 3 give the same trunk output hash in every run (bit-exact). Mode 1 differs because its sigmoid is
the CPU one. Mode 3 vs mode 1: HTTP `-616 ms` mean (`-539` median), trunk `-581`, HC `-525`. `prep` grows `+117 ms`
in mode 3: the CPU RMSNorm now runs next to NPU traffic (shared DDR), as the model predicted.

**Why it is not the default**: the AIE2P native `tanh` is piecewise linear (`tanh(x) = x` up to `|x| = 0.5`, `+8%` at
`0.5`; silicon probe `probe_nonlinear.py`, all bf16 inputs). The sigmoid bias reaches `+9e-3` and WikiText2 PPL at
12K goes `6.3771 -> 6.3976` (`+0.32%`). The native `exp2` is piecewise linear too: `2^n (1 + f)` (one's complement
`f` and truncation for negative inputs, exact on integers), up to `6.15%` high. An accurate variant
(`hc_upgm_core_acc.cc`: native exp2 + mantissa correction `t = P2 w(z)`, degree-4 `1/(1+t)`, `q = p * (g < 0 ? t : 1)`)
cuts the bias 13-25x in bf16 emulation, but Peano does not software-pipeline it (~100 cycles per 64 values vs a budget
of ~50), so it needs hand-scheduled ASM first. Other kernels that use the native `exp2` (MoE SwiGLU, GDN, QSA
softmax) carry the same error; their share of the NPU-prefill PPL gap is not measured yet.

Model (`qwen4_hc_upgm_model.py`): event-driven CPU/NPU executor with the shared-DDR law. Before the run it predicted
mode 2 `1,946 ms` / mode 3 `1,649 ms`. Calibrated on mode 2 (CPU step times of the window, derive `105.7 GB/s`, live
NPU extra `+0.15 / +0.33 ms` per 84 passes over the standalone array law, scaled with passes), mode 3 out of sample:
`1,665` vs `1,640 ms` (`+1.5%`; per step prep `+2%`, dn `-1%`, mid `+31%` (17 ms), up `-3%`, post `+11%`).

![HC with post on the NPU, measured vs simulated](results/qwen4_hc_upgm_ab.png)

### 13. V18a: accurate sigmoid in hand-scheduled ASM, HC post on the NPU by default (live 21K `-248 ms`)

The post core now computes `sigmoid` from a lookup table (512 segments of `1/32` over `[-8, 8)`, slope + offset pairs)
in a modulo-scheduled ASM loop (`gen_hc_gm_asm.py`: 8 steps per call, II = 29, cascade read, LUT gather, BFP16 `xn`
decode and the fp32 sum in one schedule; the `s = 3` variant pushes the BFP16 output). P = 84 standalone: `5.80 ms`,
cos `0.99998`, gain `1.00002` (native-tanh core `5.34 ms`, gain `1.0023`).

Silicon laws found on the way:

- **LUT bank law**: the two tables must sit in different 16 KiB quarters of the core data memory (`alignas(16384)`).
  In the same quarter every `vldb.4x64` gather costs one extra cycle: `7.03 -> 5.81 ms` at P = 84. With the tables
  apart, a run with plain loads instead of the gathers (wrong values) takes the same time, so aligned gathers are free
  on random data.
- **The gathers are data dependent**: P = 84 takes `5.87 ms` with gates `~N(0, 1.15)` or all equal, `7.43 ms` with
  gates `~N(0, 0.26)`, `8.46 ms` with gates `~N(0, 3.8)`; the native-tanh core is `5.34 ms` for all. Live gates cost
  `~6.8 ms` per P = 84 run (mode 2 `up` = `541 ms` / 80). Open item: give each gather lane its own table copy in its
  own bank.
- `vshuffle` into an `x` register forwards through the MV bypass: the slope shuffle must not issue before the offset
  shuffle has read the source (a one-cycle swap broke the `s = 3` variant: cos `0.9925`).
- The 4 cascade reads of a step in 4 consecutive cycles are not faster than spread reads (`5.84` vs `5.81 ms`).

Cascade coupling model (`hc_post_cascade_model.py`): GEMM core = C compute cycles + 16 pushes per block, FIFO depth D,
post core = static bundle stream with a refill penalty after an empty-FIFO stall. One fit (C = 193, D = 11, 6 cycles)
covers drain-only `5.19`, native `5.39`, LUT `5.81`, LUT clustered `5.84 ms` within `-2.3 .. +1.9%`.

Live (V18a ELF, lean test server, interleaved 21K runs, 12-12):

| Window | Arm | HTTP prefill | trunk | HC | prep | dn | mid | up | post |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| w3 (4 + 4) | mode 1 (post on CPU) | `9,112 ms` | `8,517` | `1,924` | `919` | `38` | `52` | `136` | `766` |
| w3 | **mode 3 (post on NPU)** | **`8,865 ms`** (`2,387 tok/s`) | **`8,292`** | **`1,724`** | `1,023` | `88` | `47` | `348` | `187` |
| w4 (3 + 3) | mode 2 (sequential) | noisy | | `2,079` | `910` | `350`* | `57` | `541` | `178` |
| w4 | mode 3 | noisy | | `1,737` | `1,031` | `84` | `50` | `352` | `194` |

\* median (one run had the `+132 ms` hc_down stall). Mode 3 vs mode 1: HTTP `-248 ms` mean (`-233` median). The gain
is smaller than the native-tanh window (`-616 ms`): in this window the CPU post was `~200 ms` faster, and the LUT core
is slower live (above). WikiText2 at 12K x 3: `6.3771` (CPU post) -> `6.3802` (native tanh: `6.3976`); 8x512 `7.512`
and 1x8192 `7.8646` do not change (the NPU post runs on P = 84 calls only). Mode 3 + V18a ELF are the default since
llama.cpp-xdna-npu `d56ce0a`.

Calibration (`qwen4_hc_upgm_model.py check_v18a`): fitted on mode 2 of w4, the live extra per P = 84 run is `+0.20 ms`
(dn) and `+1.00 ms` (up; native core `+0.33`). Mode 3 out of sample: `1,717 ms` vs `1,737` (w4, `-1.2%`) and
`1,724` (w3, `-0.4%`).

### 14. Plan: every prefill op on the NPU (`qwen4_all_npu_plan.py`)

Steps in work order, each moving one group from its live time to its live-roofline T2 time (section 10):

| Step | What moves to the NPU | Saving | 21K after |
|---|---|---:|---:|
| now | live V18 (HC post on the CPU) | | `9,112 ms` |
| A | HC post (done, measured) | `248` | `8,865` |
| C | router + shared-expert gate as extra columns of `w8_shexp_gu`, SwiGLU, top-8 | `276` | `8,589` |
| F | MTP drafter (blk.40) prefill with the trunk kernels instead of the GPU | `322` | `8,266` |
| E | QSA indexer + top-512 + RoPE + Q/mask pack + output unpack | `394` | `7,872` |
| D | GDN conv1d + SiLU + L2 norm and gated RMSNorm as GEMM epilogues; `gdn_wy` at V15 speed | `455` | `7,417` |
| B | HC prep + mid inside a single-pass HC kernel | `663` | `6,755` |
| G | MoE kernels that skip padding, larger buckets, GU + DN in one launch | `726` | `6,028` |
| H | PLE post, LM head, per-layer glue | `182` | `5,846` |

T2 = `6,023 ms` (`3,513 tok/s`). **Bandwidth caveat**: alone, the NPU moves at most `78 GB/s` (R + W), while CPU + NPU
together reach `109 GB/s`. Memory-bound glue that only moves from the CPU to a separate NPU kernel gets slower: HC
prep as its own NPU pass (R `res_hc` + combine, W `res_hc` + `xn`) is `~16-21 ms` per HC by the DDR law, `~1.2 s` per
21K prefill of NPU time, about what the CPU spends on it today in parallel with the NPU. Steps B and D only pay off
as single-pass kernels that keep `xn` / the conv output on chip (B's T2 uses the V15 `hc_fused` speed: `R res_hc`
+ op output, `W res_hc` + next input, `~10.4 ms` per HC).

### 15. Steps C, F done; fused Q pack; calibration on window w14 (`qwen4_live_w14_calib.py`)

Measured on the live test server (21K, interleaved A/B, bit-exact trunk hash unless noted):

| Change | Before | After | Check |
|---|---:|---:|---|
| C: router GEMM as 10 extra output objects of `w8_shexp_gu` | shx `464 ms` | `340 ms` | PPL 512x32 `6.4152 -> 6.4119` |
| F: MTP drafter catch-up on the NPU (KV-only, host `h` rows) | GPU `~600 ms` | `64.7 ms` | KV cos median `0.9998`, MTP-3 acceptance `85/125` vs `85/124` |
| unused F16 pool mask (`224 MB`) no longer filled on the NPU path | MTP `h` phase `50 ms` | `1.6 ms` | same function runs once per trunk call |
| Q decode + `attn_q_norm` + RoPE fused into the FA hex pack, gate unpack behind the FA | QSA `1,902 ms` | `1,798 ms` | model `-100.4 ms` vs measured `-104.5 ms`, zero fitted constants (CPU bytes off the critical path / `96 GB/s`) |

Calibration of the per-feature models against w14 (current default):

| Group | Model | Measured | Error |
|---|---:|---:|---:|
| HC (mode 3, V18a) | `1,545` | `1,558` | `-0.8 %` |
| MoE (V17 trace model, combine booked here) | `2,260` | `2,274` | `-0.6 %` |
| QSA (+ fused Q law) | `1,821` | `1,798` | `+1.3 %` |
| Shared expert + router (router on the NPU) | `339` | `345` | `-1.7 %` |
| GDN | `1,881` | `1,967` | `-4.4 %` |

GDN misses the 3 % gate: `gdn_prep` runs `22 %` slower than in the 12-10 V16 window with unchanged code (`314` vs
`244 ms`), `gdn_out` `6.5 %` slower. Not isolated yet; during w14 `MemAvailable` was only `8.5-10.7 GB`.

**PLE page faults.** `per_layer_token_embd` is a `10.7 GiB` IQ4_NL hash table (`160 M` rows of 128). A 21K prompt
touches `~338 K` rows, one 4 KiB page each. With `8.5-10.7 GB` available the rows fall out of the page cache between
calls: `emb+ple` measured `109-1,680 ms` (mean `718`) instead of `~97 ms` page-cached. The roofline books the
page-cached value and reports the excess (`620 ms` in w14) separately; it is a memory-capacity effect, not NPU work.

**Glue placement physics.** A standalone NPU glue kernel moves the same bytes at the NPU DDR hull
(`55.3 R / 46 W / 78 RW GB/s`) plus `~0.5 ms` per launch; the CPU streams at `~96 GB/s`. Per 21K prefill:

| CPU glue step | CPU now | NPU standalone | NPU fused (fewer bytes) |
|---|---:|---:|---:|
| HC prep (residual + norm + quant) | `1,103` | `1,226` (slower) | needs a single-pass HC kernel |
| GDN prep (conv1d + SiLU + L2 -> BF16) | `314` | `241` | `165` (BFP16 hand-off to `gdn_wy`) |
| GDN out gated RMSNorm | `241` | `203` | `162` (Z read from the q GEMM Y) |
| Shared expert SwiGLU | `50` | `39` | `0` (GEMM epilogue) |

Forward plan from w14 (`8,922 ms` measured, `8,302 ms` without the page faults): C2 `-122`, F2 `-28`, E `-270`,
D `-542`, B `-564`, G `-740`, H `-143` -> `5,893 ms` (`3,591 tok/s`); T2 = `5,814 ms` (`3,640 tok/s`).

### 16. V20-V22: GDN gated RMSNorm on the NPU; initialized core data is PDI (`qwen4_pdi_tax.py`)

**D2, GDN output gate on the NPU.** `w8_gdn_qkvz` drains Z in the layout `gdn_onorm` reads; `gdn_onorm` computes
`rmsnorm(O) * w * sigmoid(Z)` and writes the `w8_out2k` A. One bf16 rounding per step gave `rel_rms 0.794 %` (BFP16
floor `0.711 %`) and 8192x2 PPL `+0.58 %`; products as (hi, lo) bf16 pairs bring it to `0.707 %` and PPL
`5.4536 -> 5.4476`, 512x32 `6.4152 -> 6.4055`.

**PDI .data law.** Every merged-ELF launch rewrites the kernel's PDI, and the PDI carries each core's initialized
`.data`. The LUT sigmoid kernels kept two 8 KiB tables per core, the second aligned to 16 KiB so the pair sits in
different quarters: `24 KB` per core with padding. Kernel pairs that differ only in that data (`probe_pdi_data.py`):

| Pair | PDI KB | .data KB | Launch difference | Slope |
|---|---:|---:|---:|---:|
| `gdn_onorm_p2` vs `gdn_onorml_p2` | `1037 / 281` | `756` | `0.85-0.87 ms` | `1.12-1.15 us/KB` |
| `hc_upgm_p28_o0` vs `hc_upgml_p28_o0` | `596 / 221` | `375` | `0.42-0.44 ms` | `1.12-1.18 us/KB` |

So the launch law is now `85.3 + 107.0 + 1.680 x (PDI_KB - DATA_KB) + 1.14 x DATA_KB` us
(`Qwen4HwSpec.elf_launch_us(pdi_kb, data_kb)`). The `l` kernels get the tables by DMA (a 16 KiB BO, copied into
`mem_bank`-pinned IRON Buffers at launch start) and are bit-identical to the PDI-table kernels. PDI reload per 21K
prefill: `580 ms` (V20 default) -> `452 ms` (V22), of which `.data` `133 -> 2 ms`.

Live, 21K, interleaved, lean test server (window w21a: 4-5 runs per arm; w22a: 4-5 runs per arm):

| Change | Before | After | Model | Check |
|---|---:|---:|---:|---|
| D2 gated RMSNorm on the NPU (`gdn_onorml`) | GDN `1,948` | `1,849 / 1,860` | glue model `-80` | PPL above |
| `gdn_onorm` -> `gdn_onorml` (tables by DMA) | gout `460` | `436` | `-26` (.data law) | merged == standalone, bit-exact |
| `hc_upgm` -> `hc_upgml` (tables by DMA) | HC `1,709` | `1,641` | `-75` (HC pipe model + .data law) | trunk output hash identical |

The HC prediction was made before the run (V18a-calibrated mode-3 model with the up launch lowered by
`384 KB x 1.14 us/KB`): HC `1,642` predicted vs `1,641 ms` measured. Live HTTP 21K: `8,172 -> 8,023 ms`
(`2,638 tok/s`) for the two changes together.

Forward plan from w22a (`8,032 ms`, page cache warm): C2 `-112`, F2 `-25`, E `-280`, D `-432`, B `-475`, G `-712`,
H `-111` -> `5,885 ms` (`3,596 tok/s`); T2 = `5,814 ms` (`3,640 tok/s`).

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
├── qwen4_v9_emulator.py            # Calibrated V9 14-op Pure-NPU emulator (L=4,096 & L=20,480)
├── qwen4_v14_emulator.py           # Calibrated V14 17-ELF Pure-NPU 20K emulator (-0.13% / +0.87% err, 1.08% E2E MAPE)
├── plot_qwen4_v14_report.py        # V9->V14 3,567 tok/s trajectory, waterfall & calibrated parity chart plotter
├── qwen4_v15_emulator.py           # Calibrated V15 17-ELF Pure-NPU 20K emulator (-0.40% err, 0.87% E2E MAPE, 3,811 tok/s)
├── plot_qwen4_v15_report.py        # V9->V15 3,927/3,811 tok/s trajectory, waterfall & parity chart plotter
├── qwen4_v16_llama_emulator.py     # Calibrated V16 60-kernel Live `llama-server` 21K emulator (-0.17% err, 0.95% MAPE, 2,108 tok/s E2E)
├── plot_qwen4_v16_report.py        # V16 Live `llama-server` Pass 2->4D progression, waterfall & Real-ELF parity plotter
├── qwen4_moe_live_model.py         # V17 per-bucket live MoE model (NPU launch + host steps + overlap), mirrors the C++ planner
├── plot_qwen4_v17_moe_gap.py       # V17 MoE gap decomposition + per-pass model error chart
├── qwen4_live_roofline.py          # Live 21K roofline tiers: physics floor, + unavoidable overheads, demonstrated kernels, measured
├── plot_qwen4_live_roofline.py     # Roofline tier ladder + per-subsystem split chart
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
