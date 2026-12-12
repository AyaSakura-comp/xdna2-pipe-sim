"""
qwen4_live_roofline.py - roofline for the live llama.cpp NPU prefill (Qwen4-35B-A3B, one 21,162-token prompt)
that keeps the overheads the live server cannot avoid.

The old "roofline" (V15 standalone, 3,811 tok/s at 20,480 tokens) left out the work that only exists in the live server:
real routing, the token gathers, the routed-expert un-sort, the QSA indexer, the head and the MTP drafter layer.
This file prices every piece of the live prefill under one target design and splits it into tiers:

  T0 physics floor        every NPU kernel at max(MAC peak, LPDDR5X roof) on its essential bytes, no overhead at all
  T1 T0 + unavoidable     + the overheads below, priced with measured laws at T0 kernel speed
  T2 demonstrated         kernels at the best efficiency already measured on this silicon (V15 standalone kernels,
                          live V16 kernels, fitted MoE laws) + the same unavoidable overheads -> the realistic target
  T3 measured             live V18 (12-11 w4 window totals; per subsystem from the calibrated emulator)

Target design ("all-NPU prefill"): the V15 standalone kernel set at live sizes (HC fused, conv1d, GDN WY, shared expert
with the router fused, SwiGLU) + ragged MoE kernels (one launch covers many experts, rows padded to 32 per expert)
+ the QSA indexer/top-k on the NPU + the MTP drafter layer (blk.40, today on the GPU) on the NPU.
The host keeps only what the AIE2P array cannot do: token-id lookups (embedding, PLE), routing decisions, and moving
routed rows between token order and expert order (shim DMA has 4-D strides only, no gather/scatter lists).

Unavoidable overheads (each from a measured law; "unavoidable" = no design of this kind removes it):
  U1 runs    one NPU run per kernel per layer x fixed cost per run (XRT dispatch 55 us + PDI 107 us + 1.68 us/KB
             + completion 80 us; matches the fitted MoE launch cost 0.576 / 0.548 ms within 10 us)
  U2 padding each expert's rows padded to the 32-row tile (2.3 % of the 169,264 pairs/layer with real routing)
  U3 gather  host routing + first gather chunk not hidden behind swiglu + shexp_dn (routing starts once the fused
             router has written its logits); CPU+NPU share 109 GB/s while overlapped (measured)
  U4 combine routed DN outputs un-sorted on the host: read + weighted 8-way sum + write token order
  U3/U4 use the best schedule per layer: expert-chunked GU (design A) or token-chunked MoE as in the V15 two-half
             E2E run (design B); host rates are the best demonstrated ones (V15 E2E gather 105 GB/s, scatter-reduce
             60 GB/s); the extra runs and extra weight streaming of chunking are charged
  U5 host    token embedding + PLE gathers before layer 0 (measured), sampling/first-token tail (2 ms, estimate)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qwen4_moe_live_model as mlm  # noqa: E402

# ---------------------------------------------------------------------------------------------------------------
# Hardware (Strix Halo, AIE2P 8x4 @ 1.81 GHz) - same constants as the calibrated emulators
# ---------------------------------------------------------------------------------------------------------------
PEAK_FLOPS = 32 * 1024 * 1.81e9                  # 59.3 TFLOPS bfp16/int8
R_GBS, W_GBS, RW_GBS = 55.3, 46.0, 78.0          # LPDDR5X as seen by the NPU: read, write, read+write
SHARED_GBS = 109.0                               # CPU + NPU traffic at the same time: fitted on the HC pipeline A/B
                                                 # (12-11 windows w4 109 / w3 114 GB/s; was 108, a V15 E2E estimate)
XRT_US, PDI_BASE_US, PDI_US_PER_KB, DONE_US = 55.0, 107.0, 1.68, 80.0
BEST_MAC_EFF = 0.756   # best VMAC share of any live/V15 GEMM kernel (W8 dense); used where no kernel exists yet
BEST_DDR_EFF = 0.95    # best share of the DDR roof (w8_hc_up 95.2 %, w8_hc_down 93.9 %)
IDX_TOPK_MS = 1.5      # QSA indexer scores + top-k per layer on the NPU: estimate (the score GEMM is 0.24 ms at peak;
                       # the selection over 4 x 1,322 pooled blocks per token runs on the vector units; no kernel yet)

# ---------------------------------------------------------------------------------------------------------------
# Model (GGUF metadata) and workload
# ---------------------------------------------------------------------------------------------------------------
D, HC, HC_DIM, HC_LR = 2048, 4, 8192, 512
N_EXP, TOPK, F_EXP = 256, 8, 512
GDN_QKV_N, QSA_QKV_N = 12288, 10240               # q,k,v,z (GDN) / q+gate, k, v, indexer (QSA) projection widths
KVI_N = 512 + 512 + 128                           # K, V, indexer K (the drafter catch-up needs only these)
BFP = 1.125                                       # bytes per value, BFP16EBS8 activations
W4 = 0.53125                                      # bytes per value, mx4-g32 expert weights
FP16 = 2.0
L_PROMPT, L_TRUNK, M_PAD, L_V15 = 21162, 21158, 21504, 20480
N_GDN, N_QSA = 30, 10
LM_HEAD_BYTES = 540.3e6                           # output.weight Q8_0 [2048, 248320]

MOE_TRACE = HERE / "results" / "v17_runs" / "moe_gap" / "ab2.trace.jsonl"
V15_CAL = HERE / "results" / "qwen4_v15_20k_calibrated.json"
V16_ELF = Path("/home/chihmin/.cache/qwen4-npu-prefill/qwen4_llama_prefill_v16_elf")

# measured live V17 (ab2 window, plan 3, 3 passes after the first 21K pass)
MEAS_V17 = dict(trunk_ms=(8921.3 + 9310.0 + 9381.7) / 3, prompt_ms=(9483.992 + 9886.474 + 9954.682) / 3)
# measured live V18 = V17 + HC 3-chunk pipeline + BFP16 staged MoE rows (12-11 window w4, arm "1 1", 5 x 21K)
MEAS_V18 = dict(trunk_ms=(8619 + 8736 + 8510 + 8655 + 8753) / 5, prompt_ms=(9186 + 9306 + 9080 + 9228 + 9319) / 5)
# measured live 12-12 window w14, arm "3 1 1 1 1" (current default: HC mode 3 V18a, router + MTP drafter on the NPU,
# fused Q pack), 3 x 21K interleaved with the unfused-Q arm. Groups book the routed 8-slot combine (172.2 ms, inside
# hc_prep) under MoE. emb+ple is the page-cached value; the measured mean was 717.5 ms because the 10.7 GiB PLE table
# did not stay in the page cache (MemAvailable 8.5-10.7 GB). Head includes the layer-39 combine (~22 ms) and the host
# glue is the rest of the trunk. qwen4_live_w14_calib.py checks the models against these numbers.
MEAS_W14 = dict(trunk_ms=8778.0, prompt_ms=8922.3, emb_meas_ms=717.5, server_other_ms=79.6,
                groups={"HC": 1558.2, "MoE": 2274.2, "QSA attention": 1797.7, "GDN": 1967.4,
                        "Shared expert + router": 344.6, "Embedding + PLE": 97.2, "Head": 48.7,
                        "Per-layer host glue": 69.7, "MTP drafter": 64.7})
# measured live 12-12 window w22a, arm "3 1 1 1 1 3 1" (V22 ELF: GDN gated RMSNorm on the NPU (gdn_onorml) and the
# HC post kernel with its sigmoid tables sent by DMA (hc_upgml)), 5 x 21K interleaved with the V20-default arm and the
# onorml-only arm. Same booking as w14 (routed combine 172.2 ms under MoE, layer-39 combine 21.7 ms under Head). The
# PLE table stayed in the page cache in this window (emb+ple 70.6 ms measured).
MEAS_W22 = dict(trunk_ms=7898.5, prompt_ms=8032.3, emb_meas_ms=70.6, server_other_ms=71.3,
                groups={"HC": 1641.4 - 172.2, "MoE": 2073.5 + 172.2, "QSA attention": 1807.5, "GDN": 1857.7,
                        "Shared expert + router": 334.7, "Embedding + PLE": 70.6, "Head": 27.0 + 21.7,
                        "Per-layer host glue": 86.1 - 21.7, "MTP drafter": 62.5})
MEAS_CUR = MEAS_W22
# measured V16 P4D profile (host gathers before layer 0)
EMB_GATHER_MS, PLE_GATHER_MS = 8.3, 20.9
TAIL_MS = 2.0          # first-token sampling + final sync (estimate, below the noise of any measurement here)
# host laws for the routed rows, best demonstrated on this machine (V15 E2E, L3-tiled NT-store gather and native BFP16
# scatter-reduce): gather 105 GB/s on the routed BFP16 rows, combine 60 GB/s on 2,880 B per routed row; the live V17
# code is slower (gather ~61 GB/s + per-slot cost, BF16 8-slot staging) and that difference counts as avoidable
GATHER_GBS, COMBINE_GBS, COMBINE_B_ROW, HOST_CHUNK_MS = 105.0, 60.0, 2880.0, 0.03
ROUTE_MS = 1.5         # host softmax + top-8 + counting sort per layer (estimate; hidden behind w8_shexp_dn
                       # unless > ~1.7 ms, see sensitivity())


def mac_ms(flop: float) -> float:
    return flop / PEAK_FLOPS * 1e3


def ddr_ms(r_bytes: float, w_bytes: float) -> float:
    return max(r_bytes / R_GBS, w_bytes / W_GBS, (r_bytes + w_bytes) / RW_GBS) / 1e6


def roof_ms(flop: float, r_bytes: float, w_bytes: float) -> float:
    return max(mac_ms(flop), ddr_ms(r_bytes, w_bytes))


def t_run(pdi_kb: float) -> float:
    return (XRT_US + PDI_BASE_US + PDI_US_PER_KB * pdi_kb + DONE_US) / 1e3


def ceil32(n: int) -> int:
    return 32 * math.ceil(n / 32)


# ---------------------------------------------------------------------------------------------------------------
# Kernel set of the target design: physics floor and demonstrated array time per run (no launch cost)
# ---------------------------------------------------------------------------------------------------------------
def kernel_table(L: int) -> list:
    v15 = json.load(V15_CAL.open())["ops"]
    r15 = L / L_V15
    rp = L / M_PAD

    def k(group, name, runs, floor, demo, pdi, src):
        return dict(group=group, name=name, runs=runs, floor_ms=floor, demo_ms=demo, pdi_kb=pdi, demo_src=src)

    a_in = L * D * BFP                                                    # one BFP16 hidden row per token
    hc_flop = 2.0 * L * (HC_DIM * (HC_LR + HC) + HC_LR * HC_DIM)
    hc_floor = roof_ms(hc_flop, L * (HC_DIM * FP16) + a_in, L * (HC_DIM * FP16) + a_in)   # res_hc FP16 R+W, block io
    out2k_flop = 2.0 * L * 4096 * D
    t = []
    # hyper-connections: 2 per layer (attention side, FFN side); fused combine(prev) + mix(next) per run
    # drafter: only its attention-side HC (the catch-up needs only the K/V/indexer caches of blk.40)
    for grp, n in (("HC", 2 * (N_GDN + N_QSA)), ("MTP drafter", 1)):
        t.append(k(grp, "hc_fused", n, hc_floor, v15["hc_fused"]["array_ms"] * r15, v15["hc_fused"]["pdi_kb"], "V15 hc_fused"))
        t.append(k(grp, "hc_down_red", n, 0.0, v15["hc_down_red"]["array_ms"] * r15, v15["hc_down_red"]["pdi_kb"], "V15 hc_down_red"))
    # GDN layers
    t.append(k("GDN", "gdn_qkv", N_GDN, roof_ms(2.0 * L * D * GDN_QKV_N, a_in + 25.95e6, L * GDN_QKV_N * BFP),
               min(v15["gdn_qkv"]["array_ms"] * r15, 24.177 * rp), v15["gdn_qkv"]["pdi_kb"], "live w8_gdn_qkv_p84"))
    t.append(k("GDN", "conv1d_k4", N_GDN, ddr_ms(L * 8192 * BFP, L * 8192 * BFP),
               v15["conv1d_k4_bfp"]["array_ms"] * r15, v15["conv1d_k4_bfp"]["pdi_kb"], "V15 conv1d_k4_bfp"))
    t.append(k("GDN", "gdn_wy", N_GDN, max(3.471 * rp, ddr_ms(L * 8192 * BFP + 1.18e6, L * 4096 * BFP + 1.31e6)),
               v15["gdn_wy"]["array_ms"] * r15, v15["gdn_wy"]["pdi_kb"], "V15 gdn_wy"))
    t.append(k("GDN", "out2k_gated", N_GDN, roof_ms(out2k_flop, 2 * L * 4096 * BFP + 8.65e6, a_in),
               v15["attn_ssm_out1"]["array_ms"] * r15, v15["attn_ssm_out1"]["pdi_kb"], "V15 attn_ssm_out1"))
    # QSA layers; the drafter needs only the K / V / indexer-K projection (KVI_N columns) and the cache writes
    idx_flop = 0.5 * L * (L / 16.0) * 4 * 128 * 2.0
    t.append(k("MTP drafter", "qsa_kvi", 1, roof_ms(2.0 * L * D * KVI_N, a_in + 2.4e6, L * KVI_N * BFP),
               4.072 * rp, 75.2, "live w8_qsa_kvi_p84"))
    for grp, n in (("QSA attention", N_QSA),):
        t.append(k(grp, "qsa_qkv", n, roof_ms(2.0 * L * D * QSA_QKV_N, a_in + 21.6e6, L * QSA_QKV_N * BFP),
                   v15["qsa_qkv"]["array_ms"] * r15, v15["qsa_qkv"]["pdi_kb"], "V15 qsa_qkv"))
        t.append(k(grp, "qsa_idx_topk", n, mac_ms(idx_flop), max(mac_ms(idx_flop) / BEST_MAC_EFF, IDX_TOPK_MS), 180.0,
                   "no kernel yet: estimate IDX_TOPK_MS"))
        t.append(k(grp, "qsa_fa", n, 69.926 * L / 21154, 121.4 * L / 21154, 559.3, "live qsa_fa_h224 (real masks)"))
        t.append(k(grp, "out2k_gated", n, roof_ms(out2k_flop, 2 * L * 4096 * BFP + 8.65e6, a_in),
                   v15["attn_ssm_out1"]["array_ms"] * r15, v15["attn_ssm_out1"]["pdi_kb"], "V15 attn_ssm_out1"))
    # shared expert (router fused into gate/up, SwiGLU, down) for the 40 trunk layers
    for grp, n in (("Shared expert + router", N_GDN + N_QSA),):
        t.append(k(grp, "shexp_rtr_gu", n, roof_ms(2.0 * L * D * (2 * F_EXP + N_EXP), a_in + 2.7e6, L * (2 * F_EXP * BFP + N_EXP * 4)),
                   v15["shexp_rtr_gu"]["array_ms"] * r15, v15["shexp_rtr_gu"]["pdi_kb"], "V15 shexp_rtr_gu"))
        t.append(k(grp, "swiglu", n, ddr_ms(L * 2 * F_EXP * BFP, L * F_EXP * BFP),
                   v15["swiglu_bfp"]["array_ms"] * r15, v15["swiglu_bfp"]["pdi_kb"], "V15 swiglu_bfp"))
        t.append(k(grp, "shexp_dn", n, roof_ms(2.0 * L * F_EXP * D, L * F_EXP * BFP + 1.08e6, a_in),
                   v15["shexp_down"]["array_ms"] * r15, v15["shexp_down"]["pdi_kb"], "V15 shexp_down"))
    # embedding + PLE: the projections on the NPU (host gathers are U5)
    t.append(k("Embedding + PLE", "ple_proj", 1, roof_ms(2.0 * L * D * (8192 + 2048), 2 * a_in + 21.6e6, L * 10240 * BFP),
               (16.135 + 4.072) * rp, 173.8, "live w8_qsa_q + w8_qsa_kvi shapes"))
    t.append(k("Embedding + PLE", "ple_post", 1, ddr_ms(L * HC_DIM * BFP + L * D * 4, L * HC_DIM * FP16),
               ddr_ms(L * HC_DIM * BFP + L * D * 4, L * HC_DIM * FP16) / BEST_DDR_EFF, 180.0,
               "no kernel yet: floor / best DDR eff"))
    # head: final norm (fused) + lm_head for the last token: one read of output.weight
    t.append(k("Head", "lm_head", 1, ddr_ms(LM_HEAD_BYTES, 0), ddr_ms(LM_HEAD_BYTES, 0) / BEST_DDR_EFF, 180.0,
               "no kernel yet: floor / best DDR eff"))
    # MTP drafter: eh_proj (e @ W_e once + h_s @ W_h for 4 streams)
    eh_flop = 2.0 * L * D * D + 2.0 * (HC * L) * D * D
    t.append(k("MTP drafter", "eh_proj", 1, roof_ms(eh_flop, a_in + HC * a_in + 5.8e6, L * HC_DIM * FP16),
               mac_ms(eh_flop) / BEST_MAC_EFF, 180.0, "no kernel yet: MAC / best MAC eff"))
    return t


# ---------------------------------------------------------------------------------------------------------------
# MoE with real routing (cnt[256] per layer from the live trace)
# ---------------------------------------------------------------------------------------------------------------
def moe_layers(trace: Path = MOE_TRACE) -> list:
    rows = [json.loads(l) for l in trace.open()]
    p = min(r["pass"] for r in rows if r["M"] >= 20000)
    return [r["cnt"] for r in sorted((r for r in rows if r["pass"] == p), key=lambda r: r["layer"])]


def moe_kernel_times(cnt: list, padded: bool = True) -> dict:
    """GU / DN time of one layer without launch cost: physics floor and demonstrated (fitted ragged law)."""
    ne = [n for n in cnt if n > 0]
    rows = [ceil32(n) if padded else n for n in ne]
    P = float(sum(rows))
    nexp = len(ne)
    gu_floor = roof_ms(2.0 * P * D * 2 * F_EXP, P * D * BFP + nexp * D * 2 * F_EXP * W4, P * F_EXP * BFP)
    dn_floor = roof_ms(2.0 * P * F_EXP * D, P * F_EXP * BFP + nexp * F_EXP * D * W4, P * D * BFP)
    G, Dn = mlm.GU, mlm.DN
    gu_demo = sum(max(r * G["tok"] + G["exp"], G["w"] + G["a"] * r * G["tok"]) for r in rows)
    dn_demo = sum(max(r * Dn["tok"] + Dn["exp"], Dn["w"] + Dn["a"] * r * Dn["tok"]) for r in rows)
    gu_bytes = P * D * BFP + nexp * D * 2 * F_EXP * W4 + P * F_EXP * BFP
    dn_bytes = P * F_EXP * BFP + nexp * F_EXP * D * W4 + P * D * BFP
    return dict(P=sum(ne), P_pad=P, nexp=nexp, gu_floor=gu_floor, dn_floor=dn_floor, gu_demo=gu_demo, dn_demo=dn_demo,
                gu_bytes=gu_bytes, dn_bytes=dn_bytes)


def _host_costs(cnt: list) -> dict:
    """Host work of one MoE layer (or token chunk): gather into expert order, combine back (best demonstrated laws)."""
    useful = float(sum(cnt))
    row = D * BFP
    return dict(gather=useful * row / GATHER_GBS / 1e6 + HOST_CHUNK_MS,
                g_bytes=useful * row,      # V15 convention (calibrated -0.40 % E2E): routed volume once
                combine=useful * COMBINE_B_ROW / COMBINE_GBS / 1e6 + HOST_CHUNK_MS,
                c_bytes=useful * COMBINE_B_ROW)


def _split(cnt: list, fracs: list) -> list:
    """Split every expert's tokens over token chunks with the given fractions (tokens are routed independently)."""
    out = [[0] * len(cnt) for _ in fracs]
    for e, n in enumerate(cnt):
        left = n
        for j, f in enumerate(fracs):
            take = left if j == len(fracs) - 1 else min(left, int(round(n * f)))
            out[j][e] = take
            left -= take
    return out


def moe_boundary(cnt: list, ktime, t_hide: float, t_hc: float, hc_bytes: float, hc_run_ms: float, only=None,
                 hide_bytes: float = 0.0) -> dict:
    """Host side of one MoE layer that the NPU cannot do (U3 gather + U4 combine) under the best schedule found.

    ktime(cnt) -> (gu_ms, dn_ms, {"gu": bytes, "dn": bytes}) at the tier's kernel speed, launch cost excluded
    t_hide     NPU time that hides routing + the first gather chunk (swiglu + shexp_dn runs), hide_bytes their DDR bytes
    t_hc       array time of the next fused HC kernel (can be split in token chunks to hide the last combine)
    Returned costs are everything above one GU run + one DN run over the whole layer:
      gather   exposed host time + CPU/NPU DDR contention while gathering
      combine  exposed host time + contention while combining
      split    extra runs and extra kernel time from chunking (weights streamed once per run, padding per run)
    Design A: expert chunks for GU (gather of chunk j+1 behind GU run j), one DN run, combine after DN pipelined
              with the next HC in k_c token chunks.
    Design B: token chunks for the whole MoE (the V15 "two-half" schedule): gather(j+1) and combine(j-1) behind
              MoE(j); the last chunk's combine exposed or hidden behind the earlier tokens of a split HC.
    """
    k_cpu = mlm.OVL["cpu"]
    gc = HOST_CHUNK_MS
    run_moe = mlm.GU["fixed"] + mlm.DN["fixed"]
    gu0, dn0, b0 = ktime(cnt)
    h = _host_costs(cnt)
    sh = SHARED_GBS * 1e6                       # bytes per ms
    best = None

    def head_cost(g0: float, g0_bytes: float) -> float:
        """Routing + first gather chunk behind the shared-expert tail, incl. CPU+NPU DDR sharing in that window."""
        cpu = k_cpu * (ROUTE_MS + g0)
        return max(0.0, cpu - t_hide) + max(0.0, (hide_bytes + g0_bytes) / sh - max(t_hide, cpu))

    def keep(**kw):
        nonlocal best
        if only is not None and not only(kw):
            return
        kw["ms"] = kw["gather"] + kw["combine"] + kw["split"]
        if best is None or kw["ms"] < best["ms"]:
            best = kw

    # design A
    for kg in range(1, 7):
        for f1 in ((None,) if kg == 1 else (None, 0.05, 0.1, 0.2)):
            fr = [1.0 / kg] * kg if f1 is None else [f1] + [(1.0 - f1) / (kg - 1)] * (kg - 1)
            g = [(h["gather"] - gc) * f + gc for f in fr]
            gath = head_cost(g[0], h["g_bytes"] * fr[0])
            for j in range(kg - 1):              # gather(j+1) behind GU run j
                t_np = gu0 * fr[j] + mlm.GU["fixed"]
                w = max(t_np, k_cpu * g[j + 1], (b0["gu"] * fr[j] + h["g_bytes"] * fr[j + 1]) / sh)
                gath += w - t_np
            for kc in range(1, 7):               # combine after DN, pipelined with kc token chunks of the next HC
                f = (kc - 1) / kc
                comb = k_cpu * h["combine"] / kc + max(
                    0.0, (hc_bytes * f + h["c_bytes"] * f) / sh - t_hc * f, k_cpu * h["combine"] * f - t_hc * f)
                keep(design="A", k_g=kg, f1=f1, k_c=kc, gather=gath, combine=comb,
                     split=(kg - 1) * mlm.GU["fixed"] + (kc - 1) * hc_run_ms)
    # design B
    for kt in range(2, 5):
        if kt == 2:
            frs = [[f, round(1.0 - f, 3)] for f in (0.5, 0.1, 0.2, 0.3, 0.4, 0.6, 0.7)]
        else:
            frs = [[1.0 / kt] * kt] + [[a] + [(1.0 - a - b) / (kt - 2)] * (kt - 2) + [b]
                                       for a in (0.05, 0.1, 0.2, 0.3) for b in (0.05, 0.1, 0.2, 0.3)]
        for fr in frs:
            chunks = _split(cnt, fr)
            kt_ = [ktime(c) for c in chunks]
            hs = [_host_costs(c) for c in chunks]
            split = sum(x[0] + x[1] for x in kt_) - (gu0 + dn0) + (kt - 1) * run_moe
            gath = head_cost(hs[0]["gather"], hs[0]["g_bytes"])
            comb = 0.0
            for j in range(kt):
                t_np = kt_[j][0] + kt_[j][1] + run_moe
                hg = hs[j + 1]["gather"] if j + 1 < kt else 0.0
                hc = hs[j - 1]["combine"] if j >= 1 else 0.0
                hb = (hs[j + 1]["g_bytes"] if j + 1 < kt else 0.0) + (hs[j - 1]["c_bytes"] if j >= 1 else 0.0)
                w = max(t_np, k_cpu * (hg + hc), (kt_[j][2]["gu"] + kt_[j][2]["dn"] + hb) / sh)
                if hg + hc > 0:                  # book the overrun by share of host work
                    gath += (w - t_np) * hg / (hg + hc)
                    comb += (w - t_np) * hc / (hg + hc)
            # last chunk's combine: exposed, or behind HC over the earlier tokens (one extra HC run)
            last, fl = hs[-1], fr[-1]
            t_ovl = t_hc * (1.0 - fl)
            hidden = max(0.0, k_cpu * last["combine"] - t_ovl) + max(
                0.0, (hc_bytes * (1.0 - fl) + last["c_bytes"]) / sh - max(t_ovl, k_cpu * last["combine"]))
            if hidden + hc_run_ms < k_cpu * last["combine"]:
                keep(design="B", k_t=kt, fracs=[round(f, 3) for f in fr], hc_split=True, gather=gath,
                     combine=comb + hidden, split=split + hc_run_ms)
            else:
                keep(design="B", k_t=kt, fracs=[round(f, 3) for f in fr], hc_split=False, gather=gath,
                     combine=comb + k_cpu * last["combine"], split=split)
    best["gather_cpu_ms"] = h["gather"]
    best["combine_cpu_ms"] = h["combine"]
    return best


# ---------------------------------------------------------------------------------------------------------------
# Tiers
# ---------------------------------------------------------------------------------------------------------------
GROUPS = ["HC", "MoE", "QSA attention", "GDN", "Shared expert + router", "Embedding + PLE", "Head",
          "Per-layer host glue", "MTP drafter"]


def tiers(L: int = L_PROMPT) -> dict:
    kt = kernel_table(L)
    layers = moe_layers()
    out = {}
    for tier in ("physics", "demo"):
        key = "floor_ms" if tier == "physics" else "demo_ms"
        g = {n: dict(kernel=0.0, runs=0.0, padding=0.0, gather=0.0, combine=0.0, split=0.0, host=0.0) for n in GROUPS}
        for r in kt:
            g[r["group"]]["kernel"] += r["runs"] * r[key]
            g[r["group"]]["runs"] += r["runs"] * t_run(r["pdi_kb"])
        hc = next(r for r in kt if r["name"] == "hc_fused" and r["group"] == "HC")
        hcr = next(r for r in kt if r["name"] == "hc_down_red" and r["group"] == "HC")
        sdn = next(r for r in kt if r["name"] == "shexp_dn" and r["group"] == "Shared expert + router")
        ssw = next(r for r in kt if r["name"] == "swiglu" and r["group"] == "Shared expert + router")
        t_hc = hc[key] + hcr[key]
        hc_bytes = 2 * L * (HC_DIM * FP16 + D * BFP)
        hc_run = t_run(hc["pdi_kb"]) + t_run(hcr["pdi_kb"])
        t_hide = sdn[key] + t_run(sdn["pdi_kb"]) + ssw[key] + t_run(ssw["pdi_kb"])   # routing starts after shexp_rtr_gu
        hide_bytes = L * 3 * F_EXP * BFP + (L * F_EXP * BFP + 1.08e6 + L * D * BFP)

        def ktime(c, _tier=tier):
            m = moe_kernel_times(c)
            if _tier == "physics":
                return m["gu_floor"], m["dn_floor"], dict(gu=m["gu_bytes"], dn=m["dn_bytes"])
            return m["gu_demo"], m["dn_demo"], dict(gu=m["gu_bytes"], dn=m["dn_bytes"])

        detail = []
        for cnt in layers:                   # 40 trunk layers (the drafter catch-up has no FFN work)
            grp = "MoE"
            if cnt is None:                  # drafter: same token count, the mean trunk routing pattern (layer-average)
                grp = "MTP drafter"
                cnt = [round(sum(l[e] for l in layers) / len(layers)) for e in range(N_EXP)]
            m, m0 = moe_kernel_times(cnt), moe_kernel_times(cnt, padded=False)
            t_gu, t_dn, _ = ktime(cnt)
            pad = (t_gu + t_dn) - ((m0["gu_floor"] + m0["dn_floor"]) if tier == "physics" else (m0["gu_demo"] + m0["dn_demo"]))
            b = moe_boundary(cnt, ktime, t_hide, t_hc, hc_bytes, hc_run, hide_bytes=hide_bytes)
            g[grp]["kernel"] += t_gu + t_dn - pad
            g[grp]["padding"] += pad
            g[grp]["runs"] += mlm.GU["fixed"] + mlm.DN["fixed"]
            g[grp]["gather"] += b["gather"]
            g[grp]["combine"] += b["combine"]
            g[grp]["split"] += b["split"]
            detail.append(dict(P=m["P"], nexp=m["nexp"], pad_rows=m["P_pad"] - m["P"], gu=round(t_gu, 3), dn=round(t_dn, 3),
                               design=b["design"], k=b.get("k_t", b.get("k_g")), k_c=b.get("k_c"), fracs=b.get("fracs"),
                               gather=round(b["gather"], 3), combine=round(b["combine"], 3), split=round(b["split"], 3),
                               gather_cpu=round(b["gather_cpu_ms"], 3), combine_cpu=round(b["combine_cpu_ms"], 3)))
        g["Embedding + PLE"]["host"] += EMB_GATHER_MS + PLE_GATHER_MS
        g["Head"]["host"] += TAIL_MS
        for n in GROUPS:
            v = g[n]
            v["unavoidable"] = v["runs"] + v["padding"] + v["gather"] + v["combine"] + v["split"] + v["host"]
            v["total"] = v["kernel"] + v["unavoidable"]
        out[tier] = dict(groups=g, moe_layers=detail)
    return out


def current_groups() -> dict:
    """Live per group: the measured groups of the newest window (MEAS_CUR); the calibrated emulator buckets of the V18 config are kept
    for reference (qwen4_live_w14_calib.py adds the per-feature models and checks them against w14)."""
    import qwen4_v16_llama_emulator as emu
    _, s = emu.emulate_v16_live_21k(V16_ELF, emu.Qwen4HwSpecV16(), moe_trace=MOE_TRACE, moe_sched=1, moe_plan=3,
                                    hc_pipe=1, moe_flat_bfp=1)
    b, det = s["buckets"], s["detail"]
    L = L_TRUNK
    # the 8-slot routed combine runs inside hc_prep today; book it under MoE like the target design does
    comb_in_hc = 39.0 * (L * 8.0 * 2304.0 / (emu.COMB_GBS[2304.0] * 1e9)) * 1e3
    qsa_unp = det["qsa_fa_breakdown"]["unp"]
    cur = {
        "HC": b["hc"] - comb_in_hc,
        "MoE": b["moe_gu"] + b["moe_dn"] + comb_in_hc,
        "QSA attention": b["qsa_idx"] + b["qsa_fa"] + b["qsa_out"] + qsa_unp,
        "GDN": b["gdn_qkv"] + b["gdn_prep"] + b["gdn_wy"] + b["gdn_out"],
        "Shared expert + router": b["shexp+rtr"],
        "Embedding + PLE": b["emb+ple"],
        "Head": b["comb+head"],
        "Per-layer host glue": b["qsa_unp+glue"] - qsa_unp,
        "MTP drafter": MEAS_CUR["prompt_ms"] - MEAS_CUR["trunk_ms"],
    }
    trunk_sim = sum(b.values())
    if "groups" in MEAS_CUR:
        cur = dict(MEAS_CUR["groups"])
    return dict(groups=cur, trunk_sim_ms=trunk_sim, buckets=b, comb_in_hc_ms=comb_in_hc)


WHY = {  # what the measured-vs-T2 gap is made of (from the calibrated emulator breakdowns)
    "HC": "hc_prep (pending combine + FP16 residual update + RMSNorm + BFP16 quant) on 16 Zen 5 threads, DDR-bound "
          "at ~84 GB/s, plus hc_mid on the CPU; the NPU runs w8_hc_down2 + hc_upgm (post) in a 3-chunk pipeline",
    "MoE": "293 GU+DN launches (bucket ladder), bucket padding, CPU weight copies, GU->DN repack, BF16 8-slot staging, "
           "invalidates of padded slots",
    "QSA attention": "indexer GEMM + top-512 on the CPU (mostly hidden behind w8_qsa_q), kvi unpack + KV pack, "
                     "Q prep fused into the FA pack, FA output unpack on the CPU",
    "GDN": "conv1d+SiLU+L2norm on the CPU (gated RMSNorm on the NPU since V21: gdn_onorml, -94 ms); stateful "
           "gdn_wy_c1344 (11.9 ms) vs V15 gdn_wy (8.0 ms)",
    "Shared expert + router": "softmax/top-8, routing plan and SwiGLU on the CPU (router GEMM on the NPU)",
    "Embedding + PLE": "PLE post (gating, norms, conv1d over 8,192 channels) on the CPU",
    "Head": "h_nextn copy to the GPU for the drafter + layer-39 combine on the CPU",
    "Per-layer host glue": "per-layer BO dispatch and OpenMP barriers",
    "MTP drafter": "NPU catch-up today (eh_proj 32 ms incl. packing, one HC mix 18 ms, K/V/indexer-K 11 ms); "
                   "blk.40 catch-up over the whole prompt: only its K/V/indexer caches are used later, so the target "
                   "is eh_proj + one HC mix + the K/V/indexer-K projection (KV dump GPU vs NPU: cos >= 0.9991 per row)",
}


def build() -> dict:
    t = tiers()
    cur = current_groups()
    L = L_PROMPT
    phys, demo = t["physics"]["groups"], t["demo"]["groups"]
    rows = []
    for n in GROUPS:
        rows.append(dict(group=n,
                         t0_floor=round(phys[n]["kernel"], 1),
                         t1_physics_plus_unavoidable=round(phys[n]["total"], 1),
                         unavoidable_at_t0=round(phys[n]["unavoidable"], 1),
                         t2_demo_kernels=round(demo[n]["kernel"], 1),
                         unavoidable_at_t2=round(demo[n]["unavoidable"], 1),
                         t2_total=round(demo[n]["total"], 1),
                         t3_current=round(cur["groups"][n], 1),
                         avoidable_gap=round(cur["groups"][n] - demo[n]["total"], 1),
                         unavoidable_split_t2={k: round(demo[n][k], 1) for k in ("runs", "padding", "gather", "combine", "split", "host")},
                         why_gap=WHY[n]))
    tot = lambda key: sum(r[key] for r in rows)  # noqa: E731
    v15_scaled = 5373.664621962234 * L / L_V15
    summary = dict(
        tokens=L,
        t0_floor_ms=round(tot("t0_floor"), 1),
        t1_ms=round(tot("t1_physics_plus_unavoidable"), 1),
        t2_ms=round(tot("t2_total"), 1),
        t3_model_ms=round(tot("t3_current"), 1),
        t3_measured_prompt_ms=round(MEAS_CUR["prompt_ms"], 1),
        t3_measured_trunk_ms=round(MEAS_CUR["trunk_ms"], 1),
        t3_page_fault_excess_ms=round(MEAS_CUR.get("emb_meas_ms", 0.0) - MEAS_CUR.get("groups", {}).get("Embedding + PLE", 0.0), 1) if "groups" in MEAS_CUR else 0.0,
        t3_server_other_ms=MEAS_CUR.get("server_other_ms", 0.0),
        t3_sim_trunk_ms=round(cur["trunk_sim_ms"], 1),
        old_roofline_v15_scaled_ms=round(v15_scaled, 1),
    )
    for k in ("t0_floor_ms", "t1_ms", "t2_ms", "t3_measured_prompt_ms", "old_roofline_v15_scaled_ms"):
        summary[k.replace("_ms", "_tps")] = round(L / summary[k] * 1e3, 1)
    summary["unavoidable_t1_ms"] = round(summary["t1_ms"] - summary["t0_floor_ms"], 1)
    summary["unavoidable_t2_ms"] = round(tot("unavoidable_at_t2"), 1)
    summary["kernel_headroom_t2_minus_t1_ms"] = round(summary["t2_ms"] - summary["t1_ms"], 1)
    summary["avoidable_t3_minus_t2_ms"] = round(summary["t3_measured_prompt_ms"] - summary["t2_ms"], 1)
    summary["avoidable_ex_env_ms"] = round(summary["avoidable_t3_minus_t2_ms"] - summary["t3_page_fault_excess_ms"]
                                           - summary["t3_server_other_ms"], 1)
    return dict(summary=summary, groups=rows, moe_layers_demo=t["demo"]["moe_layers"],
                moe_layers_physics=t["physics"]["moe_layers"], kernels=kernel_table(L),
                current_buckets=cur["buckets"], comb_in_hc_ms=round(cur["comb_in_hc_ms"], 1),
                assumptions=dict(ROUTE_MS=ROUTE_MS, TAIL_MS=TAIL_MS, IDX_TOPK_MS=IDX_TOPK_MS, BEST_MAC_EFF=BEST_MAC_EFF, BEST_DDR_EFF=BEST_DDR_EFF,
                                 SHARED_GBS=SHARED_GBS, run_fixed="55+107+1.68*pdi_kb+80 us"))


def checks(res: dict) -> list:
    """Sanity: no subsystem may measure faster than its realistic target; cross-checks of the unavoidable terms."""
    out = []
    for r in res["groups"]:
        ok = r["t3_current"] >= r["t2_total"] - 1e-6
        out.append(("T2 <= measured", r["group"], ok, r["t2_total"], r["t3_current"]))
    # U1: per-run law vs the fitted MoE launch cost
    out.append(("U1 law vs MoE fit (GU)", "MoE", abs(t_run(195.9) - mlm.GU["fixed"]) < 0.02, round(t_run(195.9), 3), mlm.GU["fixed"]))
    out.append(("U1 law vs MoE fit (DN)", "MoE", abs(t_run(185.9) - mlm.DN["fixed"]) < 0.02, round(t_run(185.9), 3), mlm.DN["fixed"]))
    # U3+U4: the V15 standalone E2E run did the same host gather/combine for a uniform-routed MoE at 20,480 tokens with
    # the two-half schedule; E2E minus All-Compute = 158.7 ms over 40 layers (exposed glue, contention, extra runs).
    # What V15 achieved bounds the unavoidable cost from above, so the model's best schedule must not cost more.
    L15 = L_V15
    v15 = json.load(V15_CAL.open())["ops"]

    def kt15(c):
        m = moe_kernel_times(c)
        return m["gu_demo"], m["dn_demo"], dict(gu=m["gu_bytes"], dn=m["dn_bytes"])
    cnt15 = [L15 * TOPK // N_EXP] * N_EXP
    hb15 = sum(v15[o]["ddr_read_mb"] + v15[o]["ddr_write_mb"] for o in ("swiglu_bfp", "shexp_down")) * 1e6
    global ROUTE_MS
    route_saved, ROUTE_MS = ROUTE_MS, 0.0      # V15 used precomputed uniform routing: no top-k on the host
    b15 = moe_boundary(cnt15, kt15, v15["shexp_down"]["elf_ms"] + v15["swiglu_bfp"]["elf_ms"],
                       v15["hc_fused"]["array_ms"] + v15["hc_down_red"]["array_ms"], 2 * L15 * (HC_DIM * FP16 + D * BFP),
                       t_run(v15["hc_fused"]["pdi_kb"]) + t_run(v15["hc_down_red"]["pdi_kb"]), hide_bytes=hb15)
    ROUTE_MS = route_saved
    meas15 = 5373.664621962234 - 5215.018054004759
    out.append(("U3+U4 model (best schedule) <= V15 E2E measured, uniform routing 20,480 tok", "MoE",
                40 * b15["ms"] <= meas15, round(40 * b15["ms"], 1), round(meas15, 1)))
    route_saved, ROUTE_MS = ROUTE_MS, 0.0
    v15s = moe_boundary(cnt15, kt15, v15["shexp_down"]["elf_ms"] + v15["swiglu_bfp"]["elf_ms"],
                        v15["hc_fused"]["array_ms"] + v15["hc_down_red"]["array_ms"], 2 * L15 * (HC_DIM * FP16 + D * BFP),
                        t_run(v15["hc_fused"]["pdi_kb"]) + t_run(v15["hc_down_red"]["pdi_kb"]),
                        only=lambda c: c["design"] == "B" and c["k_t"] == 2 and c["fracs"] == [0.5, 0.5] and c["hc_split"],
                        hide_bytes=hb15)
    ROUTE_MS = route_saved
    err = 40 * v15s["ms"] / meas15 - 1.0
    out.append((f"U3+U4 model with V15's two-half schedule vs V15 E2E measured (err {err * 100:+.1f} %)", "MoE",
                abs(err) <= 0.25, round(40 * v15s["ms"], 1), round(meas15, 1)))
    return out


def sensitivity() -> list:
    """How much T2 moves when the estimated (not measured) inputs move."""
    global ROUTE_MS, TAIL_MS, SHARED_GBS, DONE_US
    base = build()["summary"]["t2_ms"]
    res = []
    for name, attr, vals in (("ROUTE_MS", "ROUTE_MS", (0.5, 3.0)), ("SHARED_GBS", "SHARED_GBS", (104.0, 119.0)),
                             ("DONE_US", "DONE_US", (0.0, 160.0))):
        old = globals()[attr]
        for v in vals:
            globals()[attr] = v
            res.append((name, v, round(build()["summary"]["t2_ms"] - base, 1)))
        globals()[attr] = old
    return res


def main() -> dict:
    res = build()
    s = res["summary"]
    print("=" * 118)
    print(f"Qwen4-35B-A3B live NPU prefill roofline, {s['tokens']:,} tokens (all-NPU target incl. the MTP drafter layer)")
    print("=" * 118)
    hdr = f"{'group':24s} | {'T0 floor':>8s} | {'+unav':>6s} | {'T1':>7s} | {'T2 kern':>7s} | {'+unav':>6s} | {'T2':>7s} | {'T3 now':>7s} | {'avoid':>7s}"
    print(hdr)
    print("-" * len(hdr))
    for r in res["groups"]:
        print(f"{r['group']:24s} | {r['t0_floor']:8.1f} | {r['unavoidable_at_t0']:6.1f} | {r['t1_physics_plus_unavoidable']:7.1f} | "
              f"{r['t2_demo_kernels']:7.1f} | {r['unavoidable_at_t2']:6.1f} | {r['t2_total']:7.1f} | {r['t3_current']:7.1f} | {r['avoidable_gap']:7.1f}")
    print("-" * len(hdr))
    print(f"{'total':24s} | {s['t0_floor_ms']:8.1f} | {s['unavoidable_t1_ms']:6.1f} | {s['t1_ms']:7.1f} | "
          f"{s['t2_ms'] - s['unavoidable_t2_ms']:7.1f} | {s['unavoidable_t2_ms']:6.1f} | {s['t2_ms']:7.1f} | {s['t3_model_ms']:7.1f} | "
          f"{s['t3_model_ms'] - s['t2_ms']:7.1f}")
    print(f"\nT0 physics floor        {s['t0_floor_ms']:8.1f} ms  {s['t0_floor_tps']:7.1f} tok/s")
    print(f"T1 + unavoidable        {s['t1_ms']:8.1f} ms  {s['t1_tps']:7.1f} tok/s")
    print(f"T2 demonstrated target  {s['t2_ms']:8.1f} ms  {s['t2_tps']:7.1f} tok/s")
    print(f"T3 measured V18         {s['t3_measured_prompt_ms']:8.1f} ms  {s['t3_measured_prompt_tps']:7.1f} tok/s "
          f"(trunk {s['t3_measured_trunk_ms']:.1f} ms; emulator trunk {s['t3_sim_trunk_ms']:.1f} ms)")
    print(f"old roofline (V15 standalone scaled to {s['tokens']:,} tok) {s['old_roofline_v15_scaled_ms']:.1f} ms "
          f"{s['old_roofline_v15_scaled_tps']:.1f} tok/s")
    print("\nunavoidable at T2 by kind (ms):")
    kinds = {k: sum(r["unavoidable_split_t2"][k] for r in res["groups"]) for k in ("runs", "padding", "gather", "combine", "split", "host")}
    print("  " + "  ".join(f"{k} {v:.1f}" for k, v in kinds.items()))
    dl = res["moe_layers_demo"][:40]
    from collections import Counter
    print(f"  MoE per layer (T2): designs {dict(Counter((x['design'], x['k']) for x in dl))}, "
          f"gather {sum(x['gather'] for x in dl) / 40:.2f} ms, combine {sum(x['combine'] for x in dl) / 40:.2f} ms, "
          f"split {sum(x['split'] for x in dl) / 40:.2f} ms, padding rows {sum(x['pad_rows'] for x in dl) / 40:.0f}")
    dp = res["moe_layers_physics"][:40]
    print(f"  MoE per layer (T1): designs {dict(Counter((x['design'], x['k']) for x in dp))}, "
          f"gather {sum(x['gather'] for x in dp) / 40:.2f} ms, combine {sum(x['combine'] for x in dp) / 40:.2f} ms, "
          f"split {sum(x['split'] for x in dp) / 40:.2f} ms")
    print("\nchecks:")
    for c in checks(res):
        print(f"  [{'PASS' if c[2] else 'FAIL'}] {c[0]} ({c[1]}): {c[3]} vs {c[4]}")
    print("\nsensitivity of T2 to estimated inputs (ms):")
    for c in sensitivity():
        print(f"  {c[0]} = {c[1]}: {c[2]:+.1f}")
    out = HERE / "results" / "qwen4_live_roofline_21k.json"
    json.dump(res, out.open("w"), indent=1)
    print(f"\nwrote {out}")
    return res


if __name__ == "__main__":
    main()
