"""
qwen4_live_w14_calib.py - calibration check of the live 21K prefill model against window w14 (12-12).

Config of w14 arm 1 (the current default): V19 ELF, HC mode 3 with the V18a LUT-sigmoid hc_upgm, router GEMM on the
NPU, MTP drafter catch-up on the NPU, BFP16 staged MoE rows, Q prep fused into the QSA FA pack.
Arm 0 is the same build with the fused Q pack off (LLAMA_XDNA_QSA_CTL=0).

Model per group = calibrated V16 emulator buckets (V17 MoE trace model) with the per-feature models on top:
  HC      qwen4_hc_upgm_model.check_v18a()      (mode 3, V18a kernel, calibrated on mode 2 of window w4)
  shx     qwen4_rtr_npu_model                    (router on the NPU)
  QSA     fused Q pack: zero-parameter CPU traffic law at the CPU stream bandwidth (no fit)
  MTP     measured phase sum (no independent model yet)
The 8-slot routed combine runs inside hc_prep; it is booked under MoE for both model and measurement.
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "qwen4_live_w14_calib.json"
M = 21158
N_QSA = 10
CPU_GBS = 96.0                     # Zen 5 stream bandwidth (skill: hardware-ceilings)

# w14: 3 x 21K per arm, interleaved; per-call [XDNA-FULL-PREFILL] stage means (stage_means.py)
MEAS = {
    "0": dict(total=9083.8, hc=1762.7, prep=1089.3, dn=90.8, mid=53.8, up=332.9, post=158.2, moe=2117.0, shx=348.5,
              gdn=1962.6, qkv=791.3, gprep=310.3, wy=356.8, gout=504.2, qsa=1902.2, kvi=411.7, fa=1397.8, qout=92.7,
              emb=859.9, head=26.4, http=9243.1),
    "1": dict(total=8778.0, hc=1730.4, prep=1102.9, dn=85.6, mid=53.3, up=310.3, post=158.9, moe=2102.0, shx=344.6,
              gdn=1967.4, qkv=787.5, gprep=313.9, wy=357.7, gout=508.2, qsa=1797.7, kvi=411.2, fa=1294.6, qout=91.9,
              emb=717.5, head=26.7, http=8922.3),
}
MTP_NPU_MS = 64.7                   # mean of 5 warm 21K calls (h 1.6, norm 2.3, eh 31.7, hc 18.2, kv 11.0)
EMB_CACHED_MS = 97.2                # emulator emb+ple with the PLE rows in the page cache (w11 measured gath ~20 ms)


def fused_q_delta_ms() -> float:
    """CPU bytes per QSA layer, unfused vs fused Q pack (only the part on the critical path)."""
    q_y = M * 4096 * 1.125         # BFP16 Q columns of the q GEMM Y
    g_y = M * 4096 * 1.125         # BFP16 gate columns
    unfused = (q_y + g_y) + M * 4096 * 4 + M * 4096 * 2 + M * 4096 * 4 + M * 16 * 256 * 1.125 * 1.5
    #          Step 4 reads   f32 Q write   bf16 gate    pack reads f32  hex write (+ masks, empty rows)
    fused = q_y + M * 16 * 256 * 1.125 * 1.5     # gate unpack runs behind the FA kernel
    return N_QSA * (unfused - fused) / (CPU_GBS * 1e9) * 1e3


def main() -> dict:
    import qwen4_hc_upgm_model as hcm
    import qwen4_live_roofline as R

    cur = R.current_groups()
    b, comb = cur["buckets"], cur["comb_in_hc_ms"]
    hc3 = hcm.check_v18a()["mode3"]
    rtr = json.loads((HERE / "results" / "qwen4_rtr_npu_model.json").read_text())
    dq = fused_q_delta_ms()
    import qwen4_v16_llama_emulator as emu
    _, s = emu.emulate_v16_live_21k(R.V16_ELF, emu.Qwen4HwSpecV16(), moe_trace=R.MOE_TRACE, moe_sched=1, moe_plan=3,
                                    hc_pipe=1, moe_flat_bfp=1)
    qsa_unp = s["detail"]["qsa_fa_breakdown"]["unp"]
    qsa_arm0 = b["qsa_idx"] + b["qsa_fa"] + b["qsa_out"] + qsa_unp
    sim = {
        "HC": hc3["total"] - comb,
        "MoE": b["moe_gu"] + b["moe_dn"] + comb,
        "QSA attention": qsa_arm0 - dq,
        "GDN": b["gdn_qkv"] + b["gdn_prep"] + b["gdn_wy"] + b["gdn_out"],
        "Shared expert + router": rtr["arms"]["w8_npu"]["sim_shx"],
        "Embedding + PLE": EMB_CACHED_MS,
        "Head": b["comb+head"],
    }
    m1 = MEAS["1"]
    meas = {
        "HC": m1["hc"] - comb,
        "MoE": m1["moe"] + comb,
        "QSA attention": m1["qsa"],
        "GDN": m1["gdn"],
        "Shared expert + router": m1["shx"],
        "Embedding + PLE": m1["emb"],
        "Head": m1["head"],
    }
    rows = []
    for g in sim:
        e = 100 * (sim[g] / meas[g] - 1)
        rows.append(dict(group=g, sim=round(sim[g], 1), meas=round(meas[g], 1), err_pct=round(e, 2)))
    sub = {  # stage-level checks where the model has the stage
        "gdn_qkv": (b["gdn_qkv"], m1["qkv"]), "gdn_prep": (b["gdn_prep"], m1["gprep"]),
        "gdn_wy": (b["gdn_wy"], m1["wy"]), "gdn_out": (b["gdn_out"], m1["gout"]),
        "qsa_fa (arm 0, unfused)": (b["qsa_fa"], MEAS["0"]["fa"]), "qsa_out": (b["qsa_out"], m1["qout"]),
        "hc_prep": (hc3["prep"], m1["prep"]), "hc_up": (hc3["up"], m1["up"]), "hc_post": (hc3["post"], m1["post"]),
    }
    stages = [dict(stage=k, sim=round(a, 1), meas=round(c, 1), err_pct=round(100 * (a / c - 1), 2)) for k, (a, c) in sub.items()]
    feat = dict(
        fused_q=dict(pred_ms=round(-dq, 1), meas_ms=round(m1["qsa"] - MEAS["0"]["qsa"], 1),
                     meas_fa_ms=round(m1["fa"] - MEAS["0"]["fa"], 1),
                     law="CPU bytes removed from the critical path / 96 GB/s, no fitted constant"),
        router_npu=dict(pred_shx=rtr["arms"]["w8_npu"]["sim_shx"], meas_shx=m1["shx"]),
        mtp_npu=dict(meas_ms=MTP_NPU_MS, gpu_before_ms=600.0, roofline_t2_ms=37.1),
        kpool_mask=dict(meas_mtp_h_before=50.0, meas_mtp_h_after=1.6,
                        law="224 MB F16 fill (one thread) + 224 MB vector copy, once per trunk call and once per MTP call"),
    )
    trunk_ex_emb = sum(sim[g] for g in sim if g != "Embedding + PLE")
    meas_ex_emb = sum(meas[g] for g in meas if g != "Embedding + PLE")
    out = dict(window="w14 (12-12), 3 x 21K per arm, interleaved", groups=rows, stages=stages, features=feat,
               groups_ex_emb=dict(sim=round(trunk_ex_emb, 1), meas=round(meas_ex_emb, 1),
                                  err_pct=round(100 * (trunk_ex_emb / meas_ex_emb - 1), 2)),
               mape_ex_emb=round(sum(abs(r["err_pct"]) for r in rows if r["group"] != "Embedding + PLE") / (len(rows) - 1), 2),
               emb_page_faults=dict(meas_mean=m1["emb"], meas_range=[109.2, 1679.6], cached_model=EMB_CACHED_MS,
                                    cause="per_layer_token_embd is 10.7 GiB (IQ4_NL, 160M rows); 21K tokens touch "
                                          "~338K rows in ~338K pages; MemAvailable 8.5-10.7 GB during w14, so the "
                                          "rows fall out of the page cache between calls"),
               http_minus_trunk=dict(arm1=round(m1["http"] - m1["total"], 1), mtp=MTP_NPU_MS,
                                     other=round(m1["http"] - m1["total"] - MTP_NPU_MS, 1)))
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"{'group':24s} {'sim':>8s} {'meas':>8s} {'err%':>7s}")
    for r in rows:
        print(f"{r['group']:24s} {r['sim']:8.1f} {r['meas']:8.1f} {r['err_pct']:+7.2f}")
    print("ex-emb total:", out["groups_ex_emb"], "MAPE", out["mape_ex_emb"])
    for r in stages:
        print(f"  {r['stage']:26s} {r['sim']:8.1f} {r['meas']:8.1f} {r['err_pct']:+7.2f}")
    print("fused Q:", feat["fused_q"])
    return out


if __name__ == "__main__":
    main()
