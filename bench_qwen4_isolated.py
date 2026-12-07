"""Measure exact isolated (same-kernel, ZERO PDI reload) vs alternating (WITH PDI reload)
silicon runtimes + live SMU H-clock for all 9 active Qwen4-35B-A3B V4 NPU kernels.
"""
import json
import os
import sys
import time
import numpy as np
import pyxrt

sys.path.insert(0, "/home/chihmin/src/qwen4-npu-prefill")
import repack as R
import moe_w4_design as M4D
import dense_w8_design as D8D
import gdn_wy_design as GDND
import qsa_fa_design as QSAD

ELF_DIR = "/home/chihmin/.cache/qwen4-npu-prefill/qwen4_512_v4_elf"
ELF_PATH = os.path.join(ELF_DIR, "qwen4_512.elf")


def main():
    dev = pyxrt.device(0)
    elf = pyxrt.elf(ELF_PATH)
    ctx = pyxrt.hw_context(dev, elf)

    def d8(NC, NW, KB, CH, YS, SPLIT_K=0):
        A_O, W_O, Y_O = D8D.sizes(KB)
        return (
            8 * 2 * 4 * A_O * (NC if SPLIT_K else 1),
            8 * NC * NW * W_O,
            ((8 // CH) * YS) * NC * 2 * NW * (4 // YS) * Y_O,
        )

    a_g, w_g, y_g = M4D.sizes(32, fuse_swiglu=1, hw_pad_half=1)
    a_d, w_d, y_d = M4D.sizes(16, fuse_swiglu=0, hw_pad_half=1)
    a_g_ddr, a_d_ddr = a_g // 2, a_d // 2
    sizes = dict(
        moe_gu_256=(8 * 256 * 4 * a_g_ddr, 8 * 256 * 32 * w_g, 2 * 256 * 32 * 2 * y_g),
        moe_dn_256=(8 * 256 * 4 * a_d_ddr, 8 * 256 * 32 * w_d, 2 * 256 * 32 * 4 * y_d),
        gdn_qkv=d8(13, 30, 32, 8, 2),
        qsa_qkv=d8(11, 28, 32, 8, 2),
        attn_ssm_out1=d8(4, 32, 32, 8, 2, SPLIT_K=1),
        hc_down=d8(4, 9, 32, 8, 2, SPLIT_K=1),
        hc_up=d8(4, 32, 8, 4, 2),
        gdn_wy=(8 * 2 * 32 * GDND.QK_BYTES, 8 * 2 * 32 * 4 * GDND.VB_BYTES, 8 * 2 * 32 * 4 * GDND.O_BYTES),
        qsa_fa=(2 * 16 * QSAD.KV_TILE_BYTES, 8 * 32 * 4 * QSAD.Q_BLK_BYTES, 8 * 32 * 4 * QSAD.O_BLK_BYTES),
    )

    to_dev = pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE
    kernels = {n: pyxrt.ext.kernel(ctx, f"{n}:sequence") for n in sizes}
    runs = {n: pyxrt.run(kernels[n]) for n in sizes}
    bos = {}
    for n, szs in sizes.items():
        b0 = pyxrt.bo(dev, szs[0], pyxrt.bo.host_only, 0); b0.sync(to_dev)
        b1 = pyxrt.bo(dev, szs[1], pyxrt.bo.host_only, 0); b1.sync(to_dev)
        b2 = pyxrt.bo(dev, szs[2], pyxrt.bo.host_only, 0)
        bos[n] = (b0, b1, b2)

    def exec_k(n):
        r = runs[n]
        for i, b in enumerate(bos[n]):
            r.set_arg(i, b)
        r.start()
        assert r.wait() == pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED

    # Warmup all kernels to boost NPU H-clock into active DPM state (~1.75-1.80 GHz)
    for _ in range(3):
        for n in sizes:
            exec_k(n)

    results = {}
    print(f"{'Kernel':14s} | {'PDI_KB':7s} | {'Same_ms':8s} | {'Alt_ms':8s} | {'PDI_ms':7s} | {'Clk_Same':8s} | {'Clk_Alt':8s}")
    print("-" * 82)
    for n in sizes:
        pdi_kb = os.path.getsize(os.path.join(ELF_DIR, "elf.prj", f"{n}.pdi")) / 1024.0
        # Keep clock warm by priming with moe_gu_256 then warming kernel n
        exec_k("moe_gu_256")
        for _ in range(3):
            exec_k(n)
        mon = R.SmuMonitor()
        ts_same = []
        reps = 10 if "moe" in n else 30
        for _ in range(reps):
            t0 = time.perf_counter()
            exec_k(n)
            ts_same.append((time.perf_counter() - t0) * 1e3)
        smu_same = mon.stop()
        med_same = float(np.median(ts_same))

        # Alternating: buddy -> n (exact 1 PDI switch into n per timed call!)
        buddy = "hc_up" if n == "hc_down" else "hc_down"
        exec_k("moe_gu_256")
        exec_k(buddy)
        exec_k(n)
        mon2 = R.SmuMonitor()
        ts_alt = []
        for _ in range(reps):
            exec_k(buddy)
            t0 = time.perf_counter()
            exec_k(n)
            ts_alt.append((time.perf_counter() - t0) * 1e3)
        smu_alt = mon2.stop()
        med_alt = float(np.median(ts_alt))
        pdi_delta = med_alt - med_same

        results[n] = dict(
            pdi_kb=pdi_kb,
            same_ms=med_same,
            alt_ms=med_alt,
            pdi_delta_ms=pdi_delta,
            smu_same=smu_same,
            smu_alt=smu_alt,
            ddr_in_bytes=sizes[n][0] + sizes[n][1],
            ddr_out_bytes=sizes[n][2],
        )
        print(
            f"{n:14s} | {pdi_kb:7.1f} | {med_same:8.3f} | {med_alt:8.3f} | {pdi_delta:7.3f} "
            f"| {smu_same.get('npuclk_mhz', 0):8.0f} | {smu_alt.get('npuclk_mhz', 0):8.0f}"
        )

    # Fit linear PDI reload law: pdi_us = a + b * pdi_kb
    xs = np.array([results[k]["pdi_kb"] for k in results])
    ys = np.array([results[k]["pdi_delta_ms"] * 1e3 for k in results])
    b_slope, a_int = np.polyfit(xs, ys, 1)
    print(f"\nLinear PDI reload law: t_pdi_us = {a_int:.1f} + {b_slope:.3f} * pdi_kb (R^2={np.corrcoef(xs, ys)[0,1]**2:.3f})")

    out_path = "/home/chihmin/src/xdna2-pipe-sim/results/qwen4_v4_isolated_silicon.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(dict(kernels=results, pdi_fit=dict(base_us=float(a_int), us_per_kb=float(b_slope))), f, indent=2)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
