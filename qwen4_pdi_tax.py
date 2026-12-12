"""
qwen4_pdi_tax.py - the PDI reload cost of every NPU launch in the live 21K prefill, per kernel.

Law (skill hardware-ceilings, R^2 = 0.9998 over merged-ELF kernels): with --expand-load-pdis every launch rewrites its
kernel's whole PDI over the control path:
    t_launch = 85.3 us (XRT) + 107.0 us + 1.680 us x (PDI_KB - DATA_KB) + 1.14 us x DATA_KB
The PDI holds each core's program memory image (.text), the DMA / switch / lock configuration AND the cores'
initialized data (.data, e.g. LUT tables, padded to their alignment). The .data part is written faster (1.14 us/KB,
measured 2026-12-12 on two kernel pairs that differ only in .data: probe_pdi_data.py in qwen4-npu-prefill). Data that
arrives by DMA instead (an ObjectFifo / META stream into an uninitialized buffer) is not part of the PDI.
(Uninitialized .bss does not help: aie-rt XAie_LoadElf writes the zeros into the CDO.)

This script reads the PDI sizes and the per-core .text / .data sizes from a merged ELF build directory, multiplies by
the launches per 21K prefill (the live host's kernel sequence, run_layer_* in xdna-full-prefill-qwen4.cpp), and
prints where the reload time goes and what moving initialized data out of the PDI saves.
"""
from __future__ import annotations

import glob
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "qwen4_pdi_tax_21k.json"
READELF = "/home/chihmin/src/Triton-XDNA/sandbox/lib/python3.13/site-packages/llvm-aie/bin/llvm-readelf"
US_FIXED, US_PER_KB, US_PER_KB_DATA = 107.0, 1.680, 1.14   # config path (the 85.3 us XRT part is launch, not PDI)

# launches per 21K prefill (M = 21158, P = 84) by kernel, live default path (HC mode 3 = 3 chunks of 28 passes)
LAUNCHES_21K = {
    "w8_gdn_qkvz_p84": 30, "gdn_wy_c1344": 30, "gdn_onorm_p84": 30, "w8_out2k_p84": 40,
    "w8_qsa_q_p84": 10, "w8_qsa_kvi_p84": 10, "qsa_fa_h224": 10,
    "w8_hc_down2_p28": 240, "hc_upgm_p28_o0": 80, "hc_upgm_p28_o28": 80, "hc_upgm_p28_o56": 80,
    "w8_shexp_rtr_gu_p84": 40, "w8_shexp_dn_p84": 40,
    "moe_*": 293,                              # GU + DN bucket launches (V17 live plan, 21K WikiText)
}
# V22 default path: the gated norm and the HC post run the streamed-table kernels
SWAP_V22 = {"gdn_onorm_p84": "gdn_onorml_p84", "hc_upgm_p28_o0": "hc_upgml_p28_o0",
            "hc_upgm_p28_o28": "hc_upgml_p28_o28", "hc_upgm_p28_o56": "hc_upgml_p28_o56"}


def pdi_kb(prj: str, name: str) -> float:
    return os.path.getsize(os.path.join(prj, f"{name}.pdi")) / 1024.0


def core_sections(prj: str, name: str) -> dict:
    """Sum of .text and .data bytes over the kernel's core ELFs."""
    tot = dict(text=0, data=0, cores=0)
    for e in glob.glob(os.path.join(prj, f"elfs_{name}_core_*", "*.elf")):
        out = subprocess.run([READELF, "-S", e], capture_output=True, text=True).stdout
        for m in re.finditer(r"\]\s+\.(text|data)\s+PROGBITS\s+\S+\s+\S+\s+(\S+)", out):
            tot[m.group(1)] += int(m.group(2), 16)
        tot["cores"] += 1
    return tot


def tax_ms(kb: float, data_kb: float = 0.0) -> float:
    return (US_FIXED + US_PER_KB * (kb - data_kb) + US_PER_KB_DATA * data_kb) / 1e3


def main(prj: str, v22: bool = False) -> dict:
    rows = []
    moe = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(prj, "moe_*.pdi")))
    for k0, n in LAUNCHES_21K.items():
        k = SWAP_V22.get(k0, k0) if v22 else k0
        names = moe if k == "moe_*" else [k]
        names = [x for x in names if os.path.exists(os.path.join(prj, f"{x}.pdi"))]
        if not names:
            continue
        kb = sum(pdi_kb(prj, x) for x in names) / len(names)
        sec = core_sections(prj, names[0])
        dkb = sec["data"] / 1024
        rows.append(dict(kernel=k, launches=n, pdi_kb=round(kb, 1), text_kb=round(sec["text"] / 1024, 1),
                         data_kb=round(dkb, 1), cores=sec["cores"],
                         tax_ms_each=round(tax_ms(kb, dkb), 3), tax_ms_21k=round(n * tax_ms(kb, dkb), 1),
                         data_tax_ms_21k=round(n * US_PER_KB_DATA * dkb / 1e3, 1)))
    tot = sum(r["tax_ms_21k"] for r in rows)
    dat = sum(r["data_tax_ms_21k"] for r in rows)
    out = dict(law=f"t = 85.3 us + {US_FIXED} us + {US_PER_KB} us/KB x (PDI_KB - DATA_KB) + {US_PER_KB_DATA} us/KB x "
                   f"DATA_KB per launch", prj=prj, path="V22 default" if v22 else "V20 default", rows=rows,
               total_tax_ms_21k=round(tot, 1), data_part_ms_21k=round(dat, 1))
    OUT.parent.mkdir(exist_ok=True)
    OUT.with_name(OUT.stem + ("_v22" if v22 else "") + ".json").write_text(json.dumps(out, indent=1))
    print(f"{'kernel':22s} {'n':>4s} {'PDI KB':>7s} {'text':>6s} {'data':>6s} {'ms/launch':>9s} {'ms/21K':>7s} {'data ms':>7s}")
    for r in sorted(rows, key=lambda r: -r["tax_ms_21k"]):
        print(f"{r['kernel']:22s} {r['launches']:4d} {r['pdi_kb']:7.1f} {r['text_kb']:6.1f} {r['data_kb']:6.1f} "
              f"{r['tax_ms_each']:9.3f} {r['tax_ms_21k']:7.1f} {r['data_tax_ms_21k']:7.1f}")
    print(f"PDI reload per 21K prefill: {tot:.0f} ms, of which initialized data {dat:.0f} ms")
    return out


if __name__ == "__main__":
    # args: [elf.prj dir] [v22]  (v22 = the default path with the streamed-table kernels)
    args = [a for a in sys.argv[1:] if a != "v22"]
    main(args[0] if args else os.path.expanduser("~/.cache/qwen4-npu-prefill/qwen4_llama_v22_elf/elf.prj"),
         v22="v22" in sys.argv[1:])
