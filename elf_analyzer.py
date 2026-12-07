"""
elf_analyzer.py — Real AIE2P (XDNA2) ELF Disassembler, VLIW 7-Slot Decoder,
ZLOOP / CFG Cycle Estimator, and Per-PC Instruction Bottleneck Locator.

Uses Peano's `llvm-objdump -d -z` (with `-z` so zero/nop bundles are NEVER elided!)
to decode every VLIW bundle at every PC, classify all 7 AIE2P VLIW slots
(LDA, LDB, ST, ALU, MV, VEC, LNG), detect ZLOOP hardware loops & software backedges,
attribute exposed-pipeline NOP bubbles back to the exact producer PC (using AIE2P
TableGen latencies from spec_db.py), and compute exact per-call active cycle counts
and per-PC bottleneck rankings.
"""

from __future__ import annotations

import dataclasses
import re
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from spec_db import XDNA2ArchSpec

DEFAULT_PEANO = Path(
    "/home/chihmin/src/Triton-XDNA/sandbox/lib/python3.13/site-packages/llvm-aie"
)

# Mnemonic -> AIE2P VLIW slot classification (grounded in AIE2PSlots.td / AIE2PInstrInfo.td)
_LDA_PFX = ("vlda", "lda", "padda", "mova")
_LDB_PFX = ("vldb", "ldb", "paddb")
_ST_PFX = ("vst", "st", "padds", "vpush")
_VEC_MAC_PFX = ("vmac", "vmul", "vmsc", "vnegmul")
_VEC_OTHER_PFX = (
    "vadd", "vsub", "vmin", "vmax", "vabs", "vlt", "vge", "veqz", "vneqz",
    "vexp2", "vinv", "vband", "vbor", "vbxor", "vbcst", "vshuffle", "vshift",
    "vunpack", "vpack", "vextract", "vinsert", "vmov", "vsrs", "vups",
    "vconv", "vfloor", "vneg", "vsel", "vclr", "vpop", "vldb.unpack",
    "vlda.unpack", "vldb.pop", "vlda.pop", "vlda.fill", "vldb.fill",
)
_MV_PFX = (
    "mov", "movx", "movs", "vshuffle", "vshift", "vsrs", "vconv", "vmov",
    "vextract", "vbcst", "vadd", "vsub", "vmin", "vmax", "vband", "vbor",
    "vbxor", "vsel", "vlt", "vge", "vabs", "vpack", "vunpack", "vups",
)
_LNG_PFX = ("movxm", "paddxm")
_NOP_OPS = {"nop", "nopa", "nopb", "nops", "nopm", "nopx", "nopxm", "nopv"}
_BRANCH_OPS = {"j", "jl", "jz", "jnz", "ret", "jr", "jlr"}


@dataclasses.dataclass
class VliwBundle:
    pc: int
    size: int
    func: str
    raw_text: str
    ops: List[str]
    slots: Dict[str, List[str]]
    is_pure_nop: bool = False
    is_vmac: bool = False
    is_vec_any: bool = False
    is_vload: bool = False
    is_vstore: bool = False
    is_unpack: bool = False
    is_acq: bool = False
    is_rel: bool = False
    lock_id: Optional[int] = None
    is_cascade_get: bool = False
    is_cascade_put: bool = False
    is_stream_get: bool = False
    is_stream_put: bool = False
    is_branch: bool = False
    is_call: bool = False
    is_ret: bool = False
    branch_target: Optional[int] = None
    category: str = "SCALAR_CTRL"
    nop_cause: Optional[str] = None


@dataclasses.dataclass
class ZLoopRegion:
    func: str
    setup_pc: int
    start_pc: int
    end_pc: int
    trip_count: Optional[int]      # Total iterations if statically known
    body_bundles: int              # Active cycles per iteration (II)
    vmac_per_iter: int
    vload_per_iter: int
    vstore_per_iter: int
    unpack_per_iter: int
    nop_per_iter: int
    slot_counts: Dict[str, int]


@dataclasses.dataclass
class FunctionProfile:
    name: str
    start_pc: int
    end_pc: int
    num_bundles: int
    zloops: List[ZLoopRegion]
    est_active_cycles: int         # Estimated dynamic active cycles per single call
    est_vmac_cycles: int
    est_vec_cycles: int            # Corresponds to HW CoreEventAIE2P.INSTR_VECTOR
    est_load_cycles: int           # Corresponds to HW CoreEventAIE2P.INSTR_LOAD
    est_store_cycles: int          # Corresponds to HW CoreEventAIE2P.INSTR_STORE
    est_unpack_cycles: int
    est_nop_cycles: int
    est_cascade_cycles: int
    est_dual_load_cycles: int      # Bundles issuing BOTH vlda and vldb simultaneously (bank-conflict candidates!)
    est_ld_st_same_cycles: int     # Bundles issuing vlda/vldb + vst simultaneously (C read+write conflict!)
    dual_load_pcs: List[Tuple[int, int, str]]  # [(pc, dynamic_count, asm)]
    est_lock_ops: List[Tuple[int, str, int]]  # (pc, "acq"|"rel", lock_id)
    category_cycles: Dict[str, int]
    slot_utilization: Dict[str, float]
    pc_hotspots: List[dict]


def _classify_op(op_str: str) -> Tuple[str, str]:
    """Return (slot_name, mnemonic) for a single sub-instruction inside a VLIW bundle."""
    s = op_str.strip()
    if not s:
        return "NOP", "nop"
    tok = s.split()[0].lower()
    if tok in _NOP_OPS:
        return "NOP", tok
    if tok.startswith(_LNG_PFX):
        return "LNG", tok
    if tok.startswith(_VEC_MAC_PFX):
        return "VEC", tok
    if tok.startswith(_LDA_PFX):
        return "LDA", tok
    if tok.startswith(_LDB_PFX):
        return "LDB", tok
    if tok.startswith(_ST_PFX):
        return "ST", tok
    if tok.startswith(("vshuffle", "vshift", "vsrs", "vconv", "vmov", "vextract", "vinsert", "vbcst", "vpack", "vunpack", "vups")):
        return "MV", tok
    if tok.startswith(("vadd", "vsub", "vmin", "vmax", "vabs", "vlt", "vge", "veqz", "vexp2", "vinv", "vband", "vbor", "vbxor", "vsel", "vclr", "vfloor", "vneg", "vpop")):
        return "VEC", tok
    if tok in ("mov", "movx", "movs") or tok.startswith(("mov.", "movx.")):
        return "MV", tok
    return "ALU", tok


def _parse_hex_imm(op_str: str) -> Optional[int]:
    m = re.search(r"#(-?0x[0-9a-fA-F]+|-?\d+)", op_str)
    if not m:
        return None
    try:
        return int(m.group(1), 0)
    except ValueError:
        return None


def disassemble_elf(elf_path: Path, peano_dir: Path = DEFAULT_PEANO) -> str:
    objdump = peano_dir / "bin" / "llvm-objdump"
    res = subprocess.run(
        [str(objdump), "-d", "-z", str(elf_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout


def parse_disassembly(disasm: str, spec: Optional[XDNA2ArchSpec] = None) -> Dict[str, List[VliwBundle]]:
    """Parse llvm-objdump -d -z output into per-function lists of VliwBundle objects."""
    if spec is None:
        spec = XDNA2ArchSpec()

    funcs: Dict[str, List[VliwBundle]] = {}
    cur_func: Optional[str] = None
    fn_re = re.compile(r"^([0-9a-fA-F]+)\s+<([^>]+)>:\s*$")
    inst_re = re.compile(r"^\s*([0-9a-fA-F]+):\s+((?:[0-9a-fA-F]{2}\s+)+)\s*(.*)$")

    for line in disasm.splitlines():
        m_fn = fn_re.match(line)
        if m_fn:
            name = m_fn.group(2)
            # Keep basic-block labels (.LBB...) grouped inside the enclosing function
            if not name.startswith("."):
                cur_func = name
                funcs.setdefault(cur_func, [])
            continue
        if cur_func is None:
            continue
        m_in = inst_re.match(line)
        if not m_in:
            continue
        pc = int(m_in.group(1), 16)
        hex_bytes = m_in.group(2).strip().split()
        raw_text = m_in.group(3).strip()
        if not raw_text:
            continue

        raw_ops = [p.strip() for p in raw_text.split(";") if p.strip()]
        slots: Dict[str, List[str]] = {s: [] for s in spec.vliw_slots}
        b = VliwBundle(pc=pc, size=len(hex_bytes), func=cur_func, raw_text=raw_text, ops=raw_ops, slots=slots)

        non_nop = 0
        for op in raw_ops:
            slot, mn = _classify_op(op)
            if slot != "NOP":
                non_nop += 1
                slots[slot].append(op)
            low = op.lower()
            if mn.startswith(_VEC_MAC_PFX):
                b.is_vmac = True
                b.is_vec_any = True
            elif mn.startswith("v") and mn not in _NOP_OPS:
                if mn.startswith(("vlda", "vldb")):
                    b.is_vload = True
                    if "unpack" in mn:
                        b.is_unpack = True
                        b.is_vec_any = True
                elif mn.startswith("vst") or mn.startswith("vpush"):
                    b.is_vstore = True
                else:
                    b.is_vec_any = True
                    if "unpack" in mn or "shuffle" in mn:
                        b.is_unpack = True
            if mn.startswith("lda"):
                b.is_vload = True
            if mn == "st" or mn.startswith("st."):
                b.is_vstore = True
            if mn == "acq" or mn.startswith("acq."):
                b.is_acq = True
                lid = _parse_hex_imm(op)
                if lid is not None:
                    b.lock_id = lid - 0x30 if lid >= 0x30 else lid
            if mn == "rel" or mn.startswith("rel."):
                b.is_rel = True
                lid = _parse_hex_imm(op)
                if lid is not None:
                    b.lock_id = lid - 0x30 if lid >= 0x30 else lid
            if "scd" in low or "get_scd" in low or "vlda.pop" in low:
                if "scd" in low:
                    b.is_cascade_get = True
            if "mcd" in low or "put_mcd" in low:
                b.is_cascade_put = True
            if "get_ss" in low or "mov.s" in low:
                b.is_stream_get = True
            if "put_ms" in low:
                b.is_stream_put = True
            if mn in _BRANCH_OPS or mn.startswith(("j.", "jl.", "jz.", "jnz.", "ret")):
                b.is_branch = True
                if mn.startswith("jl"):
                    b.is_call = True
                if mn.startswith("ret"):
                    b.is_ret = True
                b.branch_target = _parse_hex_imm(op)

        b.is_pure_nop = (non_nop == 0)
        if b.is_pure_nop:
            b.category = "EXPOSED_NOP"
        elif b.is_vmac:
            b.category = "VMAC_BUSY"
        elif b.is_vec_any:
            b.category = "VOTHER_BUSY"
        elif b.is_acq or b.is_rel or b.is_cascade_get or b.is_cascade_put:
            b.category = "SYNC_CASCADE"
        elif b.is_vload or b.is_vstore:
            b.category = "MEM_ONLY"
        else:
            b.category = "SCALAR_CTRL"

        funcs[cur_func].append(b)

    # Attribute exposed-pipeline NOP bubbles back to exact producer PCs!
    for fname, bundles in funcs.items():
        for i, b in enumerate(bundles):
            if not b.is_pure_nop:
                continue
            cause = "ALIGN_OR_PAD_NOP"
            # Check branch delay slots first (5 cycles after branch on AIE2P!)
            for d in range(1, min(spec.branch_delay_slots + 1, i + 1)):
                prev = bundles[i - d]
                if prev.is_branch:
                    kind = "CALL" if prev.is_call else ("RET" if prev.is_ret else "BRANCH")
                    cause = f"{kind}_DELAY_SLOT (PC 0x{prev.pc:x}, +{d}/{spec.branch_delay_slots})"
                    break
            if cause == "ALIGN_OR_PAD_NOP":
                # Check exposed RAW latencies (vlda/vldb 7c, vmac 6c, vsrs 4c, vadd/vshuffle 2c)
                for d in range(1, min(spec.lat_vlda + 1, i + 1)):
                    prev = bundles[i - d]
                    if prev.is_vload and d < spec.lat_vlda:
                        cause = f"LOAD_RAW_NOP (vlda/vldb @ 0x{prev.pc:x}, lat={spec.lat_vlda}c)"
                        break
                    if prev.is_vmac and d < spec.lat_vmac:
                        cause = f"VMAC_RAW_NOP (vmac @ 0x{prev.pc:x}, lat={spec.lat_vmac}c)"
                        break
                    if prev.is_vec_any and d < spec.lat_vsrs:
                        cause = f"VEC_RAW_NOP (vec/mv @ 0x{prev.pc:x}, lat={spec.lat_vsrs}c)"
                        break
            b.nop_cause = cause

    return funcs


def _detect_zloops(bundles: List[VliwBundle], spec: XDNA2ArchSpec) -> List[ZLoopRegion]:
    """Detect AIE2P Zero-Overhead Hardware Loops (`ls`, `le`, `lc`) inside a function."""
    pc_to_idx = {b.pc: i for i, b in enumerate(bundles)}
    zloops: List[ZLoopRegion] = []
    reg_const: Dict[str, int] = {}
    cur_ls: Optional[int] = None
    cur_le: Optional[int] = None
    cur_lc: Optional[int] = None

    for i, b in enumerate(bundles):
        # Snapshot scalar constants BEFORE executing parallel ops in this VLIW bundle!
        old_consts = dict(reg_const)
        for op in b.ops:
            low = op.lower().strip()
            # Track simple constant loads into scalar regs: `mova r2, #0x20` or `movx r2, #0x10`
            m_mc = re.match(r"mov(?:a|x|xm)?\s+(r\d+|lc|ls|le)\s*,\s*#(-?0x[0-9a-fA-F]+|-?\d+)", low)
            if m_mc:
                dst, val = m_mc.group(1), int(m_mc.group(2), 0)
                if dst == "ls":
                    cur_ls = val
                elif dst == "le":
                    cur_le = val
                elif dst == "lc":
                    cur_lc = val
                else:
                    reg_const[dst] = val
                continue
            # Track `add.nc lc, r2, #-0x1` (reads OLD value of r2 in parallel VLIW!)
            # On AIE2P hardware, `lc` is the exact number of ZLOOP executions (peeled tail runs after `le`).
            m_lc = re.match(r"add(?:\.nc)?\s+lc\s*,\s*(r\d+)\s*,\s*#(-?0x[0-9a-fA-F]+|-?\d+)", low)
            if m_lc:
                src, delta = m_lc.group(1), int(m_lc.group(2), 0)
                if src in old_consts:
                    cur_lc = old_consts[src] + delta
                else:
                    cur_lc = None
                continue
            m_mlc = re.match(r"mov\s+lc\s*,\s*(r\d+)", low)
            if m_mlc:
                cur_lc = old_consts.get(m_mlc.group(1))
                continue
            # Invalidate reg_const[dst] when any non-constant op writes to rN
            m_wr = re.match(r"[a-z][a-z0-9_.]*\s+(r\d+)\s*,", low)
            if m_wr and not low.startswith(("st", "vst", "jz", "jnz")):
                reg_const.pop(m_wr.group(1), None)

        # Check AFTER all parallel ops in bundle `b` have updated cur_ls / cur_le / cur_lc
        if cur_ls is not None and cur_le is not None and cur_ls in pc_to_idx:
            if b.pc <= cur_ls and (cur_lc is not None or (i + 1 < len(bundles) and bundles[i + 1].pc == cur_ls)):
                idx_s = pc_to_idx[cur_ls]
                # `le` is the start address of the LAST bundle in the loop body (inclusive)
                idx_e = pc_to_idx.get(cur_le)
                if idx_e is None:
                    idx_e = max((j for j, x in enumerate(bundles) if x.pc < cur_le), default=idx_s)
                if idx_e >= idx_s:
                    body = bundles[idx_s : idx_e + 1]
                    sc = {s: sum(1 for x in body if x.slots[s]) for s in spec.vliw_slots}
                    if not any(z.start_pc == cur_ls and z.end_pc == bundles[idx_e].pc for z in zloops):
                        zloops.append(ZLoopRegion(
                            func=b.func,
                            setup_pc=b.pc,
                            start_pc=cur_ls,
                            end_pc=bundles[idx_e].pc,
                            trip_count=cur_lc if (cur_lc is not None and cur_lc > 0) else None,
                            body_bundles=len(body),
                            vmac_per_iter=sum(1 for x in body if x.is_vmac),
                            vload_per_iter=sum(1 for x in body if x.is_vload),
                            vstore_per_iter=sum(1 for x in body if x.is_vstore),
                            unpack_per_iter=sum(1 for x in body if x.is_unpack),
                            nop_per_iter=sum(1 for x in body if x.is_pure_nop),
                            slot_counts=sc,
                        ))
                cur_ls, cur_le, cur_lc = None, None, None
    return zloops


def _detect_sw_backedges(bundles: List[VliwBundle], zloops: List[ZLoopRegion]) -> List[Tuple[int, int, Optional[int]]]:
    """Detect software loop backedges (`jz`/`jnz rX, #target` with target < pc) outside ZLOOPs.
    Resolves exact trip counts for Peano's up-counting/down-counting induction loops:
      init:  mova/movx/movxm iv, #init;  mova/movx/movxm step, #S;  mova/movx/movxm lim, #L
      step:  add iv, iv, step  (or add iv, iv, #S)
      test:  eq/ne cond, iv, lim ; jz/jnz cond, #header
    """
    pc_to_idx = {b.pc: i for i, b in enumerate(bundles)}
    z_ranges = [(z.start_pc, z.end_pc) for z in zloops]
    reg_const: Dict[str, int] = {}
    # Track recent comparisons: cond_reg -> (op, lhs_reg, rhs_reg)
    last_cmp: Dict[str, Tuple[str, str, str]] = {}
    sw_loops = []
    for i, b in enumerate(bundles):
        old_consts = dict(reg_const)
        for op in b.ops:
            low = op.lower().strip()
            m_mc = re.match(r"mov(?:a|x|xm)?\s+(r\d+)\s*,\s*#(-?0x[0-9a-fA-F]+|-?\d+)", low)
            if m_mc:
                reg_const[m_mc.group(1)] = int(m_mc.group(2), 0)
                continue
            m_cmp = re.match(r"(eq|ne|lt|le|gt|ge)\s+(r\d+)\s*,\s*(r\d+)\s*,\s*(r\d+)", low)
            if m_cmp:
                last_cmp[m_cmp.group(2)] = (m_cmp.group(1), m_cmp.group(3), m_cmp.group(4))
                reg_const.pop(m_cmp.group(2), None)
                continue
            m_br = re.match(r"j(nz|z)\s+(r\d+)\s*,\s*#(0x[0-9a-fA-F]+|\d+)", low)
            if m_br:
                bkind, cond_reg, tgt = m_br.group(1), m_br.group(2), int(m_br.group(3), 0)
                if tgt < b.pc and tgt in pc_to_idx:
                    if not any(s <= b.pc <= e for s, e in z_ranges):
                        idx_s = pc_to_idx[tgt]
                        end_idx = min(len(bundles) - 1, i + 5)
                        trip: Optional[int] = None
                        body_ops = [o.lower().strip() for x in bundles[idx_s : end_idx + 1] for o in x.ops]
                        # Case 1: comparison against limit register (`eq cond, iv, lim; jz cond, #tgt`)
                        if cond_reg in last_cmp:
                            cop, r_lhs, r_rhs = last_cmp[cond_reg]
                            # Find which of (r_lhs, r_rhs) is incremented inside [idx_s..end_idx]
                            for iv, lim in ((r_lhs, r_rhs), (r_rhs, r_lhs)):
                                step_val = None
                                for bo in body_ops:
                                    m_ai = re.match(rf"add(?:\.nc)?\s+{iv}\s*,\s*{iv}\s*,\s*#(-?0x[0-9a-fA-F]+|-?\d+)", bo)
                                    if m_ai:
                                        step_val = int(m_ai.group(1), 0)
                                        break
                                    m_ar = re.match(rf"add(?:\.nc)?\s+{iv}\s*,\s*{iv}\s*,\s*(r\d+)", bo)
                                    if m_ar and m_ar.group(1) in old_consts:
                                        step_val = old_consts[m_ar.group(1)]
                                        break
                                if step_val and step_val != 0 and lim in old_consts:
                                    # Find initial value of `iv` set BEFORE loop header idx_s (or inside outer loop)
                                    init_val = old_consts.get(iv, 0)
                                    for pre in reversed(bundles[:idx_s]):
                                        found_init = False
                                        for po in pre.ops:
                                            m_pi = re.match(rf"mov(?:a|x|xm)?\s+{iv}\s*,\s*#(-?0x[0-9a-fA-F]+|-?\d+)", po.lower().strip())
                                            if m_pi:
                                                init_val = int(m_pi.group(1), 0)
                                                found_init = True
                                                break
                                        if found_init:
                                            break
                                    lim_val = old_consts[lim]
                                    diff = lim_val - init_val
                                    if diff != 0 and (diff * step_val) > 0 and diff % step_val == 0 and (diff // step_val) <= 4096:
                                        trip = diff // step_val
                                        break
                        # Case 2: direct countdown register (`add r, r, #-1; jnz r, #tgt`)
                        # MUST verify cond_reg is actually decremented inside loop body (not a boolean flag!)
                        if trip is None and cond_reg in old_consts and 1 < old_consts[cond_reg] <= 4096:
                            if any(re.match(rf"add(?:\.nc)?\s+{cond_reg}\s*,\s*{cond_reg}\s*,\s*#-0x1\b|add(?:\.nc)?\s+{cond_reg}\s*,\s*{cond_reg}\s*,\s*#-1\b", bo) for bo in body_ops):
                                trip = old_consts[cond_reg]
                        sw_loops.append((idx_s, end_idx, trip if (trip and trip > 1) else None))
                continue
            # Invalidate reg_const[dst] when any non-constant instruction writes to rN
            m_wr = re.match(r"[a-z][a-z0-9_.]*\s+(r\d+)\s*,", low)
            if m_wr and not low.startswith(("st", "vst")):
                reg_const.pop(m_wr.group(1), None)
    return sw_loops


def analyze_function(
    name: str,
    bundles: List[VliwBundle],
    spec: Optional[XDNA2ArchSpec] = None,
    trip_overrides: Optional[Dict[int, int]] = None,
    default_outer_trips: int = 1,
) -> FunctionProfile:
    """Estimate exact dynamic active cycles, slot utilization, and per-PC hotspots for a function."""
    if spec is None:
        spec = XDNA2ArchSpec()
    if not bundles:
        return FunctionProfile(name, 0, 0, 0, [], 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, [], [], {}, {}, [])

    zloops = _detect_zloops(bundles, spec)
    sw_loops = _detect_sw_backedges(bundles, zloops)
    pc_to_idx = {b.pc: i for i, b in enumerate(bundles)}

    # Compute per-bundle dynamic execution multiplier!
    mult = [1] * len(bundles)
    # Apply ZLOOP multipliers
    for z in zloops:
        tc = z.trip_count
        if trip_overrides and z.start_pc in trip_overrides:
            tc = trip_overrides[z.start_pc]
        if tc is None:
            tc = default_outer_trips
        z.trip_count = tc
        idx_s = pc_to_idx[z.start_pc]
        idx_e = pc_to_idx[z.end_pc]
        for j in range(idx_s, idx_e + 1):
            mult[j] *= tc

    # Apply enclosing software loop multipliers (outer loops wrapping inner ZLOOPs!)
    for idx_s, idx_e, tc in sw_loops:
        t_eff = tc
        if trip_overrides and bundles[idx_s].pc in trip_overrides:
            t_eff = trip_overrides[bundles[idx_s].pc]
        if t_eff is None:
            t_eff = default_outer_trips
        for j in range(idx_s, idx_e + 1):
            mult[j] *= t_eff

    cat_cyc: Dict[str, int] = defaultdict(int)
    slot_cyc: Dict[str, int] = {s: 0 for s in spec.vliw_slots}
    tot_cyc = vmac_cyc = vec_cyc = load_cyc = store_cyc = unpack_cyc = nop_cyc = cas_cyc = dual_ld_cyc = ld_st_cyc = 0
    dual_load_pcs: List[Tuple[int, int, str]] = []
    lock_ops: List[Tuple[int, str, int]] = []
    hotspots: List[dict] = []

    for b, m in zip(bundles, mult):
        tot_cyc += m
        cat_cyc[b.category] += m
        if b.is_vmac:
            vmac_cyc += m
        if b.is_vec_any:
            vec_cyc += m
        if b.is_vload:
            load_cyc += m
        # Detect simultaneous LDA + LDB vector loads AND simultaneous vlda.ups + vst.srs in the SAME bundle!
        has_vlda = any(o.lower().startswith("vlda") for o in b.slots["LDA"])
        has_vldb = any(o.lower().startswith("vldb") for o in b.slots["LDB"])
        has_vst = any(o.lower().startswith("vst") for o in b.slots["ST"])
        if has_vlda and has_vldb:
            dual_ld_cyc += m
            dual_load_pcs.append((b.pc, m, b.raw_text))
        if has_vlda and has_vst and any("ups" in o.lower() for o in b.slots["LDA"]):
            ld_st_cyc += m
        if b.is_vstore:
            store_cyc += m
        if b.is_unpack:
            unpack_cyc += m
        if b.is_pure_nop:
            nop_cyc += m
        if b.is_cascade_get or b.is_cascade_put:
            cas_cyc += m
        if b.is_acq and b.lock_id is not None:
            lock_ops.append((b.pc, "acq", b.lock_id))
        if b.is_rel and b.lock_id is not None:
            lock_ops.append((b.pc, "rel", b.lock_id))
        for s in spec.vliw_slots:
            if b.slots[s]:
                slot_cyc[s] += m

        if not b.is_vmac and m >= 2:
            reason = b.nop_cause if b.is_pure_nop else b.category
            if b.is_unpack and not b.is_vmac:
                reason = "UNPACK_WITHOUT_VMAC (MV/LDB contention)"
            hotspots.append({
                "pc": f"0x{b.pc:x}",
                "pc_int": b.pc,
                "cycles": m,
                "pct_of_func": 0.0,
                "category": b.category,
                "reason": reason,
                "asm": b.raw_text,
            })

    for h in hotspots:
        h["pct_of_func"] = 100.0 * h["cycles"] / max(1, tot_cyc)
    hotspots.sort(key=lambda x: -x["cycles"])

    slot_util = {s: 100.0 * slot_cyc[s] / max(1, tot_cyc) for s in spec.vliw_slots}
    return FunctionProfile(
        name=name,
        start_pc=bundles[0].pc,
        end_pc=bundles[-1].pc,
        num_bundles=len(bundles),
        zloops=zloops,
        est_active_cycles=tot_cyc,
        est_vmac_cycles=vmac_cyc,
        est_vec_cycles=vec_cyc,
        est_load_cycles=load_cyc,
        est_store_cycles=store_cyc,
        est_unpack_cycles=unpack_cyc,
        est_nop_cycles=nop_cyc,
        est_cascade_cycles=cas_cyc,
        est_dual_load_cycles=dual_ld_cyc,
        est_ld_st_same_cycles=ld_st_cyc,
        dual_load_pcs=dual_load_pcs,
        est_lock_ops=lock_ops,
        category_cycles=dict(cat_cyc),
        slot_utilization=slot_util,
        pc_hotspots=hotspots[:15],
    )


def analyze_elf(
    elf_path: Path,
    spec: Optional[XDNA2ArchSpec] = None,
    peano_dir: Path = DEFAULT_PEANO,
    trip_overrides: Optional[Dict[int, int]] = None,
) -> Dict[str, FunctionProfile]:
    """Full ELF analysis returning FunctionProfile per function + global PC map."""
    disasm = disassemble_elf(elf_path, peano_dir)
    funcs = parse_disassembly(disasm, spec)
    return {
        fn: analyze_function(fn, bnds, spec, trip_overrides=trip_overrides)
        for fn, bnds in funcs.items()
    }


def build_pc_map(elf_path: Path, peano_dir: Path = DEFAULT_PEANO) -> Dict[int, VliwBundle]:
    """Return dict mapping exact PC -> VliwBundle for HW EventPC trace correlation!"""
    disasm = disassemble_elf(elf_path, peano_dir)
    funcs = parse_disassembly(disasm)
    pc_map: Dict[int, VliwBundle] = {}
    for bnds in funcs.values():
        for b in bnds:
            pc_map[b.pc] = b
    return pc_map


if __name__ == "__main__":
    import sys
    elf = Path(sys.argv[1]) if len(sys.argv) > 1 else next(
        Path("/home/chihmin/.cache/xdna_lfm3").rglob("*core*.elf")
    )
    profs = analyze_elf(elf)
    print(f"Analyzed ELF: {elf} ({len(profs)} functions)")
    for fn, p in sorted(profs.items(), key=lambda x: -x[1].est_active_cycles)[:8]:
        print(
            f"  {fn:30s} | bundles={p.num_bundles:4d} | est_cyc={p.est_active_cycles:6d} "
            f"| vmac={p.est_vmac_cycles:5d} ({100*p.est_vmac_cycles/max(1,p.est_active_cycles):4.1f}%) "
            f"| vec={p.est_vec_cycles:5d} | nop={p.est_nop_cycles:4d} | zloops={len(p.zloops)}"
        )
        for z in p.zloops[:3]:
            print(
                f"      ZLOOP [0x{z.start_pc:x}..0x{z.end_pc:x}] trips={z.trip_count} II={z.body_bundles} "
                f"vmac/it={z.vmac_per_iter} vload/it={z.vload_per_iter} nop/it={z.nop_per_iter}"
            )
