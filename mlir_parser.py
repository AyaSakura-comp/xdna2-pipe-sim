"""
mlir_parser.py — Automatic MLIR-AIE (`input_with_addresses.mlir`) Dataflow,
Buffer/Bank, Lock, DMA BD, and Shim Transfer Extractor for XDNA2 (AIE2P).
"""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclasses.dataclass
class BufferInfo:
    sym_name: str
    tile: Tuple[int, int]          # (col, row)
    address: int
    mem_bank: int
    size_bytes: int
    dtype: str


@dataclasses.dataclass
class LockInfo:
    sym_name: str
    tile: Tuple[int, int]
    lock_id: int
    init: int


@dataclasses.dataclass
class DmaChannelInfo:
    tile: Tuple[int, int]
    direction: str                 # "S2MM" or "MM2S"
    channel: int
    bds: List[dict]                # [{buf, bytes, acq_lock, rel_lock, pad_bytes}]
    fifo_depth: int


@dataclasses.dataclass
class ShimTransferInfo:
    col: int
    direction: str                 # "MM2S" (fill) or "S2MM" (drain)
    metadata: str
    total_bytes: int
    sizes: List[int]
    strides: List[int]
    bd_id: Optional[int] = None


@dataclasses.dataclass
class PacketRuleInfo:
    tile: Tuple[int, int]
    slave_port: str
    is_ctrl_pkt_overlay: bool
    rules: List[dict]              # [{mask, pkt_id, amsel}]
    amsels: List[dict]             # [{var, arbiter, msel}]
    mastersets: List[dict]         # [{port, amsel, keep_hdr}]


@dataclasses.dataclass
class RoutingTopology:
    n_switchboxes: int = 0
    n_circuit_edges_sb: int = 0
    n_circuit_edges_shim_mux: int = 0
    n_multicast_forks: int = 0
    multicast_forks: List[dict] = dataclasses.field(default_factory=list)
    n_cross_col_hops: int = 0
    cross_col_hops: List[dict] = dataclasses.field(default_factory=list)
    packet_rules: List[PacketRuleInfo] = dataclasses.field(default_factory=list)
    n_data_plane_packet_rules: int = 0
    n_ctrl_overlay_packet_rules: int = 0
    hw_pad_bds: int = 0
    has_load_pdi: bool = False

    @property
    def n_circuit_edges_total(self) -> int:
        return self.n_circuit_edges_sb + self.n_circuit_edges_shim_mux


@dataclasses.dataclass
class MlirDataflowGraph:
    tiles: List[Tuple[int, int]]
    shim_tiles: List[Tuple[int, int]]
    mem_tiles: List[Tuple[int, int]]
    core_tiles: List[Tuple[int, int]]
    buffers: Dict[str, BufferInfo]
    locks: Dict[str, LockInfo]
    dma_channels: List[DmaChannelInfo]
    flows: List[Tuple[Tuple[int, int], str, int, Tuple[int, int], str, int]]
    shim_transfers: List[ShimTransferInfo]
    routing: RoutingTopology = dataclasses.field(default_factory=RoutingTopology)

    def tile_buffers(self, tile: Tuple[int, int]) -> List[BufferInfo]:
        return [b for b in self.buffers.values() if b.tile == tile]

    def tile_locks(self, tile: Tuple[int, int]) -> List[LockInfo]:
        return sorted([l for l in self.locks.values() if l.tile == tile], key=lambda x: x.lock_id)


def _dtype_bytes(dt: str) -> int:
    dt = dt.strip().lower()
    if dt in ("i8", "ui8", "si8"):
        return 1
    if dt in ("bf16", "f16", "i16", "ui16", "si16"):
        return 2
    if dt in ("f32", "i32", "ui32", "si32"):
        return 4
    if dt in ("f64", "i64", "ui64"):
        return 8
    m = re.match(r"[ius]?i(\d+)", dt)
    if m:
        return max(1, int(m.group(1)) // 8)
    return 1


def _memref_bytes(memref_str: str) -> Tuple[int, str]:
    # e.g. memref<131072xui8> or memref<64x64xi8> or memref<2048xbf16>
    m = re.search(r"memref<([^>]+)>", memref_str)
    if not m:
        return 0, "unknown"
    parts = [p.strip() for p in m.group(1).split("x")]
    dtype = parts[-1]
    elems = 1
    for p in parts[:-1]:
        if p.isdigit():
            elems *= int(p)
    return elems * _dtype_bytes(dtype), dtype


def parse_mlir_dataflow(mlir_path: Path) -> MlirDataflowGraph:
    text = mlir_path.read_text(errors="replace")
    tile_var_to_coord: Dict[str, Tuple[int, int]] = {}
    tiles: List[Tuple[int, int]] = []

    for m in re.finditer(r"(%[\w\.]+)\s*=\s*aie\.tile\((\d+),\s*(\d+)\)", text):
        var, col, row = m.group(1), int(m.group(2)), int(m.group(3))
        tile_var_to_coord[var] = (col, row)
        if (col, row) not in tiles:
            tiles.append((col, row))

    buffers: Dict[str, BufferInfo] = {}
    for m in re.finditer(
        r"(%[\w\.]+)\s*=\s*aie\.buffer\((%[\w\.]+)\)\s*\{([^}]+)\}\s*:\s*(memref<[^>]+>)",
        text,
    ):
        var, tvar, attrs, mref = m.group(1), m.group(2), m.group(3), m.group(4)
        coord = tile_var_to_coord.get(tvar, (-1, -1))
        m_addr = re.search(r"address\s*=\s*(\d+)", attrs)
        m_bank = re.search(r"mem_bank\s*=\s*(\d+)", attrs)
        m_sym = re.search(r'sym_name\s*=\s*"([^"]+)"', attrs)
        sz, dt = _memref_bytes(mref)
        sym = m_sym.group(1) if m_sym else var.lstrip("%")
        buffers[var] = BufferInfo(
            sym_name=sym,
            tile=coord,
            address=int(m_addr.group(1)) if m_addr else 0,
            mem_bank=int(m_bank.group(1)) if m_bank else 0,
            size_bytes=sz,
            dtype=dt,
        )

    locks: Dict[str, LockInfo] = {}
    for m in re.finditer(
        r"(%[\w\.]+)\s*=\s*aie\.lock\((%[\w\.]+),\s*(\d+)\)\s*\{([^}]*)\}",
        text,
    ):
        var, tvar, lid, attrs = m.group(1), m.group(2), int(m.group(3)), m.group(4)
        coord = tile_var_to_coord.get(tvar, (-1, -1))
        m_init = re.search(r"init\s*=\s*(\d+)", attrs)
        m_sym = re.search(r'sym_name\s*=\s*"([^"]+)"', attrs)
        sym = m_sym.group(1) if m_sym else var.lstrip("%")
        locks[var] = LockInfo(
            sym_name=sym,
            tile=coord,
            lock_id=lid,
            init=int(m_init.group(1)) if m_init else 0,
        )

    # Parse stream flows: aie.flow(%t1, DMA : 0, %t2, DMA : 1)
    flows = []
    for m in re.finditer(
        r"aie\.flow\((%[\w\.]+),\s*(\w+)\s*:\s*(\d+),\s*(%[\w\.]+),\s*(\w+)\s*:\s*(\d+)\)",
        text,
    ):
        t1 = tile_var_to_coord.get(m.group(1), (-1, -1))
        t2 = tile_var_to_coord.get(m.group(4), (-1, -1))
        flows.append((t1, m.group(2), int(m.group(3)), t2, m.group(5), int(m.group(6))))

    # Parse mem / memtile_dma blocks for DMA channels & BDs
    dma_channels: List[DmaChannelInfo] = []
    block_re = re.compile(r"aie\.(?:mem|memtile_dma)\((%[\w\.]+)\)\s*\{(.*?)^\s*\}\s*(?:loc\(.*?\))?$", re.M | re.S)
    for bm in block_re.finditer(text):
        coord = tile_var_to_coord.get(bm.group(1), (-1, -1))
        body = bm.group(2)
        # Split into basic blocks ^bbN:
        bbs: Dict[str, str] = {}
        cur_bb = "entry"
        for line in body.splitlines():
            mb = re.match(r"^\s*\^(\w+):", line)
            if mb:
                cur_bb = mb.group(1)
                bbs[cur_bb] = ""
            else:
                bbs[cur_bb] = bbs.get(cur_bb, "") + line + "\n"
        # Find dma_start(S2MM|MM2S, ch, ^first_bd, ^next_ch)
        for sm in re.finditer(r"aie\.dma_start\((S2MM|MM2S),\s*(\d+),\s*\^(\w+),", body):
            direction, ch, first_bb = sm.group(1), int(sm.group(2)), sm.group(3)
            bds = []
            visited = set()
            cur = first_bb
            while cur and cur not in visited and cur in bbs:
                visited.add(cur)
                btxt = bbs[cur]
                m_bd = re.search(r"aie\.dma_bd\((%[\w\.]+)\s*:\s*(memref<[^>]+>)(?:,\s*(\d+),\s*(\d+))?([^)]*)\)", btxt)
                m_acq = re.search(r"aie\.use_lock\((%[\w\.]+),\s*AcquireGreaterEqual", btxt)
                m_rel = re.search(r"aie\.use_lock\((%[\w\.]+),\s*Release", btxt)
                if m_bd:
                    bvar = m_bd.group(1)
                    binfo = buffers.get(bvar)
                    extra_bd = m_bd.group(5) or ""
                    m_len_kw = re.search(r"\blen\s*=\s*(\d+)", extra_bd)
                    _, dt = _memref_bytes(m_bd.group(2))
                    if m_len_kw:
                        nbytes = int(m_len_kw.group(1)) * _dtype_bytes(dt)
                    elif m_bd.group(4):
                        nbytes = int(m_bd.group(4)) * _dtype_bytes(dt)
                    else:
                        nbytes = binfo.size_bytes if binfo else _memref_bytes(m_bd.group(2))[0]
                    pad_after_vals = [int(x) for x in re.findall(r"const_pad_after\s*=\s*(\d+)", btxt)]
                    pad_before_vals = [int(x) for x in re.findall(r"const_pad_before\s*=\s*(\d+)", btxt)]
                    bds.append({
                        "buf": binfo.sym_name if binfo else bvar,
                        "bank": binfo.mem_bank if binfo else -1,
                        "bytes": nbytes,
                        "acq_lock": locks[m_acq.group(1)].lock_id if (m_acq and m_acq.group(1) in locks) else None,
                        "rel_lock": locks[m_rel.group(1)].lock_id if (m_rel and m_rel.group(1) in locks) else None,
                        "pad_bytes": (sum(pad_before_vals) + sum(pad_after_vals)) * _dtype_bytes(dt),
                    })
                m_nxt = re.search(r"aie\.next_bd\s*\^(\w+)", btxt)
                cur = m_nxt.group(1) if m_nxt else None
            if bds:
                dma_channels.append(DmaChannelInfo(
                    tile=coord,
                    direction=direction,
                    channel=ch,
                    bds=bds,
                    fifo_depth=len(bds),
                ))

    # Parse shim DMA transfers in runtime_sequence: aiex.npu.dma_memcpy_nd and aiex.dma_configure_task_for
    shim_transfers: List[ShimTransferInfo] = []
    # Map shim_dma_allocation metadata -> (col, dir)
    meta_map: Dict[str, Tuple[int, str]] = {}
    # Legacy form: aie.shim_dma_allocation @name(MM2S, ch, col)
    for mm in re.finditer(r"aie\.shim_dma_allocation\s+@(\w+)\((MM2S|S2MM),\s*\d+,\s*(\d+)\)", text):
        meta_map[mm.group(1)] = (int(mm.group(3)), mm.group(2))
    # Modern IRON form: aie.shim_dma_allocation @name(%shim_tile_var, MM2S, ch)
    for mm in re.finditer(r"aie\.shim_dma_allocation\s+@(\w+)\((%[\w\.]+),\s*(MM2S|S2MM),\s*\d+\)", text):
        col = tile_var_to_coord.get(mm.group(2), (-1, 0))[0]
        meta_map[mm.group(1)] = (col, mm.group(3))

    for sm in re.finditer(
        r"aiex\.npu\.dma_memcpy_nd\(%[\w\.]+\[[^\]]+\]\[([^\]]+)\]\[([^\]]+)\]\)\s*\{([^}]+)\}\s*:\s*(memref<[^>]+>)",
        text,
    ):
        sizes = [int(x.strip()) for x in sm.group(1).split(",") if x.strip().isdigit()]
        strides = [int(x.strip()) for x in sm.group(2).split(",") if x.strip().isdigit()]
        attrs = sm.group(3)
        _, dt = _memref_bytes(sm.group(4))
        m_meta = re.search(r"metadata\s*=\s*@(\w+)", attrs)
        m_id = re.search(r"\bid\s*=\s*(\d+)", attrs)
        meta = m_meta.group(1) if m_meta else ""
        col, direction = meta_map.get(meta, (-1, "UNKNOWN"))
        # Skip trace egress transfers when computing workload data volume
        if "trace" in meta.lower():
            continue
        elems = 1
        for s in sizes:
            if s > 0:
                elems *= s
        shim_transfers.append(ShimTransferInfo(
            col=col,
            direction=direction,
            metadata=meta,
            total_bytes=elems * _dtype_bytes(dt),
            sizes=sizes,
            strides=strides,
            bd_id=int(m_id.group(1)) if m_id else None,
        ))

    # Modern IRON form: aiex.dma_configure_task_for @meta { aie.dma_bd(...) ... } {repeat_count = N : i32}
    for tm in re.finditer(
        r"aiex\.dma_configure_task_for\s+@(\w+)\s*\{(.*?)\}\s*(?:\{([^}]*)\})?",
        text,
        re.S,
    ):
        meta = tm.group(1)
        if "trace" in meta.lower():
            continue
        body = tm.group(2)
        attrs = tm.group(3) or ""
        col, direction = meta_map.get(meta, (-1, "UNKNOWN"))
        m_rep = re.search(r"repeat_count\s*=\s*(\d+)", attrs)
        repeats = (int(m_rep.group(1)) + 1) if m_rep else 1
        for bdm in re.finditer(
            r"aie\.dma_bd\(%[\w\.]+\s*:\s*(memref<[^>]+>)(?:,\s*(\d+),\s*(\d+))?([^)]*)\)",
            body,
        ):
            _, dt = _memref_bytes(bdm.group(1))
            dt_b = _dtype_bytes(dt)
            extra = bdm.group(4) or ""
            m_len = re.search(r"\blen\s*=\s*(\d+)", extra)
            m_sz = re.search(r"\bsizes\s*=\s*\[([^\]]+)\]", extra)
            m_st = re.search(r"\bstrides\s*=\s*\[([^\]]+)\]", extra)
            sizes = [int(x.strip()) for x in m_sz.group(1).split(",") if x.strip().isdigit()] if m_sz else []
            strides = [int(x.strip()) for x in m_st.group(1).split(",") if x.strip().isdigit()] if m_st else []
            if m_len:
                bd_elems = int(m_len.group(1)) * repeats
            elif bdm.group(3):
                bd_elems = int(bdm.group(3)) * repeats
            elif sizes:
                bd_elems = 1
                for s in sizes:
                    if s > 0:
                        bd_elems *= s
                bd_elems *= repeats
            else:
                bd_elems = _memref_bytes(bdm.group(1))[0] // max(dt_b, 1) * repeats
            shim_transfers.append(ShimTransferInfo(
                col=col,
                direction=direction,
                metadata=meta,
                total_bytes=bd_elems * dt_b,
                sizes=sizes,
                strides=strides,
            ))

    # Parse lowered switchbox circuit-switched edges, hardware multicast forks,
    # cross-column East/West hops, shim_mux connections, and packet-switched rules!
    n_sb = 0
    sb_edges = 0
    multicast_forks: List[dict] = []
    cross_col_hops: List[dict] = []
    packet_rules: List[PacketRuleInfo] = []

    for sbm in re.finditer(r"aie\.switchbox\((%[\w\.]+)\)\s*\{(.*?)^\s*\}\s*(?:loc\(.*?\))?$", text, re.M | re.S):
        n_sb += 1
        tvar = sbm.group(1)
        coord = tile_var_to_coord.get(tvar, (-1, -1))
        if coord == (-1, -1):
            cm_xy = re.search(r"_(\d+)_(\d+)$", tvar)
            if cm_xy:
                coord = (int(cm_xy.group(1)), int(cm_xy.group(2)))
        sbody = sbm.group(2)

        src_fanout: Dict[Tuple[str, int], List[Tuple[str, int]]] = {}
        for cm in re.finditer(r"aie\.connect<(\w+)\s*:\s*(\d+),\s*(\w+)\s*:\s*(\d+)>", sbody):
            s_dir, s_ch, d_dir, d_ch = cm.group(1), int(cm.group(2)), cm.group(3), int(cm.group(4))
            sb_edges += 1
            src_fanout.setdefault((s_dir, s_ch), []).append((d_dir, d_ch))
            if s_dir in ("East", "West") or d_dir in ("East", "West"):
                cross_col_hops.append(dict(tile=coord, src=f"{s_dir}:{s_ch}", dst=f"{d_dir}:{d_ch}"))

        for src, dsts in src_fanout.items():
            if len(dsts) > 1:
                multicast_forks.append(dict(
                    tile=coord, src=f"{src[0]}:{src[1]}",
                    dsts=[f"{d[0]}:{d[1]}" for d in dsts],
                ))

        for pm in re.finditer(
            r"aie\.packet_rules\((\w+)\s*:\s*(\d+)\)\s*\{((?:[^{}]|\{[^}]*\})*)\}\s*(\{[^}]*\})?",
            sbody, re.S,
        ):
            s_dir, s_ch, rbody, attrs = pm.group(1), int(pm.group(2)), pm.group(3), pm.group(4) or ""
            is_ctrl = "is_ctrl_pkt_overlay" in attrs
            rules = re.findall(r"aie\.rule\((\d+),\s*(\d+),\s*(%\d+)\)", rbody)
            amsels = re.findall(r"(%\d+)\s*=\s*aie\.amsel<(\d+)>\s*\((\d+)\)", sbody)
            msets = re.findall(r"aie\.masterset\((\w+)\s*:\s*(\d+),\s*(%\d+)\)\s*(\{[^}]*\})?", sbody)
            packet_rules.append(PacketRuleInfo(
                tile=coord,
                slave_port=f"{s_dir}:{s_ch}",
                is_ctrl_pkt_overlay=is_ctrl,
                rules=[dict(mask=int(r[0]), pkt_id=int(r[1]), amsel=r[2]) for r in rules],
                amsels=[dict(var=a[0], arbiter=int(a[1]), msel=int(a[2])) for a in amsels],
                mastersets=[dict(port=f"{ms[0]}:{ms[1]}", amsel=ms[2], keep_hdr=("keep_pkt_header = true" in (ms[3] or ""))) for ms in msets],
            ))

    shim_mux_edges = sum(
        len(re.findall(r"aie\.connect<", m.group(1)))
        for m in re.finditer(r"aie\.shim_mux\([^\)]+\)\s*\{(.*?)\}", text, re.S)
    )
    hw_pad_bds = len(re.findall(r"const_pad_(?:before|after)\s*=\s*[1-9]\d*", text))
    has_load_pdi = "aiex.npu.load_pdi" in text

    routing = RoutingTopology(
        n_switchboxes=n_sb,
        n_circuit_edges_sb=sb_edges,
        n_circuit_edges_shim_mux=shim_mux_edges,
        n_multicast_forks=len(multicast_forks),
        multicast_forks=multicast_forks,
        n_cross_col_hops=len(cross_col_hops),
        cross_col_hops=cross_col_hops,
        packet_rules=packet_rules,
        n_data_plane_packet_rules=sum(1 for p in packet_rules if not p.is_ctrl_pkt_overlay),
        n_ctrl_overlay_packet_rules=sum(1 for p in packet_rules if p.is_ctrl_pkt_overlay),
        hw_pad_bds=hw_pad_bds,
        has_load_pdi=has_load_pdi,
    )

    return MlirDataflowGraph(
        tiles=tiles,
        shim_tiles=[t for t in tiles if t[1] == 0],
        mem_tiles=[t for t in tiles if t[1] == 1],
        core_tiles=[t for t in tiles if t[1] >= 2],
        buffers=buffers,
        locks=locks,
        dma_channels=dma_channels,
        flows=flows,
        shim_transfers=shim_transfers,
        routing=routing,
    )


if __name__ == "__main__":
    import sys
    p = Path(sys.argv[1]) if len(sys.argv) > 1 else next(
        Path("/home/chihmin/.cache/xdna_lfm3").rglob("input_with_addresses.mlir")
    )
    g = parse_mlir_dataflow(p)
    print(f"MLIR: {p}")
    print(f"  Tiles: {len(g.shim_tiles)} shim, {len(g.mem_tiles)} memtile, {len(g.core_tiles)} cores")
    print(f"  Buffers: {len(g.buffers)}, Locks: {len(g.locks)}, DMA chs: {len(g.dma_channels)}, Flows: {len(g.flows)}")
    tot_in = sum(t.total_bytes for t in g.shim_transfers if t.direction == "MM2S")
    tot_out = sum(t.total_bytes for t in g.shim_transfers if t.direction == "S2MM")
    print(f"  Shim transfers: {len(g.shim_transfers)} (MM2S in={tot_in/1e6:.2f} MB, S2MM out={tot_out/1e6:.2f} MB)")
