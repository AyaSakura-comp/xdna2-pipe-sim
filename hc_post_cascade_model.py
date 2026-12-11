"""
hc_post_cascade_model.py - cycle model of the hc_upgm column: GEMM core (w8_hc_up, K = 256) -> cascade -> post core
(gated mean of the 4 HC streams). Calibrated on the 12-12 silicon runs of bench_hc_upgm.py at P = 84.

Model
  - GEMM core: per block (8 tokens x 8 dims x 4 rp, 64 MACs deep) C compute cycles, then 16 cascade pushes in 16
    consecutive cycles (dm0, dm2, dm1, dm3 of each rp). 32 blocks per output tile (64 tokens x 32 dims x 4 streams).
  - Cascade FIFO of depth D words between the cores. The GEMM stalls on a full FIFO, the post core on an empty one.
  - Post core: a static bundle stream per tile (from the disassembly of the post core); each cascade read sits at a
    fixed bundle position. After an empty-FIFO stall the post core resumes PEN cycles late (pipeline refill).
  - Time per block = (post stream end of the last tile) / tiles / 32. Array time = blocks * cycles / 1.81 GHz plus
    the launch overhead (~0.19 ms in the standalone bench).

Silicon law found on the way (not in the coupling model): `vldb.4x64` gathers from two lookup tables cost one extra
cycle each when both tables sit in the same 16 KiB quarter of the core's data memory (fused LUT core 7.03 -> 5.81 ms
at P = 84 after `alignas(16384)` on the second table; a run with plain `vldb` loads instead of the gathers took 5.89 ms,
so aligned gathers are free).
"""
from __future__ import annotations

CLK_GHZ = 1.81
BLOCKS_P84 = 1344 * 32          # output tiles of the post core at P = 84 x blocks per tile
LAUNCH_MS = 0.19


def post_native():
    """Peano native-tanh core (hc_upgm_core.cc): 4 passes over the 32 blocks of a tile."""
    segs = [(10, [])]
    segs += [(19, [5, 6, 7, 8])] + [(20, [7, 8, 9, 10])] * 31 + [(10, [])]
    for _ in (1, 2):
        segs += [(2, []), (23, [15, 16, 17, 18])] + [(22, [15, 16, 17, 18])] * 31 + [(16, [])]
    segs += [(25, [12, 13, 14, 15])] + [(20, [8, 9, 10, 11])] * 31 + [(16, []), (12, [])]
    return segs


def post_fused(II=29, cas=(0, 6, 12, 18), base=19, call=296, wrap=8, tile=12):
    """Hand-scheduled LUT-sigmoid core (gen_hc_gm_asm.py): 16 calls of 8 modulo-scheduled steps per tile."""
    segs = [(tile, [])]
    for _ in range(16):
        reads = [base + i * II + o for i in range(8) for o in cas]
        segs += [(wrap, []), (call, reads)]
    return segs


def post_drain():
    """Lower bound: a core that only drains the cascade."""
    return [(8, []), (128 * 4 + 16, list(range(0, 512))), (40, [])]


def flatten(segs):
    t, reads = 0, []
    for n, rs in segs:
        reads += [t + r for r in rs]
        t += n
    assert len(reads) == 512, len(reads)
    return reads, t


def run(segs, C=193, D=11, L=1, pen=6, tiles=24) -> float:
    """Cycles per block of the coupled pair."""
    rel, total = flatten(segs)
    read = []
    tg, post_t0, stall = 0, 0, 0
    for _ in range(tiles):
        for k in range(512):
            K = len(read)
            if k % 16 == 0:
                tg += C
            p = tg
            if K - D >= 0 and read[K - D] + 1 > p:
                p = read[K - D] + 1
            tg = p + 1
            want = post_t0 + rel[k] + stall
            r = want if p + L <= want else p + L + pen
            stall += r - want
            read.append(r)
        post_t0 += total
    return max(read[-1] + (total - rel[-1]), tg) / tiles / 32


def p84_ms(cyc_per_block: float) -> float:
    return LAUNCH_MS + cyc_per_block * BLOCKS_P84 / (CLK_GHZ * 1e6)


# 12-12 silicon, bench_hc_upgm.py P = 84 (min of 5): ms
MEAS_P84 = dict(drain=5.19, native=5.39, fused=5.81, fused_clustered=5.84)


def main():
    cores = dict(drain=post_drain(), native=post_native(), fused=post_fused(),
                 fused_clustered=post_fused(II=30, cas=(0, 1, 2, 3), call=309))
    print(f"{'core':16s} {'meas ms':>8s} {'model ms':>9s} {'err':>6s}")
    for k, segs in cores.items():
        m = p84_ms(run(segs))
        print(f"{k:16s} {MEAS_P84[k]:8.2f} {m:9.2f} {100 * (m / MEAS_P84[k] - 1):+5.1f}%")


if __name__ == "__main__":
    main()
