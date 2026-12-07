// v6_w4a8_128x128x64.cc — Simulator-recommended Full-Array W4A8 Winner: M_t=128, N_t=128, K_t=64!
// L1 = A(8KB*2) + B_i4(4KB*2) + C(32KB) = 56 KB! 2,048 VMACs per K-tile!
// Hoists INT4->INT8 unpack to outer hp loop (unpacks 1024B = 16 blocks into tiny 1KB scratchpad once
// per hp, then reuses across all 8 gp row-pairs -> 8x fewer vunpacks AND 100% pure VMAC inner loop!).
// Layouts:
//   A    (8192 B):  [gp 0..7][s 0..7][2 row sub-blocks][8x8 int8]
//   B_i4 (4096 B):  [hp 0..7][s 0..7][2 col sub-blocks][8x8 signed int4 packed = 32 B each]
//   C   (32768 B):  [hp 0..7][gp 0..7][4 sub-blocks c00..c11][8x8 int16]
#include <aie_api/aie.hpp>
#include <cstdint>

alignas(64) static int8_t b_unpacked_hp[1024]; // 8 k-steps * 2 col sub-blocks * 64 int8 = 1024 B!

extern "C" {

static inline void gemm_v6_w4_impl(
    const int8_t *__restrict A,
    const uint8_t *__restrict B_i4,
    int16_t *__restrict C,
    const bool first_k
) {
    using MM = aie::mmul<8, 8, 8, int8, int8>;
    int16_t *__restrict c_ptr = C;

    for (int hp = 0; hp < 8; hp++) {
        // Unpack hp's 512 B of packed int4 -> 1024 B of int8 ONCE (8 x 128 int4 = 8 vunpacks total!)
        const uint8_t *__restrict b_in = B_i4 + hp * 512;
        for (int u = 0; u < 8; u++)
            chess_prepare_for_pipelining
            chess_loop_range(8, 8)
        {
            aie::store_v(b_unpacked_hp + u * 128,
                         aie::unpack(aie::load_v<128>(reinterpret_cast<const int4 *>(b_in + u * 64))));
        }

        const int8_t *__restrict a_gp = A;
        for (int gp = 0; gp < 8; gp++) {
            const int8_t *__restrict ap = a_gp;
            const int8_t *__restrict bp = b_unpacked_hp;

            MM m00, m01, m10, m11;
            const aie::vector<int8, 64> av0_0 = aie::load_v<64>(ap); ap += 64;
            const aie::vector<int8, 64> av1_0 = aie::load_v<64>(ap); ap += 64;
            const aie::vector<int8, 64> bv0_0 = aie::load_v<64>(bp); bp += 64;
            const aie::vector<int8, 64> bv1_0 = aie::load_v<64>(bp); bp += 64;
            if (first_k) {
                m00.mul(av0_0, bv0_0);
                m01.mul(av0_0, bv1_0);
                m10.mul(av1_0, bv0_0);
                m11.mul(av1_0, bv1_0);
            } else {
                m00 = MM(aie::load_v<64>(c_ptr + 0));
                m01 = MM(aie::load_v<64>(c_ptr + 64));
                m10 = MM(aie::load_v<64>(c_ptr + 128));
                m11 = MM(aie::load_v<64>(c_ptr + 192));
                m00.mac(av0_0, bv0_0);
                m01.mac(av0_0, bv1_0);
                m10.mac(av1_0, bv0_0);
                m11.mac(av1_0, bv1_0);
            }

            #pragma clang loop unroll(disable)
            for (int s = 1; s < 8; s++)
                chess_prepare_for_pipelining
                chess_loop_range(7, 7)
            {
                const aie::vector<int8, 64> av0 = aie::load_v<64>(ap); ap += 64;
                const aie::vector<int8, 64> av1 = aie::load_v<64>(ap); ap += 64;
                const aie::vector<int8, 64> bv0 = aie::load_v<64>(bp); bp += 64;
                const aie::vector<int8, 64> bv1 = aie::load_v<64>(bp); bp += 64;
                m00.mac(av0, bv0);
                m01.mac(av0, bv1);
                m10.mac(av1, bv0);
                m11.mac(av1, bv1);
            }

            aie::store_v(c_ptr + 0,   m00.template to_vector<int16_t>(0));
            aie::store_v(c_ptr + 64,  m01.template to_vector<int16_t>(0));
            aie::store_v(c_ptr + 128, m10.template to_vector<int16_t>(0));
            aie::store_v(c_ptr + 192, m11.template to_vector<int16_t>(0));

            a_gp += 1024;
            c_ptr += 256;
        }
    }
}

void gemm_v6_w4_first(const int8_t *__restrict A, const uint8_t *__restrict B_i4, int16_t *__restrict C) {
    gemm_v6_w4_impl(A, B_i4, C, true);
}

void gemm_v6_w4_acc(const int8_t *__restrict A, const uint8_t *__restrict B_i4, int16_t *__restrict C) {
    gemm_v6_w4_impl(A, B_i4, C, false);
}

} // extern "C"
