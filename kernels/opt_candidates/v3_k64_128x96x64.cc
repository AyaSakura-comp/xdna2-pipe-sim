// v3_k64_128x96x64.cc — Simulator-recommended Pareto winner #1: M_t=128, N_t=96, K_t=64 (L1=52KB)!
// Doubles K-depth per L1 tile (8 k-steps -> 32 VMACs per 2x2 accumulator load/store, 2x less C traffic!).
// Sequential tile-direct layouts:
//   A (8192 B):  [gp 0..7][s 0..7][2 row sub-blocks][8x8 int8]
//   B (6144 B):  [hp 0..5][s 0..7][2 col sub-blocks][8x8 int8]
//   C (24576 B): [gp 0..7][hp 0..5][4 sub-blocks c00..c11][8x8 int16]
#include <aie_api/aie.hpp>
#include <cstdint>

extern "C" {

static inline void gemm_v3_impl(
    const int8_t *__restrict A,
    const int8_t *__restrict B,
    int16_t *__restrict C,
    const bool first_k
) {
    using MM = aie::mmul<8, 8, 8, int8, int8>;
    int16_t *__restrict c_ptr = C;

    for (int gp = 0; gp < 8; gp++) {
        const int8_t *__restrict a_gp = A + gp * 1024;
        const int8_t *__restrict b_hp = B;

        for (int hp = 0; hp < 6; hp++)
            chess_prepare_for_pipelining
            chess_loop_range(6, 6)
        {
            MM m00, m01, m10, m11;
            const int8_t *__restrict ap = a_gp;
            const int8_t *__restrict bp = b_hp;

            const aie::vector<int8, 64> av0_0 = aie::load_v<64>(ap + 0);
            const aie::vector<int8, 64> av1_0 = aie::load_v<64>(ap + 64);
            const aie::vector<int8, 64> bv0_0 = aie::load_v<64>(bp + 0);
            const aie::vector<int8, 64> bv1_0 = aie::load_v<64>(bp + 64);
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

            #pragma unroll
            for (int s = 1; s < 8; s++) {
                const aie::vector<int8, 64> av0 = aie::load_v<64>(ap + s * 128);
                const aie::vector<int8, 64> av1 = aie::load_v<64>(ap + s * 128 + 64);
                const aie::vector<int8, 64> bv0 = aie::load_v<64>(bp + s * 128);
                const aie::vector<int8, 64> bv1 = aie::load_v<64>(bp + s * 128 + 64);
                m00.mac(av0, bv0);
                m01.mac(av0, bv1);
                m10.mac(av1, bv0);
                m11.mac(av1, bv1);
            }

            aie::store_v(c_ptr + 0,   m00.template to_vector<int16_t>(0));
            aie::store_v(c_ptr + 64,  m01.template to_vector<int16_t>(0));
            aie::store_v(c_ptr + 128, m10.template to_vector<int16_t>(0));
            aie::store_v(c_ptr + 192, m11.template to_vector<int16_t>(0));

            b_hp += 1024;
            c_ptr += 256;
        }
    }
}

void gemm_v3_first(const int8_t *__restrict A, const int8_t *__restrict B, int16_t *__restrict C) {
    gemm_v3_impl(A, B, C, true);
}

void gemm_v3_acc(const int8_t *__restrict A, const int8_t *__restrict B, int16_t *__restrict C) {
    gemm_v3_impl(A, B, C, false);
}

} // extern "C"
