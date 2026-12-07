// v8_z2x_64x64x128.cc — 2x-unrolled inner K-ZLOOP on K_t=128 (7 iters x 8 VMAC = 56 + 8 = 64 VMAC/block!)
// M_t=64, N_t=64, K_t=128 (L1 = 40 KB, 1024 VMACs per call)
// Target: II = 8 cycles (100% ZLOOP VMAC) amortized over 64 VMACs per C load/store!
#include <aie_api/aie.hpp>
#include <cstdint>

extern "C" {

static inline void gemm_v8_impl(
    const int8_t *__restrict A,
    const int8_t *__restrict B,
    int16_t *__restrict C,
    const bool first_k
) {
    using MM = aie::mmul<8, 8, 8, int8, int8>;
    int16_t *__restrict c_ptr = C;

    for (int gp = 0; gp < 4; gp++) {
        const int8_t *__restrict a_gp = A + gp * 2048;
        const int8_t *__restrict b_hp = B;

        for (int hp = 0; hp < 4; hp++) {
            const int8_t *__restrict ap = a_gp;
            const int8_t *__restrict bp = b_hp;

            MM m00, m01, m10, m11;
            const aie::vector<int8, 64> a0_0 = aie::load_v<64>(ap); ap += 64;
            const aie::vector<int8, 64> a1_0 = aie::load_v<64>(ap); ap += 64;
            const aie::vector<int8, 64> b0_0 = aie::load_v<64>(bp); bp += 64;
            const aie::vector<int8, 64> b1_0 = aie::load_v<64>(bp); bp += 64;
            if (first_k) {
                m00.mul(a0_0, b0_0);
                m01.mul(a0_0, b1_0);
                m10.mul(a1_0, b0_0);
                m11.mul(a1_0, b1_0);
            } else {
                m00 = MM(aie::load_v<64>(c_ptr + 0));
                m01 = MM(aie::load_v<64>(c_ptr + 64));
                m10 = MM(aie::load_v<64>(c_ptr + 128));
                m11 = MM(aie::load_v<64>(c_ptr + 192));
                m00.mac(a0_0, b0_0);
                m01.mac(a0_0, b1_0);
                m10.mac(a1_0, b0_0);
                m11.mac(a1_0, b1_0);
            }
            const aie::vector<int8, 64> a0_1 = aie::load_v<64>(ap); ap += 64;
            const aie::vector<int8, 64> a1_1 = aie::load_v<64>(ap); ap += 64;
            const aie::vector<int8, 64> b0_1 = aie::load_v<64>(bp); bp += 64;
            const aie::vector<int8, 64> b1_1 = aie::load_v<64>(bp); bp += 64;
            m00.mac(a0_1, b0_1);
            m01.mac(a0_1, b1_1);
            m10.mac(a1_1, b0_1);
            m11.mac(a1_1, b1_1);

            #pragma clang loop unroll(disable)
            for (int sp = 0; sp < 7; sp++)
                chess_prepare_for_pipelining
                chess_loop_range(7, 7)
            {
                const aie::vector<int8, 64> av0a = aie::load_v<64>(ap); ap += 64;
                const aie::vector<int8, 64> av1a = aie::load_v<64>(ap); ap += 64;
                const aie::vector<int8, 64> bv0a = aie::load_v<64>(bp); bp += 64;
                const aie::vector<int8, 64> bv1a = aie::load_v<64>(bp); bp += 64;
                m00.mac(av0a, bv0a);
                m01.mac(av0a, bv1a);
                m10.mac(av1a, bv0a);
                m11.mac(av1a, bv1a);

                const aie::vector<int8, 64> av0b = aie::load_v<64>(ap); ap += 64;
                const aie::vector<int8, 64> av1b = aie::load_v<64>(ap); ap += 64;
                const aie::vector<int8, 64> bv0b = aie::load_v<64>(bp); bp += 64;
                const aie::vector<int8, 64> bv1b = aie::load_v<64>(bp); bp += 64;
                m00.mac(av0b, bv0b);
                m01.mac(av0b, bv1b);
                m10.mac(av1b, bv0b);
                m11.mac(av1b, bv1b);
            }

            aie::store_v(c_ptr + 0,   m00.template to_vector<int16_t>(0));
            aie::store_v(c_ptr + 64,  m01.template to_vector<int16_t>(0));
            aie::store_v(c_ptr + 128, m10.template to_vector<int16_t>(0));
            aie::store_v(c_ptr + 192, m11.template to_vector<int16_t>(0));

            b_hp += 2048;
            c_ptr += 256;
        }
    }
}

void gemm_v8_first(const int8_t *__restrict A, const int8_t *__restrict B, int16_t *__restrict C) {
    gemm_v8_impl(A, B, C, true);
}

void gemm_v8_acc(const int8_t *__restrict A, const int8_t *__restrict B, int16_t *__restrict C) {
    gemm_v8_impl(A, B, C, false);
}

} // extern "C"
