// v4_k64_zloop_s_128x96x64.cc — Inner ZLOOP over K-steps s=0..7 targeting II=4 (100% VMAC in ZLOOP!)
// Tests whether keeping s=0..7 as a hardware ZLOOP (instead of unrolling 8x) avoids register spills
// and prevents Peano from emitting dual-load vlda+vldb bank conflicts!
#include <aie_api/aie.hpp>
#include <cstdint>

extern "C" {

static inline void gemm_v4_impl(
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

        for (int hp = 0; hp < 6; hp++) {
            const int8_t *__restrict ap = a_gp;
            const int8_t *__restrict bp = b_hp;

            MM m00, m01, m10, m11;
            const aie::vector<int8, 64> av0_0 = aie::load_v<64>(ap);      ap += 64;
            const aie::vector<int8, 64> av1_0 = aie::load_v<64>(ap);      ap += 64;
            const aie::vector<int8, 64> bv0_0 = aie::load_v<64>(bp);      bp += 64;
            const aie::vector<int8, 64> bv1_0 = aie::load_v<64>(bp);      bp += 64;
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
                const aie::vector<int8, 64> av0 = aie::load_v<64>(ap);  ap += 64;
                const aie::vector<int8, 64> av1 = aie::load_v<64>(ap);  ap += 64;
                const aie::vector<int8, 64> bv0 = aie::load_v<64>(bp);  bp += 64;
                const aie::vector<int8, 64> bv1 = aie::load_v<64>(bp);  bp += 64;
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

void gemm_v4_first(const int8_t *__restrict A, const int8_t *__restrict B, int16_t *__restrict C) {
    gemm_v4_impl(A, B, C, true);
}

void gemm_v4_acc(const int8_t *__restrict A, const int8_t *__restrict B, int16_t *__restrict C) {
    gemm_v4_impl(A, B, C, false);
}

} // extern "C"
