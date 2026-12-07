// v7b_int8_128x96x64.cc — Pure INT8 128x96x64 using aie::begin_vector<64> iterators
// to eliminate dual padda overhead and hit 8/8 = 100% ZLOOP VMAC!
#include <aie_api/aie.hpp>
#include <cstdint>

extern "C" {

static inline void gemm_v7b_impl(
    const int8_t *__restrict A,
    const int8_t *__restrict B,
    int16_t *__restrict C,
    const bool first_k
) {
    using MM = aie::mmul<8, 8, 8, int8, int8>;
    auto c_it = aie::begin_vector<64>(C);

    for (int gp = 0; gp < 8; gp++) {
        const int8_t *__restrict a_gp = A + gp * 1024;
        const int8_t *__restrict b_hp = B;

        for (int hp = 0; hp < 6; hp++) {
            auto ap = aie::begin_vector<64>(a_gp);
            auto bp = aie::begin_vector<64>(b_hp);

            MM m00, m01, m10, m11;
            const aie::vector<int8, 64> a0_0 = *ap++;
            const aie::vector<int8, 64> a1_0 = *ap++;
            const aie::vector<int8, 64> b0_0 = *bp++;
            const aie::vector<int8, 64> b1_0 = *bp++;
            if (first_k) {
                m00.mul(a0_0, b0_0);
                m01.mul(a0_0, b1_0);
                m10.mul(a1_0, b0_0);
                m11.mul(a1_0, b1_0);
            } else {
                auto cr = c_it;
                m00 = MM(*cr++);
                m01 = MM(*cr++);
                m10 = MM(*cr++);
                m11 = MM(*cr++);
                m00.mac(a0_0, b0_0);
                m01.mac(a0_0, b1_0);
                m10.mac(a1_0, b0_0);
                m11.mac(a1_0, b1_0);
            }
            const aie::vector<int8, 64> a0_1 = *ap++;
            const aie::vector<int8, 64> a1_1 = *ap++;
            const aie::vector<int8, 64> b0_1 = *bp++;
            const aie::vector<int8, 64> b1_1 = *bp++;
            m00.mac(a0_1, b0_1);
            m01.mac(a0_1, b1_1);
            m10.mac(a1_1, b0_1);
            m11.mac(a1_1, b1_1);

            #pragma clang loop unroll(disable)
            for (int sp = 0; sp < 3; sp++)
                chess_prepare_for_pipelining
                chess_loop_range(3, 3)
            {
                const aie::vector<int8, 64> av0a = *ap++;
                const aie::vector<int8, 64> av1a = *ap++;
                const aie::vector<int8, 64> bv0a = *bp++;
                const aie::vector<int8, 64> bv1a = *bp++;
                m00.mac(av0a, bv0a);
                m01.mac(av0a, bv1a);
                m10.mac(av1a, bv0a);
                m11.mac(av1a, bv1a);

                const aie::vector<int8, 64> av0b = *ap++;
                const aie::vector<int8, 64> av1b = *ap++;
                const aie::vector<int8, 64> bv0b = *bp++;
                const aie::vector<int8, 64> bv1b = *bp++;
                m00.mac(av0b, bv0b);
                m01.mac(av0b, bv1b);
                m10.mac(av1b, bv0b);
                m11.mac(av1b, bv1b);
            }

            *c_it++ = m00.template to_vector<int16_t>(0);
            *c_it++ = m01.template to_vector<int16_t>(0);
            *c_it++ = m10.template to_vector<int16_t>(0);
            *c_it++ = m11.template to_vector<int16_t>(0);

            b_hp += 1024;
        }
    }
}

void gemm_v7b_first(const int8_t *__restrict A, const int8_t *__restrict B, int16_t *__restrict C) {
    gemm_v7b_impl(A, B, C, true);
}

void gemm_v7b_acc(const int8_t *__restrict A, const int8_t *__restrict B, int16_t *__restrict C) {
    gemm_v7b_impl(A, B, C, false);
}

} // extern "C"
