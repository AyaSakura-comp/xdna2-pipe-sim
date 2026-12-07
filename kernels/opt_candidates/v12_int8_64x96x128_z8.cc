// v12_int8_64x96x128_z8.cc — Round-2 Pure INT8 Deep K_t=128 Super-Kernel!
// M_t=64, N_t=96, K_t=128: A(8KB*2=16KB) + B(12KB*2=24KB) + C(12KB) = 52 KB L1!
// Unpeeled 8x (sp=0..7) II=8 hardware ZLOOP in `_acc` -> 64 consecutive VMACs per C load/store!
#include <aie_api/aie.hpp>
#include <cstdint>

extern "C" {

void gemm_v12_first(
    const int8_t *__restrict A,
    const int8_t *__restrict B,
    int16_t *__restrict C
) {
    using MM = aie::mmul<8, 8, 8, int8, int8>;
    auto c_it = aie::begin_vector<64>(C);

    for (int gp = 0; gp < 4; gp++) {
        const int8_t *__restrict a_gp = A + gp * 2048;
        const int8_t *__restrict b_hp = B;
        for (int hp = 0; hp < 6; hp++) {
            auto ap = aie::begin_vector<64>(a_gp);
            auto bp = aie::begin_vector<64>(b_hp);

            MM m00, m01, m10, m11;
            const aie::vector<int8, 64> a0_0 = *ap++;
            const aie::vector<int8, 64> a1_0 = *ap++;
            const aie::vector<int8, 64> b0_0 = *bp++;
            const aie::vector<int8, 64> b1_0 = *bp++;
            m00.mul(a0_0, b0_0);
            m01.mul(a0_0, b1_0);
            m10.mul(a1_0, b0_0);
            m11.mul(a1_0, b1_0);

            const aie::vector<int8, 64> a0_1 = *ap++;
            const aie::vector<int8, 64> a1_1 = *ap++;
            const aie::vector<int8, 64> b0_1 = *bp++;
            const aie::vector<int8, 64> b1_1 = *bp++;
            m00.mac(a0_1, b0_1);
            m01.mac(a0_1, b1_1);
            m10.mac(a1_1, b0_1);
            m11.mac(a1_1, b1_1);

            #pragma clang loop unroll(disable)
            for (int sp = 0; sp < 7; sp++)
                chess_prepare_for_pipelining
                chess_loop_range(7, 7)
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
            b_hp += 2048;
        }
    }
}

void gemm_v12_acc(
    const int8_t *__restrict A,
    const int8_t *__restrict B,
    int16_t *__restrict C
) {
    using MM = aie::mmul<8, 8, 8, int8, int8>;
    auto c_it = aie::begin_vector<64>(C);

    for (int gp = 0; gp < 4; gp++) {
        const int8_t *__restrict a_gp = A + gp * 2048;
        const int8_t *__restrict b_hp = B;
        for (int hp = 0; hp < 6; hp++) {
            auto ap = aie::begin_vector<64>(a_gp);
            auto bp = aie::begin_vector<64>(b_hp);
            auto cr = c_it;

            MM m00(*cr++);
            MM m01(*cr++);
            MM m10(*cr++);
            MM m11(*cr++);

            #pragma clang loop unroll(disable)
            for (int sp = 0; sp < 8; sp++)
                chess_prepare_for_pipelining
                chess_loop_range(8, 8)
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
            b_hp += 2048;
        }
    }
}

} // extern "C"
