// v10_z2x_w4a8_96x96x128.cc — Deep K_t=128 W4A8: A(96x128=12KB*2=24KB) + B_i4(128x96/2=6KB*2=12KB) + C(96x96*2=18KB) = 54 KB!
// 2,304 VMACs per K-tile!! 64 VMACs per 2x2 block (16 k-steps -> 7 x II=8 ZLOOP = 100% VMAC)!
// AND B_i4 is half DDR volume -> high AI + deep K reuse + 100% ZLOOP!
#include <aie_api/aie.hpp>
#include <cstdint>

alignas(64) static int8_t b_unp_v10[2048]; // 16 k-steps * 2 col sub-blocks * 64 int8 = 2048 B!

extern "C" {

static inline void gemm_v10_w4_impl(
    const int8_t *__restrict A,
    const uint8_t *__restrict B_i4,
    int16_t *__restrict C,
    const bool first_k
) {
    using MM = aie::mmul<8, 8, 8, int8, int8>;
    int16_t *__restrict c_ptr = C;

    for (int hp = 0; hp < 6; hp++) {
        const uint8_t *__restrict b_in = B_i4 + hp * 1024;
        for (int u = 0; u < 16; u++)
            chess_prepare_for_pipelining
            chess_loop_range(16, 16)
        {
            aie::store_v(b_unp_v10 + u * 128,
                         aie::unpack(aie::load_v<128>(reinterpret_cast<const int4 *>(b_in + u * 64))));
        }

        const int8_t *__restrict a_gp = A;
        for (int gp = 0; gp < 6; gp++) {
            const int8_t *__restrict ap = a_gp;
            const int8_t *__restrict bp = b_unp_v10;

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

            a_gp += 2048;
            c_ptr += 256;
        }
    }
}

void gemm_v10_w4_first(const int8_t *__restrict A, const uint8_t *__restrict B_i4, int16_t *__restrict C) {
    gemm_v10_w4_impl(A, B_i4, C, true);
}

void gemm_v10_w4_acc(const int8_t *__restrict A, const uint8_t *__restrict B_i4, int16_t *__restrict C) {
    gemm_v10_w4_impl(A, B_i4, C, false);
}

} // extern "C"
