// v1_flat_ptr_128x128x32.cc — Rewrite v1 on exact same 128x128x32 W1 layout:
// Eliminates 2D index arithmetic (lshl/m0/paddb) via sequential pointer increments,
// hoists A vectors into registers across all hp, and splits k==0 (mul, no zero_c!) vs k>0 (mac).
#include <aie_api/aie.hpp>
#include <cstdint>

extern "C" {

static inline void gemm_128x128x32_impl(
    const int8_t *__restrict A,
    const int8_t *__restrict B,
    int16_t *__restrict C,
    const bool first_k
) {
    using MM = aie::mmul<8, 8, 8, int8, int8>;
    for (int gp = 0; gp < 8; gp++) {
        const int8_t *__restrict a0 = A + (2 * gp) * 256;
        const int8_t *__restrict a1 = a0 + 256;
        // Hoist all 8 A vectors (4 k-steps x 2 row groups) into x0..x7 registers once per gp!
        const aie::vector<int8, 64> a0_0 = aie::load_v<64>(a0 + 0);
        const aie::vector<int8, 64> a0_1 = aie::load_v<64>(a0 + 64);
        const aie::vector<int8, 64> a0_2 = aie::load_v<64>(a0 + 128);
        const aie::vector<int8, 64> a0_3 = aie::load_v<64>(a0 + 192);
        const aie::vector<int8, 64> a1_0 = aie::load_v<64>(a1 + 0);
        const aie::vector<int8, 64> a1_1 = aie::load_v<64>(a1 + 64);
        const aie::vector<int8, 64> a1_2 = aie::load_v<64>(a1 + 128);
        const aie::vector<int8, 64> a1_3 = aie::load_v<64>(a1 + 192);

        const int8_t *__restrict b_ptr = B;
        int16_t *__restrict c0_ptr = C + (2 * gp) * 1024;
        int16_t *__restrict c1_ptr = c0_ptr + 1024;

        for (int hp = 0; hp < 8; hp++)
            chess_prepare_for_pipelining
            chess_loop_range(8, 8)
        {
            const int8_t *__restrict b0 = b_ptr;
            const int8_t *__restrict b1 = b_ptr + 256;

            MM m00, m01, m10, m11;
            const aie::vector<int8, 64> b0_0 = aie::load_v<64>(b0 + 0);
            const aie::vector<int8, 64> b1_0 = aie::load_v<64>(b1 + 0);
            if (first_k) {
                m00.mul(a0_0, b0_0);
                m01.mul(a0_0, b1_0);
                m10.mul(a1_0, b0_0);
                m11.mul(a1_0, b1_0);
            } else {
                m00 = MM(aie::load_v<64>(c0_ptr));
                m01 = MM(aie::load_v<64>(c0_ptr + 64));
                m10 = MM(aie::load_v<64>(c1_ptr));
                m11 = MM(aie::load_v<64>(c1_ptr + 64));
                m00.mac(a0_0, b0_0);
                m01.mac(a0_0, b1_0);
                m10.mac(a1_0, b0_0);
                m11.mac(a1_0, b1_0);
            }

            const aie::vector<int8, 64> b0_1 = aie::load_v<64>(b0 + 64);
            const aie::vector<int8, 64> b1_1 = aie::load_v<64>(b1 + 64);
            m00.mac(a0_1, b0_1);
            m01.mac(a0_1, b1_1);
            m10.mac(a1_1, b0_1);
            m11.mac(a1_1, b1_1);

            const aie::vector<int8, 64> b0_2 = aie::load_v<64>(b0 + 128);
            const aie::vector<int8, 64> b1_2 = aie::load_v<64>(b1 + 128);
            m00.mac(a0_2, b0_2);
            m01.mac(a0_2, b1_2);
            m10.mac(a1_2, b0_2);
            m11.mac(a1_2, b1_2);

            const aie::vector<int8, 64> b0_3 = aie::load_v<64>(b0 + 192);
            const aie::vector<int8, 64> b1_3 = aie::load_v<64>(b1 + 192);
            m00.mac(a0_3, b0_3);
            m01.mac(a0_3, b1_3);
            m10.mac(a1_3, b0_3);
            m11.mac(a1_3, b1_3);

            aie::store_v(c0_ptr,      m00.template to_vector<int16_t>(0));
            aie::store_v(c0_ptr + 64, m01.template to_vector<int16_t>(0));
            aie::store_v(c1_ptr,      m10.template to_vector<int16_t>(0));
            aie::store_v(c1_ptr + 64, m11.template to_vector<int16_t>(0));

            b_ptr += 512;
            c0_ptr += 128;
            c1_ptr += 128;
        }
    }
}

void gemm_v1_first(const int8_t *__restrict A, const int8_t *__restrict B, int16_t *__restrict C) {
    gemm_128x128x32_impl(A, B, C, true);
}

void gemm_v1_acc(const int8_t *__restrict A, const int8_t *__restrict B, int16_t *__restrict C) {
    gemm_128x128x32_impl(A, B, C, false);
}

} // extern "C"
