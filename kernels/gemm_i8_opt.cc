// gemm_i8_opt.cc — Pipelined 4-accumulator INT8 GEMM microkernel for XDNA2 (AIE2P).
// Computes C[128x128] += A[128x32] * B[32x128] in 8x8 blocked layout (exact int16 accumulation).
// Layout:
//   A (4096 B):  [16 row groups g][4 k steps s][8x8 int8 row-major]
//   B (4096 B):  [16 col groups h][4 k steps s][8x8 int8 row-major]
//   C (32768 B): [16 row groups g][16 col groups h][8x8 int16 row-major]
#include <aie_api/aie.hpp>
#include <cstdint>

extern "C" {

void zero_c_i16(int16_t *__restrict C) {
    const aie::vector<int16_t, 32> z = aie::zeros<int16_t, 32>();
    for (int i = 0; i < 128 * 128; i += 32) {
        aie::store_v(C + i, z);
    }
}

void gemm_i8_opt(const int8_t *__restrict A,
                 const int8_t *__restrict B,
                 int16_t *__restrict C) {
    using MM = aie::mmul<8, 8, 8, int8, int8>;
    // 2x2 output block (16x16) per iteration -> 4 independent 2048-bit accumulators
    // hiding the 4-cycle VEC_Bypass RAW latency of vmac.
    for (int gp = 0; gp < 8; gp++) {
        const int g0 = 2 * gp;
        const int g1 = g0 + 1;
        const int8_t *__restrict a0_base = A + (g0 * 4) * 64;
        const int8_t *__restrict a1_base = A + (g1 * 4) * 64;
        for (int hp = 0; hp < 8; hp++) {
            const int h0 = 2 * hp;
            const int h1 = h0 + 1;
            const int8_t *__restrict b0_base = B + (h0 * 4) * 64;
            const int8_t *__restrict b1_base = B + (h1 * 4) * 64;

            int16_t *__restrict c00 = C + (g0 * 16 + h0) * 64;
            int16_t *__restrict c01 = C + (g0 * 16 + h1) * 64;
            int16_t *__restrict c10 = C + (g1 * 16 + h0) * 64;
            int16_t *__restrict c11 = C + (g1 * 16 + h1) * 64;

            MM m00(aie::load_v<64>(c00));
            MM m01(aie::load_v<64>(c01));
            MM m10(aie::load_v<64>(c10));
            MM m11(aie::load_v<64>(c11));

            #pragma unroll
            for (int s = 0; s < 4; s++) {
                const aie::vector<int8, 64> av0 = aie::load_v<64>(a0_base + s * 64);
                const aie::vector<int8, 64> av1 = aie::load_v<64>(a1_base + s * 64);
                const aie::vector<int8, 64> bv0 = aie::load_v<64>(b0_base + s * 64);
                const aie::vector<int8, 64> bv1 = aie::load_v<64>(b1_base + s * 64);
                m00.mac(av0, bv0);
                m01.mac(av0, bv1);
                m10.mac(av1, bv0);
                m11.mac(av1, bv1);
            }

            aie::store_v(c00, m00.template to_vector<int16_t>(0));
            aie::store_v(c01, m01.template to_vector<int16_t>(0));
            aie::store_v(c10, m10.template to_vector<int16_t>(0));
            aie::store_v(c11, m11.template to_vector<int16_t>(0));
        }
    }
}

} // extern "C"
