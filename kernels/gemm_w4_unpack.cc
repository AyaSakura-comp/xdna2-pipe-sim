// gemm_w4_unpack.cc — W4A8 GEMM microkernel with on-the-fly INT4->INT8 nibble unpack.
// Computes C[128x128] += A[128x32 int8] * unpack(B_i4[32x128 int4]) in 8x8 blocked layout.
// Layout:
//   A    (4096 B):  [16 row groups g][4 k steps s][8x8 int8]
//   B_i4 (2048 B):  [16 col groups h][4 k steps s][8x8 signed int4 packed (32 B per 8x8)]
//   C   (32768 B):  [16 row groups g][16 col groups h][8x8 int16]
// On-the-fly unpack exercises the AIE2P vunpack / MV / LDB slots alongside VMAC.
#include <aie_api/aie.hpp>
#include <cstdint>

extern "C" {

void zero_c_i16(int16_t *__restrict C) {
    const aie::vector<int16_t, 32> z = aie::zeros<int16_t, 32>();
    for (int i = 0; i < 128 * 128; i += 32) {
        aie::store_v(C + i, z);
    }
}

void gemm_w4_unpack(const int8_t *__restrict A,
                    const uint8_t *__restrict B_i4,
                    int16_t *__restrict C) {
    using MM = aie::mmul<8, 8, 8, int8, int8>;
    // Inner-loop on-the-fly INT4->INT8 unpack (gp outer, hp inner -> unpacks B_i4 per subtile,
    // modeling streaming weight-stationary W4A8 unpack pressure on LDB/MV/VEC slots).
    for (int gp = 0; gp < 8; gp++) {
        const int g0 = 2 * gp;
        const int g1 = g0 + 1;
        const int8_t *__restrict a0_base = A + (g0 * 4) * 64;
        const int8_t *__restrict a1_base = A + (g1 * 4) * 64;

        for (int hp = 0; hp < 8; hp++) {
            const int h0 = 2 * hp;
            const int h1 = h0 + 1;
            const uint8_t *__restrict b0_bytes = B_i4 + h0 * 128;
            const uint8_t *__restrict b1_bytes = B_i4 + h1 * 128;

            int16_t *__restrict c00 = C + (g0 * 16 + h0) * 64;
            int16_t *__restrict c01 = C + (g0 * 16 + h1) * 64;
            int16_t *__restrict c10 = C + (g1 * 16 + h0) * 64;
            int16_t *__restrict c11 = C + (g1 * 16 + h1) * 64;

            MM m00(aie::load_v<64>(c00));
            MM m01(aie::load_v<64>(c01));
            MM m10(aie::load_v<64>(c10));
            MM m11(aie::load_v<64>(c11));

            #pragma unroll
            for (int sb = 0; sb < 2; sb++) {
                // Load 128 int4 = 64 bytes (2 consecutive 8x8 k-steps) -> unpack to 128 int8
                const aie::vector<int8, 128> b0_u = aie::unpack(
                    aie::load_v<128>(reinterpret_cast<const int4 *>(b0_bytes + sb * 64)));
                const aie::vector<int8, 128> b1_u = aie::unpack(
                    aie::load_v<128>(reinterpret_cast<const int4 *>(b1_bytes + sb * 64)));

                const aie::vector<int8, 64> bv0_lo = b0_u.extract<64>(0);
                const aie::vector<int8, 64> bv1_lo = b1_u.extract<64>(0);
                const aie::vector<int8, 64> av0_lo = aie::load_v<64>(a0_base + (2 * sb) * 64);
                const aie::vector<int8, 64> av1_lo = aie::load_v<64>(a1_base + (2 * sb) * 64);
                m00.mac(av0_lo, bv0_lo);
                m01.mac(av0_lo, bv1_lo);
                m10.mac(av1_lo, bv0_lo);
                m11.mac(av1_lo, bv1_lo);

                const aie::vector<int8, 64> bv0_hi = b0_u.extract<64>(1);
                const aie::vector<int8, 64> bv1_hi = b1_u.extract<64>(1);
                const aie::vector<int8, 64> av0_hi = aie::load_v<64>(a0_base + (2 * sb + 1) * 64);
                const aie::vector<int8, 64> av1_hi = aie::load_v<64>(a1_base + (2 * sb + 1) * 64);
                m00.mac(av0_hi, bv0_hi);
                m01.mac(av0_hi, bv1_hi);
                m10.mac(av1_hi, bv0_hi);
                m11.mac(av1_hi, bv1_hi);
            }

            aie::store_v(c00, m00.template to_vector<int16_t>(0));
            aie::store_v(c01, m01.template to_vector<int16_t>(0));
            aie::store_v(c10, m10.template to_vector<int16_t>(0));
            aie::store_v(c11, m11.template to_vector<int16_t>(0));
        }
    }
}

} // extern "C"
