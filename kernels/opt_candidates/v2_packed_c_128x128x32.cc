// v2_packed_c_128x128x32.cc — Rewrite v2: Tile-direct linear pointer layout for C & B!
// C layout: [gp 0..7][hp 0..7][sub 0..3 (c00,c01,c10,c11)][8x8 int16] -> single sequential pointer c_ptr!
// B layout: [hp 0..7][s 0..3][sub 0..1 (b0,b1)][8x8 int8] -> single sequential pointer b_ptr!
// Eliminates ALL dual-row pointer tracking (c0_ptr/c1_ptr/b0/b1 -> just c_ptr and b_ptr) so
// Peano's modulo scheduler packs vlda.ups + vldb + vst.srs + vmac cleanly into minimal II!
#include <aie_api/aie.hpp>
#include <cstdint>

extern "C" {

static inline void gemm_v2_impl(
    const int8_t *__restrict A,
    const int8_t *__restrict B,
    int16_t *__restrict C,
    const bool first_k
) {
    using MM = aie::mmul<8, 8, 8, int8, int8>;
    int16_t *__restrict c_ptr = C;
    const int8_t *__restrict a_ptr = A;

    for (int gp = 0; gp < 8; gp++) {
        const aie::vector<int8, 64> a0_0 = aie::load_v<64>(a_ptr + 0);
        const aie::vector<int8, 64> a1_0 = aie::load_v<64>(a_ptr + 64);
        const aie::vector<int8, 64> a0_1 = aie::load_v<64>(a_ptr + 128);
        const aie::vector<int8, 64> a1_1 = aie::load_v<64>(a_ptr + 192);
        const aie::vector<int8, 64> a0_2 = aie::load_v<64>(a_ptr + 256);
        const aie::vector<int8, 64> a1_2 = aie::load_v<64>(a_ptr + 320);
        const aie::vector<int8, 64> a0_3 = aie::load_v<64>(a_ptr + 384);
        const aie::vector<int8, 64> a1_3 = aie::load_v<64>(a_ptr + 448);
        a_ptr += 512;

        const int8_t *__restrict b_ptr = B;
        for (int hp = 0; hp < 8; hp++)
            chess_prepare_for_pipelining
            chess_loop_range(8, 8)
        {
            MM m00, m01, m10, m11;
            const aie::vector<int8, 64> b0_0 = aie::load_v<64>(b_ptr + 0);
            const aie::vector<int8, 64> b1_0 = aie::load_v<64>(b_ptr + 64);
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

            const aie::vector<int8, 64> b0_1 = aie::load_v<64>(b_ptr + 128);
            const aie::vector<int8, 64> b1_1 = aie::load_v<64>(b_ptr + 192);
            m00.mac(a0_1, b0_1);
            m01.mac(a0_1, b1_1);
            m10.mac(a1_1, b0_1);
            m11.mac(a1_1, b1_1);

            const aie::vector<int8, 64> b0_2 = aie::load_v<64>(b_ptr + 256);
            const aie::vector<int8, 64> b1_2 = aie::load_v<64>(b_ptr + 320);
            m00.mac(a0_2, b0_2);
            m01.mac(a0_2, b1_2);
            m10.mac(a1_2, b0_2);
            m11.mac(a1_2, b1_2);

            const aie::vector<int8, 64> b0_3 = aie::load_v<64>(b_ptr + 384);
            const aie::vector<int8, 64> b1_3 = aie::load_v<64>(b_ptr + 448);
            m00.mac(a0_3, b0_3);
            m01.mac(a0_3, b1_3);
            m10.mac(a1_3, b0_3);
            m11.mac(a1_3, b1_3);

            aie::store_v(c_ptr + 0,   m00.template to_vector<int16_t>(0));
            aie::store_v(c_ptr + 64,  m01.template to_vector<int16_t>(0));
            aie::store_v(c_ptr + 128, m10.template to_vector<int16_t>(0));
            aie::store_v(c_ptr + 192, m11.template to_vector<int16_t>(0));

            b_ptr += 512;
            c_ptr += 256;
        }
    }
}

void gemm_v2_first(const int8_t *__restrict A, const int8_t *__restrict B, int16_t *__restrict C) {
    gemm_v2_impl(A, B, C, true);
}

void gemm_v2_acc(const int8_t *__restrict A, const int8_t *__restrict B, int16_t *__restrict C) {
    gemm_v2_impl(A, B, C, false);
}

} // extern "C"
