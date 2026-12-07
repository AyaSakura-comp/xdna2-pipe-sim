// v11_w4a8_96x96x128_z8.cc — Round-2 Co-Designed Super-Kernel (W4A8 96x96x128)!
// Guided directly by Round-1 Simulator + EventPC Trace:
//   1. Unpeeled 8x (sp=0..7) II=8 hardware ZLOOP in `_acc` -> 64 consecutive VMACs per C load/store!
//   2. Explicit `b_scratch` 4th arg pinned to `mem_bank=3` via IRON `Buffer(..., mem_bank=3)` so
//      A (bank 1/2) and b_scratch (bank 3) NEVER collide -> eliminates R4_V10's 7,264c MEMORY_STALL!
//   3. Hoisted INT4->INT8 unpack (once per hp, reused 6x across gp=0..5).
#include <aie_api/aie.hpp>
#include <cstdint>

extern "C" {

void gemm_v11_w4_first(
    const int8_t *__restrict A,
    const uint8_t *__restrict B_i4,
    int16_t *__restrict C,
    int8_t *__restrict b_scratch
) {
    using MM = aie::mmul<8, 8, 8, int8, int8>;
    auto c_it = aie::begin_vector<64>(C);

    for (int hp = 0; hp < 6; hp++) {
        const uint8_t *__restrict b_in = B_i4 + hp * 1024;
        for (int u = 0; u < 16; u++)
            chess_prepare_for_pipelining
            chess_loop_range(16, 16)
        {
            aie::store_v(b_scratch + u * 128,
                         aie::unpack(aie::load_v<128>(reinterpret_cast<const int4 *>(b_in + u * 64))));
        }

        const int8_t *__restrict a_gp = A;
        for (int gp = 0; gp < 6; gp++) {
            auto ap = aie::begin_vector<64>(a_gp);
            auto bp = aie::begin_vector<64>(b_scratch);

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
            a_gp += 2048;
        }
    }
}

void gemm_v11_w4_acc(
    const int8_t *__restrict A,
    const uint8_t *__restrict B_i4,
    int16_t *__restrict C,
    int8_t *__restrict b_scratch
) {
    using MM = aie::mmul<8, 8, 8, int8, int8>;
    auto c_it = aie::begin_vector<64>(C);

    for (int hp = 0; hp < 6; hp++) {
        const uint8_t *__restrict b_in = B_i4 + hp * 1024;
        for (int u = 0; u < 16; u++)
            chess_prepare_for_pipelining
            chess_loop_range(16, 16)
        {
            aie::store_v(b_scratch + u * 128,
                         aie::unpack(aie::load_v<128>(reinterpret_cast<const int4 *>(b_in + u * 64))));
        }

        const int8_t *__restrict a_gp = A;
        for (int gp = 0; gp < 6; gp++) {
            auto ap = aie::begin_vector<64>(a_gp);
            auto bp = aie::begin_vector<64>(b_scratch);
            auto cr = c_it;

            MM m00(*cr++);
            MM m01(*cr++);
            MM m10(*cr++);
            MM m11(*cr++);

            // ALL 8 pairs (16 k-steps = 64 VMACs!) INSIDE the II=8 hardware ZLOOP! Zero peeling!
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
            a_gp += 2048;
        }
    }
}

} // extern "C"
