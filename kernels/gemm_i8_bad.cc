// gemm_i8_bad.cc — Deliberately un-pipelined 1-accumulator INT8 GEMM microkernel.
// Computes the EXACT same C[128x128] += A[128x32] * B[32x128] math as gemm_i8_opt.cc,
// but uses a single accumulator with unrolling & software pipelining disabled so the
// AIE2P exposed pipeline emits heavy RAW-hazard and branch-delay NOP bubbles.
#include <aie_api/aie.hpp>
#include <cstdint>

extern "C" {

void zero_c_i16(int16_t *__restrict C) {
    const aie::vector<int16_t, 32> z = aie::zeros<int16_t, 32>();
    for (int i = 0; i < 128 * 128; i += 32) {
        aie::store_v(C + i, z);
    }
}

void gemm_i8_bad(const int8_t *__restrict A,
                 const int8_t *__restrict B,
                 int16_t *__restrict C) {
    using MM = aie::mmul<8, 8, 8, int8, int8>;
    for (int g = 0; g < 16; g++) {
        for (int h = 0; h < 16; h++) {
            int16_t *__restrict cp = C + (g * 16 + h) * 64;
            const int8_t *__restrict ap = A + (g * 4) * 64;
            const int8_t *__restrict bp = B + (h * 4) * 64;

            MM m(aie::load_v<64>(cp));
            #pragma clang loop unroll(disable)
            #pragma clang loop pipeline(disable)
            for (int s = 0; s < 4; s++) {
                const aie::vector<int8, 64> av = aie::load_v<64>(ap + s * 64);
                const aie::vector<int8, 64> bv = aie::load_v<64>(bp + s * 64);
                m.mac(av, bv);
            }
            aie::store_v(cp, m.template to_vector<int16_t>(0));
        }
    }
}

} // extern "C"
