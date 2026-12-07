// elem_stream.cc — Streaming bf16 elementwise mul+add kernel (pure DMA/Stream-bound regime).
// Computes y[i] = x[i] * w[i] + w[i] for TILE_ELEMS=2048 bf16 values (4096 B per core).
// Software-pipelined 2x unroll keeps core active cycles well below the 3-core-per-col
// 12 KB stream time (3072 cyc) so the pipeline is strictly Shim/Stream DMA-bound.
#include <aie_api/aie.hpp>

#ifndef TILE_ELEMS
#define TILE_ELEMS 2048
#endif

extern "C" {

void elem_mul_add_bf16(const bfloat16 *__restrict x,
                       const bfloat16 *__restrict w,
                       bfloat16 *__restrict y) {
    aie::set_rounding(aie::rounding_mode::conv_even);
    for (int i = 0; i < TILE_ELEMS; i += 64) {
        const aie::vector<bfloat16, 32> vx0 = aie::load_v<32>(x + i);
        const aie::vector<bfloat16, 32> vw0 = aie::load_v<32>(w + i);
        const aie::vector<bfloat16, 32> vx1 = aie::load_v<32>(x + i + 32);
        const aie::vector<bfloat16, 32> vw1 = aie::load_v<32>(w + i + 32);
        const aie::vector<bfloat16, 32> p0 = aie::mul(vx0, vw0).to_vector<bfloat16>();
        const aie::vector<bfloat16, 32> p1 = aie::mul(vx1, vw1).to_vector<bfloat16>();
        aie::store_v(y + i, aie::add(p0, vw0));
        aie::store_v(y + i + 32, aie::add(p1, vw1));
    }
}

} // extern "C"
