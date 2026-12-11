// Microbenchmark of the MoE combine read in hc_prep: per token, acc[2048] += sum_k w_k * row_k (8 rows).
// Variants: BF16 rows (4,096 B), BFP16 rows (2,304 B) decoded then FMA, BFP16 rows with the weight folded in the scale.
#include <immintrin.h>
#include <omp.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static constexpr int D = 2048, K = 8;
static constexpr size_t RB = 64 * 36, RH = 4096;
static float LUT[256];

static inline __m512 bf16_load16(const uint16_t * s) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *) s)), 16));
}
static inline __m512 decode16(const uint8_t * b0, const uint8_t * b1) {
    __m128i m16 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *) (b0 + 1)), _mm_loadl_epi64((const __m128i *) (b1 + 1)));
    __m512 vf = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(m16));
    __m512 sc = _mm512_mask_broadcastss_ps(_mm512_set1_ps(LUT[b0[0]]), 0xFF00u, _mm_set_ss(LUT[b1[0]]));
    return _mm512_mul_ps(vf, sc);
}
static inline __m512 fmadd16(__m512 acc, const uint8_t * b0, const uint8_t * b1, float wk) {
    __m128i m16 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *) (b0 + 1)), _mm_loadl_epi64((const __m128i *) (b1 + 1)));
    __m512 vf = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(m16));
    __m512 sc = _mm512_mask_broadcastss_ps(_mm512_set1_ps(wk * LUT[b0[0]]), 0xFF00u, _mm_set_ss(wk * LUT[b1[0]]));
    return _mm512_fmadd_ps(vf, sc, acc);
}

int main(int argc, char ** argv) {
    const int M = argc > 1 ? atoi(argv[1]) : 21158;
    const int reps = argc > 2 ? atoi(argv[2]) : 5;
    for (int e = 0; e < 256; ++e) LUT[e] = std::ldexp(1.0f, e - 127 - 6);
    const size_t nrow = (size_t) M * K;
    uint8_t * yb = (uint8_t *) aligned_alloc(64, nrow * RB);
    uint16_t * yh = (uint16_t *) aligned_alloc(64, nrow * RH);
    std::vector<float> w((size_t) M * K);
    #pragma omp parallel for schedule(static)
    for (size_t r = 0; r < nrow; ++r) {
        uint8_t * g = yb + r * RB;
        for (size_t i = 0; i < RB; ++i) g[i] = (uint8_t) ((r * 131 + i * 7) & 0x7f);
        for (int gq = 0; gq < 256; ++gq) g[gq * 9] = 120 + (gq & 7);   // block exponents
        for (int d = 0; d < D; ++d) yh[r * D + d] = (uint16_t) (0x3c00 + ((r + d) & 0xff));
    }
    for (size_t i = 0; i < w.size(); ++i) w[i] = 0.1f + 0.01f * (i % 7);
    const int nt = omp_get_max_threads();
    std::vector<float> sink(nt * 16, 0.0f);
    auto run = [&](int mode) {
        double best = 1e9;
        for (int rep = 0; rep < reps; ++rep) {
            // evict: stream through a 256 MB buffer so the rows come from DRAM
            static std::vector<uint8_t> ev(256u << 20, 1);
            volatile uint64_t s = 0; for (size_t i = 0; i < ev.size(); i += 64) s += ev[i];
            auto t0 = std::chrono::steady_clock::now();
            #pragma omp parallel
            {
                alignas(64) float acc[D];
                __m512 keep = _mm512_setzero_ps();
                #pragma omp for schedule(static)
                for (int t = 0; t < M; ++t) {
                    for (int d = 0; d < D; d += 16) _mm512_store_ps(acc + d, _mm512_setzero_ps());
                    const float * ws = w.data() + (size_t) t * K;
                    if (mode == 0) {
                        const uint16_t * y = yh + (size_t) t * K * D;
                        for (int d = 0; d < D; d += 16) {
                            __m512 a = _mm512_load_ps(acc + d);
                            for (int k = 0; k < K; ++k) a = _mm512_fmadd_ps(bf16_load16(y + (size_t) k * D + d), _mm512_set1_ps(ws[k]), a);
                            _mm512_store_ps(acc + d, a);
                        }
                    } else {
                        const uint8_t * y = yb + (size_t) t * K * RB;
                        for (int d = 0; d < D; d += 16) {
                            const size_t o = (size_t) (d >> 5) * 36 + (size_t) ((d >> 4) & 1) * 18;
                            __m512 a = _mm512_load_ps(acc + d);
                            for (int k = 0; k < K; ++k) {
                                const uint8_t * g = y + (size_t) k * RB + o;
                                a = (mode == 1) ? _mm512_fmadd_ps(decode16(g, g + 9), _mm512_set1_ps(ws[k]), a)
                                                : fmadd16(a, g, g + 9, ws[k]);
                            }
                            _mm512_store_ps(acc + d, a);
                        }
                    }
                    keep = _mm512_add_ps(keep, _mm512_load_ps(acc + (t & 127) * 16));
                }
                sink[omp_get_thread_num() * 16] += _mm512_reduce_add_ps(keep);
            }
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (ms < best) best = ms;
        }
        return best;
    };
    const char * nm[3] = {"bf16 rows      ", "bfp16 decode   ", "bfp16 fused fma"};
    const size_t by[3] = {nrow * RH, nrow * RB, nrow * RB};
    for (int mode = 0; mode < 3; ++mode) {
        const double ms = run(mode);
        printf("%s M=%d threads=%d  %7.3f ms  %6.1f MB  %6.1f GB/s\n", nm[mode], M, nt, ms, by[mode] / 1e6, by[mode] / ms / 1e6);
    }
    double s = 0; for (float v : sink) s += v; printf("sink %g\n", s);
    return 0;
}
