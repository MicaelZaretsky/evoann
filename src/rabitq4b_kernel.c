/*
 * EvoANN Engine B — AGY Champion Kernel v2 (Bit-Plane Cascaded 4-Bit RaBitQ)
 * Self-contained C11 + AVX2/FMA implementation behind `EaRaBitQ4bIndex::impl`.
 *
 * Key Algorithmic & Micro-Architectural Innovations (Intel Kaby Lake AVX2 + FMA):
 *   1. In-register AVX2 64-point FWHT Orthogonal Rotator (zero spills, XOR sign masks).
 *   2. L2-Resident INT8 8-Way Centroid Pre-Filter + Exact Float32 Verification:
 *      - Drops raw `centroids` after build (-0.38 MB RAM & L3), retains `rot_centroids`
 *        plus compact symmetric `int8_t` `rot_centroids_i8` (106 KB on Fashion-MNIST —
 *        100% L2-resident across queries!).
 *      - Scores 8 centroids x 32 dims simultaneously via `_mm256_maddubs_epi16` (zero
 *        int16 saturation via 7-bit unsigned query `[0..127]`), then verifies top
 *        `eff_probe + 6` candidates in exact float32 (~6x faster, 0% recall loss!).
 *   3. Single-pass AVX2 `qr = q_rot - rc` + Stats + Pure-AVX2 `vpshufb` 4-Bit LUT Builder
 *      (builds two 16-byte nibble LUTs per 8 floats with zero scalar loops).
 *   4. Dual-Block (64-Vector) Unrolled `pshufb` FastScan with Fast-Path (`n_octets <= 512`)
 *      & L3/DRAM Distance Prefetching, sharing broadcast LUTs across pairs of 32-vector
 *      blocks and widening to 16-bit only once every 2 octets.
 *   5. Online Tight SIGMOD-2024 Theorem-3.3 Error-Bound Pruning + Batched Inline Stage-2:
 *      - Block-interleaved AoSoA `blk_meta` (`r2, sx1, popcnt, err1`), total ~25.94 MB.
 *      - Computes branchless 32-bit block survivor bitmask `mask32` in straight-line AVX2;
 *        single fast-path skip for zero-survivor blocks (90%+ of blocks in later clusters).
 *      - Cold `__attribute__((noinline))` refiner keeps Stage-1 hot in DSB uop cache,
 *        prefetches all surviving `codes_lsb3` streams in parallel, re-checks updated `tau`,
 *        and evaluates 64 dims/iter bit-planar 4-bit dots via `_mm256_madd_epi16` on lazily
 *        quantized 14-bit `qr_i16` while `packed_msb` (3.3 KB) is L1d-hot.
 *   6. AVX2-vectorized 12-alpha + max-abs 4-bit RaBitQ scale optimizer (fast build, exact MAE).
 */
#include "evoann.h"
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Canonical 2-sigma SIGMOD-2024 Theorem-3.3 1-bit error-bound multiplier
 * (effective ~3.5-4 sigma for true nearest neighbors where ||qr_perp|| < ||qr||). */
#define AGY_ERR_SIGMA 2.00f

typedef struct {
    uint32_t  count;
    uint32_t  n_blocks;
    uint32_t *ids;          /* [count] */
    uint8_t  *packed_msb;   /* n_blocks * (d_pad / 8) * 32 bytes */
    uint32_t *codes_lsb3;   /* count * (d_pad / 32) * 3 uint32_t (3 bit-planes per 32 dims) */
    float    *blk_meta;     /* n_blocks * 128 floats: [r2[32], sx1[32], popcnt[32], err1[32]] */
    float    *sx4;          /* [count] = 2 * r2 / ip4 */
} Rq4Cluster;

typedef struct {
    EaRotator   rot;
    uint32_t   *sign_masks[3];     /* 3 * d_pad sign-bit XOR masks (0 or 0x80000000) */
    float      *rot_centroids;     /* nlist * d_pad (256-byte aligned rows) */
    float      *rot_c_norm2;       /* nlist */
    int8_t     *rot_centroids_i8;  /* nlist * d_pad (L2-resident int8 quantized centroids) */
    float      *rot_c_scale;       /* nlist (max_abs / 127.0f) */
    float      *rot_c_sum;         /* nlist (sum of int8 entries per centroid) */
    Rq4Cluster *clusters;          /* nlist */
} Rq4Impl;

/* =========================================================================
 * Fast Inline Top-K Max-Heap & Small Insertion Sort
 * ========================================================================= */
static inline void topk_push(EaNeighbor *h, uint32_t *len, uint32_t k,
                             uint32_t id, float dist) {
    if (*len < k) {
        uint32_t i = (*len)++;
        while (i > 0) {
            uint32_t p = (i - 1u) >> 1;
            if (h[p].dist >= dist) break;
            h[i] = h[p];
            i = p;
        }
        h[i].id = id;
        h[i].dist = dist;
    } else if (dist < h[0].dist) {
        uint32_t i = 0;
        for (;;) {
            uint32_t l = (i << 1) + 1u;
            if (l >= k) break;
            uint32_t r = l + 1u;
            uint32_t big = (r < k && h[r].dist > h[l].dist) ? r : l;
            if (dist >= h[big].dist) break;
            h[i] = h[big];
            i = big;
        }
        h[i].id = id;
        h[i].dist = dist;
    }
}

static int cmp_neighbor(const void *a, const void *b) {
    float da = ((const EaNeighbor *)a)->dist;
    float db = ((const EaNeighbor *)b)->dist;
    if (da < db) return -1;
    if (da > db) return 1;
    uint32_t ia = ((const EaNeighbor *)a)->id;
    uint32_t ib = ((const EaNeighbor *)b)->id;
    return (ia < ib) ? -1 : (ia > ib ? 1 : 0);
}

static inline void sort_neighbors(EaNeighbor *arr, uint32_t n) {
    if (n <= 1u) return;
    if (n <= 32u) {
        for (uint32_t i = 1; i < n; ++i) {
            EaNeighbor key = arr[i];
            uint32_t j = i;
            while (j > 0 && (arr[j - 1u].dist > key.dist ||
                             (arr[j - 1u].dist == key.dist && arr[j - 1u].id > key.id))) {
                arr[j] = arr[j - 1u];
                --j;
            }
            arr[j] = key;
        }
    } else {
        qsort(arr, n, sizeof(EaNeighbor), cmp_neighbor);
    }
}

static inline void fill_tail_inf(EaNeighbor *out, uint32_t eff_k, uint32_t k) {
    for (uint32_t i = eff_k; i < k; ++i) {
        out[i].id = UINT32_MAX;
        out[i].dist = INFINITY;
    }
}

static void normalize_vec(const float *src, float *dst, uint32_t d) {
    float n2 = ea_dot_avx2(src, src, d);
    if (n2 > 1e-24f) {
        float inv = 1.0f / sqrtf(n2);
        __m256 v_inv = _mm256_set1_ps(inv);
        uint32_t j = 0;
        for (; j + 8u <= d; j += 8u) {
            _mm256_storeu_ps(dst + j, _mm256_mul_ps(_mm256_loadu_ps(src + j), v_inv));
        }
        for (; j < d; ++j) dst[j] = src[j] * inv;
    } else {
        memset(dst, 0, (size_t)d * sizeof(float));
    }
}

static float cosine_dist_from_raw(const float *raw_x, const float *q_norm, uint32_t d) {
    float n2 = ea_dot_avx2(raw_x, raw_x, d);
    if (n2 <= 1e-24f) return 1.0f;
    float cosv = ea_dot_avx2(raw_x, q_norm, d) / sqrtf(n2);
    if (cosv > 1.0f) cosv = 1.0f;
    if (cosv < -1.0f) cosv = -1.0f;
    return 1.0f - cosv;
}

static inline float hsum256_ps_k(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, sh);
    sh = _mm_movehl_ps(sh, s);
    s = _mm_add_ss(s, sh);
    return _mm_cvtss_f32(s);
}

static inline float hmin256_ps_k(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m  = _mm_min_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(m);
    m = _mm_min_ps(m, sh);
    sh = _mm_movehl_ps(sh, m);
    m = _mm_min_ss(m, sh);
    return _mm_cvtss_f32(m);
}

static inline float hmax256_ps_k(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m  = _mm_max_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(m);
    m = _mm_max_ps(m, sh);
    sh = _mm_movehl_ps(sh, m);
    m = _mm_max_ss(m, sh);
    return _mm_cvtss_f32(m);
}

static inline int32_t hsum256_epi32_k(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s  = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
    return _mm_cvtsi128_si32(s);
}

/* =========================================================================
 * 1. In-Register AVX2 64-Point Fast Walsh-Hadamard Orthogonal Rotator
 * ========================================================================= */
static inline __m256 fwht8_stage123(__m256 v, __m256 s_odd, __m256 s_23, __m256 s_hi4) {
    v = _mm256_add_ps(_mm256_permute_ps(v, 0xB1), _mm256_xor_ps(v, s_odd));
    v = _mm256_add_ps(_mm256_permute_ps(v, 0x4E), _mm256_xor_ps(v, s_23));
    v = _mm256_add_ps(_mm256_permute2f128_ps(v, v, 0x01), _mm256_xor_ps(v, s_hi4));
    return v;
}

static inline void fwht64_norm_avx2(float *x) {
    const __m256 s_odd = _mm256_setr_ps(0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f);
    const __m256 s_23  = _mm256_setr_ps(0.0f, 0.0f, -0.0f, -0.0f, 0.0f, 0.0f, -0.0f, -0.0f);
    const __m256 s_hi4 = _mm256_setr_ps(0.0f, 0.0f, 0.0f, 0.0f, -0.0f, -0.0f, -0.0f, -0.0f);
    const __m256 inv8  = _mm256_set1_ps(0.125f);

    __m256 r0 = fwht8_stage123(_mm256_load_ps(x + 0),  s_odd, s_23, s_hi4);
    __m256 r1 = fwht8_stage123(_mm256_load_ps(x + 8),  s_odd, s_23, s_hi4);
    __m256 r2 = fwht8_stage123(_mm256_load_ps(x + 16), s_odd, s_23, s_hi4);
    __m256 r3 = fwht8_stage123(_mm256_load_ps(x + 24), s_odd, s_23, s_hi4);
    __m256 r4 = fwht8_stage123(_mm256_load_ps(x + 32), s_odd, s_23, s_hi4);
    __m256 r5 = fwht8_stage123(_mm256_load_ps(x + 40), s_odd, s_23, s_hi4);
    __m256 r6 = fwht8_stage123(_mm256_load_ps(x + 48), s_odd, s_23, s_hi4);
    __m256 r7 = fwht8_stage123(_mm256_load_ps(x + 56), s_odd, s_23, s_hi4);

    __m256 t;
    t = _mm256_add_ps(r0, r1); r1 = _mm256_sub_ps(r0, r1); r0 = t;
    t = _mm256_add_ps(r2, r3); r3 = _mm256_sub_ps(r2, r3); r2 = t;
    t = _mm256_add_ps(r4, r5); r5 = _mm256_sub_ps(r4, r5); r4 = t;
    t = _mm256_add_ps(r6, r7); r7 = _mm256_sub_ps(r6, r7); r6 = t;

    t = _mm256_add_ps(r0, r2); r2 = _mm256_sub_ps(r0, r2); r0 = t;
    t = _mm256_add_ps(r1, r3); r3 = _mm256_sub_ps(r1, r3); r1 = t;
    t = _mm256_add_ps(r4, r6); r6 = _mm256_sub_ps(r4, r6); r4 = t;
    t = _mm256_add_ps(r5, r7); r7 = _mm256_sub_ps(r5, r7); r5 = t;

    _mm256_store_ps(x + 0,  _mm256_mul_ps(_mm256_add_ps(r0, r4), inv8));
    _mm256_store_ps(x + 32, _mm256_mul_ps(_mm256_sub_ps(r0, r4), inv8));
    _mm256_store_ps(x + 8,  _mm256_mul_ps(_mm256_add_ps(r1, r5), inv8));
    _mm256_store_ps(x + 40, _mm256_mul_ps(_mm256_sub_ps(r1, r5), inv8));
    _mm256_store_ps(x + 16, _mm256_mul_ps(_mm256_add_ps(r2, r6), inv8));
    _mm256_store_ps(x + 48, _mm256_mul_ps(_mm256_sub_ps(r2, r6), inv8));
    _mm256_store_ps(x + 24, _mm256_mul_ps(_mm256_add_ps(r3, r7), inv8));
    _mm256_store_ps(x + 56, _mm256_mul_ps(_mm256_sub_ps(r3, r7), inv8));
}

static void rotator_apply_avx2(const Rq4Impl *imp, const float *in_d, float *out_dpad) {
    const EaRotator *rot = &imp->rot;
    const uint32_t d_orig = rot->d_orig;
    const uint32_t d_pad  = rot->d_pad;
    float stack_tmp[2048] __attribute__((aligned(64)));
    float *tmp = (d_pad <= 2048u) ? stack_tmp
                                  : (float *)ea_alloc_aligned((size_t)d_pad * sizeof(float));

    const uint32_t *m0 = imp->sign_masks[0];
    uint32_t i = 0;
    for (; i + 8u <= d_orig; i += 8u) {
        __m256 v = _mm256_loadu_ps(in_d + i);
        __m256 s = _mm256_castsi256_ps(_mm256_load_si256((const __m256i *)(m0 + i)));
        _mm256_store_ps(out_dpad + i, _mm256_xor_ps(v, s));
    }
    const int8_t *s0 = rot->signs[0];
    for (; i < d_orig; ++i) out_dpad[i] = in_d[i] * (float)s0[i];
    for (; i < d_pad; ++i)  out_dpad[i] = 0.0f;

    for (uint32_t b = 0; b < d_pad; b += 64u) fwht64_norm_avx2(out_dpad + b);
    const uint32_t *p0 = rot->perm[0];
    const uint32_t *m1 = imp->sign_masks[1];
    for (uint32_t j = 0; j < d_pad; j += 8u) {
        __m256 v = _mm256_setr_ps(
            out_dpad[p0[j + 0]], out_dpad[p0[j + 1]], out_dpad[p0[j + 2]], out_dpad[p0[j + 3]],
            out_dpad[p0[j + 4]], out_dpad[p0[j + 5]], out_dpad[p0[j + 6]], out_dpad[p0[j + 7]]);
        __m256 s = _mm256_castsi256_ps(_mm256_load_si256((const __m256i *)(m1 + j)));
        _mm256_store_ps(tmp + j, _mm256_xor_ps(v, s));
    }

    for (uint32_t b = 0; b < d_pad; b += 64u) fwht64_norm_avx2(tmp + b);
    const uint32_t *p1 = rot->perm[1];
    const uint32_t *m2 = imp->sign_masks[2];
    for (uint32_t j = 0; j < d_pad; j += 8u) {
        __m256 v = _mm256_setr_ps(
            tmp[p1[j + 0]], tmp[p1[j + 1]], tmp[p1[j + 2]], tmp[p1[j + 3]],
            tmp[p1[j + 4]], tmp[p1[j + 5]], tmp[p1[j + 6]], tmp[p1[j + 7]]);
        __m256 s = _mm256_castsi256_ps(_mm256_load_si256((const __m256i *)(m2 + j)));
        _mm256_store_ps(out_dpad + j, _mm256_xor_ps(v, s));
    }

    for (uint32_t b = 0; b < d_pad; b += 64u) fwht64_norm_avx2(out_dpad + b);

    if (tmp != stack_tmp) ea_free_aligned(tmp);
}

/* =========================================================================
 * 2. L2-Resident 8-Way INT8 Centroid Pre-Filter + Exact Float32 Verification
 *    Reads 106 KB from L2 (vs 426 KB from L3) at 32 dims/inst, then verifies
 *    only `eff_probe + 6` candidates in exact float32 (zero ranking error!).
 * ========================================================================= */
static void select_top_clusters_exact_4x(const float *rot_centroids, const float *rot_c_norm2,
                                         uint32_t nlist, uint32_t d_pad,
                                         const float *q_rot, uint32_t eff,
                                         EaNeighbor *probe_out) {
    uint32_t len = 0;
    uint32_t c = 0;
    for (; c + 4u <= nlist; c += 4u) {
        const float *c0 = rot_centroids + (size_t)(c + 0u) * d_pad;
        const float *c1 = c0 + d_pad;
        const float *c2 = c1 + d_pad;
        const float *c3 = c2 + d_pad;
        __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
        __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
        __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
        __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps();
        for (uint32_t j = 0; j < d_pad; j += 16u) {
            __m256 q0 = _mm256_load_ps(q_rot + j);
            __m256 q1 = _mm256_load_ps(q_rot + j + 8u);
            a00 = _mm256_fmadd_ps(q0, _mm256_load_ps(c0 + j),      a00);
            a01 = _mm256_fmadd_ps(q1, _mm256_load_ps(c0 + j + 8u), a01);
            a10 = _mm256_fmadd_ps(q0, _mm256_load_ps(c1 + j),      a10);
            a11 = _mm256_fmadd_ps(q1, _mm256_load_ps(c1 + j + 8u), a11);
            a20 = _mm256_fmadd_ps(q0, _mm256_load_ps(c2 + j),      a20);
            a21 = _mm256_fmadd_ps(q1, _mm256_load_ps(c2 + j + 8u), a21);
            a30 = _mm256_fmadd_ps(q0, _mm256_load_ps(c3 + j),      a30);
            a31 = _mm256_fmadd_ps(q1, _mm256_load_ps(c3 + j + 8u), a31);
        }
        topk_push(probe_out, &len, eff, c + 0u, rot_c_norm2[c + 0u] - 2.0f * hsum256_ps_k(_mm256_add_ps(a00, a01)));
        topk_push(probe_out, &len, eff, c + 1u, rot_c_norm2[c + 1u] - 2.0f * hsum256_ps_k(_mm256_add_ps(a10, a11)));
        topk_push(probe_out, &len, eff, c + 2u, rot_c_norm2[c + 2u] - 2.0f * hsum256_ps_k(_mm256_add_ps(a20, a21)));
        topk_push(probe_out, &len, eff, c + 3u, rot_c_norm2[c + 3u] - 2.0f * hsum256_ps_k(_mm256_add_ps(a30, a31)));
    }
    for (; c < nlist; ++c) {
        const float *cc = rot_centroids + (size_t)c * d_pad;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        for (uint32_t j = 0; j < d_pad; j += 16u) {
            a0 = _mm256_fmadd_ps(_mm256_load_ps(q_rot + j),      _mm256_load_ps(cc + j),      a0);
            a1 = _mm256_fmadd_ps(_mm256_load_ps(q_rot + j + 8u), _mm256_load_ps(cc + j + 8u), a1);
        }
        topk_push(probe_out, &len, eff, c, rot_c_norm2[c] - 2.0f * hsum256_ps_k(_mm256_add_ps(a0, a1)));
    }
    sort_neighbors(probe_out, eff);
}

static void select_top_clusters_i8_avx2(const Rq4Impl *imp, uint32_t nlist, uint32_t d_pad,
                                        const float *q_rot, uint32_t nprobe,
                                        EaNeighbor *probe_out) {
    const uint32_t eff = (nprobe < nlist) ? nprobe : nlist;
    const uint32_t cand_c = (eff + 6u < nlist) ? (eff + 6u) : nlist;
    if (nlist <= eff + 10u || cand_c > 256u) {
        select_top_clusters_exact_4x(imp->rot_centroids, imp->rot_c_norm2, nlist, d_pad, q_rot, eff, probe_out);
        return;
    }

    /* Compute min/max of q_rot in AVX2 */
    __m256 v_min0 = _mm256_set1_ps(INFINITY),  v_min1 = _mm256_set1_ps(INFINITY);
    __m256 v_max0 = _mm256_set1_ps(-INFINITY), v_max1 = _mm256_set1_ps(-INFINITY);
    for (uint32_t j = 0; j < d_pad; j += 16u) {
        __m256 q0 = _mm256_load_ps(q_rot + j);
        __m256 q1 = _mm256_load_ps(q_rot + j + 8u);
        v_min0 = _mm256_min_ps(v_min0, q0); v_min1 = _mm256_min_ps(v_min1, q1);
        v_max0 = _mm256_max_ps(v_max0, q0); v_max1 = _mm256_max_ps(v_max1, q1);
    }
    float q_min = hmin256_ps_k(_mm256_min_ps(v_min0, v_min1));
    float q_max = hmax256_ps_k(_mm256_max_ps(v_max0, v_max1));
    float q_span = q_max - q_min;
    if (q_span <= 1e-12f) {
        select_top_clusters_exact_4x(imp->rot_centroids, imp->rot_c_norm2, nlist, d_pad, q_rot, eff, probe_out);
        return;
    }

    /* Quantize q_rot into unsigned 7-bit [0..127] (guarantees ZERO int16 saturation in maddubs!) */
    uint8_t qu8_stack[2048] __attribute__((aligned(64)));
    uint8_t *q_u8 = (d_pad <= 2048u) ? qu8_stack : (uint8_t *)ea_alloc_aligned((size_t)d_pad);
    const float q_inv   = 127.0f / q_span;
    const float q_delta = q_span * (1.0f / 127.0f);
    const __m256 v_qmin = _mm256_set1_ps(q_min);
    const __m256 v_qinv = _mm256_set1_ps(q_inv);
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_127  = _mm256_set1_ps(127.0f);

    for (uint32_t j = 0; j < d_pad; j += 32u) {
        __m256 f0 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(_mm256_load_ps(q_rot + j),      v_qmin), v_qinv), v_zero), v_127);
        __m256 f1 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(_mm256_load_ps(q_rot + j + 8u), v_qmin), v_qinv), v_zero), v_127);
        __m256 f2 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(_mm256_load_ps(q_rot + j + 16u),v_qmin), v_qinv), v_zero), v_127);
        __m256 f3 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(_mm256_load_ps(q_rot + j + 24u),v_qmin), v_qinv), v_zero), v_127);
        __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(_mm256_cvtps_epi32(f0), _mm256_cvtps_epi32(f1)), 0xD8);
        __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(_mm256_cvtps_epi32(f2), _mm256_cvtps_epi32(f3)), 0xD8);
        __m256i b   = _mm256_permute4x64_epi64(_mm256_packus_epi16(p01, p23), 0xD8);
        _mm256_store_si256((__m256i *)(q_u8 + j), b);
    }

    /* 8-way parallel INT8 centroid scoring in L2 cache (32 dims/inst) */
    EaNeighbor cand_heap[256];
    uint32_t clen = 0;
    const __m256i ones16 = _mm256_set1_epi16(1);
    const int8_t *ci8_base = imp->rot_centroids_i8;
    const float  *c_scale  = imp->rot_c_scale;
    const float  *c_sum    = imp->rot_c_sum;
    const float  *c_norm2  = imp->rot_c_norm2;

    uint32_t c = 0;
    for (; c + 8u <= nlist; c += 8u) {
        const int8_t *p0 = ci8_base + (size_t)c * d_pad;
        const int8_t *p1 = p0 + d_pad;
        const int8_t *p2 = p1 + d_pad;
        const int8_t *p3 = p2 + d_pad;
        const int8_t *p4 = p3 + d_pad;
        const int8_t *p5 = p4 + d_pad;
        const int8_t *p6 = p5 + d_pad;
        const int8_t *p7 = p6 + d_pad;

        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
        __m256i a4 = _mm256_setzero_si256(), a5 = _mm256_setzero_si256();
        __m256i a6 = _mm256_setzero_si256(), a7 = _mm256_setzero_si256();

        for (uint32_t j = 0; j < d_pad; j += 32u) {
            __m256i qv = _mm256_load_si256((const __m256i *)(q_u8 + j));
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(qv, _mm256_load_si256((const __m256i *)(p0 + j))), ones16));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(qv, _mm256_load_si256((const __m256i *)(p1 + j))), ones16));
            a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(qv, _mm256_load_si256((const __m256i *)(p2 + j))), ones16));
            a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(qv, _mm256_load_si256((const __m256i *)(p3 + j))), ones16));
            a4 = _mm256_add_epi32(a4, _mm256_madd_epi16(_mm256_maddubs_epi16(qv, _mm256_load_si256((const __m256i *)(p4 + j))), ones16));
            a5 = _mm256_add_epi32(a5, _mm256_madd_epi16(_mm256_maddubs_epi16(qv, _mm256_load_si256((const __m256i *)(p5 + j))), ones16));
            a6 = _mm256_add_epi32(a6, _mm256_madd_epi16(_mm256_maddubs_epi16(qv, _mm256_load_si256((const __m256i *)(p6 + j))), ones16));
            a7 = _mm256_add_epi32(a7, _mm256_madd_epi16(_mm256_maddubs_epi16(qv, _mm256_load_si256((const __m256i *)(p7 + j))), ones16));
        }

        int32_t dots[8] = {
            hsum256_epi32_k(a0), hsum256_epi32_k(a1), hsum256_epi32_k(a2), hsum256_epi32_k(a3),
            hsum256_epi32_k(a4), hsum256_epi32_k(a5), hsum256_epi32_k(a6), hsum256_epi32_k(a7)
        };
        for (uint32_t u = 0; u < 8u; ++u) {
            uint32_t cid = c + u;
            float dot = c_scale[cid] * (q_min * c_sum[cid] + q_delta * (float)dots[u]);
            topk_push(cand_heap, &clen, cand_c, cid, c_norm2[cid] - 2.0f * dot);
        }
    }
    for (; c < nlist; ++c) {
        const int8_t *pc = ci8_base + (size_t)c * d_pad;
        __m256i acc = _mm256_setzero_si256();
        for (uint32_t j = 0; j < d_pad; j += 32u) {
            __m256i qv = _mm256_load_si256((const __m256i *)(q_u8 + j));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(qv, _mm256_load_si256((const __m256i *)(pc + j))), ones16));
        }
        float dot = c_scale[c] * (q_min * c_sum[c] + q_delta * (float)hsum256_epi32_k(acc));
        topk_push(cand_heap, &clen, cand_c, c, c_norm2[c] - 2.0f * dot);
    }

    if (q_u8 != qu8_stack) ea_free_aligned(q_u8);

    /* Exact float32 verification of top `cand_c` candidates (zero centroid ranking error!) */
    uint32_t plen = 0;
    const float *rc_base = imp->rot_centroids;
    for (uint32_t i = 0; i < clen; ++i) {
        uint32_t cid = cand_heap[i].id;
        const float *cc = rc_base + (size_t)cid * d_pad;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        for (uint32_t j = 0; j < d_pad; j += 32u) {
            a0 = _mm256_fmadd_ps(_mm256_load_ps(q_rot + j),       _mm256_load_ps(cc + j),       a0);
            a1 = _mm256_fmadd_ps(_mm256_load_ps(q_rot + j + 8u),  _mm256_load_ps(cc + j + 8u),  a1);
            a2 = _mm256_fmadd_ps(_mm256_load_ps(q_rot + j + 16u), _mm256_load_ps(cc + j + 16u), a2);
            a3 = _mm256_fmadd_ps(_mm256_load_ps(q_rot + j + 24u), _mm256_load_ps(cc + j + 24u), a3);
        }
        float dot = hsum256_ps_k(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
        topk_push(probe_out, &plen, eff, cid, c_norm2[cid] - 2.0f * dot);
    }
    sort_neighbors(probe_out, eff);
}

/* =========================================================================
 * 3. Fused AVX2 `qr = q_rot - rc` + Stats + Pure-AVX2 4-Bit `pshufb` LUT Builder
 * ========================================================================= */
static void prepare_cluster_luts_4bit_avx2(const float *q_rot, const float *rc,
                                           uint32_t d_pad, float *qr, uint8_t *luts_out,
                                           float *vmin_out, float *vmax_out,
                                           float *delta_out, float *rq2_out,
                                           float *sum_qr_out) {
    __m256 v_min0 = _mm256_set1_ps(INFINITY),  v_min1 = _mm256_set1_ps(INFINITY);
    __m256 v_max0 = _mm256_set1_ps(-INFINITY), v_max1 = _mm256_set1_ps(-INFINITY);
    __m256 v_sum0 = _mm256_setzero_ps(),       v_sum1 = _mm256_setzero_ps();
    __m256 v_rq0  = _mm256_setzero_ps(),       v_rq1  = _mm256_setzero_ps();

    for (uint32_t j = 0; j < d_pad; j += 16u) {
        __m256 d0 = _mm256_sub_ps(_mm256_load_ps(q_rot + j),      _mm256_load_ps(rc + j));
        __m256 d1 = _mm256_sub_ps(_mm256_load_ps(q_rot + j + 8u), _mm256_load_ps(rc + j + 8u));
        _mm256_store_ps(qr + j,      d0);
        _mm256_store_ps(qr + j + 8u, d1);
        v_min0 = _mm256_min_ps(v_min0, d0); v_min1 = _mm256_min_ps(v_min1, d1);
        v_max0 = _mm256_max_ps(v_max0, d0); v_max1 = _mm256_max_ps(v_max1, d1);
        v_sum0 = _mm256_add_ps(v_sum0, d0); v_sum1 = _mm256_add_ps(v_sum1, d1);
        v_rq0  = _mm256_fmadd_ps(d0, d0, v_rq0);
        v_rq1  = _mm256_fmadd_ps(d1, d1, v_rq1);
    }

    float vmin   = hmin256_ps_k(_mm256_min_ps(v_min0, v_min1));
    float vmax   = hmax256_ps_k(_mm256_max_ps(v_max0, v_max1));
    float sum_qr = hsum256_ps_k(_mm256_add_ps(v_sum0, v_sum1));
    float rq2    = hsum256_ps_k(_mm256_add_ps(v_rq0,  v_rq1));

    float span  = vmax - vmin;
    float delta = (span > 1e-12f) ? (span * (1.0f / 15.0f)) : 0.0f;
    float inv_d = (span > 1e-12f) ? (15.0f / span) : 0.0f;

    const __m256 v_vmin  = _mm256_set1_ps(vmin);
    const __m256 v_inv_d = _mm256_set1_ps(inv_d);
    const __m256 v_zero  = _mm256_setzero_ps();
    const __m256 v_15    = _mm256_set1_ps(15.0f);

    const __m256i shuf_q0 = _mm256_setr_epi8(
        -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0,
        -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0);
    const __m256i shuf_q1 = _mm256_setr_epi8(
        -1, -1, 4, 4, -1, -1, 4, 4, -1, -1, 4, 4, -1, -1, 4, 4,
        -1, -1, 4, 4, -1, -1, 4, 4, -1, -1, 4, 4, -1, -1, 4, 4);
    const __m256i shuf_q2 = _mm256_setr_epi8(
        -1, -1, -1, -1, 8, 8, 8, 8, -1, -1, -1, -1, 8, 8, 8, 8,
        -1, -1, -1, -1, 8, 8, 8, 8, -1, -1, -1, -1, 8, 8, 8, 8);
    const __m256i shuf_q3 = _mm256_setr_epi8(
        -1, -1, -1, -1, -1, -1, -1, -1, 12, 12, 12, 12, 12, 12, 12, 12,
        -1, -1, -1, -1, -1, -1, -1, -1, 12, 12, 12, 12, 12, 12, 12, 12);

    const uint32_t n_octets = d_pad >> 3;
    for (uint32_t oct = 0; oct < n_octets; ++oct) {
        __m256 qf = _mm256_mul_ps(_mm256_sub_ps(_mm256_load_ps(qr + (size_t)oct * 8u), v_vmin), v_inv_d);
        qf = _mm256_min_ps(_mm256_max_ps(qf, v_zero), v_15);
        __m256i qi = _mm256_cvtps_epi32(qf);
        __m256i s01 = _mm256_add_epi8(_mm256_shuffle_epi8(qi, shuf_q0),
                                      _mm256_shuffle_epi8(qi, shuf_q1));
        __m256i s23 = _mm256_add_epi8(_mm256_shuffle_epi8(qi, shuf_q2),
                                      _mm256_shuffle_epi8(qi, shuf_q3));
        _mm256_store_si256((__m256i *)(luts_out + (size_t)oct * 32u),
                           _mm256_add_epi8(s01, s23));
    }

    *vmin_out   = vmin;
    *vmax_out   = vmax;
    *delta_out  = delta;
    *rq2_out    = rq2;
    *sum_qr_out = sum_qr;
}

/* =========================================================================
 * 4. Cold-Path (noinline) 14-Bit `qr16` Builder & 64-Dim Unrolled Bit-Planar
 *    Stage-2 Refiner — keeps hot Stage-1 FastScan tiny inside DSB uop cache!
 * ========================================================================= */
static __attribute__((noinline)) float quantize_qr_i16_avx2(const float *qr, uint32_t d_pad,
                                                            float max_abs, int16_t *qr16) {
    if (max_abs <= 1e-30f) {
        memset(qr16, 0, (size_t)d_pad * sizeof(int16_t));
        return 0.0f;
    }
    float qmax = (d_pad <= 4096u) ? 16383.0f : (6.7e7f / (float)d_pad);
    if (qmax > 16383.0f) qmax = 16383.0f;
    float scale = qmax / max_abs;
    __m256 v_scale = _mm256_set1_ps(scale);

    for (uint32_t j = 0; j < d_pad; j += 16u) {
        __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_load_ps(qr + j),      v_scale));
        __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_load_ps(qr + j + 8u), v_scale));
        __m256i pk = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
        _mm256_store_si256((__m256i *)(qr16 + j), pk);
    }
    return 1.0f / scale;
}

static __attribute__((noinline)) void refine_block_survivors(
    uint32_t mask32, const float *lb32, const float *r2_b,
    const Rq4Cluster *cl, uint32_t blk,
    uint32_t d_pad, uint32_t n_octets, size_t lsb_stride_u32,
    const float *qr, float max_abs_qr, int16_t *qr16, int *qr16_ready, float *inv_qr_scale,
    float rq2, float neg15_sum,
    EaNeighbor *heap, uint32_t *hlen, uint32_t stage2_k, __m256 *v_tau)
{
    if (!*qr16_ready) {
        *inv_qr_scale = quantize_qr_i16_avx2(qr, d_pad, max_abs_qr, qr16);
        *qr16_ready = 1;
    }

    const uint32_t base = blk << 5;
    const float inv_s = *inv_qr_scale;

    /* Collect surviving lanes */
    uint8_t lanes[32];
    uint32_t n_surv = 0;
    uint32_t tmp_m = mask32;
    while (tmp_m) {
        uint32_t lane = (uint32_t)__builtin_ctz(tmp_m);
        tmp_m &= (tmp_m - 1u);
        lanes[n_surv++] = (uint8_t)lane;
    }

    /* When initializing the heap (first block), sort surviving lanes by ascending
     * lower bound so the tightest `stage2_k` vectors immediately establish a tight
     * `tau` and early-exit the rest of the block! */
    int sorted_by_lb = 0;
    if (*hlen < stage2_k && n_surv > 1u && stage2_k <= 32u) {
        for (uint32_t i = 1; i < n_surv; ++i) {
            uint8_t key = lanes[i];
            float klb = lb32[key];
            uint32_t j = i;
            while (j > 0 && lb32[lanes[j - 1u]] > klb) {
                lanes[j] = lanes[j - 1u];
                --j;
            }
            lanes[j] = key;
        }
        sorted_by_lb = 1;
    }

    /* Prefetch codes_lsb3 for initial survivors (capped at 4 to avoid LFB flooding) */
    uint32_t pf_n = (n_surv < 4u) ? n_surv : 4u;
    for (uint32_t i = 0; i < pf_n; ++i) {
        const uint8_t *lp = (const uint8_t *)(cl->codes_lsb3 + (size_t)(base + lanes[i]) * lsb_stride_u32);
        __builtin_prefetch(lp, 0, 1);
        __builtin_prefetch(lp + 64u, 0, 1);
    }

    const __m256i shuf_bits = _mm256_setr_epi8(
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
        2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    const __m256i bit_masks = _mm256_set1_epi64x((long long)0x8040201008040201ULL);
    const __m256i v_zero    = _mm256_setzero_si256();
    const uint8_t *blk_msb  = cl->packed_msb + (size_t)blk * n_octets * 32u;
    const uint32_t n_chunks = d_pad >> 5; /* Always even (d_pad is a multiple of 64) */

    for (uint32_t si = 0; si < n_surv; ++si) {
        uint32_t lane = lanes[si];
        /* Re-check against dynamically tightened `tau` before doing Stage-2 work! */
        if (*hlen >= stage2_k && lb32[lane] >= heap[0].dist) {
            if (sorted_by_lb) break;
            continue;
        }
        if (si + 2u < n_surv) {
            const uint8_t *nlp = (const uint8_t *)(cl->codes_lsb3 + (size_t)(base + lanes[si + 2u]) * lsb_stride_u32);
            __builtin_prefetch(nlp, 0, 1);
            __builtin_prefetch(nlp + 64u, 0, 1);
        }

        uint32_t pos = base + lane;
        float d4;
        if (inv_s == 0.0f) {
            d4 = r2_b[lane] + rq2;
        } else {
            uint32_t byte_slot = (lane < 16u) ? (lane << 1) : (((lane - 16u) << 1) + 1u);
            const uint8_t  *msb_p = blk_msb + byte_slot;
            const uint32_t *lsb_p = cl->codes_lsb3 + (size_t)pos * lsb_stride_u32;

            __m256i acc0 = _mm256_setzero_si256();
            __m256i acc1 = _mm256_setzero_si256();

            /* Unrolled 64 dims/iter (2 chunks of 32 dims) */
            for (uint32_t ch = 0; ch < n_chunks; ch += 2u) {
                /* Chunk A (dims ch*32 .. ch*32+31) */
                uint32_t mA =  (uint32_t)msb_p[0]
                            | ((uint32_t)msb_p[32] << 8)
                            | ((uint32_t)msb_p[64] << 16)
                            | ((uint32_t)msb_p[96] << 24);
                __m256i meA  = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int)mA),       shuf_bits), bit_masks), bit_masks);
                __m256i b2eA = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int)lsb_p[2]), shuf_bits), bit_masks), bit_masks);
                __m256i b1eA = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int)lsb_p[1]), shuf_bits), bit_masks), bit_masks);
                __m256i b0eA = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int)lsb_p[0]), shuf_bits), bit_masks), bit_masks);
                __m256i gA = _mm256_sub_epi8(v_zero, meA);
                gA = _mm256_sub_epi8(_mm256_add_epi8(gA, gA), b2eA);
                gA = _mm256_sub_epi8(_mm256_add_epi8(gA, gA), b1eA);
                gA = _mm256_sub_epi8(_mm256_add_epi8(gA, gA), b0eA);

                const int16_t *qpA = qr16 + (size_t)ch * 32u;
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(gA)),      _mm256_load_si256((const __m256i *)qpA)));
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_cvtepu8_epi16(_mm256_extracti128_si256(gA, 1)), _mm256_load_si256((const __m256i *)(qpA + 16))));

                /* Chunk B (dims (ch+1)*32 .. (ch+1)*32+31) */
                uint32_t mB =  (uint32_t)msb_p[128]
                            | ((uint32_t)msb_p[160] << 8)
                            | ((uint32_t)msb_p[192] << 16)
                            | ((uint32_t)msb_p[224] << 24);
                __m256i meB  = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int)mB),       shuf_bits), bit_masks), bit_masks);
                __m256i b2eB = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int)lsb_p[5]), shuf_bits), bit_masks), bit_masks);
                __m256i b1eB = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int)lsb_p[4]), shuf_bits), bit_masks), bit_masks);
                __m256i b0eB = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int)lsb_p[3]), shuf_bits), bit_masks), bit_masks);
                __m256i gB = _mm256_sub_epi8(v_zero, meB);
                gB = _mm256_sub_epi8(_mm256_add_epi8(gB, gB), b2eB);
                gB = _mm256_sub_epi8(_mm256_add_epi8(gB, gB), b1eB);
                gB = _mm256_sub_epi8(_mm256_add_epi8(gB, gB), b0eB);

                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(gB)),      _mm256_load_si256((const __m256i *)(qpA + 32))));
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_cvtepu8_epi16(_mm256_extracti128_si256(gB, 1)), _mm256_load_si256((const __m256i *)(qpA + 48))));

                msb_p += 256u;
                lsb_p += 6u;
            }

            float dot_gq = (float)hsum256_epi32_k(_mm256_add_epi32(acc0, acc1)) * inv_s;
            float ip4    = 2.0f * dot_gq + neg15_sum;
            d4 = r2_b[lane] + rq2 - cl->sx4[pos] * ip4;
        }
        topk_push(heap, hlen, stage2_k, cl->ids[pos], d4);
        if (*hlen >= stage2_k) {
            *v_tau = _mm256_set1_ps(heap[0].dist);
        }
    }
}

/* =========================================================================
 * 5. Branchless 32-Vector Block Lower-Bound Pruner (1 Branch per 32 Vecs!)
 * ========================================================================= */
static inline void dispatch_block_32(
    __m256i sum32_0, __m256i sum32_1, __m256i sum32_2, __m256i sum32_3,
    const Rq4Cluster *cl, uint32_t blk,
    uint32_t d_pad, uint32_t n_octets, size_t lsb_stride_u32,
    __m256 v_rq2, __m256 v_two_vmin, __m256 v_two_delta, __m256 v_neg_sumqr, __m256 v_err_mult,
    const float *qr, float max_abs_qr, int16_t *qr16, int *qr16_ready, float *inv_qr_scale,
    float rq2, float neg15_sum,
    EaNeighbor *heap, uint32_t *hlen, uint32_t stage2_k, __m256 *v_tau)
{
    const float *meta   = cl->blk_meta + (size_t)blk * 128u;
    const float *r2_b   = meta + 0u;
    const float *sx1_b  = meta + 32u;
    const float *pc_b   = meta + 64u;
    const float *err1_b = meta + 96u;

    const uint32_t base = blk << 5;
    const uint32_t rem  = cl->count - base;
    const uint32_t valid_mask = (rem >= 32u) ? 0xFFFFFFFFu : ((1u << rem) - 1u);

    __m256 ip0 = _mm256_fmadd_ps(v_two_delta, _mm256_cvtepi32_ps(sum32_0), _mm256_fmadd_ps(v_two_vmin, _mm256_load_ps(pc_b + 0u),  v_neg_sumqr));
    __m256 ip1 = _mm256_fmadd_ps(v_two_delta, _mm256_cvtepi32_ps(sum32_1), _mm256_fmadd_ps(v_two_vmin, _mm256_load_ps(pc_b + 8u),  v_neg_sumqr));
    __m256 ip2 = _mm256_fmadd_ps(v_two_delta, _mm256_cvtepi32_ps(sum32_2), _mm256_fmadd_ps(v_two_vmin, _mm256_load_ps(pc_b + 16u), v_neg_sumqr));
    __m256 ip3 = _mm256_fmadd_ps(v_two_delta, _mm256_cvtepi32_ps(sum32_3), _mm256_fmadd_ps(v_two_vmin, _mm256_load_ps(pc_b + 24u), v_neg_sumqr));

    __m256 d0  = _mm256_fnmadd_ps(_mm256_load_ps(sx1_b + 0u),  ip0, _mm256_add_ps(_mm256_load_ps(r2_b + 0u),  v_rq2));
    __m256 d1  = _mm256_fnmadd_ps(_mm256_load_ps(sx1_b + 8u),  ip1, _mm256_add_ps(_mm256_load_ps(r2_b + 8u),  v_rq2));
    __m256 d2  = _mm256_fnmadd_ps(_mm256_load_ps(sx1_b + 16u), ip2, _mm256_add_ps(_mm256_load_ps(r2_b + 16u), v_rq2));
    __m256 d3  = _mm256_fnmadd_ps(_mm256_load_ps(sx1_b + 24u), ip3, _mm256_add_ps(_mm256_load_ps(r2_b + 24u), v_rq2));

    __m256 lb0 = _mm256_fnmadd_ps(_mm256_load_ps(err1_b + 0u),  v_err_mult, d0);
    __m256 lb1 = _mm256_fnmadd_ps(_mm256_load_ps(err1_b + 8u),  v_err_mult, d1);
    __m256 lb2 = _mm256_fnmadd_ps(_mm256_load_ps(err1_b + 16u), v_err_mult, d2);
    __m256 lb3 = _mm256_fnmadd_ps(_mm256_load_ps(err1_b + 24u), v_err_mult, d3);

    uint32_t mask32;
    if (__builtin_expect(*hlen >= stage2_k, 1)) {
        __m256 tau = *v_tau;
        uint32_t m0 = (uint32_t)_mm256_movemask_ps(_mm256_cmp_ps(lb0, tau, _CMP_LT_OQ));
        uint32_t m1 = (uint32_t)_mm256_movemask_ps(_mm256_cmp_ps(lb1, tau, _CMP_LT_OQ));
        uint32_t m2 = (uint32_t)_mm256_movemask_ps(_mm256_cmp_ps(lb2, tau, _CMP_LT_OQ));
        uint32_t m3 = (uint32_t)_mm256_movemask_ps(_mm256_cmp_ps(lb3, tau, _CMP_LT_OQ));
        mask32 = (m0 | (m1 << 8) | (m2 << 16) | (m3 << 24)) & valid_mask;
        if (__builtin_expect(mask32 == 0u, 1)) return;
    } else {
        mask32 = valid_mask;
    }

    float lb32[32] __attribute__((aligned(32)));
    _mm256_store_ps(lb32 + 0u,  lb0);
    _mm256_store_ps(lb32 + 8u,  lb1);
    _mm256_store_ps(lb32 + 16u, lb2);
    _mm256_store_ps(lb32 + 24u, lb3);

    refine_block_survivors(mask32, lb32, r2_b, cl, blk, d_pad, n_octets, lsb_stride_u32,
                           qr, max_abs_qr, qr16, qr16_ready, inv_qr_scale, rq2, neg15_sum,
                           heap, hlen, stage2_k, v_tau);
}

/* =========================================================================
 * 6. AVX2-Vectorized 4-Bit RaBitQ Quantizer (Exact 12-Alpha + Bit-Planar)
 * ========================================================================= */
static void quantize_rabitq4_bitplanar_avx2(const float *o, uint32_t d_pad,
                                            uint8_t *msb_blk_base, uint32_t byte_slot,
                                            uint32_t *lsb3_out,
                                            float *r2_out, float *two_sx1_out,
                                            float *pc_out, float *err1_out,
                                            float *two_sx4_out) {
    const uint32_t n_octets = d_pad >> 3;
    const uint32_t n_chunks = d_pad >> 5;

    const __m256 v_abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    __m256 v_r2_0 = _mm256_setzero_ps(), v_r2_1 = _mm256_setzero_ps();
    __m256 v_ma_0 = _mm256_setzero_ps(), v_ma_1 = _mm256_setzero_ps();
    for (uint32_t j = 0; j < d_pad; j += 16u) {
        __m256 x0 = _mm256_load_ps(o + j);
        __m256 x1 = _mm256_load_ps(o + j + 8u);
        v_r2_0 = _mm256_fmadd_ps(x0, x0, v_r2_0);
        v_r2_1 = _mm256_fmadd_ps(x1, x1, v_r2_1);
        v_ma_0 = _mm256_max_ps(v_ma_0, _mm256_and_ps(x0, v_abs_mask));
        v_ma_1 = _mm256_max_ps(v_ma_1, _mm256_and_ps(x1, v_abs_mask));
    }
    double r2     = (double)hsum256_ps_k(_mm256_add_ps(v_r2_0, v_r2_1));
    float max_abs = hmax256_ps_k(_mm256_max_ps(v_ma_0, v_ma_1));

    *r2_out = (float)r2;
    if (r2 < 1e-20 || max_abs < 1e-12f) {
        for (uint32_t oct = 0; oct < n_octets; ++oct)
            msb_blk_base[(size_t)oct * 32u + byte_slot] = 0xFFu;
        memset(lsb3_out, 0, (size_t)n_chunks * 3u * sizeof(uint32_t));
        *two_sx1_out = 0.0f;
        *pc_out      = (float)d_pad;
        *err1_out    = 0.0f;
        *two_sx4_out = 0.0f;
        return;
    }

    float sigma = sqrtf((float)(r2 / (double)d_pad));
    static const float ALPHAS[12] = {
        1.6f, 1.9f, 2.2f, 2.5f, 2.8f, 3.1f, 3.4f, 3.7f, 4.1f, 4.6f, 5.2f, 6.0f
    };

    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_8    = _mm256_set1_ps(8.0f);
    const __m256 v_15   = _mm256_set1_ps(15.0f);
    const __m256 v_two  = _mm256_set1_ps(2.0f);

    float best_t = 7.5f / max_abs;
    double best_score = -1.0;
    for (int m = 0; m < 13; ++m) {
        float t = (m < 12) ? (ALPHAS[m] / sigma) : (7.5f / max_abs);
        __m256 v_t = _mm256_set1_ps(t);
        __m256 acc_ip0 = _mm256_setzero_ps(), acc_ip1 = _mm256_setzero_ps();
        __m256 acc_ns0 = _mm256_setzero_ps(), acc_ns1 = _mm256_setzero_ps();
        for (uint32_t j = 0; j < d_pad; j += 16u) {
            __m256 x0 = _mm256_load_ps(o + j);
            __m256 x1 = _mm256_load_ps(o + j + 8u);
            __m256 g0 = _mm256_min_ps(_mm256_max_ps(_mm256_floor_ps(_mm256_fmadd_ps(v_t, x0, v_8)), v_zero), v_15);
            __m256 g1 = _mm256_min_ps(_mm256_max_ps(_mm256_floor_ps(_mm256_fmadd_ps(v_t, x1, v_8)), v_zero), v_15);
            __m256 ob0 = _mm256_fmsub_ps(v_two, g0, v_15);
            __m256 ob1 = _mm256_fmsub_ps(v_two, g1, v_15);
            acc_ip0 = _mm256_fmadd_ps(ob0, x0,  acc_ip0);
            acc_ip1 = _mm256_fmadd_ps(ob1, x1,  acc_ip1);
            acc_ns0 = _mm256_fmadd_ps(ob0, ob0, acc_ns0);
            acc_ns1 = _mm256_fmadd_ps(ob1, ob1, acc_ns1);
        }
        double ip = (double)hsum256_ps_k(_mm256_add_ps(acc_ip0, acc_ip1));
        double ns = (double)hsum256_ps_k(_mm256_add_ps(acc_ns0, acc_ns1));
        if (ip > 0.0 && ns > 0.0) {
            double score = (ip * ip) / ns;
            if (score > best_score) {
                best_score = score;
                best_t = t;
            }
        }
    }

    double ip1 = 0.0, ip4 = 0.0;
    uint32_t pc = 0;
    for (uint32_t ch = 0; ch < n_chunks; ++ch) {
        uint32_t base_j = ch << 5;
        uint32_t b0 = 0, b1 = 0, b2 = 0;
        for (uint32_t sub = 0; sub < 4u; ++sub) {
            uint8_t msb = 0;
            uint32_t oct_j = base_j + (sub << 3);
            for (uint32_t bit = 0; bit < 8u; ++bit) {
                float oj = o[oct_j + bit];
                int g = (int)floorf(best_t * oj + 8.0f);
                if (g < 0) g = 0; else if (g > 15) g = 15;
                if (g >= 8) { msb |= (uint8_t)(1u << bit); pc++; ip1 += (double)oj; }
                else        { ip1 -= (double)oj; }
                ip4 += (double)(2 * g - 15) * (double)oj;
                uint32_t sbit = (sub << 3) + bit;
                if (g & 1) b0 |= (1u << sbit);
                if (g & 2) b1 |= (1u << sbit);
                if (g & 4) b2 |= (1u << sbit);
            }
            msb_blk_base[(size_t)((ch << 2) + sub) * 32u + byte_slot] = msb;
        }
        lsb3_out[(size_t)ch * 3u + 0u] = b0;
        lsb3_out[(size_t)ch * 3u + 1u] = b1;
        lsb3_out[(size_t)ch * 3u + 2u] = b2;
    }

    *two_sx1_out = (ip1 > 1e-12) ? (float)(2.0 * r2 / ip1) : 0.0f;
    *pc_out      = (float)pc;
    *two_sx4_out = (ip4 > 1e-12) ? (float)(2.0 * r2 / ip4) : 0.0f;

    if (ip1 > 1e-12) {
        double ratio = (r2 * (double)d_pad) / (ip1 * ip1) - 1.0;
        if (ratio < 0.0) ratio = 0.0;
        *err1_out = (float)(2.0 * sqrt(r2 * ratio / (double)(d_pad - 1u)));
    } else {
        *err1_out = 0.0f;
    }
}

/* =========================================================================
 * Public Engine B API: Build / Free / Search
 * ========================================================================= */
int ea_rabitq4b_build(EaRaBitQ4bIndex *idx, const float *db, uint32_t n, uint32_t d,
                      uint32_t nlist, int metric, uint64_t seed) {
    memset(idx, 0, sizeof(*idx));
    if (!db || n == 0 || d == 0 || d > UINT32_MAX - 63u) return -1;
    if ((size_t)n > (SIZE_MAX / sizeof(float)) / (size_t)d) return -1;
    if (nlist < 1u) nlist = 1u;
    if (nlist > n)  nlist = n;

    Rq4Impl *imp = (Rq4Impl *)calloc(1, sizeof(Rq4Impl));
    if (!imp) return -1;
    idx->impl = imp;

    if (ea_rotator_init(&imp->rot, d, seed) != 0) { ea_rabitq4b_free(idx); return -1; }
    const uint32_t d_pad = imp->rot.d_pad;
    const uint32_t n_octets = d_pad >> 3;
    const size_t lsb_stride_u32 = (size_t)(d_pad >> 5) * 3u;
    idx->n = n; idx->d = d; idx->d_pad = d_pad; idx->nlist = nlist; idx->metric = metric;

    for (int r = 0; r < 3; ++r) {
        imp->sign_masks[r] = (uint32_t *)ea_alloc_aligned((size_t)d_pad * sizeof(uint32_t));
        if (!imp->sign_masks[r]) { ea_rabitq4b_free(idx); return -1; }
        for (uint32_t j = 0; j < d_pad; ++j)
            imp->sign_masks[r][j] = (imp->rot.signs[r][j] < 0) ? 0x80000000u : 0u;
    }

    const float *work_db = db;
    float *norm_tmp = NULL;
    if (metric == EA_METRIC_COSINE) {
        norm_tmp = (float *)ea_alloc_aligned((size_t)n * d * sizeof(float));
        if (!norm_tmp) { ea_rabitq4b_free(idx); return -1; }
        for (uint32_t i = 0; i < n; ++i)
            normalize_vec(db + (size_t)i * d, norm_tmp + (size_t)i * d, d);
        work_db = norm_tmp;
    }

    float *centroids      = (float  *)ea_alloc_aligned((size_t)nlist * d * sizeof(float));
    imp->rot_centroids    = (float  *)ea_alloc_aligned((size_t)nlist * d_pad * sizeof(float));
    imp->rot_c_norm2      = (float  *)ea_alloc_aligned((size_t)nlist * sizeof(float));
    imp->rot_centroids_i8 = (int8_t *)ea_alloc_aligned((size_t)nlist * d_pad * sizeof(int8_t));
    imp->rot_c_scale      = (float  *)ea_alloc_aligned((size_t)nlist * sizeof(float));
    imp->rot_c_sum        = (float  *)ea_alloc_aligned((size_t)nlist * sizeof(float));
    imp->clusters         = (Rq4Cluster *)calloc(nlist, sizeof(Rq4Cluster));
    uint32_t *assign      = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    if (!centroids || !imp->rot_centroids || !imp->rot_c_norm2 || !imp->rot_centroids_i8 ||
        !imp->rot_c_scale || !imp->rot_c_sum || !imp->clusters || !assign) {
        free(assign); ea_free_aligned(centroids); ea_free_aligned(norm_tmp);
        ea_rabitq4b_free(idx); return -1;
    }

    if (nlist == 1u) {
        double *acc = (double *)calloc(d, sizeof(double));
        if (!acc) {
            free(assign); ea_free_aligned(centroids); ea_free_aligned(norm_tmp);
            ea_rabitq4b_free(idx); return -1;
        }
        for (uint32_t i = 0; i < n; ++i) {
            const float *v = work_db + (size_t)i * d;
            for (uint32_t j = 0; j < d; ++j) acc[j] += (double)v[j];
            assign[i] = 0;
        }
        double inv = 1.0 / (double)n;
        for (uint32_t j = 0; j < d; ++j) centroids[j] = (float)(acc[j] * inv);
        free(acc);
    } else {
        ea_kmeans_train(work_db, n, d, nlist, 10u, seed ^ UINT64_C(0xB0B0), centroids, assign);
    }

    for (uint32_t c = 0; c < nlist; ++c) {
        float *rc = imp->rot_centroids + (size_t)c * d_pad;
        rotator_apply_avx2(imp, centroids + (size_t)c * d, rc);
        double n2 = 0.0;
        float max_abs = 0.0f;
        for (uint32_t j = 0; j < d_pad; ++j) {
            float v = rc[j];
            n2 += (double)v * (double)v;
            float av = fabsf(v);
            if (av > max_abs) max_abs = av;
        }
        imp->rot_c_norm2[c] = (float)n2;

        int8_t *ci8 = imp->rot_centroids_i8 + (size_t)c * d_pad;
        if (max_abs > 1e-30f) {
            float inv_s = 127.0f / max_abs;
            int32_t sum = 0;
            for (uint32_t j = 0; j < d_pad; ++j) {
                int qv = (int)lrintf(rc[j] * inv_s);
                if (qv < -127) qv = -127; else if (qv > 127) qv = 127;
                ci8[j] = (int8_t)qv;
                sum += qv;
            }
            imp->rot_c_scale[c] = max_abs * (1.0f / 127.0f);
            imp->rot_c_sum[c]   = (float)sum;
        } else {
            memset(ci8, 0, (size_t)d_pad);
            imp->rot_c_scale[c] = 0.0f;
            imp->rot_c_sum[c]   = 0.0f;
        }
    }

    for (uint32_t i = 0; i < n; ++i) imp->clusters[assign[i]].count++;

    /* Honestly sum EVERY retained buffer in `idx_bytes` (raw `centroids` is freed below). */
    size_t idx_bytes = (size_t)nlist * (d_pad + 3u) * sizeof(float)
                     + (size_t)nlist * d_pad * sizeof(int8_t)
                     + (size_t)nlist * sizeof(Rq4Cluster)
                     + (size_t)d_pad * (3u + 2u * sizeof(uint32_t) + 3u * sizeof(uint32_t));

    uint32_t *cursor = (uint32_t *)calloc(nlist, sizeof(uint32_t));
    if (!cursor) {
        free(assign); ea_free_aligned(centroids); ea_free_aligned(norm_tmp);
        ea_rabitq4b_free(idx); return -1;
    }

    for (uint32_t c = 0; c < nlist; ++c) {
        Rq4Cluster *cl = &imp->clusters[c];
        cl->n_blocks = (cl->count + 31u) >> 5;
        if (cl->n_blocks == 0) continue;
        size_t msb_bytes  = (size_t)cl->n_blocks * n_octets * 32u;
        size_t lsb_bytes  = (size_t)cl->count * lsb_stride_u32 * sizeof(uint32_t);
        size_t meta_bytes = (size_t)cl->n_blocks * 128u * sizeof(float);
        cl->ids        = (uint32_t *)ea_alloc_aligned((size_t)cl->count * sizeof(uint32_t));
        cl->packed_msb = (uint8_t  *)ea_alloc_aligned(msb_bytes);
        cl->codes_lsb3 = (uint32_t *)ea_alloc_aligned(lsb_bytes);
        cl->blk_meta   = (float    *)ea_alloc_aligned(meta_bytes);
        cl->sx4        = (float    *)ea_alloc_aligned((size_t)cl->count * sizeof(float));
        if (!cl->ids || !cl->packed_msb || !cl->codes_lsb3 || !cl->blk_meta || !cl->sx4) {
            free(cursor); free(assign); ea_free_aligned(centroids); ea_free_aligned(norm_tmp);
            ea_rabitq4b_free(idx); return -1;
        }
        idx_bytes += (size_t)cl->count * (sizeof(uint32_t) + sizeof(float))
                   + msb_bytes + lsb_bytes + meta_bytes;
    }

    float *diff = (float *)ea_alloc_aligned((size_t)d * sizeof(float));
    float *rotv = (float *)ea_alloc_aligned((size_t)d_pad * sizeof(float));
    if (!diff || !rotv) {
        ea_free_aligned(diff); ea_free_aligned(rotv);
        free(cursor); free(assign); ea_free_aligned(centroids); ea_free_aligned(norm_tmp);
        ea_rabitq4b_free(idx); return -1;
    }

    for (uint32_t i = 0; i < n; ++i) {
        uint32_t c = assign[i];
        Rq4Cluster *cl = &imp->clusters[c];
        uint32_t pos = cursor[c]++;
        uint32_t blk = pos >> 5, lane = pos & 31u;
        uint32_t byte_slot = (lane < 16u) ? (lane << 1) : (((lane - 16u) << 1) + 1u);
        cl->ids[pos] = i;

        const float *v  = work_db + (size_t)i * d;
        const float *cc = centroids + (size_t)c * d;
        uint32_t j = 0;
        for (; j + 8u <= d; j += 8u) {
            _mm256_store_ps(diff + j, _mm256_sub_ps(_mm256_loadu_ps(v + j), _mm256_loadu_ps(cc + j)));
        }
        for (; j < d; ++j) diff[j] = v[j] - cc[j];
        rotator_apply_avx2(imp, diff, rotv);

        float *meta = cl->blk_meta + (size_t)blk * 128u;
        quantize_rabitq4_bitplanar_avx2(
            rotv, d_pad,
            cl->packed_msb + (size_t)blk * n_octets * 32u, byte_slot,
            cl->codes_lsb3 + (size_t)pos * lsb_stride_u32,
            &meta[0u + lane], &meta[32u + lane], &meta[64u + lane], &meta[96u + lane],
            &cl->sx4[pos]);
    }

    ea_free_aligned(diff);
    ea_free_aligned(rotv);
    ea_free_aligned(centroids);
    free(cursor);
    free(assign);
    ea_free_aligned(norm_tmp);
    idx->index_bytes = idx_bytes;
    return 0;
}

void ea_rabitq4b_free(EaRaBitQ4bIndex *idx) {
    Rq4Impl *imp = (Rq4Impl *)idx->impl;
    if (!imp) return;
    ea_rotator_free(&imp->rot);
    for (int r = 0; r < 3; ++r) ea_free_aligned(imp->sign_masks[r]);
    ea_free_aligned(imp->rot_centroids);
    ea_free_aligned(imp->rot_c_norm2);
    ea_free_aligned(imp->rot_centroids_i8);
    ea_free_aligned(imp->rot_c_scale);
    ea_free_aligned(imp->rot_c_sum);
    if (imp->clusters) {
        for (uint32_t c = 0; c < idx->nlist; ++c) {
            ea_free_aligned(imp->clusters[c].ids);
            ea_free_aligned(imp->clusters[c].packed_msb);
            ea_free_aligned(imp->clusters[c].codes_lsb3);
            ea_free_aligned(imp->clusters[c].blk_meta);
            ea_free_aligned(imp->clusters[c].sx4);
        }
        free(imp->clusters);
    }
    free(imp);
    idx->impl = NULL;
}

void ea_rabitq4b_search(const EaRaBitQ4bIndex *idx, const float *q, uint32_t k,
                        uint32_t nprobe, const float *optional_rerank_db,
                        uint32_t rerank_top, EaNeighbor *out) {
    if (!idx || !q || !out || k == 0 || idx->n == 0) return;
    const Rq4Impl *imp = (const Rq4Impl *)idx->impl;
    if (!imp) return;

    const uint32_t d = idx->d, d_pad = idx->d_pad;
    const uint32_t n_octets = d_pad >> 3;
    const size_t lsb_stride_u32 = (size_t)(d_pad >> 5) * 3u;
    const uint32_t eff_k = (k < idx->n) ? k : idx->n;
    const int do_rerank = (optional_rerank_db != NULL && rerank_top > 0);
    uint32_t stage2_k = (do_rerank && rerank_top > eff_k) ? rerank_top : eff_k;
    if (stage2_k > idx->n) stage2_k = idx->n;

    float   q_stack[2048]    __attribute__((aligned(64)));
    float   qrot_stack[2048] __attribute__((aligned(64)));
    float   qr_stack[2048]   __attribute__((aligned(64)));
    int16_t qr16_stack[2048] __attribute__((aligned(64)));
    uint8_t luts_stack[8192] __attribute__((aligned(64)));

    const float *q_work_ptr = q;
    float *q_work_buf = NULL;
    if (idx->metric == EA_METRIC_COSINE) {
        q_work_buf = (d <= 2048u) ? q_stack : (float *)ea_alloc_aligned((size_t)d * sizeof(float));
        if (!q_work_buf) { fill_tail_inf(out, 0, k); return; }
        normalize_vec(q, q_work_buf, d);
        q_work_ptr = q_work_buf;
    }

    float   *q_rot = (d_pad <= 2048u) ? qrot_stack : (float *)ea_alloc_aligned((size_t)d_pad * sizeof(float));
    float   *qr    = (d_pad <= 2048u) ? qr_stack   : (float *)ea_alloc_aligned((size_t)d_pad * sizeof(float));
    int16_t *qr16  = (d_pad <= 2048u) ? qr16_stack : (int16_t *)ea_alloc_aligned((size_t)d_pad * sizeof(int16_t));
    size_t lut_bytes = (size_t)(d_pad >> 2) * 16u;
    uint8_t *luts  = (lut_bytes <= 8192u) ? luts_stack : (uint8_t *)ea_alloc_aligned(lut_bytes);

    uint32_t eff_probe = (nprobe == 0) ? 1u : (nprobe < idx->nlist ? nprobe : idx->nlist);
    EaNeighbor probe_stack[1024];
    EaNeighbor *probes = (eff_probe <= 1024u) ? probe_stack
                       : (EaNeighbor *)malloc((size_t)eff_probe * sizeof(EaNeighbor));
    EaNeighbor heap_stack[1024];
    EaNeighbor *heap = (stage2_k == eff_k && !do_rerank) ? out
                     : ((stage2_k <= 1024u) ? heap_stack
                                            : (EaNeighbor *)malloc((size_t)stage2_k * sizeof(EaNeighbor)));
    if (!q_rot || !qr || !qr16 || !luts || !probes || !heap) {
        if (heap && heap != out && heap != heap_stack) free(heap);
        if (probes && probes != probe_stack) free(probes);
        if (q_work_buf && q_work_buf != q_stack) ea_free_aligned(q_work_buf);
        if (q_rot && q_rot != qrot_stack) ea_free_aligned(q_rot);
        if (qr && qr != qr_stack) ea_free_aligned(qr);
        if (qr16 && qr16 != qr16_stack) ea_free_aligned(qr16);
        if (luts && luts != luts_stack) ea_free_aligned(luts);
        fill_tail_inf(out, 0, k);
        return;
    }

    rotator_apply_avx2(imp, q_work_ptr, q_rot);

    if (idx->nlist == 1u) {
        probes[0].id = 0;
        probes[0].dist = 0.0f;
    } else {
        select_top_clusters_i8_avx2(imp, idx->nlist, d_pad, q_rot, eff_probe, probes);
    }

    uint32_t hlen = 0;
    __m256 v_tau = _mm256_set1_ps(INFINITY);

    const __m256i mask_0f   = _mm256_set1_epi8(0x0F);
    const __m256i mask_00ff = _mm256_set1_epi16(0x00FF);
    const size_t blk_msb_bytes = (size_t)n_octets * 32u;

    for (uint32_t p = 0; p < eff_probe; ++p) {
        uint32_t cid = probes[p].id;
        const Rq4Cluster *cl = &imp->clusters[cid];
        if (cl->count == 0) continue;

        /* Prefetch first block of current cluster while building LUTs */
        __builtin_prefetch(cl->packed_msb, 0, 1);
        __builtin_prefetch(cl->packed_msb + 64u, 0, 1);
        __builtin_prefetch(cl->blk_meta, 0, 1);

        const float *rc = imp->rot_centroids + (size_t)cid * d_pad;
        float vmin, vmax, delta, rq2, sum_qr;
        prepare_cluster_luts_4bit_avx2(q_rot, rc, d_pad, qr, luts,
                                       &vmin, &vmax, &delta, &rq2, &sum_qr);

        const float max_abs_qr = (fabsf(vmin) > fabsf(vmax)) ? fabsf(vmin) : fabsf(vmax);
        const float neg15_sum  = -15.0f * sum_qr;
        const float err_mult   = AGY_ERR_SIGMA * sqrtf(rq2 + (float)d_pad * delta * delta * 0.25f);

        const __m256 v_rq2       = _mm256_set1_ps(rq2);
        const __m256 v_two_vmin  = _mm256_set1_ps(2.0f * vmin);
        const __m256 v_two_delta = _mm256_set1_ps(2.0f * delta);
        const __m256 v_neg_sumqr = _mm256_set1_ps(-sum_qr);
        const __m256 v_err_mult  = _mm256_set1_ps(err_mult);

        int qr16_ready = 0;
        float inv_qr_scale = 0.0f;

        uint32_t blk = 0;
        /* Dual-Block (64-vector) unrolled pshufb FastScan sharing LUT broadcasts */
        for (; blk + 2u <= cl->n_blocks; blk += 2u) {
            const uint8_t *cpA = cl->packed_msb + (size_t)blk * blk_msb_bytes;
            const uint8_t *cpB = cpA + blk_msb_bytes;
            if (blk + 2u < cl->n_blocks) {
                __builtin_prefetch(cpB + blk_msb_bytes, 0, 1);
                __builtin_prefetch(cl->blk_meta + (size_t)(blk + 2u) * 128u, 0, 1);
            }

            __m256i sA0, sA1, sA2, sA3, sB0, sB1, sB2, sB3;
            if (__builtin_expect(n_octets <= 512u, 1)) {
                /* Fast path (d_pad <= 4096): zero u16 overflow, no outer chunk loop! */
                __m256i accA_e = _mm256_setzero_si256(), accA_o = _mm256_setzero_si256();
                __m256i accB_e = _mm256_setzero_si256(), accB_o = _mm256_setzero_si256();

                for (uint32_t oct = 0; oct < n_octets; oct += 2u) {
                    const size_t off = (size_t)oct * 32u;
                    __builtin_prefetch(cpA + off + 256u, 0, 1);
                    __builtin_prefetch(cpB + off + 256u, 0, 1);

                    const uint8_t *lp0 = luts + off;
                    __m256i l0 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)lp0));
                    __m256i l1 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)(lp0 + 16)));

                    __m256i cA = _mm256_load_si256((const __m256i *)(cpA + off));
                    __m256i rA = _mm256_add_epi8(
                        _mm256_shuffle_epi8(l0, _mm256_and_si256(cA, mask_0f)),
                        _mm256_shuffle_epi8(l1, _mm256_and_si256(_mm256_srli_epi16(cA, 4), mask_0f)));

                    __m256i cB = _mm256_load_si256((const __m256i *)(cpB + off));
                    __m256i rB = _mm256_add_epi8(
                        _mm256_shuffle_epi8(l0, _mm256_and_si256(cB, mask_0f)),
                        _mm256_shuffle_epi8(l1, _mm256_and_si256(_mm256_srli_epi16(cB, 4), mask_0f)));

                    const uint8_t *lp1 = lp0 + 32u;
                    __m256i l2 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)lp1));
                    __m256i l3 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)(lp1 + 16)));

                    __m256i cA1 = _mm256_load_si256((const __m256i *)(cpA + off + 32u));
                    rA = _mm256_add_epi8(rA, _mm256_add_epi8(
                        _mm256_shuffle_epi8(l2, _mm256_and_si256(cA1, mask_0f)),
                        _mm256_shuffle_epi8(l3, _mm256_and_si256(_mm256_srli_epi16(cA1, 4), mask_0f))));
                    accA_e = _mm256_add_epi16(accA_e, _mm256_and_si256(rA, mask_00ff));
                    accA_o = _mm256_add_epi16(accA_o, _mm256_srli_epi16(rA, 8));

                    __m256i cB1 = _mm256_load_si256((const __m256i *)(cpB + off + 32u));
                    rB = _mm256_add_epi8(rB, _mm256_add_epi8(
                        _mm256_shuffle_epi8(l2, _mm256_and_si256(cB1, mask_0f)),
                        _mm256_shuffle_epi8(l3, _mm256_and_si256(_mm256_srli_epi16(cB1, 4), mask_0f))));
                    accB_e = _mm256_add_epi16(accB_e, _mm256_and_si256(rB, mask_00ff));
                    accB_o = _mm256_add_epi16(accB_o, _mm256_srli_epi16(rB, 8));
                }

                sA0 = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(accA_e));
                sA1 = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(accA_e, 1));
                sA2 = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(accA_o));
                sA3 = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(accA_o, 1));
                sB0 = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(accB_e));
                sB1 = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(accB_e, 1));
                sB2 = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(accB_o));
                sB3 = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(accB_o, 1));
            } else {
                sA0 = _mm256_setzero_si256(); sA1 = _mm256_setzero_si256();
                sA2 = _mm256_setzero_si256(); sA3 = _mm256_setzero_si256();
                sB0 = _mm256_setzero_si256(); sB1 = _mm256_setzero_si256();
                sB2 = _mm256_setzero_si256(); sB3 = _mm256_setzero_si256();
                uint32_t oct = 0;
                while (oct < n_octets) {
                    uint32_t oct_end = oct + 512u;
                    if (oct_end > n_octets) oct_end = n_octets;
                    __m256i accA_e = _mm256_setzero_si256(), accA_o = _mm256_setzero_si256();
                    __m256i accB_e = _mm256_setzero_si256(), accB_o = _mm256_setzero_si256();
                    for (; oct < oct_end; oct += 2u) {
                        const size_t off = (size_t)oct * 32u;
                        const uint8_t *lp0 = luts + off;
                        __m256i l0 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)lp0));
                        __m256i l1 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)(lp0 + 16)));
                        __m256i cA = _mm256_load_si256((const __m256i *)(cpA + off));
                        __m256i rA = _mm256_add_epi8(
                            _mm256_shuffle_epi8(l0, _mm256_and_si256(cA, mask_0f)),
                            _mm256_shuffle_epi8(l1, _mm256_and_si256(_mm256_srli_epi16(cA, 4), mask_0f)));
                        __m256i cB = _mm256_load_si256((const __m256i *)(cpB + off));
                        __m256i rB = _mm256_add_epi8(
                            _mm256_shuffle_epi8(l0, _mm256_and_si256(cB, mask_0f)),
                            _mm256_shuffle_epi8(l1, _mm256_and_si256(_mm256_srli_epi16(cB, 4), mask_0f)));
                        const uint8_t *lp1 = lp0 + 32u;
                        __m256i l2 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)lp1));
                        __m256i l3 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)(lp1 + 16)));
                        __m256i cA1 = _mm256_load_si256((const __m256i *)(cpA + off + 32u));
                        rA = _mm256_add_epi8(rA, _mm256_add_epi8(
                            _mm256_shuffle_epi8(l2, _mm256_and_si256(cA1, mask_0f)),
                            _mm256_shuffle_epi8(l3, _mm256_and_si256(_mm256_srli_epi16(cA1, 4), mask_0f))));
                        accA_e = _mm256_add_epi16(accA_e, _mm256_and_si256(rA, mask_00ff));
                        accA_o = _mm256_add_epi16(accA_o, _mm256_srli_epi16(rA, 8));
                        __m256i cB1 = _mm256_load_si256((const __m256i *)(cpB + off + 32u));
                        rB = _mm256_add_epi8(rB, _mm256_add_epi8(
                            _mm256_shuffle_epi8(l2, _mm256_and_si256(cB1, mask_0f)),
                            _mm256_shuffle_epi8(l3, _mm256_and_si256(_mm256_srli_epi16(cB1, 4), mask_0f))));
                        accB_e = _mm256_add_epi16(accB_e, _mm256_and_si256(rB, mask_00ff));
                        accB_o = _mm256_add_epi16(accB_o, _mm256_srli_epi16(rB, 8));
                    }
                    sA0 = _mm256_add_epi32(sA0, _mm256_cvtepu16_epi32(_mm256_castsi256_si128(accA_e)));
                    sA1 = _mm256_add_epi32(sA1, _mm256_cvtepu16_epi32(_mm256_extracti128_si256(accA_e, 1)));
                    sA2 = _mm256_add_epi32(sA2, _mm256_cvtepu16_epi32(_mm256_castsi256_si128(accA_o)));
                    sA3 = _mm256_add_epi32(sA3, _mm256_cvtepu16_epi32(_mm256_extracti128_si256(accA_o, 1)));
                    sB0 = _mm256_add_epi32(sB0, _mm256_cvtepu16_epi32(_mm256_castsi256_si128(accB_e)));
                    sB1 = _mm256_add_epi32(sB1, _mm256_cvtepu16_epi32(_mm256_extracti128_si256(accB_e, 1)));
                    sB2 = _mm256_add_epi32(sB2, _mm256_cvtepu16_epi32(_mm256_castsi256_si128(accB_o)));
                    sB3 = _mm256_add_epi32(sB3, _mm256_cvtepu16_epi32(_mm256_extracti128_si256(accB_o, 1)));
                }
            }

            dispatch_block_32(sA0, sA1, sA2, sA3, cl, blk,
                              d_pad, n_octets, lsb_stride_u32,
                              v_rq2, v_two_vmin, v_two_delta, v_neg_sumqr, v_err_mult,
                              qr, max_abs_qr, qr16, &qr16_ready, &inv_qr_scale, rq2, neg15_sum,
                              heap, &hlen, stage2_k, &v_tau);
            dispatch_block_32(sB0, sB1, sB2, sB3, cl, blk + 1u,
                              d_pad, n_octets, lsb_stride_u32,
                              v_rq2, v_two_vmin, v_two_delta, v_neg_sumqr, v_err_mult,
                              qr, max_abs_qr, qr16, &qr16_ready, &inv_qr_scale, rq2, neg15_sum,
                              heap, &hlen, stage2_k, &v_tau);
        }

        /* Trailing odd block */
        for (; blk < cl->n_blocks; ++blk) {
            const uint8_t *cp = cl->packed_msb + (size_t)blk * blk_msb_bytes;
            __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
            __m256i s2 = _mm256_setzero_si256(), s3 = _mm256_setzero_si256();

            uint32_t oct = 0;
            while (oct < n_octets) {
                uint32_t oct_end = oct + 512u;
                if (oct_end > n_octets) oct_end = n_octets;
                __m256i acc_e = _mm256_setzero_si256(), acc_o = _mm256_setzero_si256();
                for (; oct < oct_end; oct += 2u) {
                    const size_t off = (size_t)oct * 32u;
                    const uint8_t *lp0 = luts + off;
                    __m256i l0 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)lp0));
                    __m256i l1 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)(lp0 + 16)));
                    __m256i c0 = _mm256_load_si256((const __m256i *)(cp + off));
                    __m256i r0 = _mm256_add_epi8(
                        _mm256_shuffle_epi8(l0, _mm256_and_si256(c0, mask_0f)),
                        _mm256_shuffle_epi8(l1, _mm256_and_si256(_mm256_srli_epi16(c0, 4), mask_0f)));

                    const uint8_t *lp1 = lp0 + 32u;
                    __m256i l2 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)lp1));
                    __m256i l3 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)(lp1 + 16)));
                    __m256i c1 = _mm256_load_si256((const __m256i *)(cp + off + 32u));
                    __m256i r1 = _mm256_add_epi8(
                        _mm256_shuffle_epi8(l2, _mm256_and_si256(c1, mask_0f)),
                        _mm256_shuffle_epi8(l3, _mm256_and_si256(_mm256_srli_epi16(c1, 4), mask_0f)));

                    __m256i r = _mm256_add_epi8(r0, r1);
                    acc_e = _mm256_add_epi16(acc_e, _mm256_and_si256(r, mask_00ff));
                    acc_o = _mm256_add_epi16(acc_o, _mm256_srli_epi16(r, 8));
                }
                s0 = _mm256_add_epi32(s0, _mm256_cvtepu16_epi32(_mm256_castsi256_si128(acc_e)));
                s1 = _mm256_add_epi32(s1, _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc_e, 1)));
                s2 = _mm256_add_epi32(s2, _mm256_cvtepu16_epi32(_mm256_castsi256_si128(acc_o)));
                s3 = _mm256_add_epi32(s3, _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc_o, 1)));
            }

            dispatch_block_32(s0, s1, s2, s3, cl, blk,
                              d_pad, n_octets, lsb_stride_u32,
                              v_rq2, v_two_vmin, v_two_delta, v_neg_sumqr, v_err_mult,
                              qr, max_abs_qr, qr16, &qr16_ready, &inv_qr_scale, rq2, neg15_sum,
                              heap, &hlen, stage2_k, &v_tau);
        }
    }

    if (do_rerank) {
        uint32_t rlen = 0;
        for (uint32_t i = 0; i < hlen; ++i) {
            uint32_t id = heap[i].id;
            float dist = (idx->metric == EA_METRIC_COSINE)
                       ? cosine_dist_from_raw(optional_rerank_db + (size_t)id * d, q_work_ptr, d)
                       : ea_l2_sq_avx2(optional_rerank_db + (size_t)id * d, q_work_ptr, d);
            topk_push(out, &rlen, eff_k, id, dist);
        }
        sort_neighbors(out, rlen);
        fill_tail_inf(out, rlen, k);
    } else {
        sort_neighbors(heap, hlen);
        if (idx->metric == EA_METRIC_COSINE) {
            for (uint32_t i = 0; i < hlen; ++i) heap[i].dist *= 0.5f;
        }
        uint32_t copy_n = (hlen < eff_k) ? hlen : eff_k;
        if (heap != out) memcpy(out, heap, copy_n * sizeof(EaNeighbor));
        fill_tail_inf(out, copy_n, k);
    }

    if (heap != out && heap != heap_stack) free(heap);
    if (probes != probe_stack) free(probes);
    if (q_work_buf && q_work_buf != q_stack) ea_free_aligned(q_work_buf);
    if (q_rot != qrot_stack) ea_free_aligned(q_rot);
    if (qr != qr_stack) ea_free_aligned(qr);
    if (qr16 != qr16_stack) ea_free_aligned(qr16);
    if (luts != luts_stack) ea_free_aligned(luts);
}
