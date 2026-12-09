/*
 * EvoANN Engine B — Island 4 (4-Bit LUT 2-Octet-Widened Dual-Block FastScan
 * + Online Per-Cluster Error-Bounded 4-Bit Refinement + AoSoA Block Metadata
 * + 4-Way Rotated Centroid Scan)
 * Self-contained C11 + AVX2/FMA implementation behind `EaRaBitQ4bIndex::impl`.
 */
#include "evoann.h"
#include <immintrin.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    float r2[8];
    float sx1[8];
    float popcnt[8];
    float err1[8];
} Rq4Meta8; /* 128 bytes = 2 cache lines; 4 per 32-vector block */

typedef struct {
    uint32_t  count;
    uint32_t  n_blocks;
    uint32_t *ids;          /* [count] */
    uint8_t  *packed_msb;   /* n_blocks * (d_pad / 8) * 32 bytes */
    uint8_t  *codes_lsb3;   /* count * (d_pad / 8) * 3 + 4 bytes */
    Rq4Meta8 *meta;         /* [n_blocks * 4] */
    float    *sx4;          /* 2 * r2 / ip4 [count] */
} Rq4Cluster;

typedef struct {
    EaRotator   rot;
    float      *rot_centroids;  /* nlist * d_pad */
    float      *cent_norm2;     /* nlist */
    Rq4Cluster *clusters;       /* nlist */
} Rq4Impl;

typedef struct {
    uint32_t pos;
    float    lb;
} BlockCand;

static inline void topk_push(EaNeighbor *h, uint32_t *len, uint32_t k, uint32_t id, float dist) {
    if (*len < k) {
        uint32_t i = (*len)++;
        while (i > 0) {
            uint32_t p = (i - 1u) >> 1;
            if (h[p].dist >= dist) break;
            h[i] = h[p]; i = p;
        }
        h[i].id = id; h[i].dist = dist;
    } else if (dist < h[0].dist) {
        uint32_t i = 0;
        for (;;) {
            uint32_t l = (i << 1) + 1u;
            if (l >= k) break;
            uint32_t r = l + 1u;
            uint32_t big = (r < k && h[r].dist > h[l].dist) ? r : l;
            if (dist >= h[big].dist) break;
            h[i] = h[big]; i = big;
        }
        h[i].id = id; h[i].dist = dist;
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

static void fill_tail_inf(EaNeighbor *out, uint32_t eff_k, uint32_t k) {
    for (uint32_t i = eff_k; i < k; ++i) { out[i].id = UINT32_MAX; out[i].dist = INFINITY; }
}

static void normalize_vec(const float *src, float *dst, uint32_t d) {
    float n2 = ea_dot_avx2(src, src, d);
    if (n2 > 1e-24f) {
        float inv = 1.0f / sqrtf(n2);
        for (uint32_t j = 0; j < d; ++j) dst[j] = src[j] * inv;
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

static void select_top_clusters_4way(const float *rot_centroids, const float *cent_norm2,
                                     uint32_t nlist, uint32_t d_pad, const float *q_rot,
                                     uint32_t nprobe, EaNeighbor *probe_out) {
    uint32_t eff = (nprobe < nlist) ? nprobe : nlist;
    uint32_t len = 0;

    uint32_t c = 0;
    for (; c + 4u <= nlist; c += 4u) {
        const float *c0 = rot_centroids + (size_t)(c + 0u) * d_pad;
        const float *c1 = rot_centroids + (size_t)(c + 1u) * d_pad;
        const float *c2 = rot_centroids + (size_t)(c + 2u) * d_pad;
        const float *c3 = rot_centroids + (size_t)(c + 3u) * d_pad;
        if (c + 4u < nlist) __builtin_prefetch(rot_centroids + (size_t)(c + 4u) * d_pad, 0, 1);
        if (c + 5u < nlist) __builtin_prefetch(rot_centroids + (size_t)(c + 5u) * d_pad, 0, 1);
        if (c + 6u < nlist) __builtin_prefetch(rot_centroids + (size_t)(c + 6u) * d_pad, 0, 1);
        if (c + 7u < nlist) __builtin_prefetch(rot_centroids + (size_t)(c + 7u) * d_pad, 0, 1);

        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        for (uint32_t j = 0; j < d_pad; j += 8u) {
            __m256 vq = _mm256_load_ps(q_rot + j);
            a0 = _mm256_fmadd_ps(vq, _mm256_load_ps(c0 + j), a0);
            a1 = _mm256_fmadd_ps(vq, _mm256_load_ps(c1 + j), a1);
            a2 = _mm256_fmadd_ps(vq, _mm256_load_ps(c2 + j), a2);
            a3 = _mm256_fmadd_ps(vq, _mm256_load_ps(c3 + j), a3);
        }
        __m256 t01  = _mm256_hadd_ps(a0, a1);
        __m256 t23  = _mm256_hadd_ps(a2, a3);
        __m256 s    = _mm256_hadd_ps(t01, t23);
        __m128 sum4 = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
        float dots[4] __attribute__((aligned(16)));
        _mm_store_ps(dots, sum4);

        topk_push(probe_out, &len, eff, c + 0u, cent_norm2[c + 0u] - 2.0f * dots[0]);
        topk_push(probe_out, &len, eff, c + 1u, cent_norm2[c + 1u] - 2.0f * dots[1]);
        topk_push(probe_out, &len, eff, c + 2u, cent_norm2[c + 2u] - 2.0f * dots[2]);
        topk_push(probe_out, &len, eff, c + 3u, cent_norm2[c + 3u] - 2.0f * dots[3]);
    }
    for (; c < nlist; ++c) {
        const float *cc = rot_centroids + (size_t)c * d_pad;
        __m256 a0 = _mm256_setzero_ps();
        for (uint32_t j = 0; j < d_pad; j += 8u) {
            a0 = _mm256_fmadd_ps(_mm256_load_ps(q_rot + j), _mm256_load_ps(cc + j), a0);
        }
        topk_push(probe_out, &len, eff, c, cent_norm2[c] - 2.0f * hsum256_ps_k(a0));
    }
    qsort(probe_out, eff, sizeof(EaNeighbor), cmp_neighbor);
}

static void build_fastscan_luts_4bit_fused(const float *q_rot, const float *rc, uint32_t d_pad,
                                           float *qr_out, uint8_t *luts_out, float *vmin_out,
                                           float *delta_out, float *rq2_out, float *sum_qr_out) {
    __m256 v_min = _mm256_set1_ps(INFINITY);
    __m256 v_max = _mm256_set1_ps(-INFINITY);
    __m256 v_rq2 = _mm256_setzero_ps();
    __m256 v_sum = _mm256_setzero_ps();

    for (uint32_t j = 0; j < d_pad; j += 8u) {
        __m256 v = _mm256_sub_ps(_mm256_load_ps(q_rot + j), _mm256_load_ps(rc + j));
        _mm256_store_ps(qr_out + j, v);
        v_min = _mm256_min_ps(v_min, v);
        v_max = _mm256_max_ps(v_max, v);
        v_rq2 = _mm256_fmadd_ps(v, v, v_rq2);
        v_sum = _mm256_add_ps(v_sum, v);
    }

    float vmin  = hmin256_ps_k(v_min);
    float vmax  = hmax256_ps_k(v_max);
    float span  = vmax - vmin;
    float delta = (span > 1e-12f) ? (span * (1.0f / 15.0f)) : 0.0f;
    float inv_d = (span > 1e-12f) ? (15.0f / span) : 0.0f;

    const __m256  v_vmin  = _mm256_set1_ps(vmin);
    const __m256  v_inv_d = _mm256_set1_ps(inv_d);
    const __m256i v_zero  = _mm256_setzero_si256();
    const __m256i v_15    = _mm256_set1_epi32(15);

    for (uint32_t j = 0; j < d_pad; j += 8u) {
        __m256  v = _mm256_load_ps(qr_out + j);
        __m256i q = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_sub_ps(v, v_vmin), v_inv_d));
        q = _mm256_max_epi32(v_zero, _mm256_min_epi32(v_15, q));
        int32_t qa[8] __attribute__((aligned(32)));
        _mm256_store_si256((__m256i *)qa, q);

        uint8_t *L0 = luts_out + (size_t)(j >> 2) * 16u;
        uint32_t q0 = (uint32_t)qa[0], q1 = (uint32_t)qa[1], q2 = (uint32_t)qa[2], q3 = (uint32_t)qa[3];
        uint32_t p01 = (q0 << 8) | (q1 << 16) | ((q0 + q1) << 24);
        __m128i base0 = _mm_set1_epi32((int)p01);
        __m128i add0  = _mm_setr_epi32(0, (int)(q2 * 0x01010101u),
                                       (int)(q3 * 0x01010101u), (int)((q2 + q3) * 0x01010101u));
        _mm_store_si128((__m128i *)L0, _mm_add_epi8(base0, add0));

        uint8_t *L1 = L0 + 16u;
        uint32_t q4 = (uint32_t)qa[4], q5 = (uint32_t)qa[5], q6 = (uint32_t)qa[6], q7 = (uint32_t)qa[7];
        uint32_t p45 = (q4 << 8) | (q5 << 16) | ((q4 + q5) << 24);
        __m128i base1 = _mm_set1_epi32((int)p45);
        __m128i add1  = _mm_setr_epi32(0, (int)(q6 * 0x01010101u),
                                       (int)(q7 * 0x01010101u), (int)((q6 + q7) * 0x01010101u));
        _mm_store_si128((__m128i *)L1, _mm_add_epi8(base1, add1));
    }

    *vmin_out   = vmin;
    *delta_out  = delta;
    *rq2_out    = hsum256_ps_k(v_rq2);
    *sum_qr_out = hsum256_ps_k(v_sum);
}

static inline void fastscan_filter_8(__m256 lut_f, const Rq4Meta8 *m, uint32_t base_pos,
                                     uint32_t valid_n, __m256 v_rq2, __m256 v_two_vmin,
                                     __m256 v_two_delta, __m256 v_neg_sumqr,
                                     __m256 v_err_scale, __m256 v_tau, int heap_full,
                                     BlockCand *out_buf, uint32_t *out_n) {
    __m256 r2     = _mm256_load_ps(m->r2);
    __m256 two_sx = _mm256_load_ps(m->sx1);
    __m256 pc     = _mm256_load_ps(m->popcnt);
    __m256 err1   = _mm256_load_ps(m->err1);
    __m256 ip     = _mm256_fmadd_ps(v_two_delta, lut_f, _mm256_fmadd_ps(v_two_vmin, pc, v_neg_sumqr));
    __m256 dist1  = _mm256_fnmadd_ps(two_sx, ip, _mm256_add_ps(r2, v_rq2));
    __m256 lb     = _mm256_fnmadd_ps(v_err_scale, err1, dist1);

    int mask;
    if (!heap_full) {
        mask = (1 << valid_n) - 1;
    } else {
        mask = _mm256_movemask_ps(_mm256_cmp_ps(lb, v_tau, _CMP_LT_OQ));
        mask &= ((1 << valid_n) - 1);
        if (mask == 0) return;
    }
    float lb_arr[8] __attribute__((aligned(32)));
    _mm256_store_ps(lb_arr, lb);
    uint32_t n = *out_n;
    while (mask) {
        int b = __builtin_ctz(mask);
        mask &= (mask - 1);
        out_buf[n].pos = base_pos + (uint32_t)b;
        out_buf[n].lb  = lb_arr[b];
        n++;
    }
    *out_n = n;
}

static inline void refine_4bit_list(const Rq4Cluster *cl, const float *qr, uint32_t n_octets,
                                    size_t lsb_stride, float rq2, float neg15_sum,
                                    const BlockCand *buf, uint32_t n_cand,
                                    EaNeighbor *heap, uint32_t *hlen, uint32_t stage2_k) {
    const __m256i v_lshift = _mm256_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21);
    const __m256i v_mbit   = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    const __m256i v_mask7  = _mm256_set1_epi32(7);
    const __m256i v_eight  = _mm256_set1_epi32(8);

    for (uint32_t ci = 0; ci < n_cand; ++ci) {
        if (*hlen >= stage2_k && buf[ci].lb >= heap[0].dist) continue;
        uint32_t pos = buf[ci].pos;
        if (ci + 1u < n_cand) {
            __builtin_prefetch(cl->codes_lsb3 + (size_t)buf[ci + 1u].pos * lsb_stride, 0, 1);
        }

        uint32_t blk = pos >> 5, lane = pos & 31u;
        uint32_t byte_slot = (lane < 16u) ? (lane << 1) : (((lane - 16u) << 1) + 1u);
        const uint8_t *msb_base = cl->packed_msb + (size_t)blk * n_octets * 32u + byte_slot;
        const uint8_t *lsb_base = cl->codes_lsb3 + (size_t)pos * lsb_stride;

        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        uint32_t oct = 0;
        for (; oct + 2u <= n_octets; oct += 2u) {
            uint32_t w0, w1;
            memcpy(&w0, lsb_base + (size_t)oct * 3u, 4u);
            memcpy(&w1, lsb_base + (size_t)(oct + 1u) * 3u, 4u);
            uint32_t m0 = (uint32_t)msb_base[(size_t)oct * 32u];
            uint32_t m1 = (uint32_t)msb_base[(size_t)(oct + 1u) * 32u];

            __m256i l0  = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)w0), v_lshift), v_mask7);
            __m256i l1  = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)w1), v_lshift), v_mask7);
            __m256i me0 = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32((int)m0), v_mbit), v_mbit);
            __m256i me1 = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32((int)m1), v_mbit), v_mbit);
            __m256i g0  = _mm256_or_si256(l0, _mm256_and_si256(me0, v_eight));
            __m256i g1  = _mm256_or_si256(l1, _mm256_and_si256(me1, v_eight));

            acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(g0), _mm256_load_ps(qr + (size_t)oct * 8u), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(g1), _mm256_load_ps(qr + (size_t)(oct + 1u) * 8u), acc1);
        }
        for (; oct < n_octets; ++oct) {
            uint32_t w0;
            memcpy(&w0, lsb_base + (size_t)oct * 3u, 4u);
            uint32_t m0 = (uint32_t)msb_base[(size_t)oct * 32u];
            __m256i l0  = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)w0), v_lshift), v_mask7);
            __m256i me0 = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32((int)m0), v_mbit), v_mbit);
            __m256i g0  = _mm256_or_si256(l0, _mm256_and_si256(me0, v_eight));
            acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(g0), _mm256_load_ps(qr + (size_t)oct * 8u), acc0);
        }

        float dot_gq = hsum256_ps_k(_mm256_add_ps(acc0, acc1));
        float ip4    = 2.0f * dot_gq + neg15_sum;
        float r2_val = cl->meta[(size_t)blk * 4u + (lane >> 3)].r2[lane & 7u];
        float dist4  = r2_val + rq2 - cl->sx4[pos] * ip4;
        topk_push(heap, hlen, stage2_k, cl->ids[pos], dist4);
    }
}

static void quantize_rabitq4_bitplane(const float *o, uint32_t d_pad,
                                      uint8_t *msb_blk_base, uint32_t byte_slot,
                                      uint8_t *lsb3_out, float *r2_out,
                                      float *two_sx1_out, float *pc_out,
                                      float *err1_out, float *two_sx4_out) {
    const uint32_t n_octets = d_pad >> 3;
    double r2 = 0.0;
    float max_abs = 0.0f;
    for (uint32_t j = 0; j < d_pad; ++j) {
        float v = o[j];
        r2 += (double)v * (double)v;
        float av = fabsf(v);
        if (av > max_abs) max_abs = av;
    }
    *r2_out = (float)r2;
    if (r2 < 1e-20 || max_abs < 1e-12f) {
        for (uint32_t oct = 0; oct < n_octets; ++oct) {
            msb_blk_base[(size_t)oct * 32u + byte_slot] = 0xFFu;
            lsb3_out[(size_t)oct * 3u + 0u] = 0;
            lsb3_out[(size_t)oct * 3u + 1u] = 0;
            lsb3_out[(size_t)oct * 3u + 2u] = 0;
        }
        *two_sx1_out = 0.0f; *pc_out = (float)d_pad; *err1_out = 0.0f; *two_sx4_out = 0.0f;
        return;
    }

    float sigma = sqrtf((float)(r2 / (double)d_pad));
    static const float ALPHAS[12] = {
        1.6f, 1.9f, 2.2f, 2.5f, 2.8f, 3.1f, 3.4f, 3.7f, 4.1f, 4.6f, 5.2f, 6.0f
    };

    float best_t = 7.5f / max_abs;
    double best_score = -1.0, best_ip4 = 1.0;
    for (int m = 0; m < 13; ++m) {
        float t = (m < 12) ? (ALPHAS[m] / sigma) : (7.5f / max_abs);
        double ip = 0.0, norm_sq = 0.0;
        for (uint32_t j = 0; j < d_pad; ++j) {
            int g = (int)floorf(t * o[j] + 8.0f);
            if (g < 0) g = 0; else if (g > 15) g = 15;
            double ob = (double)(2 * g - 15);
            ip += ob * (double)o[j];
            norm_sq += ob * ob;
        }
        if (ip > 0.0 && norm_sq > 0.0) {
            double score = (ip * ip) / norm_sq;
            if (score > best_score) { best_score = score; best_t = t; best_ip4 = ip; }
        }
    }

    double ip1 = 0.0;
    uint32_t pc = 0;
    for (uint32_t oct = 0; oct < n_octets; ++oct) {
        uint32_t base_j = oct << 3;
        uint8_t msb = 0;
        uint32_t lsb24 = 0;
        for (uint32_t b = 0; b < 8u; ++b) {
            float oj = o[base_j + b];
            int g = (int)floorf(best_t * oj + 8.0f);
            if (g < 0) g = 0; else if (g > 15) g = 15;
            if (g >= 8) { msb |= (uint8_t)(1u << b); pc++; ip1 += (double)oj; }
            else        { ip1 -= (double)oj; }
            lsb24 |= ((uint32_t)(g & 7) << (3u * b));
        }
        msb_blk_base[(size_t)oct * 32u + byte_slot] = msb;
        uint8_t *dst = lsb3_out + (size_t)oct * 3u;
        dst[0] = (uint8_t)(lsb24 & 0xFFu);
        dst[1] = (uint8_t)((lsb24 >> 8) & 0xFFu);
        dst[2] = (uint8_t)((lsb24 >> 16) & 0xFFu);
    }

    double err1 = 0.0;
    if (ip1 > 1e-12 && d_pad > 1u) {
        double ratio = ((double)d_pad * r2) / (ip1 * ip1) - 1.0;
        if (ratio > 0.0) err1 = 2.0 * sqrt(r2 * ratio / (double)(d_pad - 1u));
    }

    *two_sx1_out = (ip1 > 1e-12)      ? (float)(2.0 * r2 / ip1)      : 0.0f;
    *pc_out      = (float)pc;
    *err1_out    = (float)err1;
    *two_sx4_out = (best_ip4 > 1e-12) ? (float)(2.0 * r2 / best_ip4) : 0.0f;
}

int ea_rabitq4b_build(EaRaBitQ4bIndex *idx, const float *db, uint32_t n, uint32_t d,
                      uint32_t nlist, int metric, uint64_t seed) {
    memset(idx, 0, sizeof(*idx));
    if (n == 0 || d == 0) return -1;
    if (nlist < 1u) nlist = 1u;
    if (nlist > n)  nlist = n;

    Rq4Impl *imp = (Rq4Impl *)calloc(1, sizeof(Rq4Impl));
    if (!imp) return -1;
    idx->impl = imp;

    if (ea_rotator_init(&imp->rot, d, seed) != 0) { ea_rabitq4b_free(idx); return -1; }
    const uint32_t d_pad = imp->rot.d_pad;
    const uint32_t n_octets = d_pad >> 3;
    const size_t lsb_stride = (size_t)n_octets * 3u;
    idx->n = n; idx->d = d; idx->d_pad = d_pad; idx->nlist = nlist; idx->metric = metric;

    const float *work_db = db;
    float *norm_tmp = NULL;
    if (metric == EA_METRIC_COSINE) {
        norm_tmp = (float *)ea_alloc_aligned((size_t)n * d * sizeof(float));
        if (!norm_tmp) { ea_rabitq4b_free(idx); return -1; }
        for (uint32_t i = 0; i < n; ++i)
            normalize_vec(db + (size_t)i * d, norm_tmp + (size_t)i * d, d);
        work_db = norm_tmp;
    }

    float *centroids   = (float *)ea_alloc_aligned((size_t)nlist * d * sizeof(float));
    imp->rot_centroids = (float *)ea_alloc_aligned((size_t)nlist * d_pad * sizeof(float));
    imp->cent_norm2    = (float *)ea_alloc_aligned((size_t)nlist * sizeof(float));
    imp->clusters      = (Rq4Cluster *)calloc(nlist, sizeof(Rq4Cluster));
    uint32_t *assign   = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    if (!centroids || !imp->rot_centroids || !imp->cent_norm2 || !imp->clusters || !assign) {
        free(assign); ea_free_aligned(centroids); ea_free_aligned(norm_tmp);
        ea_rabitq4b_free(idx); return -1;
    }

    if (nlist == 1u) {
        double *acc = (double *)calloc(d, sizeof(double));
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
        ea_rotator_apply(&imp->rot, centroids + (size_t)c * d, rc);
        imp->cent_norm2[c] = ea_dot_avx2(rc, rc, d_pad);
    }

    for (uint32_t i = 0; i < n; ++i) imp->clusters[assign[i]].count++;

    size_t idx_bytes = (size_t)nlist * (d_pad + 1u) * sizeof(float)
                     + (size_t)nlist * sizeof(Rq4Cluster)
                     + (size_t)d_pad * (3u + 2u * sizeof(uint32_t));

    uint32_t *cursor = (uint32_t *)calloc(nlist, sizeof(uint32_t));
    for (uint32_t c = 0; c < nlist; ++c) {
        Rq4Cluster *cl = &imp->clusters[c];
        cl->n_blocks = (cl->count + 31u) >> 5;
        if (cl->n_blocks == 0) continue;
        size_t msb_bytes  = (size_t)cl->n_blocks * n_octets * 32u;
        size_t lsb_bytes  = (size_t)cl->count * lsb_stride + 4u;
        size_t meta_bytes = (size_t)cl->n_blocks * 4u * sizeof(Rq4Meta8);
        cl->ids        = (uint32_t *)ea_alloc_aligned((size_t)cl->count * sizeof(uint32_t));
        cl->packed_msb = (uint8_t  *)ea_alloc_aligned(msb_bytes);
        cl->codes_lsb3 = (uint8_t  *)ea_alloc_aligned(lsb_bytes);
        cl->meta       = (Rq4Meta8 *)ea_alloc_aligned(meta_bytes);
        cl->sx4        = (float    *)ea_alloc_aligned((size_t)cl->count * sizeof(float));
        idx_bytes += (size_t)cl->count * (sizeof(uint32_t) + sizeof(float))
                   + msb_bytes + lsb_bytes + meta_bytes;
    }

    float *diff = (float *)ea_alloc_aligned((size_t)d * sizeof(float));
    float *rotv = (float *)ea_alloc_aligned((size_t)d_pad * sizeof(float));
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t c = assign[i];
        Rq4Cluster *cl = &imp->clusters[c];
        uint32_t pos = cursor[c]++;
        uint32_t blk = pos >> 5, lane = pos & 31u;
        uint32_t byte_slot = (lane < 16u) ? (lane << 1) : (((lane - 16u) << 1) + 1u);
        cl->ids[pos] = i;

        const float *v  = work_db + (size_t)i * d;
        const float *cc = centroids + (size_t)c * d;
        for (uint32_t j = 0; j < d; ++j) diff[j] = v[j] - cc[j];
        ea_rotator_apply(&imp->rot, diff, rotv);

        Rq4Meta8 *m = &cl->meta[(size_t)blk * 4u + (lane >> 3)];
        uint32_t off = lane & 7u;
        quantize_rabitq4_bitplane(rotv, d_pad,
                                  cl->packed_msb + (size_t)blk * n_octets * 32u, byte_slot,
                                  cl->codes_lsb3 + (size_t)pos * lsb_stride,
                                  &m->r2[off], &m->sx1[off], &m->popcnt[off],
                                  &m->err1[off], &cl->sx4[pos]);
    }

    ea_free_aligned(diff); ea_free_aligned(rotv);
    ea_free_aligned(centroids);
    free(cursor); free(assign); ea_free_aligned(norm_tmp);
    idx->index_bytes = idx_bytes;
    return 0;
}

void ea_rabitq4b_free(EaRaBitQ4bIndex *idx) {
    Rq4Impl *imp = (Rq4Impl *)idx->impl;
    if (!imp) return;
    ea_rotator_free(&imp->rot);
    ea_free_aligned(imp->rot_centroids);
    ea_free_aligned(imp->cent_norm2);
    if (imp->clusters) {
        for (uint32_t c = 0; c < idx->nlist; ++c) {
            ea_free_aligned(imp->clusters[c].ids);
            ea_free_aligned(imp->clusters[c].packed_msb);
            ea_free_aligned(imp->clusters[c].codes_lsb3);
            ea_free_aligned(imp->clusters[c].meta);
            ea_free_aligned(imp->clusters[c].sx4);
        }
        free(imp->clusters);
    }
    free(imp);
    idx->impl = NULL;
}

static inline void eval_block_32(__m256i s0, __m256i s1, __m256i s2, __m256i s3,
                                 const Rq4Meta8 *meta_blk, uint32_t base, uint32_t rem,
                                 __m256 v_rq2, __m256 v_two_vmin, __m256 v_two_delta,
                                 __m256 v_neg_sumqr, __m256 v_err_scale,
                                 __m256 v_tau, int heap_full,
                                 BlockCand *buf, uint32_t *n_cand) {
    uint32_t n0 = (rem >= 8u) ? 8u : rem;
    fastscan_filter_8(_mm256_cvtepi32_ps(s0), &meta_blk[0], base, n0,
                      v_rq2, v_two_vmin, v_two_delta, v_neg_sumqr, v_err_scale,
                      v_tau, heap_full, buf, n_cand);
    if (rem > 8u) {
        uint32_t n1 = (rem >= 16u) ? 8u : (rem - 8u);
        fastscan_filter_8(_mm256_cvtepi32_ps(s1), &meta_blk[1], base + 8u, n1,
                          v_rq2, v_two_vmin, v_two_delta, v_neg_sumqr, v_err_scale,
                          v_tau, heap_full, buf, n_cand);
    }
    if (rem > 16u) {
        uint32_t n2 = (rem >= 24u) ? 8u : (rem - 16u);
        fastscan_filter_8(_mm256_cvtepi32_ps(s2), &meta_blk[2], base + 16u, n2,
                          v_rq2, v_two_vmin, v_two_delta, v_neg_sumqr, v_err_scale,
                          v_tau, heap_full, buf, n_cand);
    }
    if (rem > 24u) {
        uint32_t n3 = (rem >= 32u) ? 8u : (rem - 24u);
        fastscan_filter_8(_mm256_cvtepi32_ps(s3), &meta_blk[3], base + 24u, n3,
                          v_rq2, v_two_vmin, v_two_delta, v_neg_sumqr, v_err_scale,
                          v_tau, heap_full, buf, n_cand);
    }
}

void ea_rabitq4b_search(const EaRaBitQ4bIndex *idx, const float *q, uint32_t k,
                        uint32_t nprobe, const float *optional_rerank_db,
                        uint32_t rerank_top, EaNeighbor *out) {
    Rq4Impl *imp = (Rq4Impl *)idx->impl;
    if (!imp || k == 0 || idx->n == 0) return;
    const uint32_t d = idx->d, d_pad = idx->d_pad;
    const uint32_t n_octets = d_pad >> 3;
    const size_t blk_bytes  = (size_t)n_octets * 32u;
    const size_t lsb_stride = (size_t)n_octets * 3u;
    const uint32_t eff_k    = (k < idx->n) ? k : idx->n;
    const int do_rerank     = (optional_rerank_db != NULL && rerank_top > 0);
    uint32_t stage2_k       = (do_rerank && rerank_top > eff_k) ? rerank_top : eff_k;
    if (stage2_k > idx->n) stage2_k = idx->n;

    float q_stack[2048] __attribute__((aligned(64)));
    float qrot_stack[2048] __attribute__((aligned(64)));
    float qr_stack[2048] __attribute__((aligned(64)));
    uint8_t luts_stack[8192] __attribute__((aligned(64)));

    float  *q_work = (d <= 2048u) ? q_stack : (float *)ea_alloc_aligned((size_t)d * sizeof(float));
    float  *q_rot  = (d_pad <= 2048u) ? qrot_stack : (float *)ea_alloc_aligned((size_t)d_pad * sizeof(float));
    float  *qr     = (d_pad <= 2048u) ? qr_stack : (float *)ea_alloc_aligned((size_t)d_pad * sizeof(float));
    size_t lut_bytes = (size_t)(d_pad >> 2) * 16u;
    uint8_t *luts  = (lut_bytes <= 8192u) ? luts_stack : (uint8_t *)ea_alloc_aligned(lut_bytes);

    if (idx->metric == EA_METRIC_COSINE) normalize_vec(q, q_work, d);
    else memcpy(q_work, q, (size_t)d * sizeof(float));

    ea_rotator_apply(&imp->rot, q_work, q_rot);

    uint32_t eff_probe = (nprobe == 0) ? 1u : (nprobe < idx->nlist ? nprobe : idx->nlist);
    EaNeighbor probe_stack[1024];
    EaNeighbor *probes = (eff_probe <= 1024u) ? probe_stack
                       : (EaNeighbor *)malloc((size_t)eff_probe * sizeof(EaNeighbor));
    if (idx->nlist == 1u) {
        probes[0].id = 0; probes[0].dist = 0.0f;
    } else {
        select_top_clusters_4way(imp->rot_centroids, imp->cent_norm2, idx->nlist, d_pad,
                                 q_rot, eff_probe, probes);
    }

    EaNeighbor heap_stack[1024];
    EaNeighbor *heap = (stage2_k == eff_k && !do_rerank) ? out
                     : ((stage2_k <= 1024u) ? heap_stack
                                            : (EaNeighbor *)malloc((size_t)stage2_k * sizeof(EaNeighbor)));
    uint32_t hlen = 0;

    const __m256i mask_0f   = _mm256_set1_epi8(0x0F);
    const __m256i mask_00ff = _mm256_set1_epi16(0x00FF);

    BlockCand cand_buf[64];

    for (uint32_t p = 0; p < eff_probe; ++p) {
        uint32_t cid = probes[p].id;
        const Rq4Cluster *cl = &imp->clusters[cid];
        if (cl->count == 0) continue;

        const float *rc = imp->rot_centroids + (size_t)cid * d_pad;
        float vmin, delta, rq2, sum_qr;
        build_fastscan_luts_4bit_fused(q_rot, rc, d_pad, qr, luts, &vmin, &delta, &rq2, &sum_qr);

        const float neg15_sum    = -15.0f * sum_qr;
        const float err_scale    = 2.6f * sqrtf(rq2 > 0.0f ? rq2 : 0.0f);
        const __m256 v_rq2       = _mm256_set1_ps(rq2);
        const __m256 v_two_vmin  = _mm256_set1_ps(2.0f * vmin);
        const __m256 v_two_delta = _mm256_set1_ps(2.0f * delta);
        const __m256 v_neg_sumqr = _mm256_set1_ps(-sum_qr);
        const __m256 v_err_scale = _mm256_set1_ps(err_scale);

        uint32_t blk = 0;
        for (; blk + 2u <= cl->n_blocks; blk += 2u) {
            const uint8_t *cp0 = cl->packed_msb + (size_t)blk * blk_bytes;
            const uint8_t *cp1 = cp0 + blk_bytes;
            if (blk + 2u < cl->n_blocks) {
                __builtin_prefetch(cp0 + 2u * blk_bytes, 0, 1);
                if (blk + 3u < cl->n_blocks) __builtin_prefetch(cp1 + 2u * blk_bytes, 0, 1);
                __builtin_prefetch(&cl->meta[(size_t)(blk + 2u) * 4u], 0, 1);
            }

            __m256i s0_0, s0_1, s0_2, s0_3;
            __m256i s1_0, s1_1, s1_2, s1_3;

            if (n_octets <= 512u) {
                __m256i acc0_even = _mm256_setzero_si256();
                __m256i acc0_odd  = _mm256_setzero_si256();
                __m256i acc1_even = _mm256_setzero_si256();
                __m256i acc1_odd  = _mm256_setzero_si256();
                uint32_t oct = 0;
                for (; oct + 2u <= n_octets; oct += 2u) {
                    const uint8_t *lp = luts + (size_t)oct * 32u;
                    const uint8_t *p0 = cp0  + (size_t)oct * 32u;
                    const uint8_t *p1 = cp1  + (size_t)oct * 32u;

                    __m256i l0 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)lp));
                    __m256i l1 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)(lp + 16)));
                    __m256i c0 = _mm256_load_si256((const __m256i *)p0);
                    __m256i r0 = _mm256_add_epi8(
                        _mm256_shuffle_epi8(l0, _mm256_and_si256(c0, mask_0f)),
                        _mm256_shuffle_epi8(l1, _mm256_and_si256(_mm256_srli_epi16(c0, 4), mask_0f)));
                    __m256i c1 = _mm256_load_si256((const __m256i *)p1);
                    __m256i r1 = _mm256_add_epi8(
                        _mm256_shuffle_epi8(l0, _mm256_and_si256(c1, mask_0f)),
                        _mm256_shuffle_epi8(l1, _mm256_and_si256(_mm256_srli_epi16(c1, 4), mask_0f)));

                    l0 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)(lp + 32)));
                    l1 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)(lp + 48)));
                    c0 = _mm256_load_si256((const __m256i *)(p0 + 32));
                    r0 = _mm256_add_epi8(r0, _mm256_add_epi8(
                        _mm256_shuffle_epi8(l0, _mm256_and_si256(c0, mask_0f)),
                        _mm256_shuffle_epi8(l1, _mm256_and_si256(_mm256_srli_epi16(c0, 4), mask_0f))));
                    c1 = _mm256_load_si256((const __m256i *)(p1 + 32));
                    r1 = _mm256_add_epi8(r1, _mm256_add_epi8(
                        _mm256_shuffle_epi8(l0, _mm256_and_si256(c1, mask_0f)),
                        _mm256_shuffle_epi8(l1, _mm256_and_si256(_mm256_srli_epi16(c1, 4), mask_0f))));

                    acc0_even = _mm256_add_epi16(acc0_even, _mm256_and_si256(r0, mask_00ff));
                    acc0_odd  = _mm256_add_epi16(acc0_odd,  _mm256_srli_epi16(r0, 8));
                    acc1_even = _mm256_add_epi16(acc1_even, _mm256_and_si256(r1, mask_00ff));
                    acc1_odd  = _mm256_add_epi16(acc1_odd,  _mm256_srli_epi16(r1, 8));
                }
                if (oct < n_octets) {
                    const uint8_t *lp = luts + (size_t)oct * 32u;
                    __m256i l0 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)lp));
                    __m256i l1 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)(lp + 16)));
                    __m256i c0 = _mm256_load_si256((const __m256i *)(cp0 + (size_t)oct * 32u));
                    __m256i r0 = _mm256_add_epi8(
                        _mm256_shuffle_epi8(l0, _mm256_and_si256(c0, mask_0f)),
                        _mm256_shuffle_epi8(l1, _mm256_and_si256(_mm256_srli_epi16(c0, 4), mask_0f)));
                    __m256i c1 = _mm256_load_si256((const __m256i *)(cp1 + (size_t)oct * 32u));
                    __m256i r1 = _mm256_add_epi8(
                        _mm256_shuffle_epi8(l0, _mm256_and_si256(c1, mask_0f)),
                        _mm256_shuffle_epi8(l1, _mm256_and_si256(_mm256_srli_epi16(c1, 4), mask_0f)));
                    acc0_even = _mm256_add_epi16(acc0_even, _mm256_and_si256(r0, mask_00ff));
                    acc0_odd  = _mm256_add_epi16(acc0_odd,  _mm256_srli_epi16(r0, 8));
                    acc1_even = _mm256_add_epi16(acc1_even, _mm256_and_si256(r1, mask_00ff));
                    acc1_odd  = _mm256_add_epi16(acc1_odd,  _mm256_srli_epi16(r1, 8));
                }
                s0_0 = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(acc0_even));
                s0_1 = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc0_even, 1));
                s0_2 = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(acc0_odd));
                s0_3 = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc0_odd, 1));
                s1_0 = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(acc1_even));
                s1_1 = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc1_even, 1));
                s1_2 = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(acc1_odd));
                s1_3 = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc1_odd, 1));
            } else {
                s0_0 = _mm256_setzero_si256(); s0_1 = _mm256_setzero_si256();
                s0_2 = _mm256_setzero_si256(); s0_3 = _mm256_setzero_si256();
                s1_0 = _mm256_setzero_si256(); s1_1 = _mm256_setzero_si256();
                s1_2 = _mm256_setzero_si256(); s1_3 = _mm256_setzero_si256();
                uint32_t oct = 0;
                while (oct < n_octets) {
                    uint32_t oct_end = oct + 512u;
                    if (oct_end > n_octets) oct_end = n_octets;
                    __m256i acc0_even = _mm256_setzero_si256();
                    __m256i acc0_odd  = _mm256_setzero_si256();
                    __m256i acc1_even = _mm256_setzero_si256();
                    __m256i acc1_odd  = _mm256_setzero_si256();
                    for (; oct + 2u <= oct_end; oct += 2u) {
                        const uint8_t *lp = luts + (size_t)oct * 32u;
                        const uint8_t *p0 = cp0  + (size_t)oct * 32u;
                        const uint8_t *p1 = cp1  + (size_t)oct * 32u;
                        __m256i l0 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)lp));
                        __m256i l1 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)(lp + 16)));
                        __m256i c0 = _mm256_load_si256((const __m256i *)p0);
                        __m256i r0 = _mm256_add_epi8(
                            _mm256_shuffle_epi8(l0, _mm256_and_si256(c0, mask_0f)),
                            _mm256_shuffle_epi8(l1, _mm256_and_si256(_mm256_srli_epi16(c0, 4), mask_0f)));
                        __m256i c1 = _mm256_load_si256((const __m256i *)p1);
                        __m256i r1 = _mm256_add_epi8(
                            _mm256_shuffle_epi8(l0, _mm256_and_si256(c1, mask_0f)),
                            _mm256_shuffle_epi8(l1, _mm256_and_si256(_mm256_srli_epi16(c1, 4), mask_0f)));
                        l0 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)(lp + 32)));
                        l1 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)(lp + 48)));
                        c0 = _mm256_load_si256((const __m256i *)(p0 + 32));
                        r0 = _mm256_add_epi8(r0, _mm256_add_epi8(
                            _mm256_shuffle_epi8(l0, _mm256_and_si256(c0, mask_0f)),
                            _mm256_shuffle_epi8(l1, _mm256_and_si256(_mm256_srli_epi16(c0, 4), mask_0f))));
                        c1 = _mm256_load_si256((const __m256i *)(p1 + 32));
                        r1 = _mm256_add_epi8(r1, _mm256_add_epi8(
                            _mm256_shuffle_epi8(l0, _mm256_and_si256(c1, mask_0f)),
                            _mm256_shuffle_epi8(l1, _mm256_and_si256(_mm256_srli_epi16(c1, 4), mask_0f))));
                        acc0_even = _mm256_add_epi16(acc0_even, _mm256_and_si256(r0, mask_00ff));
                        acc0_odd  = _mm256_add_epi16(acc0_odd,  _mm256_srli_epi16(r0, 8));
                        acc1_even = _mm256_add_epi16(acc1_even, _mm256_and_si256(r1, mask_00ff));
                        acc1_odd  = _mm256_add_epi16(acc1_odd,  _mm256_srli_epi16(r1, 8));
                    }
                    if (oct < oct_end) {
                        const uint8_t *lp = luts + (size_t)oct * 32u;
                        __m256i l0 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)lp));
                        __m256i l1 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)(lp + 16)));
                        __m256i c0 = _mm256_load_si256((const __m256i *)(cp0 + (size_t)oct * 32u));
                        __m256i r0 = _mm256_add_epi8(
                            _mm256_shuffle_epi8(l0, _mm256_and_si256(c0, mask_0f)),
                            _mm256_shuffle_epi8(l1, _mm256_and_si256(_mm256_srli_epi16(c0, 4), mask_0f)));
                        __m256i c1 = _mm256_load_si256((const __m256i *)(cp1 + (size_t)oct * 32u));
                        __m256i r1 = _mm256_add_epi8(
                            _mm256_shuffle_epi8(l0, _mm256_and_si256(c1, mask_0f)),
                            _mm256_shuffle_epi8(l1, _mm256_and_si256(_mm256_srli_epi16(c1, 4), mask_0f)));
                        acc0_even = _mm256_add_epi16(acc0_even, _mm256_and_si256(r0, mask_00ff));
                        acc0_odd  = _mm256_add_epi16(acc0_odd,  _mm256_srli_epi16(r0, 8));
                        acc1_even = _mm256_add_epi16(acc1_even, _mm256_and_si256(r1, mask_00ff));
                        acc1_odd  = _mm256_add_epi16(acc1_odd,  _mm256_srli_epi16(r1, 8));
                        oct++;
                    }
                    s0_0 = _mm256_add_epi32(s0_0, _mm256_cvtepu16_epi32(_mm256_castsi256_si128(acc0_even)));
                    s0_1 = _mm256_add_epi32(s0_1, _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc0_even, 1)));
                    s0_2 = _mm256_add_epi32(s0_2, _mm256_cvtepu16_epi32(_mm256_castsi256_si128(acc0_odd)));
                    s0_3 = _mm256_add_epi32(s0_3, _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc0_odd, 1)));
                    s1_0 = _mm256_add_epi32(s1_0, _mm256_cvtepu16_epi32(_mm256_castsi256_si128(acc1_even)));
                    s1_1 = _mm256_add_epi32(s1_1, _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc1_even, 1)));
                    s1_2 = _mm256_add_epi32(s1_2, _mm256_cvtepu16_epi32(_mm256_castsi256_si128(acc1_odd)));
                    s1_3 = _mm256_add_epi32(s1_3, _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc1_odd, 1)));
                }
            }

            uint32_t n_cand = 0;
            int heap_full = (hlen >= stage2_k);
            __m256 v_tau  = _mm256_set1_ps(heap_full ? heap[0].dist : INFINITY);

            uint32_t base0 = blk << 5;
            eval_block_32(s0_0, s0_1, s0_2, s0_3, &cl->meta[(size_t)blk * 4u], base0, cl->count - base0,
                          v_rq2, v_two_vmin, v_two_delta, v_neg_sumqr, v_err_scale,
                          v_tau, heap_full, cand_buf, &n_cand);

            uint32_t base1 = (blk + 1u) << 5;
            eval_block_32(s1_0, s1_1, s1_2, s1_3, &cl->meta[(size_t)(blk + 1u) * 4u], base1, cl->count - base1,
                          v_rq2, v_two_vmin, v_two_delta, v_neg_sumqr, v_err_scale,
                          v_tau, heap_full, cand_buf, &n_cand);

            if (n_cand > 0) {
                refine_4bit_list(cl, qr, n_octets, lsb_stride, rq2, neg15_sum,
                                 cand_buf, n_cand, heap, &hlen, stage2_k);
            }
        }

        if (blk < cl->n_blocks) {
            const uint8_t *cp0 = cl->packed_msb + (size_t)blk * blk_bytes;
            __m256i s0_0, s0_1, s0_2, s0_3;

            if (n_octets <= 512u) {
                __m256i acc_even = _mm256_setzero_si256();
                __m256i acc_odd  = _mm256_setzero_si256();
                uint32_t oct = 0;
                for (; oct + 2u <= n_octets; oct += 2u) {
                    const uint8_t *lp = luts + (size_t)oct * 32u;
                    const uint8_t *p0 = cp0  + (size_t)oct * 32u;
                    __m256i l0 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)lp));
                    __m256i l1 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)(lp + 16)));
                    __m256i c0 = _mm256_load_si256((const __m256i *)p0);
                    __m256i r0 = _mm256_add_epi8(
                        _mm256_shuffle_epi8(l0, _mm256_and_si256(c0, mask_0f)),
                        _mm256_shuffle_epi8(l1, _mm256_and_si256(_mm256_srli_epi16(c0, 4), mask_0f)));
                    l0 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)(lp + 32)));
                    l1 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)(lp + 48)));
                    c0 = _mm256_load_si256((const __m256i *)(p0 + 32));
                    r0 = _mm256_add_epi8(r0, _mm256_add_epi8(
                        _mm256_shuffle_epi8(l0, _mm256_and_si256(c0, mask_0f)),
                        _mm256_shuffle_epi8(l1, _mm256_and_si256(_mm256_srli_epi16(c0, 4), mask_0f))));
                    acc_even = _mm256_add_epi16(acc_even, _mm256_and_si256(r0, mask_00ff));
                    acc_odd  = _mm256_add_epi16(acc_odd,  _mm256_srli_epi16(r0, 8));
                }
                if (oct < n_octets) {
                    const uint8_t *lp = luts + (size_t)oct * 32u;
                    __m256i l0 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)lp));
                    __m256i l1 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)(lp + 16)));
                    __m256i c0 = _mm256_load_si256((const __m256i *)(cp0 + (size_t)oct * 32u));
                    __m256i r0 = _mm256_add_epi8(
                        _mm256_shuffle_epi8(l0, _mm256_and_si256(c0, mask_0f)),
                        _mm256_shuffle_epi8(l1, _mm256_and_si256(_mm256_srli_epi16(c0, 4), mask_0f)));
                    acc_even = _mm256_add_epi16(acc_even, _mm256_and_si256(r0, mask_00ff));
                    acc_odd  = _mm256_add_epi16(acc_odd,  _mm256_srli_epi16(r0, 8));
                }
                s0_0 = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(acc_even));
                s0_1 = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc_even, 1));
                s0_2 = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(acc_odd));
                s0_3 = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc_odd, 1));
            } else {
                s0_0 = _mm256_setzero_si256(); s0_1 = _mm256_setzero_si256();
                s0_2 = _mm256_setzero_si256(); s0_3 = _mm256_setzero_si256();
                uint32_t oct = 0;
                while (oct < n_octets) {
                    uint32_t oct_end = oct + 512u;
                    if (oct_end > n_octets) oct_end = n_octets;
                    __m256i acc_even = _mm256_setzero_si256();
                    __m256i acc_odd  = _mm256_setzero_si256();
                    for (; oct + 2u <= oct_end; oct += 2u) {
                        const uint8_t *lp = luts + (size_t)oct * 32u;
                        const uint8_t *p0 = cp0  + (size_t)oct * 32u;
                        __m256i l0 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)lp));
                        __m256i l1 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)(lp + 16)));
                        __m256i c0 = _mm256_load_si256((const __m256i *)p0);
                        __m256i r0 = _mm256_add_epi8(
                            _mm256_shuffle_epi8(l0, _mm256_and_si256(c0, mask_0f)),
                            _mm256_shuffle_epi8(l1, _mm256_and_si256(_mm256_srli_epi16(c0, 4), mask_0f)));
                        l0 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)(lp + 32)));
                        l1 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)(lp + 48)));
                        c0 = _mm256_load_si256((const __m256i *)(p0 + 32));
                        r0 = _mm256_add_epi8(r0, _mm256_add_epi8(
                            _mm256_shuffle_epi8(l0, _mm256_and_si256(c0, mask_0f)),
                            _mm256_shuffle_epi8(l1, _mm256_and_si256(_mm256_srli_epi16(c0, 4), mask_0f))));
                        acc_even = _mm256_add_epi16(acc_even, _mm256_and_si256(r0, mask_00ff));
                        acc_odd  = _mm256_add_epi16(acc_odd,  _mm256_srli_epi16(r0, 8));
                    }
                    if (oct < oct_end) {
                        const uint8_t *lp = luts + (size_t)oct * 32u;
                        __m256i l0 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)lp));
                        __m256i l1 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)(lp + 16)));
                        __m256i c0 = _mm256_load_si256((const __m256i *)(cp0 + (size_t)oct * 32u));
                        __m256i r0 = _mm256_add_epi8(
                            _mm256_shuffle_epi8(l0, _mm256_and_si256(c0, mask_0f)),
                            _mm256_shuffle_epi8(l1, _mm256_and_si256(_mm256_srli_epi16(c0, 4), mask_0f)));
                        acc_even = _mm256_add_epi16(acc_even, _mm256_and_si256(r0, mask_00ff));
                        acc_odd  = _mm256_add_epi16(acc_odd,  _mm256_srli_epi16(r0, 8));
                        oct++;
                    }
                    s0_0 = _mm256_add_epi32(s0_0, _mm256_cvtepu16_epi32(_mm256_castsi256_si128(acc_even)));
                    s0_1 = _mm256_add_epi32(s0_1, _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc_even, 1)));
                    s0_2 = _mm256_add_epi32(s0_2, _mm256_cvtepu16_epi32(_mm256_castsi256_si128(acc_odd)));
                    s0_3 = _mm256_add_epi32(s0_3, _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc_odd, 1)));
                }
            }

            uint32_t n_cand = 0;
            int heap_full = (hlen >= stage2_k);
            __m256 v_tau  = _mm256_set1_ps(heap_full ? heap[0].dist : INFINITY);
            uint32_t base0 = blk << 5;
            eval_block_32(s0_0, s0_1, s0_2, s0_3, &cl->meta[(size_t)blk * 4u], base0, cl->count - base0,
                          v_rq2, v_two_vmin, v_two_delta, v_neg_sumqr, v_err_scale,
                          v_tau, heap_full, cand_buf, &n_cand);
            if (n_cand > 0) {
                refine_4bit_list(cl, qr, n_octets, lsb_stride, rq2, neg15_sum,
                                 cand_buf, n_cand, heap, &hlen, stage2_k);
            }
        }
    }

    if (do_rerank) {
        uint32_t rlen = 0;
        for (uint32_t i = 0; i < hlen; ++i) {
            uint32_t id = heap[i].id;
            float dist = (idx->metric == EA_METRIC_COSINE)
                       ? cosine_dist_from_raw(optional_rerank_db + (size_t)id * d, q_work, d)
                       : ea_l2_sq_avx2(optional_rerank_db + (size_t)id * d, q_work, d);
            topk_push(out, &rlen, eff_k, id, dist);
        }
        qsort(out, rlen, sizeof(EaNeighbor), cmp_neighbor);
        fill_tail_inf(out, rlen, k);
    } else {
        qsort(heap, hlen, sizeof(EaNeighbor), cmp_neighbor);
        if (idx->metric == EA_METRIC_COSINE) {
            for (uint32_t i = 0; i < hlen; ++i) heap[i].dist *= 0.5f;
        }
        uint32_t copy_n = (hlen < eff_k) ? hlen : eff_k;
        if (heap != out) memcpy(out, heap, copy_n * sizeof(EaNeighbor));
        fill_tail_inf(out, copy_n, k);
    }

    if (heap != out && heap != heap_stack) free(heap);
    if (probes != probe_stack) free(probes);
    if (q_work != q_stack) ea_free_aligned(q_work);
    if (q_rot  != qrot_stack) ea_free_aligned(q_rot);
    if (qr     != qr_stack) ea_free_aligned(qr);
    if (luts   != luts_stack) ea_free_aligned(luts);
}
