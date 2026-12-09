#include "evoann.h"
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint32_t  count;
    uint32_t  n_blocks;
    uint32_t *ids;
    uint8_t  *packed_msb;   /* n_blocks * (d_pad / 8) * 32 bytes */
    uint8_t  *codes_lsb3;   /* count * (d_pad / 8) * 3 + 4 bytes */
    float    *r2;           /* [n_blocks * 32] */
    float    *sx1;          /* 2 * r2 / ip1 [n_blocks * 32] */
    float    *popcnt;       /* [n_blocks * 32] */
    float    *sx4;          /* 2 * r2 / ip4 [count] */
} Rq4Cluster;

typedef struct {
    EaRotator   rot;
    float      *centroids;      /* freed after build (raw centroids dropped) */
    float      *rot_centroids;  /* nlist * d_pad */
    float      *centroid_norms; /* nlist */
    Rq4Cluster *clusters;       /* nlist */
} Rq4Impl;

typedef struct {
    uint32_t cid;
    uint32_t pos;
    float    dist;
} CandSlot;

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

static inline void cand_push(CandSlot *h, uint32_t *len, uint32_t k,
                             uint32_t cid, uint32_t pos, float dist) {
    if (*len < k) {
        uint32_t i = (*len)++;
        while (i > 0) {
            uint32_t p = (i - 1u) >> 1;
            if (h[p].dist >= dist) break;
            h[i] = h[p]; i = p;
        }
        h[i].cid = cid; h[i].pos = pos; h[i].dist = dist;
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
        h[i].cid = cid; h[i].pos = pos; h[i].dist = dist;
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

static int cmp_cand_cid(const void *a, const void *b) {
    const CandSlot *ca = (const CandSlot *)a;
    const CandSlot *cb = (const CandSlot *)b;
    if (ca->cid != cb->cid) return (ca->cid < cb->cid) ? -1 : 1;
    return (ca->pos < cb->pos) ? -1 : (ca->pos > cb->pos ? 1 : 0);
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

/* 4-way parallel AVX2 centroid scoring in rotated space:
 *   dist(c) = ||q_rot||^2 + ||c_rot||^2 - 2 * <q_rot, c_rot>
 */
static void select_top_clusters_rot(const float *rot_centroids, const float *centroid_norms,
                                    uint32_t nlist, uint32_t d_pad, const float *q_rot,
                                    uint32_t nprobe, EaNeighbor *probe_out) {
    uint32_t eff = (nprobe < nlist) ? nprobe : nlist;
    if (eff == 0) return;

    /* q_norm2 */
    __m256 qn_acc = _mm256_setzero_ps();
    uint32_t j = 0;
    for (; j + 8u <= d_pad; j += 8u) {
        __m256 qv = _mm256_load_ps(q_rot + j);
        qn_acc = _mm256_fmadd_ps(qv, qv, qn_acc);
    }
    float q_norm2 = hsum256_ps_k(qn_acc);
    for (; j < d_pad; ++j) q_norm2 += q_rot[j] * q_rot[j];

    uint32_t len = 0;
    uint32_t c = 0;

    for (; c + 4u <= nlist; c += 4u) {
        const float *c0 = rot_centroids + (size_t)c * d_pad;
        const float *c1 = rot_centroids + (size_t)(c + 1u) * d_pad;
        const float *c2 = rot_centroids + (size_t)(c + 2u) * d_pad;
        const float *c3 = rot_centroids + (size_t)(c + 3u) * d_pad;

        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();

        uint32_t jj = 0;
        for (; jj + 8u <= d_pad; jj += 8u) {
            __m256 qv = _mm256_load_ps(q_rot + jj);
            acc0 = _mm256_fmadd_ps(qv, _mm256_load_ps(c0 + jj), acc0);
            acc1 = _mm256_fmadd_ps(qv, _mm256_load_ps(c1 + jj), acc1);
            acc2 = _mm256_fmadd_ps(qv, _mm256_load_ps(c2 + jj), acc2);
            acc3 = _mm256_fmadd_ps(qv, _mm256_load_ps(c3 + jj), acc3);
        }
        for (; jj < d_pad; ++jj) {
            float qv = q_rot[jj];
            /* scalar tail (should not happen for d_pad multiple of 8) */
            acc0 = _mm256_add_ps(acc0, _mm256_set1_ps(qv * c0[jj]));
            acc1 = _mm256_add_ps(acc1, _mm256_set1_ps(qv * c1[jj]));
            acc2 = _mm256_add_ps(acc2, _mm256_set1_ps(qv * c2[jj]));
            acc3 = _mm256_add_ps(acc3, _mm256_set1_ps(qv * c3[jj]));
        }

        float d0 = q_norm2 + centroid_norms[c]        - 2.0f * hsum256_ps_k(acc0);
        float d1 = q_norm2 + centroid_norms[c + 1u]    - 2.0f * hsum256_ps_k(acc1);
        float d2 = q_norm2 + centroid_norms[c + 2u]    - 2.0f * hsum256_ps_k(acc2);
        float d3 = q_norm2 + centroid_norms[c + 3u]    - 2.0f * hsum256_ps_k(acc3);

        topk_push(probe_out, &len, eff, c,        d0);
        topk_push(probe_out, &len, eff, c + 1u,   d1);
        topk_push(probe_out, &len, eff, c + 2u,   d2);
        topk_push(probe_out, &len, eff, c + 3u,   d3);
    }

    for (; c < nlist; ++c) {
        const float *cc = rot_centroids + (size_t)c * d_pad;
        float dot = 0.0f;
        for (uint32_t jj = 0; jj < d_pad; ++jj) dot += q_rot[jj] * cc[jj];
        float dist = q_norm2 + centroid_norms[c] - 2.0f * dot;
        topk_push(probe_out, &len, eff, c, dist);
    }

    qsort(probe_out, eff, sizeof(EaNeighbor), cmp_neighbor);
}

/* AVX2 min/max + sum/sumsq for qr vector */
static inline void qr_stats_avx2(const float *qr, uint32_t n,
                                 float *vmin, float *vmax, float *rq2, float *sum_qr) {
    __m256 minv = _mm256_set1_ps(INFINITY);
    __m256 maxv = _mm256_set1_ps(-INFINITY);
    __m256 acc_sq = _mm256_setzero_ps();
    __m256 acc_sum = _mm256_setzero_ps();
    uint32_t j = 0;
    for (; j + 8u <= n; j += 8u) {
        __m256 v = _mm256_load_ps(qr + j);
        minv = _mm256_min_ps(minv, v);
        maxv = _mm256_max_ps(maxv, v);
        acc_sq = _mm256_fmadd_ps(v, v, acc_sq);
        acc_sum = _mm256_add_ps(acc_sum, v);
    }
    float min_arr[8], max_arr[8], sq_arr[8], sum_arr[8];
    _mm256_storeu_ps(min_arr, minv);
    _mm256_storeu_ps(max_arr, maxv);
    _mm256_storeu_ps(sq_arr, acc_sq);
    _mm256_storeu_ps(sum_arr, acc_sum);
    float mn = min_arr[0], mx = max_arr[0];
    double sq = 0.0, sm = 0.0;
    for (int i = 0; i < 8; ++i) {
        if (min_arr[i] < mn) mn = min_arr[i];
        if (max_arr[i] > mx) mx = max_arr[i];
        sq += (double)sq_arr[i];
        sm += (double)sum_arr[i];
    }
    for (; j < n; ++j) {
        float v = qr[j];
        if (v < mn) mn = v;
        if (v > mx) mx = v;
        sq += (double)v * (double)v;
        sm += (double)v;
    }
    *vmin = mn; *vmax = mx; *rq2 = (float)sq; *sum_qr = (float)sm;
}

static void build_fastscan_luts_5bit(const float *qr, uint32_t d_pad,
                                     uint8_t *luts_out, float *vmin_out,
                                     float *delta_out, float *rq2_out, float *sum_qr_out) {
    float vmin, vmax, rq2, sum_qr;
    qr_stats_avx2(qr, d_pad, &vmin, &vmax, &rq2, &sum_qr);

    float span  = vmax - vmin;
    float delta = (span > 1e-12f) ? (span * (1.0f / 31.0f)) : 0.0f;
    float inv_d = (span > 1e-12f) ? (31.0f / span) : 0.0f;

    const uint32_t n_groups = d_pad >> 2;
    for (uint32_t g = 0; g < n_groups; ++g) {
        const float *qg = qr + (size_t)g * 4u;
        uint8_t q0 = (uint8_t)(int)((qg[0] - vmin) * inv_d + 0.5f);
        uint8_t q1 = (uint8_t)(int)((qg[1] - vmin) * inv_d + 0.5f);
        uint8_t q2 = (uint8_t)(int)((qg[2] - vmin) * inv_d + 0.5f);
        uint8_t q3 = (uint8_t)(int)((qg[3] - vmin) * inv_d + 0.5f);
        if (q0 > 31u) q0 = 31u;
        if (q1 > 31u) q1 = 31u;
        if (q2 > 31u) q2 = 31u;
        if (q3 > 31u) q3 = 31u;
        uint8_t *L = luts_out + (size_t)g * 16u;
        L[0] = 0;  L[1] = q0; L[2] = q1; L[3] = (uint8_t)(q0 + q1);
        L[4] = q2; L[5] = (uint8_t)(q0 + q2); L[6] = (uint8_t)(q1 + q2); L[7] = (uint8_t)(q0 + q1 + q2);
        L[8] = q3; L[9] = (uint8_t)(q0 + q3); L[10] = (uint8_t)(q1 + q3); L[11] = (uint8_t)(q0 + q1 + q3);
        L[12] = (uint8_t)(q2 + q3); L[13] = (uint8_t)(q0 + q2 + q3);
        L[14] = (uint8_t)(q1 + q2 + q3); L[15] = (uint8_t)(q0 + q1 + q2 + q3);
    }
    *vmin_out = vmin; *delta_out = delta; *rq2_out = rq2; *sum_qr_out = sum_qr;
}

static inline void fastscan_push_8_cand(__m256 lut_f, const float *r2_p, const float *two_sx1_p,
                                        const float *pc_p, uint32_t cid, uint32_t base_pos,
                                        uint32_t valid_n, __m256 v_rq2, __m256 v_two_vmin,
                                        __m256 v_two_delta, __m256 v_neg_sumqr,
                                        CandSlot *heap, uint32_t *hlen, uint32_t cand_k) {
    __m256 r2     = _mm256_load_ps(r2_p);
    __m256 two_sx = _mm256_load_ps(two_sx1_p);
    __m256 pc     = _mm256_load_ps(pc_p);
    __m256 ip     = _mm256_fmadd_ps(v_two_delta, lut_f, _mm256_fmadd_ps(v_two_vmin, pc, v_neg_sumqr));
    __m256 dist   = _mm256_fnmadd_ps(two_sx, ip, _mm256_add_ps(r2, v_rq2));

    int mask;
    if (*hlen < cand_k) {
        mask = (1 << valid_n) - 1;
    } else {
        __m256 thresh = _mm256_set1_ps(heap[0].dist);
        mask = _mm256_movemask_ps(_mm256_cmp_ps(dist, thresh, _CMP_LT_OQ));
        mask &= ((1 << valid_n) - 1);
        if (mask == 0) return;
    }
    float d_arr[8] __attribute__((aligned(32)));
    _mm256_store_ps(d_arr, dist);
    while (mask) {
        int b = __builtin_ctz(mask);
        mask &= (mask - 1);
        cand_push(heap, hlen, cand_k, cid, base_pos + (uint32_t)b, d_arr[b]);
    }
}

static void quantize_rabitq4_bitplane(const float *o, uint32_t d_pad,
                                      uint8_t *msb_blk_base, uint32_t byte_slot,
                                      uint8_t *lsb3_out, float *r2_out,
                                      float *two_sx1_out, float *pc_out, float *two_sx4_out) {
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
        *two_sx1_out = 0.0f; *pc_out = (float)d_pad; *two_sx4_out = 0.0f;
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
    *two_sx1_out = (ip1 > 1e-12)      ? (float)(2.0 * r2 / ip1)      : 0.0f;
    *pc_out      = (float)pc;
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

    imp->centroids        = (float *)ea_alloc_aligned((size_t)nlist * d * sizeof(float));
    imp->rot_centroids    = (float *)ea_alloc_aligned((size_t)nlist * d_pad * sizeof(float));
    imp->centroid_norms   = (float *)ea_alloc_aligned((size_t)nlist * sizeof(float));
    imp->clusters         = (Rq4Cluster *)calloc(nlist, sizeof(Rq4Cluster));
    uint32_t *assign      = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    if (!imp->centroids || !imp->rot_centroids || !imp->centroid_norms || !imp->clusters || !assign) {
        free(assign); ea_free_aligned(norm_tmp); ea_rabitq4b_free(idx); return -1;
    }

    if (nlist == 1u) {
        double *acc = (double *)calloc(d, sizeof(double));
        if (!acc) { free(assign); ea_free_aligned(norm_tmp); ea_rabitq4b_free(idx); return -1; }
        for (uint32_t i = 0; i < n; ++i) {
            const float *v = work_db + (size_t)i * d;
            for (uint32_t j = 0; j < d; ++j) acc[j] += (double)v[j];
            assign[i] = 0;
        }
        double inv = 1.0 / (double)n;
        for (uint32_t j = 0; j < d; ++j) imp->centroids[j] = (float)(acc[j] * inv);
        free(acc);
    } else {
        ea_kmeans_train(work_db, n, d, nlist, 10u, seed ^ UINT64_C(0xB0B0), imp->centroids, assign);
    }

    /* rotate centroids and compute their squared norms */
    for (uint32_t c = 0; c < nlist; ++c) {
        ea_rotator_apply(&imp->rot, imp->centroids + (size_t)c * d,
                         imp->rot_centroids + (size_t)c * d_pad);
        double n2 = 0.0;
        for (uint32_t j = 0; j < d_pad; ++j) {
            float v = imp->rot_centroids[(size_t)c * d_pad + j];
            n2 += (double)v * (double)v;
        }
        imp->centroid_norms[c] = (float)n2;
    }

    for (uint32_t i = 0; i < n; ++i) imp->clusters[assign[i]].count++;

    uint32_t *cursor = (uint32_t *)calloc(nlist, sizeof(uint32_t));
    if (!cursor) { free(assign); ea_free_aligned(norm_tmp); ea_rabitq4b_free(idx); return -1; }

    for (uint32_t c = 0; c < nlist; ++c) {
        Rq4Cluster *cl = &imp->clusters[c];
        cl->n_blocks = (cl->count + 31u) >> 5;
        if (cl->n_blocks == 0) continue;
        size_t padded_n  = (size_t)cl->n_blocks * 32u;
        size_t msb_bytes = (size_t)cl->n_blocks * n_octets * 32u;
        size_t lsb_bytes = (size_t)cl->count * lsb_stride + 4u;
        cl->ids        = (uint32_t *)ea_alloc_aligned((size_t)cl->count * sizeof(uint32_t));
        cl->packed_msb = (uint8_t  *)ea_alloc_aligned(msb_bytes);
        cl->codes_lsb3 = (uint8_t  *)ea_alloc_aligned(lsb_bytes);
        cl->r2         = (float    *)ea_alloc_aligned(padded_n * sizeof(float));
        cl->sx1        = (float    *)ea_alloc_aligned(padded_n * sizeof(float));
        cl->popcnt     = (float    *)ea_alloc_aligned(padded_n * sizeof(float));
        cl->sx4        = (float    *)ea_alloc_aligned((size_t)cl->count * sizeof(float)); 
        if (!cl->ids || !cl->packed_msb || !cl->codes_lsb3 ||
            !cl->r2 || !cl->sx1 || !cl->popcnt || !cl->sx4) {
            free(cursor); free(assign); ea_free_aligned(norm_tmp); ea_rabitq4b_free(idx); return -1;
        }
        /* zero padded meta lanes for safety */
        memset(cl->r2, 0, padded_n * sizeof(float));
        memset(cl->sx1, 0, padded_n * sizeof(float));
        memset(cl->popcnt, 0, padded_n * sizeof(float));
    }

    float *diff = (float *)ea_alloc_aligned((size_t)d * sizeof(float));
    float *rotv = (float *)ea_alloc_aligned((size_t)d_pad * sizeof(float));
    if (!diff || !rotv) {
        free(cursor); free(assign); ea_free_aligned(norm_tmp); ea_free_aligned(diff); ea_free_aligned(rotv);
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
        const float *cc = imp->centroids + (size_t)c * d;
        for (uint32_t j = 0; j < d; ++j) diff[j] = v[j] - cc[j];
        ea_rotator_apply(&imp->rot, diff, rotv);

        size_t meta_pos = (size_t)blk * 32u + lane;
        quantize_rabitq4_bitplane(rotv, d_pad,
                                  cl->packed_msb + (size_t)blk * n_octets * 32u, byte_slot,
                                  cl->codes_lsb3 + (size_t)pos * lsb_stride,
                                  &cl->r2[meta_pos], &cl->sx1[meta_pos],
                                  &cl->popcnt[meta_pos], &cl->sx4[pos]);
    }

    ea_free_aligned(diff);
    ea_free_aligned(rotv);
    free(cursor);
    free(assign);
    ea_free_aligned(norm_tmp);

    /* drop raw centroids -- they are no longer needed */
    ea_free_aligned(imp->centroids);
    imp->centroids = NULL;

    /* compute exact final index size */
    size_t idx_bytes = (size_t)nlist * d_pad * sizeof(float);   /* rot_centroids */
    idx_bytes += (size_t)nlist * sizeof(float);                 /* centroid_norms */
    idx_bytes += (size_t)nlist * sizeof(Rq4Cluster);            /* cluster structs */
    for (uint32_t c = 0; c < nlist; ++c) {
        const Rq4Cluster *cl = &imp->clusters[c];
        if (cl->count == 0) continue;
        size_t padded_n  = (size_t)cl->n_blocks * 32u;
        size_t msb_bytes = (size_t)cl->n_blocks * n_octets * 32u;
        size_t lsb_bytes = (size_t)cl->count * lsb_stride + 4u;
        idx_bytes += (size_t)cl->count * sizeof(uint32_t);       /* ids */
        idx_bytes += (size_t)cl->count * sizeof(float);           /* sx4 */
        idx_bytes += msb_bytes;                                   /* packed_msb */
        idx_bytes += lsb_bytes;                                   /* codes_lsb3 */
        idx_bytes += 3u * padded_n * sizeof(float);               /* r2, sx1, popcnt */
    }
    idx->index_bytes = idx_bytes;
    return 0;
}

void ea_rabitq4b_free(EaRaBitQ4bIndex *idx) {
    Rq4Impl *imp = (Rq4Impl *)idx->impl;
    if (!imp) return;
    ea_rotator_free(&imp->rot);
    if (imp->centroids) ea_free_aligned(imp->centroids);
    ea_free_aligned(imp->rot_centroids);
    ea_free_aligned(imp->centroid_norms);
    if (imp->clusters) {
        for (uint32_t c = 0; c < idx->nlist; ++c) {
            ea_free_aligned(imp->clusters[c].ids);
            ea_free_aligned(imp->clusters[c].packed_msb);
            ea_free_aligned(imp->clusters[c].codes_lsb3);
            ea_free_aligned(imp->clusters[c].r2);
            ea_free_aligned(imp->clusters[c].sx1);
            ea_free_aligned(imp->clusters[c].popcnt);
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
    Rq4Impl *imp = (Rq4Impl *)idx->impl;
    if (!imp || k == 0 || idx->n == 0) return;
    const uint32_t d = idx->d, d_pad = idx->d_pad;
    const uint32_t n_octets = d_pad >> 3;
    const size_t lsb_stride = (size_t)n_octets * 3u;
    const uint32_t eff_k = (k < idx->n) ? k : idx->n;
    const int do_rerank = (optional_rerank_db != NULL && rerank_top > 0);
    uint32_t stage2_k = (do_rerank && rerank_top > eff_k) ? rerank_top : eff_k;
    if (stage2_k > idx->n) stage2_k = idx->n;

    uint32_t stage1_k = eff_k * 10u;
    if (stage1_k < 192u) stage1_k = 192u;
    if (stage1_k < stage2_k) stage1_k = stage2_k;
    if (stage1_k > idx->n) stage1_k = idx->n;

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
        select_top_clusters_rot(imp->rot_centroids, imp->centroid_norms,
                                idx->nlist, d_pad, q_rot, eff_probe, probes);
    }

    CandSlot cand_stack[512];
    CandSlot *cands = (stage1_k <= 512u) ? cand_stack
                    : (CandSlot *)malloc((size_t)stage1_k * sizeof(CandSlot));
    uint32_t clen = 0;

    const __m256i mask_0f   = _mm256_set1_epi8(0x0F);
    const __m256i mask_00ff = _mm256_set1_epi16(0x00FF);

    for (uint32_t p = 0; p < eff_probe; ++p) {
        uint32_t cid = probes[p].id;
        const Rq4Cluster *cl = &imp->clusters[cid];
        if (cl->count == 0) continue;

        const float *rc = imp->rot_centroids + (size_t)cid * d_pad;
        for (uint32_t j = 0; j < d_pad; ++j) qr[j] = q_rot[j] - rc[j];

        float vmin, delta, rq2, sum_qr;
        build_fastscan_luts_5bit(qr, d_pad, luts, &vmin, &delta, &rq2, &sum_qr);

        const __m256 v_rq2       = _mm256_set1_ps(rq2);
        const __m256 v_two_vmin  = _mm256_set1_ps(2.0f * vmin);
        const __m256 v_two_delta = _mm256_set1_ps(2.0f * delta);
        const __m256 v_neg_sumqr = _mm256_set1_ps(-sum_qr);

        for (uint32_t blk = 0; blk < cl->n_blocks; ++blk) {
            const uint8_t *cp = cl->packed_msb + (size_t)blk * n_octets * 32u;
            if (blk + 1u < cl->n_blocks) __builtin_prefetch(cp + (size_t)n_octets * 32u, 0, 1);

            __m256i sum32_0 = _mm256_setzero_si256();
            __m256i sum32_1 = _mm256_setzero_si256();
            __m256i sum32_2 = _mm256_setzero_si256();
            __m256i sum32_3 = _mm256_setzero_si256();

            uint32_t oct = 0;
            while (oct < n_octets) {
                uint32_t oct_end = oct + 256u;
                if (oct_end > n_octets) oct_end = n_octets;
                __m256i acc_even = _mm256_setzero_si256();
                __m256i acc_odd  = _mm256_setzero_si256();

                /* 4-way unrolled LUT scan */
                for (; oct + 4u <= oct_end; oct += 4u) {
                    const uint8_t *lp0 = luts + (size_t)oct * 32u;
                    const uint8_t *lp1 = luts + (size_t)(oct + 1u) * 32u;
                    const uint8_t *lp2 = luts + (size_t)(oct + 2u) * 32u;
                    const uint8_t *lp3 = luts + (size_t)(oct + 3u) * 32u;

                    __m256i c0 = _mm256_load_si256((const __m256i *)(cp + (size_t)oct * 32u));
                    __m256i c1 = _mm256_load_si256((const __m256i *)(cp + (size_t)(oct + 1u) * 32u));
                    __m256i c2 = _mm256_load_si256((const __m256i *)(cp + (size_t)(oct + 2u) * 32u));
                    __m256i c3 = _mm256_load_si256((const __m256i *)(cp + (size_t)(oct + 3u) * 32u));

                    __m256i lo0 = _mm256_and_si256(c0, mask_0f);
                    __m256i hi0 = _mm256_and_si256(_mm256_srli_epi16(c0, 4), mask_0f);
                    __m256i lo1 = _mm256_and_si256(c1, mask_0f);
                    __m256i hi1 = _mm256_and_si256(_mm256_srli_epi16(c1, 4), mask_0f);
                    __m256i lo2 = _mm256_and_si256(c2, mask_0f);
                    __m256i hi2 = _mm256_and_si256(_mm256_srli_epi16(c2, 4), mask_0f);
                    __m256i lo3 = _mm256_and_si256(c3, mask_0f);
                    __m256i hi3 = _mm256_and_si256(_mm256_srli_epi16(c3, 4), mask_0f);

                    __m256i l00 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)lp0));
                    __m256i l01 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)(lp0 + 16)));
                    __m256i l10 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)lp1));
                    __m256i l11 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)(lp1 + 16)));
                    __m256i l20 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)lp2));
                    __m256i l21 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)(lp2 + 16)));
                    __m256i l30 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)lp3));
                    __m256i l31 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)(lp3 + 16)));

                    __m256i r0 = _mm256_add_epi8(_mm256_shuffle_epi8(l00, lo0),
                                                 _mm256_shuffle_epi8(l01, hi0));
                    __m256i r1 = _mm256_add_epi8(_mm256_shuffle_epi8(l10, lo1),
                                                 _mm256_shuffle_epi8(l11, hi1));
                    __m256i r2 = _mm256_add_epi8(_mm256_shuffle_epi8(l20, lo2),
                                                 _mm256_shuffle_epi8(l21, hi2));
                    __m256i r3 = _mm256_add_epi8(_mm256_shuffle_epi8(l30, lo3),
                                                 _mm256_shuffle_epi8(l31, hi3));

                    acc_even = _mm256_add_epi16(acc_even, _mm256_and_si256(r0, mask_00ff));
                    acc_odd  = _mm256_add_epi16(acc_odd,  _mm256_srli_epi16(r0, 8));
                    acc_even = _mm256_add_epi16(acc_even, _mm256_and_si256(r1, mask_00ff));
                    acc_odd  = _mm256_add_epi16(acc_odd,  _mm256_srli_epi16(r1, 8));
                    acc_even = _mm256_add_epi16(acc_even, _mm256_and_si256(r2, mask_00ff));
                    acc_odd  = _mm256_add_epi16(acc_odd,  _mm256_srli_epi16(r2, 8));
                    acc_even = _mm256_add_epi16(acc_even, _mm256_and_si256(r3, mask_00ff));
                    acc_odd  = _mm256_add_epi16(acc_odd,  _mm256_srli_epi16(r3, 8));
                }
                for (; oct < oct_end; ++oct) {
                    __m256i c  = _mm256_load_si256((const __m256i *)(cp + (size_t)oct * 32u));
                    __m256i lo = _mm256_and_si256(c, mask_0f);
                    __m256i hi = _mm256_and_si256(_mm256_srli_epi16(c, 4), mask_0f);
                    const uint8_t *lp = luts + (size_t)oct * 32u;
                    __m256i l0 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)lp));
                    __m256i l1 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)(lp + 16)));
                    __m256i r  = _mm256_add_epi8(_mm256_shuffle_epi8(l0, lo),
                                                 _mm256_shuffle_epi8(l1, hi));
                    acc_even = _mm256_add_epi16(acc_even, _mm256_and_si256(r, mask_00ff));
                    acc_odd  = _mm256_add_epi16(acc_odd,  _mm256_srli_epi16(r, 8));
                }
                sum32_0 = _mm256_add_epi32(sum32_0, _mm256_cvtepu16_epi32(_mm256_castsi256_si128(acc_even)));
                sum32_1 = _mm256_add_epi32(sum32_1, _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc_even, 1)));
                sum32_2 = _mm256_add_epi32(sum32_2, _mm256_cvtepu16_epi32(_mm256_castsi256_si128(acc_odd)));
                sum32_3 = _mm256_add_epi32(sum32_3, _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc_odd, 1)));
            }

            uint32_t base = blk << 5, rem = cl->count - base;
            uint32_t n0 = (rem >= 8u) ? 8u : rem;
            fastscan_push_8_cand(_mm256_cvtepi32_ps(sum32_0), cl->r2 + base, cl->sx1 + base,
                                 cl->popcnt + base, cid, base, n0,
                                 v_rq2, v_two_vmin, v_two_delta, v_neg_sumqr, cands, &clen, stage1_k);
            if (rem > 8u) {
                uint32_t n1 = (rem >= 16u) ? 8u : (rem - 8u);
                fastscan_push_8_cand(_mm256_cvtepi32_ps(sum32_1), cl->r2 + base + 8, cl->sx1 + base + 8,
                                     cl->popcnt + base + 8, cid, base + 8u, n1,
                                     v_rq2, v_two_vmin, v_two_delta, v_neg_sum
