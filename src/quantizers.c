#include "evoann.h"
#include <immintrin.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * Internal Helpers: Top-K Max-Heap, L2 Normalization, Cluster Probing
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

static void fill_tail_inf(EaNeighbor *out, uint32_t eff_k, uint32_t k) {
    for (uint32_t i = eff_k; i < k; ++i) {
        out[i].id = UINT32_MAX;
        out[i].dist = INFINITY;
    }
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
    float dot = ea_dot_avx2(raw_x, q_norm, d);
    float cosv = dot / sqrtf(n2);
    if (cosv > 1.0f) cosv = 1.0f;
    if (cosv < -1.0f) cosv = -1.0f;
    return 1.0f - cosv;
}

static void select_top_clusters(const float *centroids, uint32_t nlist, uint32_t d,
                                const float *q, uint32_t nprobe, EaNeighbor *probe_out) {
    uint32_t eff = (nprobe < nlist) ? nprobe : nlist;
    uint32_t len = 0;
    for (uint32_t c = 0; c < nlist; ++c) {
        if (c + 2u < nlist) __builtin_prefetch(centroids + (size_t)(c + 2u) * d, 0, 1);
        float dist = ea_l2_sq_avx2(centroids + (size_t)c * d, q, d);
        topk_push(probe_out, &len, eff, c, dist);
    }
    qsort(probe_out, eff, sizeof(EaNeighbor), cmp_neighbor);
}

static inline float hsum256_ps_q(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, sh);
    sh = _mm_movehl_ps(sh, s);
    s = _mm_add_ss(s, sh);
    return _mm_cvtss_f32(s);
}

/* =========================================================================
 * 1. Baseline: Naive Mean-Centered Sign-Bit Binary + Hardware POPCNT
 * ========================================================================= */
int ea_naive_bin_build(EaNaiveBinIndex *idx, const float *db, uint32_t n, uint32_t d) {
    memset(idx, 0, sizeof(*idx));
    if (n == 0 || d == 0) return -1;
    uint32_t d_words = (d + 63u) >> 6;
    idx->n = n;
    idx->d = d;
    idx->d_words = d_words;
    idx->mean  = (float    *)ea_alloc_aligned((size_t)d * sizeof(float));
    idx->codes = (uint64_t *)ea_alloc_aligned((size_t)n * d_words * sizeof(uint64_t));
    if (!idx->mean || !idx->codes) { ea_naive_bin_free(idx); return -1; }

    double *acc = (double *)calloc(d, sizeof(double));
    if (!acc) { ea_naive_bin_free(idx); return -1; }
    for (uint32_t i = 0; i < n; ++i) {
        const float *v = db + (size_t)i * d;
        for (uint32_t j = 0; j < d; ++j) acc[j] += (double)v[j];
    }
    double inv_n = 1.0 / (double)n;
    for (uint32_t j = 0; j < d; ++j) idx->mean[j] = (float)(acc[j] * inv_n);
    free(acc);

    for (uint32_t i = 0; i < n; ++i) {
        const float *v = db + (size_t)i * d;
        uint64_t *cw = idx->codes + (size_t)i * d_words;
        for (uint32_t j = 0; j < d; ++j) {
            if (v[j] >= idx->mean[j]) cw[j >> 6] |= (UINT64_C(1) << (j & 63u));
        }
    }
    idx->mem_bytes = (size_t)d * sizeof(float) + (size_t)n * d_words * sizeof(uint64_t);
    return 0;
}

void ea_naive_bin_free(EaNaiveBinIndex *idx) {
    ea_free_aligned(idx->mean);  idx->mean  = NULL;
    ea_free_aligned(idx->codes); idx->codes = NULL;
}

void ea_naive_bin_search(const EaNaiveBinIndex *idx, const float *q, uint32_t k,
                         const float *rerank_db, uint32_t rerank_top, EaNeighbor *out) {
    if (k == 0 || idx->n == 0) return;
    uint32_t eff_k = (k < idx->n) ? k : idx->n;
    uint32_t cand_k = (rerank_db && rerank_top > eff_k) ? rerank_top : eff_k;
    if (cand_k > idx->n) cand_k = idx->n;

    uint64_t qbits_stack[128];
    uint64_t *qbits = (idx->d_words <= 128u) ? qbits_stack
                    : (uint64_t *)calloc(idx->d_words, sizeof(uint64_t));
    if (idx->d_words <= 128u) memset(qbits, 0, idx->d_words * sizeof(uint64_t));
    for (uint32_t j = 0; j < idx->d; ++j) {
        if (q[j] >= idx->mean[j]) qbits[j >> 6] |= (UINT64_C(1) << (j & 63u));
    }

    EaNeighbor *heap = (cand_k == eff_k) ? out : (EaNeighbor *)malloc(cand_k * sizeof(EaNeighbor));
    uint32_t len = 0;
    const uint32_t dw = idx->d_words;
    for (uint32_t i = 0; i < idx->n; ++i) {
        const uint64_t *cw = idx->codes + (size_t)i * dw;
        uint32_t ham = 0;
        for (uint32_t w = 0; w < dw; ++w)
            ham += (uint32_t)__builtin_popcountll(cw[w] ^ qbits[w]);
        topk_push(heap, &len, cand_k, i, (float)ham);
    }

    if (rerank_db && rerank_top > 0) {
        uint32_t rlen = 0;
        for (uint32_t i = 0; i < len; ++i) {
            uint32_t id = heap[i].id;
            float d2 = ea_l2_sq_avx2(rerank_db + (size_t)id * idx->d, q, idx->d);
            topk_push(out, &rlen, eff_k, id, d2);
        }
        qsort(out, rlen, sizeof(EaNeighbor), cmp_neighbor);
        fill_tail_inf(out, rlen, k);
    } else {
        qsort(heap, len, sizeof(EaNeighbor), cmp_neighbor);
        if (heap != out) memcpy(out, heap, eff_k * sizeof(EaNeighbor));
        fill_tail_inf(out, eff_k, k);
    }
    if (heap != out) free(heap);
    if (qbits != qbits_stack) free(qbits);
}

/* =========================================================================
 * 2. Baseline: Classic Per-Dimension SQ8 Scalar Quantizer + AVX2
 * ========================================================================= */
int ea_sq8_build(EaSQ8Index *idx, const float *db, uint32_t n, uint32_t d) {
    memset(idx, 0, sizeof(*idx));
    if (n == 0 || d == 0) return -1;
    uint32_t d_pad = (d + 31u) & ~31u;
    idx->n = n;
    idx->d = d;
    idx->d_pad = d_pad;
    idx->vmin   = (float   *)ea_alloc_aligned((size_t)d_pad * sizeof(float));
    idx->vscale = (float   *)ea_alloc_aligned((size_t)d_pad * sizeof(float));
    idx->codes  = (uint8_t *)ea_alloc_aligned((size_t)n * d_pad);
    if (!idx->vmin || !idx->vscale || !idx->codes) { ea_sq8_free(idx); return -1; }

    float *vmax = (float *)malloc((size_t)d * sizeof(float));
    if (!vmax) { ea_sq8_free(idx); return -1; }
    for (uint32_t j = 0; j < d; ++j) { idx->vmin[j] = db[j]; vmax[j] = db[j]; }
    for (uint32_t i = 1; i < n; ++i) {
        const float *v = db + (size_t)i * d;
        for (uint32_t j = 0; j < d; ++j) {
            if (v[j] < idx->vmin[j]) idx->vmin[j] = v[j];
            if (v[j] > vmax[j])      vmax[j]      = v[j];
        }
    }
    float *inv_scale = (float *)calloc(d, sizeof(float));
    for (uint32_t j = 0; j < d; ++j) {
        float span = vmax[j] - idx->vmin[j];
        if (span > 1e-12f) {
            idx->vscale[j] = span * (1.0f / 255.0f);
            inv_scale[j]   = 255.0f / span;
        } else {
            idx->vscale[j] = 0.0f;
            inv_scale[j]   = 0.0f;
        }
    }
    free(vmax);

    for (uint32_t i = 0; i < n; ++i) {
        const float *v = db + (size_t)i * d;
        uint8_t *c = idx->codes + (size_t)i * d_pad;
        for (uint32_t j = 0; j < d; ++j) {
            float qv = (v[j] - idx->vmin[j]) * inv_scale[j] + 0.5f;
            if (qv < 0.0f) qv = 0.0f;
            if (qv > 255.0f) qv = 255.0f;
            c[j] = (uint8_t)(int)qv;
        }
    }
    free(inv_scale);
    idx->mem_bytes = (size_t)n * d_pad + 2u * (size_t)d_pad * sizeof(float);
    return 0;
}

void ea_sq8_free(EaSQ8Index *idx) {
    ea_free_aligned(idx->vmin);   idx->vmin   = NULL;
    ea_free_aligned(idx->vscale); idx->vscale = NULL;
    ea_free_aligned(idx->codes);  idx->codes  = NULL;
}

void ea_sq8_search(const EaSQ8Index *idx, const float *q, uint32_t k,
                   const float *rerank_db, uint32_t rerank_top, EaNeighbor *out) {
    if (k == 0 || idx->n == 0) return;
    uint32_t eff_k = (k < idx->n) ? k : idx->n;
    uint32_t cand_k = (rerank_db && rerank_top > eff_k) ? rerank_top : eff_k;
    if (cand_k > idx->n) cand_k = idx->n;

    const uint32_t d_pad = idx->d_pad;
    float *q_shift = (float *)ea_alloc_aligned((size_t)d_pad * sizeof(float));
    for (uint32_t j = 0; j < idx->d; ++j) q_shift[j] = idx->vmin[j] - q[j];

    EaNeighbor *heap = (cand_k == eff_k) ? out : (EaNeighbor *)malloc(cand_k * sizeof(EaNeighbor));
    uint32_t len = 0;
    const float *vs = idx->vscale;

    for (uint32_t i = 0; i < idx->n; ++i) {
        const uint8_t *c = idx->codes + (size_t)i * d_pad;
        if (i + 2u < idx->n) __builtin_prefetch(c + 2u * d_pad, 0, 1);
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        for (uint32_t j = 0; j < d_pad; j += 32u) {
            __m128i b0 = _mm_loadl_epi64((const __m128i *)(c + j));
            __m128i b1 = _mm_loadl_epi64((const __m128i *)(c + j + 8));
            __m128i b2 = _mm_loadl_epi64((const __m128i *)(c + j + 16));
            __m128i b3 = _mm_loadl_epi64((const __m128i *)(c + j + 24));
            __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b0));
            __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b1));
            __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b2));
            __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b3));
            __m256 d0 = _mm256_fmadd_ps(f0, _mm256_load_ps(vs + j),      _mm256_load_ps(q_shift + j));
            __m256 d1 = _mm256_fmadd_ps(f1, _mm256_load_ps(vs + j + 8),  _mm256_load_ps(q_shift + j + 8));
            __m256 d2 = _mm256_fmadd_ps(f2, _mm256_load_ps(vs + j + 16), _mm256_load_ps(q_shift + j + 16));
            __m256 d3 = _mm256_fmadd_ps(f3, _mm256_load_ps(vs + j + 24), _mm256_load_ps(q_shift + j + 24));
            a0 = _mm256_fmadd_ps(d0, d0, a0);
            a1 = _mm256_fmadd_ps(d1, d1, a1);
            a2 = _mm256_fmadd_ps(d2, d2, a2);
            a3 = _mm256_fmadd_ps(d3, d3, a3);
        }
        float dist = hsum256_ps_q(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
        topk_push(heap, &len, cand_k, i, dist);
    }

    if (rerank_db && rerank_top > 0) {
        uint32_t rlen = 0;
        for (uint32_t i = 0; i < len; ++i) {
            uint32_t id = heap[i].id;
            float d2 = ea_l2_sq_avx2(rerank_db + (size_t)id * idx->d, q, idx->d);
            topk_push(out, &rlen, eff_k, id, d2);
        }
        qsort(out, rlen, sizeof(EaNeighbor), cmp_neighbor);
        fill_tail_inf(out, rlen, k);
    } else {
        qsort(heap, len, sizeof(EaNeighbor), cmp_neighbor);
        if (heap != out) memcpy(out, heap, eff_k * sizeof(EaNeighbor));
        fill_tail_inf(out, eff_k, k);
    }
    if (heap != out) free(heap);
    ea_free_aligned(q_shift);
}

/* =========================================================================
 * 3. Textbook SIGMOD 2024 RaBitQ 1-Bit Flat Unbiased Estimator (Byte-LUT)
 * ========================================================================= */
int ea_rabitq1_flat_build(EaRaBitQ1Flat *idx, const float *db, uint32_t n, uint32_t d, uint64_t seed) {
    memset(idx, 0, sizeof(*idx));
    if (n == 0 || d == 0) return -1;
    if (ea_rotator_init(&idx->rot, d, seed) != 0) return -1;
    const uint32_t d_pad = idx->rot.d_pad;
    const uint32_t d_words = d_pad >> 6;

    idx->n = n;
    idx->d = d;
    idx->d_pad = d_pad;
    idx->d_words = d_words;
    idx->centroid = (float    *)ea_alloc_aligned((size_t)d * sizeof(float));
    idx->rot_c    = (float    *)ea_alloc_aligned((size_t)d_pad * sizeof(float));
    idx->codes    = (uint64_t *)ea_alloc_aligned((size_t)n * d_words * sizeof(uint64_t));
    idx->r2       = (float    *)ea_alloc_aligned((size_t)n * sizeof(float));
    idx->sx       = (float    *)ea_alloc_aligned((size_t)n * sizeof(float));
    if (!idx->centroid || !idx->rot_c || !idx->codes || !idx->r2 || !idx->sx) {
        ea_rabitq1_flat_free(idx);
        return -1;
    }

    double *acc = (double *)calloc(d, sizeof(double));
    for (uint32_t i = 0; i < n; ++i) {
        const float *v = db + (size_t)i * d;
        for (uint32_t j = 0; j < d; ++j) acc[j] += (double)v[j];
    }
    double inv_n = 1.0 / (double)n;
    for (uint32_t j = 0; j < d; ++j) idx->centroid[j] = (float)(acc[j] * inv_n);
    free(acc);
    ea_rotator_apply(&idx->rot, idx->centroid, idx->rot_c);

    float *diff = (float *)ea_alloc_aligned((size_t)d * sizeof(float));
    float *rotv = (float *)ea_alloc_aligned((size_t)d_pad * sizeof(float));

    for (uint32_t i = 0; i < n; ++i) {
        const float *v = db + (size_t)i * d;
        for (uint32_t j = 0; j < d; ++j) diff[j] = v[j] - idx->centroid[j];
        ea_rotator_apply(&idx->rot, diff, rotv);
        uint64_t *cw = idx->codes + (size_t)i * d_words;
        double r2 = 0.0, l1 = 0.0;
        for (uint32_t j = 0; j < d_pad; ++j) {
            float o = rotv[j];
            r2 += (double)o * (double)o;
            l1 += fabs((double)o);
            if (o >= 0.0f) cw[j >> 6] |= (UINT64_C(1) << (j & 63u));
        }
        idx->r2[i] = (float)r2;
        idx->sx[i] = (l1 > 1e-12 && r2 > 1e-20) ? (float)(r2 / l1) : 0.0f;
    }
    ea_free_aligned(diff);
    ea_free_aligned(rotv);

    idx->mem_bytes = (size_t)n * d_words * sizeof(uint64_t)
                   + (size_t)n * 2u * sizeof(float)
                   + (size_t)(d + d_pad) * sizeof(float);
    return 0;
}

void ea_rabitq1_flat_free(EaRaBitQ1Flat *idx) {
    ea_rotator_free(&idx->rot);
    ea_free_aligned(idx->centroid); idx->centroid = NULL;
    ea_free_aligned(idx->rot_c);    idx->rot_c    = NULL;
    ea_free_aligned(idx->codes);    idx->codes    = NULL;
    ea_free_aligned(idx->r2);       idx->r2       = NULL;
    ea_free_aligned(idx->sx);       idx->sx       = NULL;
}

void ea_rabitq1_flat_search(const EaRaBitQ1Flat *idx, const float *q, uint32_t k,
                            const float *rerank_db, uint32_t rerank_top, EaNeighbor *out) {
    if (k == 0 || idx->n == 0) return;
    uint32_t eff_k = (k < idx->n) ? k : idx->n;
    uint32_t cand_k = (rerank_db && rerank_top > eff_k) ? rerank_top : eff_k;
    if (cand_k > idx->n) cand_k = idx->n;

    const uint32_t d_pad = idx->d_pad;
    const uint32_t n_bytes = d_pad >> 3;
    float *q_rot = (float *)ea_alloc_aligned((size_t)d_pad * sizeof(float));
    ea_rotator_apply(&idx->rot, q, q_rot);

    double rq2_d = 0.0, sum_qr_d = 0.0;
    for (uint32_t j = 0; j < d_pad; ++j) {
        float qr = q_rot[j] - idx->rot_c[j];
        q_rot[j] = qr;
        rq2_d += (double)qr * (double)qr;
        sum_qr_d += (double)qr;
    }
    float rq2 = (float)rq2_d;
    float sum_qr = (float)sum_qr_d;

    /* Precompute 256-entry float LUT per byte (8 dims) for exact unbiased 1-bit RaBitQ */
    float *lut = (float *)malloc((size_t)n_bytes * 256u * sizeof(float));
    for (uint32_t b = 0; b < n_bytes; ++b) {
        const float *qb = q_rot + (size_t)b * 8u;
        float *lb = lut + (size_t)b * 256u;
        lb[0] = 0.0f;
        for (uint32_t m = 1; m < 256u; ++m) {
            uint32_t lsb = (uint32_t)__builtin_ctz(m);
            lb[m] = lb[m & (m - 1u)] + qb[lsb];
        }
    }

    EaNeighbor *heap = (cand_k == eff_k) ? out : (EaNeighbor *)malloc(cand_k * sizeof(EaNeighbor));
    uint32_t len = 0;
    const uint8_t *raw_codes = (const uint8_t *)idx->codes;

    for (uint32_t i = 0; i < idx->n; ++i) {
        const uint8_t *cb = raw_codes + (size_t)i * n_bytes;
        float dot_bq = 0.0f;
        for (uint32_t b = 0; b < n_bytes; ++b) {
            dot_bq += lut[(size_t)b * 256u + cb[b]];
        }
        float ip = 2.0f * dot_bq - sum_qr;
        float dist = idx->r2[i] + rq2 - 2.0f * idx->sx[i] * ip;
        topk_push(heap, &len, cand_k, i, dist);
    }

    if (rerank_db && rerank_top > 0) {
        uint32_t rlen = 0;
        for (uint32_t i = 0; i < len; ++i) {
            uint32_t id = heap[i].id;
            float d2 = ea_l2_sq_avx2(rerank_db + (size_t)id * idx->d, q, idx->d);
            topk_push(out, &rlen, eff_k, id, d2);
        }
        qsort(out, rlen, sizeof(EaNeighbor), cmp_neighbor);
        fill_tail_inf(out, rlen, k);
    } else {
        qsort(heap, len, sizeof(EaNeighbor), cmp_neighbor);
        if (heap != out) memcpy(out, heap, eff_k * sizeof(EaNeighbor));
        fill_tail_inf(out, eff_k, k);
    }
    if (heap != out) free(heap);
    free(lut);
    ea_free_aligned(q_rot);
}

/* =========================================================================
 * 4. EvoANN Engine A: IVF + 32-Wide AVX2 `pshufb` FastScan 1-Bit RaBitQ
 *    - 5-bit query quantization (0..31) inside 16-byte LUTs!
 *    - Packed even/odd 32-vector layout: zero shuffle deinterleave!
 *    - Branchless AVX2 threshold pruning: skips heap on ~99% of vectors!
 * ========================================================================= */
int ea_fastscan1b_build(EaFastScan1bIndex *idx, const float *db, uint32_t n, uint32_t d,
                        uint32_t nlist, int metric, int keep_raw_copy, uint64_t seed) {
    memset(idx, 0, sizeof(*idx));
    if (!db || n == 0 || d == 0 || d > UINT32_MAX - 63u) return -1;
    if ((size_t)n > (SIZE_MAX / sizeof(float)) / (size_t)d) return -1;
    if (nlist < 1u) nlist = 1u;
    if (nlist > n)  nlist = n;

    if (ea_rotator_init(&idx->rot, d, seed) != 0) return -1;
    const uint32_t d_pad = idx->rot.d_pad;
    idx->n = n;
    idx->d = d;
    idx->d_pad = d_pad;
    idx->nlist = nlist;
    idx->metric = metric;

    /* Prepare working matrix (normalized if COSINE) */
    const float *work_db = db;
    float *norm_tmp = NULL;
    if (metric == EA_METRIC_COSINE) {
        norm_tmp = (float *)ea_alloc_aligned((size_t)n * d * sizeof(float));
        if (!norm_tmp) { ea_fastscan1b_free(idx); return -1; }
        for (uint32_t i = 0; i < n; ++i)
            normalize_vec(db + (size_t)i * d, norm_tmp + (size_t)i * d, d);
        work_db = norm_tmp;
    }

    if (keep_raw_copy) {
        if (norm_tmp) {
            idx->owned_raw_db = norm_tmp;
            norm_tmp = NULL; /* transferred ownership */
        } else {
            idx->owned_raw_db = (float *)ea_alloc_aligned((size_t)n * d * sizeof(float));
            if (!idx->owned_raw_db) { ea_fastscan1b_free(idx); return -1; }
            memcpy(idx->owned_raw_db, db, (size_t)n * d * sizeof(float));
        }
        idx->raw_db_ref = idx->owned_raw_db;
    } else {
        idx->raw_db_ref = NULL;
    }

    idx->centroids     = (float *)ea_alloc_aligned((size_t)nlist * d * sizeof(float));
    idx->rot_centroids = (float *)ea_alloc_aligned((size_t)nlist * d_pad * sizeof(float));
    idx->clusters      = (EaFastScanCluster *)calloc(nlist, sizeof(EaFastScanCluster));
    uint32_t *assign   = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    if (!idx->centroids || !idx->rot_centroids || !idx->clusters || !assign) {
        free(assign); ea_free_aligned(norm_tmp); ea_fastscan1b_free(idx); return -1;
    }

    if (nlist == 1u) {
        double *acc = (double *)calloc(d, sizeof(double));
        for (uint32_t i = 0; i < n; ++i) {
            const float *v = work_db + (size_t)i * d;
            for (uint32_t j = 0; j < d; ++j) acc[j] += (double)v[j];
            assign[i] = 0;
        }
        double inv = 1.0 / (double)n;
        for (uint32_t j = 0; j < d; ++j) idx->centroids[j] = (float)(acc[j] * inv);
        free(acc);
    } else {
        ea_kmeans_train(work_db, n, d, nlist, 10u, seed ^ UINT64_C(0xA11CE), idx->centroids, assign);
    }

    for (uint32_t c = 0; c < nlist; ++c)
        ea_rotator_apply(&idx->rot, idx->centroids + (size_t)c * d, idx->rot_centroids + (size_t)c * d_pad);

    /* Count vectors per cluster */
    for (uint32_t i = 0; i < n; ++i) idx->clusters[assign[i]].count++;

    const uint32_t n_octets = d_pad >> 3; /* 8 dims = 1 byte per vector = 32 bytes per 32-vec block */
    size_t idx_bytes = (size_t)nlist * (d + d_pad) * sizeof(float)
                     + (size_t)nlist * sizeof(EaFastScanCluster)
                     + (size_t)d_pad * (3u + 2u * sizeof(uint32_t));

    uint32_t *cursor = (uint32_t *)calloc(nlist, sizeof(uint32_t));
    for (uint32_t c = 0; c < nlist; ++c) {
        EaFastScanCluster *cl = &idx->clusters[c];
        cl->n_blocks = (cl->count + 31u) >> 5;
        if (cl->n_blocks == 0) continue;
        size_t padded_n   = (size_t)cl->n_blocks * 32u;
        size_t code_bytes = (size_t)cl->n_blocks * n_octets * 32u;
        cl->ids          = (uint32_t *)ea_alloc_aligned((size_t)cl->count * sizeof(uint32_t));
        cl->packed_codes = (uint8_t  *)ea_alloc_aligned(code_bytes);
        cl->r2           = (float    *)ea_alloc_aligned(padded_n * sizeof(float));
        cl->sx           = (float    *)ea_alloc_aligned(padded_n * sizeof(float));
        cl->popcnt       = (float    *)ea_alloc_aligned(padded_n * sizeof(float));
        idx_bytes += (size_t)cl->count * sizeof(uint32_t)
                   + code_bytes + 3u * padded_n * sizeof(float);
    }

    /* Pack residuals into transposed 32-wide even/odd FastScan layout! */
    float *diff = (float *)ea_alloc_aligned((size_t)d * sizeof(float));
    float *rotv = (float *)ea_alloc_aligned((size_t)d_pad * sizeof(float));
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t c = assign[i];
        EaFastScanCluster *cl = &idx->clusters[c];
        uint32_t pos = cursor[c]++;
        uint32_t blk = pos >> 5;
        uint32_t lane = pos & 31u;
        /* Even/odd lane mapping: vec 0..15 -> bytes 0,2,..,30; vec 16..31 -> bytes 1,3,..,31 */
        uint32_t byte_slot = (lane < 16u) ? (lane << 1) : (((lane - 16u) << 1) + 1u);

        cl->ids[pos] = i;
        const float *v  = work_db + (size_t)i * d;
        const float *cc = idx->centroids + (size_t)c * d;
        for (uint32_t j = 0; j < d; ++j) diff[j] = v[j] - cc[j];
        ea_rotator_apply(&idx->rot, diff, rotv);

        double r2 = 0.0, l1 = 0.0;
        uint32_t pc = 0;
        uint8_t *blk_base = cl->packed_codes + (size_t)blk * n_octets * 32u;

        for (uint32_t oct = 0; oct < n_octets; ++oct) {
            uint8_t bits = 0;
            uint32_t base_j = oct << 3;
            for (uint32_t b = 0; b < 8u; ++b) {
                float o = rotv[base_j + b];
                r2 += (double)o * (double)o;
                l1 += fabs((double)o);
                if (o >= 0.0f) {
                    bits |= (uint8_t)(1u << b);
                    pc++;
                }
            }
            blk_base[(size_t)oct * 32u + byte_slot] = bits;
        }
        size_t meta_pos = (size_t)blk * 32u + lane;
        cl->r2[meta_pos]     = (float)r2;
        cl->sx[meta_pos]     = (l1 > 1e-12 && r2 > 1e-20) ? (float)(2.0 * r2 / l1) : 0.0f; /* pre-multiplied by 2! */
        cl->popcnt[meta_pos] = (float)pc;
    }

    ea_free_aligned(diff);
    ea_free_aligned(rotv);
    free(cursor);
    free(assign);
    ea_free_aligned(norm_tmp);

    idx->index_bytes = idx_bytes;
    idx->total_bytes = idx_bytes + (idx->owned_raw_db ? (size_t)n * d * sizeof(float) : 0u);
    return 0;
}

void ea_fastscan1b_free(EaFastScan1bIndex *idx) {
    ea_rotator_free(&idx->rot);
    ea_free_aligned(idx->centroids);     idx->centroids     = NULL;
    ea_free_aligned(idx->rot_centroids); idx->rot_centroids = NULL;
    if (idx->clusters) {
        for (uint32_t c = 0; c < idx->nlist; ++c) {
            ea_free_aligned(idx->clusters[c].ids);
            ea_free_aligned(idx->clusters[c].packed_codes);
            ea_free_aligned(idx->clusters[c].r2);
            ea_free_aligned(idx->clusters[c].sx);
            ea_free_aligned(idx->clusters[c].popcnt);
        }
        free(idx->clusters);
        idx->clusters = NULL;
    }
    ea_free_aligned(idx->owned_raw_db); idx->owned_raw_db = NULL;
    idx->raw_db_ref = NULL;
}

/* Build 16-byte LUTs per 4-dim nibble group with 5-bit query quantization (0..31) */
static void build_fastscan_luts_5bit(const float *qr, uint32_t d_pad,
                                     uint8_t *luts_out, float *vmin_out,
                                     float *delta_out, float *rq2_out, float *sum_qr_out) {
    float vmin = qr[0], vmax = qr[0];
    double rq2 = 0.0, sum_qr = 0.0;
    for (uint32_t j = 0; j < d_pad; ++j) {
        float v = qr[j];
        if (v < vmin) vmin = v;
        if (v > vmax) vmax = v;
        rq2 += (double)v * (double)v;
        sum_qr += (double)v;
    }
    float span = vmax - vmin;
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
        L[0]  = 0;
        L[1]  = q0;
        L[2]  = q1;
        L[3]  = (uint8_t)(q0 + q1);
        L[4]  = q2;
        L[5]  = (uint8_t)(q0 + q2);
        L[6]  = (uint8_t)(q1 + q2);
        L[7]  = (uint8_t)(q0 + q1 + q2);
        L[8]  = q3;
        L[9]  = (uint8_t)(q0 + q3);
        L[10] = (uint8_t)(q1 + q3);
        L[11] = (uint8_t)(q0 + q1 + q3);
        L[12] = (uint8_t)(q2 + q3);
        L[13] = (uint8_t)(q0 + q2 + q3);
        L[14] = (uint8_t)(q1 + q2 + q3);
        L[15] = (uint8_t)(q0 + q1 + q2 + q3);
    }
    *vmin_out   = vmin;
    *delta_out  = delta;
    *rq2_out    = (float)rq2;
    *sum_qr_out = (float)sum_qr;
}

/* Score 8 vectors from float LUT sums + branchless AVX2 threshold check */
static inline void fastscan_push_8(__m256 lut_f, const float *r2_p, const float *two_sx_p,
                                   const float *pc_p, const uint32_t *ids_p, uint32_t valid_n,
                                   __m256 v_rq2, __m256 v_two_vmin, __m256 v_two_delta,
                                   __m256 v_neg_sumqr, EaNeighbor *heap, uint32_t *hlen,
                                   uint32_t cand_k) {
    __m256 r2     = _mm256_load_ps(r2_p);
    __m256 two_sx = _mm256_load_ps(two_sx_p);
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
        topk_push(heap, hlen, cand_k, ids_p[b], d_arr[b]);
    }
}

void ea_fastscan1b_search(const EaFastScan1bIndex *idx, const float *q, uint32_t k,
                          uint32_t nprobe, uint32_t rerank_top,
                          const float *external_raw_db, EaNeighbor *out) {
    if (!idx || !q || !out || k == 0 || idx->n == 0) return;
    const uint32_t d = idx->d;
    const uint32_t d_pad = idx->d_pad;
    const uint32_t n_octets = d_pad >> 3;
    const uint32_t eff_k = (k < idx->n) ? k : idx->n;
    const float *rerank_db = external_raw_db ? external_raw_db : idx->raw_db_ref;
    const int do_rerank = (rerank_db != NULL && rerank_top > 0);
    uint32_t cand_k = (do_rerank && rerank_top > eff_k) ? rerank_top : eff_k;
    if (cand_k > idx->n) cand_k = idx->n;

    float q_stack[2048] __attribute__((aligned(64)));
    float qrot_stack[2048] __attribute__((aligned(64)));
    float qr_stack[2048] __attribute__((aligned(64)));
    uint8_t luts_stack[8192] __attribute__((aligned(64)));

    float *q_work = (d <= 2048u) ? q_stack : (float *)ea_alloc_aligned((size_t)d * sizeof(float));
    float *q_rot  = (d_pad <= 2048u) ? qrot_stack : (float *)ea_alloc_aligned((size_t)d_pad * sizeof(float));
    float *qr     = (d_pad <= 2048u) ? qr_stack : (float *)ea_alloc_aligned((size_t)d_pad * sizeof(float));
    size_t lut_bytes = (size_t)(d_pad >> 2) * 16u;
    uint8_t *luts = (lut_bytes <= 8192u) ? luts_stack : (uint8_t *)ea_alloc_aligned(lut_bytes);

    uint32_t eff_probe = (nprobe == 0) ? 1u : (nprobe < idx->nlist ? nprobe : idx->nlist);
    EaNeighbor probe_stack[1024];
    EaNeighbor *probes = (eff_probe <= 1024u) ? probe_stack
                       : (EaNeighbor *)malloc((size_t)eff_probe * sizeof(EaNeighbor));
    EaNeighbor heap_stack[1024];
    EaNeighbor *heap = (cand_k == eff_k && !do_rerank) ? out
                     : ((cand_k <= 1024u) ? heap_stack
                                          : (EaNeighbor *)malloc((size_t)cand_k * sizeof(EaNeighbor)));
    if (!q_work || !q_rot || !qr || !luts || !probes || !heap) {
        if (heap && heap != out && heap != heap_stack) free(heap);
        if (probes && probes != probe_stack) free(probes);
        if (q_work && q_work != q_stack) ea_free_aligned(q_work);
        if (q_rot  && q_rot  != qrot_stack) ea_free_aligned(q_rot);
        if (qr     && qr     != qr_stack) ea_free_aligned(qr);
        if (luts   && luts   != luts_stack) ea_free_aligned(luts);
        fill_tail_inf(out, 0, k);
        return;
    }

    if (idx->metric == EA_METRIC_COSINE) normalize_vec(q, q_work, d);
    else memcpy(q_work, q, (size_t)d * sizeof(float));

    /* Rotate query ONCE for all probed clusters (P is linear!) */
    ea_rotator_apply(&idx->rot, q_work, q_rot);

    /* Select top-nprobe IVF clusters */
    if (idx->nlist == 1u) {
        probes[0].id = 0; probes[0].dist = 0.0f;
    } else {
        select_top_clusters(idx->centroids, idx->nlist, d, q_work, eff_probe, probes);
    }

    uint32_t hlen = 0;

    const __m256i mask_0f   = _mm256_set1_epi8(0x0F);
    const __m256i mask_00ff = _mm256_set1_epi16(0x00FF);

    for (uint32_t p = 0; p < eff_probe; ++p) {
        uint32_t cid = probes[p].id;
        const EaFastScanCluster *cl = &idx->clusters[cid];
        if (cl->count == 0) continue;

        /* Compute rotated residual qr = P(q) - P(c_m) */
        const float *rc = idx->rot_centroids + (size_t)cid * d_pad;
        for (uint32_t j = 0; j < d_pad; ++j) qr[j] = q_rot[j] - rc[j];

        float vmin, delta, rq2, sum_qr;
        build_fastscan_luts_5bit(qr, d_pad, luts, &vmin, &delta, &rq2, &sum_qr);

        const __m256 v_rq2       = _mm256_set1_ps(rq2);
        const __m256 v_two_vmin  = _mm256_set1_ps(2.0f * vmin);
        const __m256 v_two_delta = _mm256_set1_ps(2.0f * delta);
        const __m256 v_neg_sumqr = _mm256_set1_ps(-sum_qr);

        for (uint32_t blk = 0; blk < cl->n_blocks; ++blk) {
            const uint8_t *cp = cl->packed_codes + (size_t)blk * n_octets * 32u;
            if (blk + 1u < cl->n_blocks) __builtin_prefetch(cp + (size_t)n_octets * 32u, 0, 1);

            /* Accumulate 32 vectors simultaneously via AVX2 pshufb! */
            __m256i sum32_0 = _mm256_setzero_si256();
            __m256i sum32_1 = _mm256_setzero_si256();
            __m256i sum32_2 = _mm256_setzero_si256();
            __m256i sum32_3 = _mm256_setzero_si256();

            uint32_t oct = 0;
            while (oct < n_octets) {
                /* Safe chunk of up to 256 octets (= 2048 dims -> max 256*248 = 63,488 < 65,535!) */
                uint32_t oct_end = oct + 256u;
                if (oct_end > n_octets) oct_end = n_octets;

                __m256i acc_even = _mm256_setzero_si256();
                __m256i acc_odd  = _mm256_setzero_si256();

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

            uint32_t base = blk << 5;
            uint32_t rem  = cl->count - base;
            uint32_t n0 = (rem >= 8u)  ? 8u : rem;
            fastscan_push_8(_mm256_cvtepi32_ps(sum32_0), cl->r2 + base, cl->sx + base,
                            cl->popcnt + base, cl->ids + base, n0,
                            v_rq2, v_two_vmin, v_two_delta, v_neg_sumqr, heap, &hlen, cand_k);
            if (rem > 8u) {
                uint32_t n1 = (rem >= 16u) ? 8u : (rem - 8u);
                fastscan_push_8(_mm256_cvtepi32_ps(sum32_1), cl->r2 + base + 8, cl->sx + base + 8,
                                cl->popcnt + base + 8, cl->ids + base + 8, n1,
                                v_rq2, v_two_vmin, v_two_delta, v_neg_sumqr, heap, &hlen, cand_k);
            }
            if (rem > 16u) {
                uint32_t n2 = (rem >= 24u) ? 8u : (rem - 16u);
                fastscan_push_8(_mm256_cvtepi32_ps(sum32_2), cl->r2 + base + 16, cl->sx + base + 16,
                                cl->popcnt + base + 16, cl->ids + base + 16, n2,
                                v_rq2, v_two_vmin, v_two_delta, v_neg_sumqr, heap, &hlen, cand_k);
            }
            if (rem > 24u) {
                uint32_t n3 = (rem >= 32u) ? 8u : (rem - 24u);
                fastscan_push_8(_mm256_cvtepi32_ps(sum32_3), cl->r2 + base + 24, cl->sx + base + 24,
                                cl->popcnt + base + 24, cl->ids + base + 24, n3,
                                v_rq2, v_two_vmin, v_two_delta, v_neg_sumqr, heap, &hlen, cand_k);
            }
        }
    }

    if (do_rerank) {
        uint32_t rlen = 0;
        const int is_owned = (rerank_db == idx->owned_raw_db);
        for (uint32_t i = 0; i < hlen; ++i) {
            uint32_t id = heap[i].id;
            float dist;
            if (idx->metric == EA_METRIC_COSINE) {
                if (is_owned) {
                    /* owned_raw_db is already L2-normalized */
                    dist = 0.5f * ea_l2_sq_avx2(rerank_db + (size_t)id * d, q_work, d);
                } else {
                    dist = cosine_dist_from_raw(rerank_db + (size_t)id * d, q_work, d);
                }
            } else {
                dist = ea_l2_sq_avx2(rerank_db + (size_t)id * d, q_work, d);
            }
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
