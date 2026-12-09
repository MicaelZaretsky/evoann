#include "evoann.h"

#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/*
 * The online filter uses a 2.55-sigma projection bound for the difference
 * between the one-bit and four-bit estimators. The query LUT rounding gets
 * a separate allowance. Both allowances use the padded dimension.
 *
 * Recall, pruning rate, build time, and QPS require measurement on the
 * supplied Fashion-MNIST benchmark.
 */
#define RQ4_BOUND_SIGMA 2.55f

typedef struct {
    uint32_t count;
    uint32_t n_blocks;
    uint32_t *ids;
    uint8_t *packed_msb;
    uint8_t *codes_lsb3;
    float *r2;
    float *sx1;
    float *popcnt;
    float *err1_fac;
    float *sx4;
} Rq4Cluster;

typedef struct {
    EaRotator rot;
    float *rot_centroids;
    Rq4Cluster *clusters;
} Rq4Impl;

typedef struct {
    const float *qr;
    EaNeighbor *heap;
    uint32_t hlen;
    uint32_t capacity;
    uint32_t n_octets;
    float rq2;
    float neg15_sum;
} Rq4Scan;

typedef struct {
    __m256 rq2;
    __m256 twice_min;
    __m256 twice_delta;
    __m256 neg_sum;
    __m256 projection_scale;
    __m256 rounding_scale;
    __m256 numerical_scale;
} Rq4Bound;

static void *rq4_alloc(size_t count, size_t stride)
{
    if (stride && count > SIZE_MAX / stride)
        return NULL;
    return ea_alloc_aligned(count * stride);
}

static inline int rq4_better(float d, uint32_t id, const EaNeighbor *other)
{
    return d < other->dist || (d == other->dist && id < other->id);
}

static inline void rq4_push(EaNeighbor *heap, uint32_t *len, uint32_t k,
                            uint32_t id, float dist)
{
    uint32_t i;
    if (*len < k) {
        i = (*len)++;
        while (i) {
            uint32_t parent = (i - 1u) >> 1;
            if (!rq4_better(heap[parent].dist, heap[parent].id,
                            &(EaNeighbor){.id = id, .dist = dist}))
                break;
            heap[i] = heap[parent];
            i = parent;
        }
    } else {
        if (!rq4_better(dist, id, heap))
            return;
        i = 0;
        while (i < k / 2u) {
            uint32_t child = 2u * i + 1u;
            uint32_t right = child + 1u;
            if (right < k && rq4_better(heap[child].dist, heap[child].id,
                                       heap + right))
                child = right;
            if (rq4_better(heap[child].dist, heap[child].id,
                           &(EaNeighbor){.id = id, .dist = dist}))
                break;
            heap[i] = heap[child];
            i = child;
        }
    }
    heap[i].id = id;
    heap[i].dist = dist;
}

static int rq4_compare(const void *a, const void *b)
{
    const EaNeighbor *x = (const EaNeighbor *)a;
    const EaNeighbor *y = (const EaNeighbor *)b;
    if (x->dist < y->dist)
        return -1;
    if (x->dist > y->dist)
        return 1;
    return (x->id > y->id) - (x->id < y->id);
}

static void rq4_fill_tail(EaNeighbor *out, uint32_t len, uint32_t k)
{
    for (uint32_t i = len; i < k; ++i) {
        out[i].id = UINT32_MAX;
        out[i].dist = INFINITY;
    }
}

static void rq4_normalize(const float *src, float *dst, uint32_t d)
{
    float n2 = ea_dot_avx2(src, src, d);
    if (n2 > 1e-24f) {
        float inv = 1.0f / sqrtf(n2);
        for (uint32_t j = 0; j < d; ++j)
            dst[j] = src[j] * inv;
    } else {
        memset(dst, 0, (size_t)d * sizeof(*dst));
    }
}

static float rq4_cosine_raw(const float *x, const float *q, uint32_t d)
{
    float n2 = ea_dot_avx2(x, x, d);
    if (n2 <= 1e-24f)
        return 1.0f;
    float ip = ea_dot_avx2(x, q, d) / sqrtf(n2);
    return 1.0f - fminf(1.0f, fmaxf(-1.0f, ip));
}

static inline float rq4_hsum(__m256 v)
{
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v),
                          _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehl_ps(s, s)));
}

static inline float rq4_hmin(__m256 v)
{
    __m128 s = _mm_min_ps(_mm256_castps256_ps128(v),
                          _mm256_extractf128_ps(v, 1));
    s = _mm_min_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_min_ss(s, _mm_shuffle_ps(s, s, 1)));
}

static inline uint32_t rq4_byte_slot(uint32_t lane)
{
    return ((lane & 15u) << 1) | (lane >> 4);
}

static void rq4_select_clusters(const Rq4Impl *imp, const float *q,
                                uint32_t d_pad, uint32_t nlist,
                                uint32_t nprobe, EaNeighbor *out)
{
    uint32_t len = 0;
    uint32_t c = 0;

    for (; nlist - c >= 4u; c += 4u) {
        const float *c0 = imp->rot_centroids + (size_t)c * d_pad;
        const float *c1 = c0 + d_pad;
        const float *c2 = c1 + d_pad;
        const float *c3 = c2 + d_pad;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();

        for (uint32_t j = 0; j < d_pad; j += 8u) {
            __m256 v = _mm256_load_ps(q + j);
            __m256 x0 = _mm256_sub_ps(v, _mm256_load_ps(c0 + j));
            __m256 x1 = _mm256_sub_ps(v, _mm256_load_ps(c1 + j));
            __m256 x2 = _mm256_sub_ps(v, _mm256_load_ps(c2 + j));
            __m256 x3 = _mm256_sub_ps(v, _mm256_load_ps(c3 + j));
            a0 = _mm256_fmadd_ps(x0, x0, a0);
            a1 = _mm256_fmadd_ps(x1, x1, a1);
            a2 = _mm256_fmadd_ps(x2, x2, a2);
            a3 = _mm256_fmadd_ps(x3, x3, a3);
        }

        rq4_push(out, &len, nprobe, c, rq4_hsum(a0));
        rq4_push(out, &len, nprobe, c + 1u, rq4_hsum(a1));
        rq4_push(out, &len, nprobe, c + 2u, rq4_hsum(a2));
        rq4_push(out, &len, nprobe, c + 3u, rq4_hsum(a3));
    }

    for (; c < nlist; ++c) {
        const float *centroid = imp->rot_centroids + (size_t)c * d_pad;
        rq4_push(out, &len, nprobe, c, ea_l2_sq_avx2(q, centroid, d_pad));
    }

    if (len > 1u)
        qsort(out, len, sizeof(*out), rq4_compare);
}

static void rq4_quantize(const float *o, uint32_t d_pad, uint8_t *msb,
                         uint8_t *lsb, float *r2_out, float *sx1_out,
                         float *pc_out, float *err1_out, float *sx4_out)
{
    static const float alphas[] = {
        1.6f, 1.9f, 2.2f, 2.5f, 2.8f, 3.1f,
        3.4f, 3.7f, 4.1f, 4.6f, 5.2f, 6.0f
    };
    uint32_t n_octets = d_pad >> 3;
    double r2 = 0.0;
    float max_abs = 0.0f;

    for (uint32_t j = 0; j < d_pad; ++j) {
        float v = o[j];
        float a = fabsf(v);
        if (a > max_abs)
            max_abs = a;
        r2 += (double)v * v;
    }

    *r2_out = (float)r2;
    if (r2 < 1e-20 || max_abs < 1e-12f) {
        for (uint32_t oct = 0; oct < n_octets; ++oct)
            msb[(size_t)oct * 32u] = 0xffu;
        memset(lsb, 0, (size_t)n_octets * 3u);
        *sx1_out = 0.0f;
        *pc_out = (float)d_pad;
        *err1_out = 0.0f;
        *sx4_out = 0.0f;
        return;
    }

    float sigma = sqrtf((float)(r2 / d_pad));
    float unclipped_t = 7.5f / max_abs;
    float best_t = unclipped_t;
    double best_score = -1.0;
    double best_ip = 0.0;
    double best_norm = 0.0;

    for (size_t m = 0; m <= sizeof(alphas) / sizeof(alphas[0]); ++m) {
        float t = m < sizeof(alphas) / sizeof(alphas[0])
                ? alphas[m] / sigma : unclipped_t;
        double ip = 0.0;
        double norm = 0.0;
        for (uint32_t j = 0; j < d_pad; ++j) {
            int g = (int)floorf(t * o[j] + 8.0f);
            g = g < 0 ? 0 : (g > 15 ? 15 : g);
            int b = 2 * g - 15;
            ip += (double)b * o[j];
            norm += b * b;
        }
        double score = ip * ip / norm;
        if (ip > 0.0 && score > best_score) {
            best_score = score;
            best_t = t;
            best_ip = ip;
            best_norm = norm;
        }
    }

    double ip1 = 0.0;
    double sign_dot_code = 0.0;
    uint32_t pc = 0;

    for (uint32_t oct = 0; oct < n_octets; ++oct) {
        uint32_t signs = 0;
        uint32_t low = 0;
        for (uint32_t b = 0; b < 8u; ++b) {
            float oj = o[8u * oct + b];
            int g = (int)floorf(best_t * oj + 8.0f);
            g = g < 0 ? 0 : (g > 15 ? 15 : g);
            if (g >= 8) {
                signs |= 1u << b;
                ip1 += oj;
                sign_dot_code += 2 * g - 15;
            } else {
                ip1 -= oj;
                sign_dot_code += 15 - 2 * g;
            }
            low |= (uint32_t)(g & 7) << (3u * b);
        }
        pc += (uint32_t)__builtin_popcount(signs);
        msb[(size_t)oct * 32u] = (uint8_t)signs;
        lsb[3u * (size_t)oct] = (uint8_t)low;
        lsb[3u * (size_t)oct + 1u] = (uint8_t)(low >> 8);
        lsb[3u * (size_t)oct + 2u] = (uint8_t)(low >> 16);
    }

    float sx1 = ip1 > 1e-12 ? (float)(2.0 * r2 / ip1) : 0.0f;
    float sx4 = best_ip > 1e-12 ? (float)(2.0 * r2 / best_ip) : 0.0f;
    *sx1_out = sx1;
    *sx4_out = sx4;
    *pc_out = (float)pc;

    /*
     * The squared-distance gap before LUT rounding is the projection
     * of sx1*sign - sx4*code onto qr. The inner product between sign
     * and the centered four-bit code is sum(abs(code)).
     */
    double a = sx1;
    double b = sx4;
    double gap2 = a * a * d_pad + b * b * best_norm
                - 2.0 * a * b * sign_dot_code;
    *err1_out = (float)sqrt(fmax(0.0, gap2) / (d_pad - 1u));
}

void ea_rabitq4b_free(EaRaBitQ4bIndex *idx)
{
    if (!idx)
        return;

    Rq4Impl *imp = (Rq4Impl *)idx->impl;
    if (imp) {
        if (imp->clusters) {
            for (uint32_t c = 0; c < idx->nlist; ++c) {
                Rq4Cluster *cl = imp->clusters + c;
                ea_free_aligned(cl->ids);
                ea_free_aligned(cl->packed_msb);
                ea_free_aligned(cl->codes_lsb3);
                ea_free_aligned(cl->r2);
                ea_free_aligned(cl->sx1);
                ea_free_aligned(cl->popcnt);
                ea_free_aligned(cl->err1_fac);
                ea_free_aligned(cl->sx4);
            }
            free(imp->clusters);
        }
        ea_free_aligned(imp->rot_centroids);
        ea_rotator_free(&imp->rot);
        free(imp);
    }

    memset(idx, 0, sizeof(*idx));
}

int ea_rabitq4b_build(EaRaBitQ4bIndex *idx, const float *db, uint32_t n,
                      uint32_t d, uint32_t nlist, int metric, uint64_t seed)
{
    if (!idx)
        return -1;
    memset(idx, 0, sizeof(*idx));
    if (!db || !n || !d)
        return -1;

    if (nlist == 0)
        nlist = 1;
    if (nlist > n)
        nlist = n;

    Rq4Impl *imp = (Rq4Impl *)calloc(1, sizeof(*imp));
    if (!imp)
        return -1;

    const float *work_db = db;
    float *normalized = NULL;
    float *centroids = NULL;
    float *diff = NULL;
    float *rotated = NULL;
    uint32_t *assign = NULL;
    uint32_t *cursor = NULL;
    int status = -1;

    idx->impl = imp;
    idx->n = n;
    idx->d = d;
    idx->nlist = nlist;
    idx->metric = metric;

    if (ea_rotator_init(&imp->rot, d, seed) != 0)
        goto cleanup;

    const uint32_t d_pad = imp->rot.d_pad;
    if (d_pad < d || (d_pad & 7u))
        goto cleanup;
    idx->d_pad = d_pad;

    const size_t dim_bytes = (size_t)d * sizeof(float);
    const size_t pad_bytes = (size_t)d_pad * sizeof(float);
    const size_t n_octets = d_pad >> 3;
    const size_t lsb_stride = n_octets * 3u;

    if (metric == EA_METRIC_COSINE) {
        normalized = (float *)rq4_alloc(n, dim_bytes);
        if (!normalized)
            goto cleanup;
        for (uint32_t i = 0; i < n; ++i)
            rq4_normalize(db + (size_t)i * d, normalized + (size_t)i * d, d);
        work_db = normalized;
    }

    centroids = (float *)rq4_alloc(nlist, dim_bytes);
    imp->rot_centroids = (float *)rq4_alloc(nlist, pad_bytes);
    imp->clusters = (Rq4Cluster *)calloc(nlist, sizeof(*imp->clusters));
    assign = (uint32_t *)rq4_alloc(n, sizeof(*assign));
    cursor = (uint32_t *)calloc(nlist, sizeof(*cursor));
    diff = (float *)rq4_alloc(d, sizeof(*diff));
    rotated = (float *)rq4_alloc(d_pad, sizeof(*rotated));
    if (!centroids || !imp->rot_centroids || !imp->clusters ||
        !assign || !cursor || !diff || !rotated)
        goto cleanup;

    if (nlist == 1u) {
        double *sum = (double *)calloc(d, sizeof(*sum));
        if (!sum)
            goto cleanup;
        for (uint32_t i = 0; i < n; ++i) {
            const float *x = work_db + (size_t)i * d;
            assign[i] = 0;
            for (uint32_t j = 0; j < d; ++j)
                sum[j] += x[j];
        }
        double inv_n = 1.0 / n;
        for (uint32_t j = 0; j < d; ++j)
            centroids[j] = (float)(sum[j] * inv_n);
        free(sum);
    } else {
        ea_kmeans_train(work_db, n, d, nlist, 10u,
                        seed ^ UINT64_C(0xB0B0), centroids, assign);
    }

    for (uint32_t c = 0; c < nlist; ++c)
        ea_rotator_apply(&imp->rot, centroids + (size_t)c * d,
                         imp->rot_centroids + (size_t)c * d_pad);

    for (uint32_t i = 0; i < n; ++i)
        ++imp->clusters[assign[i]].count;

    size_t index_bytes = sizeof(*imp)
                       + (size_t)nlist * (pad_bytes + sizeof(Rq4Cluster))
                       + (size_t)d_pad * (3u + 2u * sizeof(uint32_t));

    for (uint32_t c = 0; c < nlist; ++c) {
        Rq4Cluster *cl = imp->clusters + c;
        if (!cl->count)
            continue;

        cl->n_blocks = ((cl->count - 1u) >> 5) + 1u;
        size_t padded = (size_t)cl->n_blocks * 32u;
        if (padded > SIZE_MAX / n_octets ||
            cl->count > (SIZE_MAX - 4u) / lsb_stride)
            goto cleanup;
        size_t msb_bytes = padded * n_octets;
        size_t lsb_bytes = (size_t)cl->count * lsb_stride + 4u;

        cl->ids = (uint32_t *)rq4_alloc(cl->count, sizeof(*cl->ids));
        cl->packed_msb = (uint8_t *)rq4_alloc(msb_bytes, 1u);
        cl->codes_lsb3 = (uint8_t *)rq4_alloc(lsb_bytes, 1u);
        cl->r2 = (float *)rq4_alloc(padded, sizeof(float));
        cl->sx1 = (float *)rq4_alloc(padded, sizeof(float));
        cl->popcnt = (float *)rq4_alloc(padded, sizeof(float));
        cl->err1_fac = (float *)rq4_alloc(padded, sizeof(float));
        cl->sx4 = (float *)rq4_alloc(cl->count, sizeof(float));
        if (!cl->ids || !cl->packed_msb || !cl->codes_lsb3 ||
            !cl->r2 || !cl->sx1 || !cl->popcnt || !cl->err1_fac || !cl->sx4)
            goto cleanup;

        memset(cl->codes_lsb3 + lsb_bytes - 4u, 0, 4u);
        if (padded != cl->count) {
            size_t tail = (padded - cl->count) * sizeof(float);
            memset(cl->packed_msb + msb_bytes - 32u * n_octets,
                   0, 32u * n_octets);
            memset(cl->r2 + cl->count, 0, tail);
            memset(cl->sx1 + cl->count, 0, tail);
            memset(cl->popcnt + cl->count, 0, tail);
            memset(cl->err1_fac + cl->count, 0, tail);
        }

        index_bytes += msb_bytes + lsb_bytes + padded * 4u * sizeof(float)
                     + (size_t)cl->count * (sizeof(uint32_t) + sizeof(float));
    }

    for (uint32_t i = 0; i < n; ++i) {
        uint32_t c = assign[i];
        Rq4Cluster *cl = imp->clusters + c;
        uint32_t pos = cursor[c]++;
        const float *x = work_db + (size_t)i * d;
        const float *center = centroids + (size_t)c * d;

        cl->ids[pos] = i;
        for (uint32_t j = 0; j < d; ++j)
            diff[j] = x[j] - center[j];
        ea_rotator_apply(&imp->rot, diff, rotated);
        rq4_quantize(rotated, d_pad,
                     cl->packed_msb + (size_t)(pos >> 5) * n_octets * 32u
                                    + rq4_byte_slot(pos & 31u),
                     cl->codes_lsb3 + (size_t)pos * lsb_stride,
                     cl->r2 + pos, cl->sx1 + pos, cl->popcnt + pos,
                     cl->err1_fac + pos, cl->sx4 + pos);
    }

    idx->index_bytes = index_bytes;
    status = 0;

cleanup:
    ea_free_aligned(normalized);
    ea_free_aligned(centroids);
    ea_free_aligned(diff);
    ea_free_aligned(rotated);
    ea_free_aligned(assign);
    free(cursor);
    if (status)
        ea_rabitq4b_free(idx);
    return status;
}

/* The two 128-bit lanes each construct one 16-entry subset-sum table. */
static Rq4Bound rq4_prepare_query(Rq4Scan *scan, const float *q,
                                  const float *centroid, float *qr,
                                  uint32_t d_pad, uint8_t *luts,
                                  int use_filter)
{
    __m256 mn = _mm256_set1_ps(INFINITY);
    __m256 mx = _mm256_set1_ps(-INFINITY);
    __m256 sum = _mm256_setzero_ps();
    __m256 norm = _mm256_setzero_ps();

    for (uint32_t j = 0; j < d_pad; j += 8u) {
        __m256 x = _mm256_sub_ps(_mm256_load_ps(q + j),
                                 _mm256_load_ps(centroid + j));
        _mm256_store_ps(qr + j, x);
        sum = _mm256_add_ps(sum, x);
        norm = _mm256_fmadd_ps(x, x, norm);
        if (use_filter) {
            mn = _mm256_min_ps(mn, x);
            mx = _mm256_max_ps(mx, x);
        }
    }

    float sum_qr = rq4_hsum(sum);
    scan->qr = qr;
    scan->rq2 = rq4_hsum(norm);
    scan->neg15_sum = -15.0f * sum_qr;

    Rq4Bound bound = {0};
    if (!use_filter)
        return bound;

    float lo = rq4_hmin(mn);
    float hi = -rq4_hmin(_mm256_sub_ps(_mm256_setzero_ps(), mx));
    float span = hi - lo;
    float delta = span > 1e-12f ? span / 31.0f : 0.0f;
    float inv = span > 1e-12f ? 31.0f / span : 0.0f;

    const __m128i s0 = _mm_setr_epi8(
        -1, 0,-1, 0,-1, 0,-1, 0,-1, 0,-1, 0,-1, 0,-1, 0);
    const __m128i s1 = _mm_setr_epi8(
        -1,-1, 1, 1,-1,-1, 1, 1,-1,-1, 1, 1,-1,-1, 1, 1);
    const __m128i s2 = _mm_setr_epi8(
        -1,-1,-1,-1, 2, 2, 2, 2,-1,-1,-1,-1, 2, 2, 2, 2);
    const __m128i s3 = _mm_setr_epi8(
        -1,-1,-1,-1,-1,-1,-1,-1, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i m0 = _mm256_broadcastsi128_si256(s0);
    const __m256i m1 = _mm256_broadcastsi128_si256(s1);
    const __m256i m2 = _mm256_broadcastsi128_si256(s2);
    const __m256i m3 = _mm256_broadcastsi128_si256(s3);
    const __m256i qmax = _mm256_set1_epi32(31);
    const __m256 vlo = _mm256_set1_ps(lo);
    const __m256 vinv = _mm256_set1_ps(inv);
    const __m256 vdelta = _mm256_set1_ps(delta);
    const __m256 half = _mm256_set1_ps(0.5f);
    __m256 error_sum = _mm256_setzero_ps();
    __m256 error_sq = _mm256_setzero_ps();

    for (uint32_t j = 0; j < d_pad; j += 8u) {
        __m256 shifted = _mm256_sub_ps(_mm256_load_ps(qr + j), vlo);
        __m256 quantized = _mm256_fmadd_ps(shifted, vinv, half);
        __m256i qi = _mm256_cvttps_epi32(quantized);
        qi = _mm256_max_epi32(_mm256_setzero_si256(),
                              _mm256_min_epi32(qi, qmax));
        __m256 error = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(qi), vdelta,
                                       shifted);
        error_sum = _mm256_add_ps(error_sum, error);
        error_sq = _mm256_fmadd_ps(error, error, error_sq);

        __m256i words = _mm256_packs_epi32(qi, qi);
        __m256i bytes = _mm256_packus_epi16(words, words);
        __m256i a = _mm256_add_epi8(_mm256_shuffle_epi8(bytes, m0),
                                    _mm256_shuffle_epi8(bytes, m1));
        __m256i b = _mm256_add_epi8(_mm256_shuffle_epi8(bytes, m2),
                                    _mm256_shuffle_epi8(bytes, m3));
        _mm256_store_si256((__m256i *)(luts + (size_t)j * 4u),
                           _mm256_add_epi8(a, b));
    }

    float mean_error = rq4_hsum(error_sum) / (float)d_pad;
    float centered_error2 = fmaxf(0.0f, rq4_hsum(error_sq)
                                       - (float)d_pad * mean_error * mean_error);
    float rounding = RQ4_BOUND_SIGMA *
                     sqrtf(centered_error2 * ((float)d_pad / (d_pad - 1u)));

    bound.rq2 = _mm256_set1_ps(scan->rq2);
    bound.twice_min = _mm256_set1_ps(2.0f * (lo + mean_error));
    bound.twice_delta = _mm256_set1_ps(2.0f * delta);
    bound.neg_sum = _mm256_set1_ps(-sum_qr);
    bound.projection_scale = _mm256_set1_ps(RQ4_BOUND_SIGMA * sqrtf(scan->rq2));
    bound.rounding_scale = _mm256_set1_ps(rounding);
    bound.numerical_scale = _mm256_set1_ps(2.0e-5f);
    return bound;
}

static inline void rq4_scan_octet(const uint8_t *codes, const uint8_t *luts,
                                   __m256i *even, __m256i *odd)
{
    const __m256i mask4 = _mm256_set1_epi8(15);
    const __m256i mask8 = _mm256_set1_epi16(255);
    __m256i code = _mm256_load_si256((const __m256i *)codes);
    __m256i lo = _mm256_and_si256(code, mask4);
    __m256i hi = _mm256_and_si256(_mm256_srli_epi16(code, 4), mask4);
    __m256i l0 = _mm256_broadcastsi128_si256(
        _mm_load_si128((const __m128i *)luts));
    __m256i l1 = _mm256_broadcastsi128_si256(
        _mm_load_si128((const __m128i *)(luts + 16)));
    __m256i sums = _mm256_add_epi8(_mm256_shuffle_epi8(l0, lo),
                                  _mm256_shuffle_epi8(l1, hi));
    *even = _mm256_add_epi16(*even, _mm256_and_si256(sums, mask8));
    *odd = _mm256_add_epi16(*odd, _mm256_srli_epi16(sums, 8));
}

static inline void rq4_scan_block(const uint8_t *codes, const uint8_t *luts,
                                   uint32_t n_octets, __m256i sums[4])
{
    sums[0] = _mm256_setzero_si256();
    sums[1] = _mm256_setzero_si256();
    sums[2] = _mm256_setzero_si256();
    sums[3] = _mm256_setzero_si256();
    uint32_t oct = 0;

    do {
        uint32_t remaining = n_octets - oct;
        uint32_t end = oct + (remaining < 256u ? remaining : 256u);
        __m256i even0 = _mm256_setzero_si256();
        __m256i odd0 = _mm256_setzero_si256();
        __m256i even1 = _mm256_setzero_si256();
        __m256i odd1 = _mm256_setzero_si256();

        for (; oct + 1u < end; oct += 2u) {
            size_t off = (size_t)oct * 32u;
            rq4_scan_octet(codes + off, luts + off, &even0, &odd0);
            rq4_scan_octet(codes + off + 32u, luts + off + 32u, &even1, &odd1);
        }
        if (oct < end) {
            size_t off = (size_t)oct++ * 32u;
            rq4_scan_octet(codes + off, luts + off, &even0, &odd0);
        }

        /*
         * Each octet contributes at most 248. A 256-octet chunk therefore
         * fits in an unsigned 16-bit accumulator.
         */
        __m256i even = _mm256_add_epi16(even0, even1);
        __m256i odd = _mm256_add_epi16(odd0, odd1);
        sums[0] = _mm256_add_epi32(sums[0], _mm256_cvtepu16_epi32(
                                              _mm256_castsi256_si128(even)));
        sums[1] = _mm256_add_epi32(sums[1], _mm256_cvtepu16_epi32(
                                              _mm256_extracti128_si256(even, 1)));
        sums[2] = _mm256_add_epi32(sums[2], _mm256_cvtepu16_epi32(
                                              _mm256_castsi256_si128(odd)));
        sums[3] = _mm256_add_epi32(sums[3], _mm256_cvtepu16_epi32(
                                              _mm256_extracti128_si256(odd, 1)));
    } while (oct < n_octets);
}

static inline __m256 rq4_lower_bound(const Rq4Cluster *cl, uint32_t pos,
                                      __m256i sum, const Rq4Bound *b)
{
    __m256 sx1 = _mm256_load_ps(cl->sx1 + pos);
    __m256 base = _mm256_add_ps(b->rq2, _mm256_load_ps(cl->r2 + pos));
    __m256 pc = _mm256_load_ps(cl->popcnt + pos);
    __m256 ip = _mm256_fmadd_ps(b->twice_delta, _mm256_cvtepi32_ps(sum),
                                _mm256_fmadd_ps(b->twice_min, pc, b->neg_sum));
    __m256 dist = _mm256_fnmadd_ps(sx1, ip, base);
    __m256 slack = _mm256_mul_ps(base, b->numerical_scale);
    __m256 rounding = _mm256_fmadd_ps(sx1, b->rounding_scale, slack);
    __m256 margin = _mm256_fmadd_ps(_mm256_load_ps(cl->err1_fac + pos),
                                    b->projection_scale, rounding);
    return _mm256_sub_ps(dist, margin);
}

static inline __m256 rq4_decode8(const uint8_t *lsb, uint32_t msb)
{
    const __m256i shift = _mm256_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21);
    const __m256i bit = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    uint32_t word;
    memcpy(&word, lsb, sizeof(word));
    __m256i low = _mm256_and_si256(
        _mm256_srlv_epi32(_mm256_set1_epi32((int)word), shift),
        _mm256_set1_epi32(7));
    __m256i sign = _mm256_cmpeq_epi32(
        _mm256_and_si256(_mm256_set1_epi32((int)msb), bit), bit);
    __m256i code = _mm256_or_si256(low, _mm256_and_si256(sign, _mm256_set1_epi32(8)));
    return _mm256_cvtepi32_ps(code);
}

static inline float rq4_score4(const Rq4Scan *scan, const Rq4Cluster *cl,
                               uint32_t pos)
{
    uint32_t n_octets = scan->n_octets;
    const uint8_t *msb = cl->packed_msb + (size_t)(pos >> 5) * n_octets * 32u
                                        + rq4_byte_slot(pos & 31u);
    const uint8_t *lsb = cl->codes_lsb3 + (size_t)pos * n_octets * 3u;
    const float *qr = scan->qr;
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();

    uint32_t oct = 0;
    for (; oct + 1u < n_octets; oct += 2u) {
        size_t s = (size_t)oct;
        __m256 g0 = rq4_decode8(lsb + s * 3u, msb[s * 32u]);
        __m256 g1 = rq4_decode8(lsb + s * 3u + 3u, msb[s * 32u + 32u]);
        a0 = _mm256_fmadd_ps(g0, _mm256_load_ps(qr + s * 8u), a0);
        a1 = _mm256_fmadd_ps(g1, _mm256_load_ps(qr + s * 8u + 8u), a1);
    }
    if (oct < n_octets) {
        size_t s = (size_t)oct;
        __m256 g = rq4_decode8(lsb + s * 3u, msb[s * 32u]);
        a0 = _mm256_fmadd_ps(g, _mm256_load_ps(qr + s * 8u), a0);
    }

    float ip4 = 2.0f * rq4_hsum(_mm256_add_ps(a0, a1)) + scan->neg15_sum;
    return cl->r2[pos] + scan->rq2 - cl->sx4[pos] * ip4;
}

static inline void rq4_refine(Rq4Scan *scan, const Rq4Cluster *cl,
                              uint32_t pos)
{
    float dist = rq4_score4(scan, cl, pos);
    rq4_push(scan->heap, &scan->hlen, scan->capacity, cl->ids[pos], dist);
}

static inline uint32_t rq4_valid_mask(uint32_t n)
{
    return n == 32u ? UINT32_MAX : (UINT32_C(1) << n) - 1u;
}

/*
 * Fill a small heap from the best bounds in the first nonempty block.
 * The returned mask records the scores already evaluated in that block.
 */
static uint32_t rq4_seed_heap(Rq4Scan *scan, const Rq4Cluster *cl,
                              uint32_t base, uint32_t valid,
                              const __m256i sums[4], const Rq4Bound *bound)
{
    _Alignas(32) float lower[32];
    for (uint32_t g = 0; g * 8u < valid; ++g) {
        uint32_t off = g * 8u;
        _mm256_store_ps(lower + off,
                        rq4_lower_bound(cl, base + off, sums[g], bound));
    }

    uint32_t remaining = rq4_valid_mask(valid);
    uint32_t selected = 0;
    for (uint32_t i = 0; i < scan->capacity; ++i) {
        uint32_t best = (uint32_t)__builtin_ctz(remaining);
        uint32_t rest = remaining & (remaining - 1u);
        while (rest) {
            uint32_t lane = (uint32_t)__builtin_ctz(rest);
            rest &= rest - 1u;
            if (lower[lane] < lower[best])
                best = lane;
        }
        uint32_t bit = UINT32_C(1) << best;
        remaining ^= bit;
        selected |= bit;
        rq4_refine(scan, cl, base + best);
    }
    return selected;
}

static void rq4_search_cluster(Rq4Scan *scan, const Rq4Cluster *cl,
                                const uint8_t *luts, const Rq4Bound *bound)
{
    size_t block_bytes = (size_t)scan->n_octets * 32u;
    const uint8_t *codes = cl->packed_msb;

    for (uint32_t blk = 0; blk < cl->n_blocks; ++blk, codes += block_bytes) {
        if (blk + 1u < cl->n_blocks)
            __builtin_prefetch(codes + block_bytes, 0, 1);

        uint32_t base = blk << 5;
        uint32_t valid = cl->count - base;
        if (valid > 32u)
            valid = 32u;

        int seed = scan->hlen == 0 && scan->capacity <= 16u
                   && valid > scan->capacity;
        if (!seed && scan->capacity - scan->hlen >= valid) {
            for (uint32_t lane = 0; lane < valid; ++lane)
                rq4_refine(scan, cl, base + lane);
            continue;
        }

        __m256i sums[4];
        rq4_scan_block(codes, luts, scan->n_octets, sums);
        uint32_t seeded = seed ? rq4_seed_heap(scan, cl, base, valid,
                                               sums, bound) : 0u;

        for (uint32_t g = 0; g * 8u < valid; ++g) {
            uint32_t off = g * 8u;
            uint32_t count = valid - off;
            if (count > 8u)
                count = 8u;
            uint32_t mask = rq4_valid_mask(count) & ~(seeded >> off);
            if (!mask)
                continue;

            int full = scan->hlen == scan->capacity;
            _Alignas(32) float lower_values[8];
            if (full) {
                __m256 lower = rq4_lower_bound(cl, base + off, sums[g], bound);
                __m256 tau = _mm256_set1_ps(scan->heap[0].dist);
                mask &= (uint32_t)_mm256_movemask_ps(
                    _mm256_cmp_ps(lower, tau, _CMP_NGT_UQ));
                if (!mask)
                    continue;

                if (mask & (mask - 1u))
                    _mm256_store_ps(lower_values, lower);
                else {
                    rq4_refine(scan, cl, base + off + (uint32_t)__builtin_ctz(mask));
                    continue;
                }
            }

            while (mask) {
                uint32_t lane = (uint32_t)__builtin_ctz(mask);
                mask &= mask - 1u;
                if (!full || !(lower_values[lane] > scan->heap[0].dist))
                    rq4_refine(scan, cl, base + off + lane);
            }
        }
    }
}

void ea_rabitq4b_search(const EaRaBitQ4bIndex *idx, const float *q, uint32_t k,
                         uint32_t nprobe, const float *optional_rerank_db,
                         uint32_t rerank_top, EaNeighbor *out)
{
    if (!k)
        return;
    if (!idx || !idx->impl || !idx->n) {
        rq4_fill_tail(out, 0, k);
        return;
    }

    const Rq4Impl *imp = (const Rq4Impl *)idx->impl;
    const uint32_t d = idx->d;
    const uint32_t d_pad = idx->d_pad;
    const uint32_t eff_k = k < idx->n ? k : idx->n;
    const int cosine = idx->metric == EA_METRIC_COSINE;
    const int rerank = optional_rerank_db && rerank_top != 0;
    uint32_t stage2_k = eff_k;
    if (rerank && rerank_top > stage2_k)
        stage2_k = rerank_top < idx->n ? rerank_top : idx->n;

    const int force_all = k >= idx->n;
    const int use_filter = !force_all && d_pad >= 128u;
    uint32_t eff_probe = nprobe ? nprobe : 1u;
    if (force_all || eff_probe > idx->nlist)
        eff_probe = idx->nlist;

    _Alignas(64) float norm_stack[2048];
    _Alignas(64) float qrot_stack[2048];
    _Alignas(64) float qr_stack[2048];
    _Alignas(64) uint8_t lut_stack[8192];
    EaNeighbor probe_stack[256];
    EaNeighbor heap_stack[256];

    float *norm = NULL;
    if (cosine)
        norm = d <= 2048u ? norm_stack : (float *)rq4_alloc(d, sizeof(float));
    float *qrot = d_pad <= 2048u ? qrot_stack
                               : (float *)rq4_alloc(d_pad, sizeof(float));
    float *qr = d_pad <= 2048u ? qr_stack
                             : (float *)rq4_alloc(d_pad, sizeof(float));
    uint8_t *luts = NULL;
    if (use_filter)
        luts = d_pad <= 2048u ? lut_stack : (uint8_t *)rq4_alloc(d_pad, 4u);
    EaNeighbor *probes = eff_probe <= 256u ? probe_stack
                       : (EaNeighbor *)rq4_alloc(eff_probe, sizeof(EaNeighbor));
    EaNeighbor *heap = out;
    if (rerank)
        heap = stage2_k <= 256u ? heap_stack
             : (EaNeighbor *)rq4_alloc(stage2_k, sizeof(EaNeighbor));

    if ((cosine && !norm) || !qrot || !qr || (use_filter && !luts) ||
        !probes || !heap) {
        rq4_fill_tail(out, 0, k);
        goto cleanup;
    }

    const float *q_work = q;
    if (cosine) {
        rq4_normalize(q, norm, d);
        q_work = norm;
    }
    ea_rotator_apply(&imp->rot, q_work, qrot);

    if (idx->nlist == 1u) {
        probes[0].id = 0u;
        probes[0].dist = 0.0f;
    } else {
        rq4_select_clusters(imp, qrot, d_pad, idx->nlist, eff_probe, probes);
    }

    Rq4Scan scan = {
        .qr = qr,
        .heap = heap,
        .hlen = 0,
        .capacity = stage2_k,
        .n_octets = d_pad >> 3,
        .rq2 = 0.0f,
        .neg15_sum = 0.0f
    };

    for (uint32_t p = 0; p < eff_probe; ++p) {
        uint32_t cid = probes[p].id;
        const Rq4Cluster *cl = imp->clusters + cid;
        if (!cl->count)
            continue;

        const float *centroid = imp->rot_centroids + (size_t)cid * d_pad;
        int filter_cluster = use_filter && cl->count > stage2_k - scan.hlen;
        Rq4Bound bound = rq4_prepare_query(&scan, qrot, centroid, qr, d_pad,
                                           luts, filter_cluster);
        if (filter_cluster) {
            rq4_search_cluster(&scan, cl, luts, &bound);
        } else {
            for (uint32_t pos = 0; pos < cl->count; ++pos)
                rq4_refine(&scan, cl, pos);
        }
    }

    if (rerank) {
        uint32_t len = 0;
        for (uint32_t i = 0; i < scan.hlen; ++i) {
            uint32_t id = heap[i].id;
            const float *x = optional_rerank_db + (size_t)id * d;
            float dist = cosine ? rq4_cosine_raw(x, q_work, d)
                                : ea_l2_sq_avx2(x, q_work, d);
            rq4_push(out, &len, eff_k, id, dist);
        }
        if (len > 1u)
            qsort(out, len, sizeof(*out), rq4_compare);
        rq4_fill_tail(out, len, k);
    } else {
        if (scan.hlen > 1u)
            qsort(out, scan.hlen, sizeof(*out), rq4_compare);
        if (cosine) {
            for (uint32_t i = 0; i < scan.hlen; ++i)
                out[i].dist *= 0.5f;
        }
        rq4_fill_tail(out, scan.hlen, k);
    }

cleanup:
    if (norm && norm != norm_stack)
        ea_free_aligned(norm);
    if (qrot && qrot != qrot_stack)
        ea_free_aligned(qrot);
    if (qr && qr != qr_stack)
        ea_free_aligned(qr);
    if (luts && luts != lut_stack)
        ea_free_aligned(luts);
    if (probes && probes != probe_stack)
        ea_free_aligned(probes);
    if (heap && heap != out && heap != heap_stack)
        ea_free_aligned(heap);
}
