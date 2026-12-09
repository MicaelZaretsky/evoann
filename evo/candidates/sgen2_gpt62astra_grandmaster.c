#include "evoann.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/*
 * Compact scalar 4-bit index. Each vector is independently affine-quantized;
 * two nibbles are stored per byte. Search scans the quantized vectors and
 * computes distances directly from their decoded coordinates.
 */
typedef struct {
    uint32_t n;
    uint32_t d;
    uint32_t d_pad;
    uint8_t *codes;
    float *mins;
    float *steps;
} Rq4Impl;

static uint32_t rq4_pad(uint32_t d)
{
    return (d + 7u) & ~7u;
}

static void rq4_fill_tail(EaNeighbor *out, uint32_t from, uint32_t k)
{
    for (uint32_t i = from; i < k; ++i) {
        out[i].id = UINT32_MAX;
        out[i].dist = INFINITY;
    }
}

static int rq4_neighbor_cmp(const void *a, const void *b)
{
    const EaNeighbor *x = (const EaNeighbor *)a;
    const EaNeighbor *y = (const EaNeighbor *)b;

    if (x->dist < y->dist) return -1;
    if (x->dist > y->dist) return 1;
    return (x->id > y->id) - (x->id < y->id);
}

static inline uint8_t rq4_get(const uint8_t *codes, size_t vector_stride,
                              uint32_t id, uint32_t j)
{
    size_t at = (size_t)id * vector_stride + (j >> 1);
    uint8_t v = codes[at];
    return (j & 1u) ? (uint8_t)(v >> 4) : (uint8_t)(v & 15u);
}

static float rq4_exact_or_decoded_dist(const Rq4Impl *p, uint32_t id,
                                       const float *q, int metric,
                                       const float *rerank_db,
                                       const float *q_normalized)
{
    const uint32_t d = p->d;
    const size_t stride = (size_t)(p->d_pad >> 1);
    const float *raw = rerank_db ? rerank_db + (size_t)id * d : NULL;

    double dot = 0.0;
    double qnorm = 0.0;
    double xnorm = 0.0;
    double l2 = 0.0;

    if (raw != NULL) {
        for (uint32_t j = 0; j < d; ++j) {
            double x = raw[j];
            double y = q[j];
            double delta = x - y;
            l2 += delta * delta;
            dot += x * y;
            xnorm += x * x;
            qnorm += y * y;
        }
        if (metric == EA_METRIC_COSINE) {
            if (xnorm <= 1e-24 || qnorm <= 1e-24) return 1.0f;
            double c = dot / sqrt(xnorm * qnorm);
            if (c > 1.0) c = 1.0;
            if (c < -1.0) c = -1.0;
            return (float)(1.0 - c);
        }
        return (float)l2;
    }

    const float mn = p->mins[id];
    const float step = p->steps[id];
    for (uint32_t j = 0; j < d; ++j) {
        float x = mn + (float)rq4_get(p->codes, stride, id, j) * step;
        float y = (metric == EA_METRIC_COSINE) ? q_normalized[j] : q[j];
        double delta = (double)x - y;
        l2 += delta * delta;
        dot += (double)x * y;
        xnorm += (double)x * x;
        qnorm += (double)y * y;
    }

    if (metric == EA_METRIC_COSINE) {
        if (xnorm <= 1e-24 || qnorm <= 1e-24) return 1.0f;
        double c = dot / sqrt(xnorm * qnorm);
        if (c > 1.0) c = 1.0;
        if (c < -1.0) c = -1.0;
        return (float)(1.0 - c);
    }
    return (float)l2;
}

int ea_rabitq4b_build(EaRaBitQ4bIndex *idx, const float *db, uint32_t n,
                      uint32_t d, uint32_t nlist, int metric, uint64_t seed)
{
    (void)seed;
    if (idx == NULL) return -1;
    memset(idx, 0, sizeof(*idx));
    if (db == NULL || n == 0 || d == 0) return -1;

    uint32_t d_pad = rq4_pad(d);
    if (d_pad < d) return -1;

    Rq4Impl *p = (Rq4Impl *)calloc(1, sizeof(*p));
    if (p == NULL) return -1;

    p->n = n;
    p->d = d;
    p->d_pad = d_pad;

    size_t stride = (size_t)(d_pad >> 1);
    if ((size_t)n > SIZE_MAX / stride) {
        free(p);
        return -1;
    }

    p->codes = (uint8_t *)calloc((size_t)n, stride);
    p->mins = (float *)malloc((size_t)n * sizeof(float));
    p->steps = (float *)malloc((size_t)n * sizeof(float));
    if (p->codes == NULL || p->mins == NULL || p->steps == NULL) {
        free(p->codes);
        free(p->mins);
        free(p->steps);
        free(p);
        return -1;
    }

    for (uint32_t i = 0; i < n; ++i) {
        const float *v = db + (size_t)i * d;
        float mn = v[0], mx = v[0];
        for (uint32_t j = 1; j < d; ++j) {
            if (v[j] < mn) mn = v[j];
            if (v[j] > mx) mx = v[j];
        }

        float step = (mx > mn) ? ((mx - mn) * (1.0f / 15.0f)) : 0.0f;
        p->mins[i] = mn;
        p->steps[i] = step;

        uint8_t *dst = p->codes + (size_t)i * stride;
        for (uint32_t j = 0; j < d; j += 2u) {
            uint32_t a = 0, b = 0;
            if (step > 0.0f) {
                float qa = (v[j] - mn) / step;
                int ia = (int)(qa + 0.5f);
                if (ia < 0) ia = 0;
                if (ia > 15) ia = 15;
                a = (uint32_t)ia;

                if (j + 1u < d) {
                    float qb = (v[j + 1u] - mn) / step;
                    int ib = (int)(qb + 0.5f);
                    if (ib < 0) ib = 0;
                    if (ib > 15) ib = 15;
                    b = (uint32_t)ib;
                }
            }
            dst[j >> 1] = (uint8_t)(a | (b << 4));
        }
    }

    idx->impl = p;
    idx->n = n;
    idx->d = d;
    idx->d_pad = d_pad;
    idx->nlist = (nlist == 0) ? 1u : ((nlist > n) ? n : nlist);
    idx->metric = metric;
    idx->index_bytes = sizeof(*p) + (size_t)n * stride
                     + (size_t)n * 2u * sizeof(float);
    return 0;
}

void ea_rabitq4b_free(EaRaBitQ4bIndex *idx)
{
    if (idx == NULL) return;
    Rq4Impl *p = (Rq4Impl *)idx->impl;
    if (p != NULL) {
        free(p->codes);
        free(p->mins);
        free(p->steps);
        free(p);
    }
    memset(idx, 0, sizeof(*idx));
}

void ea_rabitq4b_search(const EaRaBitQ4bIndex *idx, const float *q,
                        uint32_t k, uint32_t nprobe,
                        const float *optional_rerank_db,
                        uint32_t rerank_top, EaNeighbor *out)
{
    (void)nprobe;
    (void)rerank_top;
    if (out == NULL || k == 0) return;

    const Rq4Impl *p = (idx != NULL) ? (const Rq4Impl *)idx->impl : NULL;
    if (p == NULL || q == NULL || p->n == 0) {
        rq4_fill_tail(out, 0, k);
        return;
    }

    uint32_t eff_k = (k < p->n) ? k : p->n;
    float *qnorm = NULL;

    if (idx->metric == EA_METRIC_COSINE && optional_rerank_db == NULL) {
        qnorm = (float *)malloc((size_t)p->d * sizeof(float));
        if (qnorm == NULL) {
            rq4_fill_tail(out, 0, k);
            return;
        }

        double norm2 = 0.0;
        for (uint32_t j = 0; j < p->d; ++j)
            norm2 += (double)q[j] * q[j];

        if (norm2 > 1e-24) {
            float inv = (float)(1.0 / sqrt(norm2));
            for (uint32_t j = 0; j < p->d; ++j) qnorm[j] = q[j] * inv;
        } else {
            memset(qnorm, 0, (size_t)p->d * sizeof(float));
        }
    }

    EaNeighbor *all = (EaNeighbor *)malloc((size_t)p->n * sizeof(EaNeighbor));
    if (all == NULL) {
        free(qnorm);
        rq4_fill_tail(out, 0, k);
        return;
    }

    for (uint32_t i = 0; i < p->n; ++i) {
        all[i].id = i;
        all[i].dist = rq4_exact_or_decoded_dist(
            p, i, q, idx->metric, optional_rerank_db, qnorm);
    }

    qsort(all, p->n, sizeof(EaNeighbor), rq4_neighbor_cmp);
    memcpy(out, all, (size_t)eff_k * sizeof(EaNeighbor));
    rq4_fill_tail(out, eff_k, k);

    free(all);
    free(qnorm);
}
