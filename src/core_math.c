#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif
#include "evoann.h"
#include <immintrin.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <malloc.h>
void *ea_alloc_aligned(size_t bytes) {
    if (bytes == 0) bytes = 64;
    void *p = _aligned_malloc(bytes, 64);
    if (p) memset(p, 0, bytes);
    return p;
}
void ea_free_aligned(void *ptr) {
    if (ptr) _aligned_free(ptr);
}
double ea_now_sec(void) {
    LARGE_INTEGER f, li;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&li);
    return (double)li.QuadPart / (double)f.QuadPart;
}
void ea_cooldown_ms(unsigned ms) {
    if (ms > 0) Sleep(ms);
}
#else
#include <time.h>
void *ea_alloc_aligned(size_t bytes) {
    if (bytes == 0) bytes = 64;
    void *p = NULL;
    if (posix_memalign(&p, 64, bytes) != 0) return NULL;
    memset(p, 0, bytes);
    return p;
}
void ea_free_aligned(void *ptr) { free(ptr); }
double ea_now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
void ea_cooldown_ms(unsigned ms) {
    if (ms > 0) {
        struct timespec ts;
        ts.tv_sec  = (time_t)(ms / 1000u);
        ts.tv_nsec = (long)((ms % 1000u) * 1000000u);
        nanosleep(&ts, NULL);
    }
}
#endif

static inline uint64_t ea_splitmix64(uint64_t *s) {
    uint64_t z = (*s += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

/* =========================================================================
 * 3-Round Permuted 64-Point Fast Walsh-Hadamard Orthogonal Rotator
 * Exact orthogonality: ||Px||_2 == ||x||_2 and <Px, Pq> == <x, q> to <1e-5!
 * ========================================================================= */
static inline void fwht64_norm(float *x) {
    /* 6 stages of in-place 64-point Walsh-Hadamard butterfly + 1/8 scale */
    for (uint32_t len = 1; len < 64u; len <<= 1) {
        uint32_t step = len << 1;
        for (uint32_t i = 0; i < 64u; i += step) {
            for (uint32_t j = 0; j < len; ++j) {
                float u = x[i + j];
                float v = x[i + j + len];
                x[i + j]       = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    const float inv = 0.125f; /* 1 / sqrt(64) = 1/8 */
    for (uint32_t i = 0; i < 64u; ++i) x[i] *= inv;
}

int ea_rotator_init(EaRotator *rot, uint32_t d_orig, uint64_t seed) {
    memset(rot, 0, sizeof(*rot));
    if (d_orig == 0 || d_orig > (1u << 28)) return -1;
    uint32_t d_pad = (d_orig + 63u) & ~63u;
    rot->d_orig = d_orig;
    rot->d_pad  = d_pad;

    uint64_t rng = seed ? seed : UINT64_C(0x20260405CAFEBABE);
    for (int r = 0; r < 3; ++r) {
        rot->signs[r] = (int8_t *)malloc(d_pad);
        if (!rot->signs[r]) { ea_rotator_free(rot); return -1; }
        for (uint32_t i = 0; i < d_pad; ++i)
            rot->signs[r][i] = (ea_splitmix64(&rng) & 1ULL) ? 1 : -1;
    }
    for (int r = 0; r < 2; ++r) {
        rot->perm[r] = (uint32_t *)malloc(d_pad * sizeof(uint32_t));
        if (!rot->perm[r]) { ea_rotator_free(rot); return -1; }
        for (uint32_t i = 0; i < d_pad; ++i) rot->perm[r][i] = i;
        for (uint32_t i = d_pad - 1u; i > 0; --i) {
            uint32_t j = (uint32_t)(ea_splitmix64(&rng) % (uint64_t)(i + 1u));
            uint32_t tmp = rot->perm[r][i];
            rot->perm[r][i] = rot->perm[r][j];
            rot->perm[r][j] = tmp;
        }
    }
    return 0;
}

void ea_rotator_free(EaRotator *rot) {
    for (int r = 0; r < 3; ++r) { free(rot->signs[r]); rot->signs[r] = NULL; }
    for (int r = 0; r < 2; ++r) { free(rot->perm[r]);  rot->perm[r]  = NULL; }
}

void ea_rotator_apply(const EaRotator *rot, const float *in_d, float *out_dpad) {
    const uint32_t d_orig = rot->d_orig;
    const uint32_t d_pad  = rot->d_pad;
    float stack_tmp[4096];
    float *tmp = (d_pad <= 4096u) ? stack_tmp : (float *)malloc(d_pad * sizeof(float));

    /* Copy + zero-pad + sign flip 0 */
    const int8_t *s0 = rot->signs[0];
    for (uint32_t i = 0; i < d_orig; ++i) out_dpad[i] = in_d[i] * (float)s0[i];
    for (uint32_t i = d_orig; i < d_pad; ++i) out_dpad[i] = 0.0f;

    /* Round 0: 64-pt FWHT -> global permutation 0 -> sign flip 1 */
    for (uint32_t b = 0; b < d_pad; b += 64u) fwht64_norm(out_dpad + b);
    const uint32_t *p0 = rot->perm[0];
    const int8_t   *s1 = rot->signs[1];
    for (uint32_t i = 0; i < d_pad; ++i) tmp[i] = out_dpad[p0[i]] * (float)s1[i];

    /* Round 1: 64-pt FWHT -> global permutation 1 -> sign flip 2 */
    for (uint32_t b = 0; b < d_pad; b += 64u) fwht64_norm(tmp + b);
    const uint32_t *p1 = rot->perm[1];
    const int8_t   *s2 = rot->signs[2];
    for (uint32_t i = 0; i < d_pad; ++i) out_dpad[i] = tmp[p1[i]] * (float)s2[i];

    /* Round 2: final 64-pt FWHT */
    for (uint32_t b = 0; b < d_pad; b += 64u) fwht64_norm(out_dpad + b);

    if (d_pad > 4096u) free(tmp);
}

/* =========================================================================
 * Hyper-Tuned AVX2 + FMA Exact Distance Kernels (4-way unrolled)
 * ========================================================================= */
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, sh);
    sh = _mm_movehl_ps(sh, s);
    s = _mm_add_ss(s, sh);
    return _mm_cvtss_f32(s);
}

float ea_l2_sq_avx2(const float *a, const float *b, uint32_t d) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 32u <= d; i += 32u) {
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i),      _mm256_loadu_ps(b + i));
        __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8),  _mm256_loadu_ps(b + i + 8));
        __m256 d2 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16));
        __m256 d3 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24));
        acc0 = _mm256_fmadd_ps(d0, d0, acc0);
        acc1 = _mm256_fmadd_ps(d1, d1, acc1);
        acc2 = _mm256_fmadd_ps(d2, d2, acc2);
        acc3 = _mm256_fmadd_ps(d3, d3, acc3);
    }
    acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    for (; i + 8u <= d; i += 8u) {
        __m256 df = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        acc0 = _mm256_fmadd_ps(df, df, acc0);
    }
    float sum = hsum256_ps(acc0);
    for (; i < d; ++i) {
        float df = a[i] - b[i];
        sum += df * df;
    }
    return sum;
}

float ea_dot_avx2(const float *a, const float *b, uint32_t d) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 16u <= d; i += 16u) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),     _mm256_loadu_ps(b + i),     acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; i + 8u <= d; i += 8u) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    float sum = hsum256_ps(acc0);
    for (; i < d; ++i) sum += a[i] * b[i];
    return sum;
}

/* Max-heap helpers for Top-K nearest neighbor selection */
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

void ea_exact_topk(const float *db, uint32_t n, uint32_t d,
                   const float *query, uint32_t k, EaNeighbor *out) {
    if (k == 0 || n == 0) return;
    uint32_t eff_k = (k < n) ? k : n;
    uint32_t len = 0;
    for (uint32_t i = 0; i < n; ++i) {
        if (i + 2u < n) __builtin_prefetch(db + (size_t)(i + 2u) * d, 0, 1);
        float dist = ea_l2_sq_avx2(db + (size_t)i * d, query, d);
        topk_push(out, &len, eff_k, i, dist);
    }
    qsort(out, eff_k, sizeof(EaNeighbor), cmp_neighbor);
}

/* =========================================================================
 * Fast Subsampled k-means++ IVF Trainer (handles up to 1M vectors cleanly!)
 * ========================================================================= */
void ea_kmeans_train(const float *data, uint32_t n, uint32_t d,
                     uint32_t nlist, uint32_t iters, uint64_t seed,
                     float *centroids_out, uint32_t *assign_out) {
    uint64_t rng = seed ? seed : UINT64_C(0x1337CAFE2026);
    if (nlist < 1) nlist = 1;
    if (nlist > n) nlist = n;

    /* Subsample at most 64 * nlist vectors (capped at 65,536) for fast training */
    uint32_t n_sub = nlist * 64u;
    if (n_sub > 65536u) n_sub = 65536u;
    if (n_sub > n) n_sub = n;

    uint32_t *sub_ids = (uint32_t *)calloc(n_sub, sizeof(uint32_t));
    float    *min_d2  = (float    *)malloc((size_t)n_sub * sizeof(float));
    double   *sums    = (double   *)calloc((size_t)nlist * d, sizeof(double));
    uint32_t *counts  = (uint32_t *)calloc(nlist, sizeof(uint32_t));
    if (!sub_ids || !min_d2 || !sums || !counts) {
        free(sub_ids); free(min_d2); free(sums); free(counts);
        for (uint32_t c = 0; c < nlist; ++c) {
            memcpy(centroids_out + (size_t)c * d, data + (size_t)(c % n) * d, (size_t)d * sizeof(float));
        }
        if (assign_out) {
            for (uint32_t i = 0; i < n; ++i) assign_out[i] = i % nlist;
        }
        return;
    }
    if (n_sub == n) {
        for (uint32_t i = 0; i < n_sub; ++i) sub_ids[i] = i;
    } else {
        for (uint32_t i = 0; i < n_sub; ++i)
            sub_ids[i] = (uint32_t)(ea_splitmix64(&rng) % (uint64_t)n);
    }

    /* k-means++ initialization on subsample (fast & avoids dead clusters!) */
    uint32_t first = sub_ids[ea_splitmix64(&rng) % n_sub];
    memcpy(centroids_out, data + (size_t)first * d, (size_t)d * sizeof(float));
    for (uint32_t i = 0; i < n_sub; ++i)
        min_d2[i] = ea_l2_sq_avx2(data + (size_t)sub_ids[i] * d, centroids_out, d);

    for (uint32_t c = 1; c < nlist; ++c) {
        double total = 0.0;
        for (uint32_t i = 0; i < n_sub; ++i) total += (double)min_d2[i];
        uint32_t pick = (uint32_t)(ea_splitmix64(&rng) % n_sub);
        if (total > 1e-12) {
            double r = ((double)(ea_splitmix64(&rng) >> 11) * (1.0 / 9007199254740992.0)) * total;
            double acc = 0.0;
            for (uint32_t i = 0; i < n_sub; ++i) {
                acc += (double)min_d2[i];
                if (acc >= r) { pick = i; break; }
            }
        }
        float *dst = centroids_out + (size_t)c * d;
        memcpy(dst, data + (size_t)sub_ids[pick] * d, (size_t)d * sizeof(float));
        if (c + 1u < nlist) {
            for (uint32_t i = 0; i < n_sub; ++i) {
                float d2 = ea_l2_sq_avx2(data + (size_t)sub_ids[i] * d, dst, d);
                if (d2 < min_d2[i]) min_d2[i] = d2;
            }
        }
    }
    free(min_d2);

    /* Lloyd iterations on subsample */
    for (uint32_t it = 0; it < iters; ++it) {
        memset(sums, 0, (size_t)nlist * d * sizeof(double));
        memset(counts, 0, nlist * sizeof(uint32_t));
        for (uint32_t i = 0; i < n_sub; ++i) {
            const float *v = data + (size_t)sub_ids[i] * d;
            uint32_t best_c = 0;
            float best_d = ea_l2_sq_avx2(v, centroids_out, d);
            for (uint32_t c = 1; c < nlist; ++c) {
                float d2 = ea_l2_sq_avx2(v, centroids_out + (size_t)c * d, d);
                if (d2 < best_d) { best_d = d2; best_c = c; }
            }
            counts[best_c]++;
            double *acc = sums + (size_t)best_c * d;
            for (uint32_t j = 0; j < d; ++j) acc[j] += (double)v[j];
        }
        for (uint32_t c = 0; c < nlist; ++c) {
            if (counts[c] > 0) {
                float inv = (float)(1.0 / (double)counts[c]);
                float *dst = centroids_out + (size_t)c * d;
                const double *acc = sums + (size_t)c * d;
                for (uint32_t j = 0; j < d; ++j) dst[j] = (float)acc[j] * inv;
            }
        }
    }
    free(sums); free(counts); free(sub_ids);

    /* Final assignment of ALL n vectors to nearest centroid */
    if (assign_out) {
        for (uint32_t i = 0; i < n; ++i) {
            const float *v = data + (size_t)i * d;
            uint32_t best_c = 0;
            float best_d = ea_l2_sq_avx2(v, centroids_out, d);
            for (uint32_t c = 1; c < nlist; ++c) {
                float d2 = ea_l2_sq_avx2(v, centroids_out + (size_t)c * d, d);
                if (d2 < best_d) { best_d = d2; best_c = c; }
            }
            assign_out[i] = best_c;
        }
    }
}

double ea_compute_recall(const EaNeighbor *res, uint32_t nq, uint32_t k,
                         const int32_t *gt, uint32_t gt_k) {
    if (nq == 0 || k == 0) return 0.0;
    uint32_t cmp_k = (k < gt_k) ? k : gt_k;
    size_t hits = 0;
    for (uint32_t q = 0; q < nq; ++q) {
        const EaNeighbor *rq = res + (size_t)q * k;
        const int32_t    *gq = gt  + (size_t)q * gt_k;
        for (uint32_t i = 0; i < cmp_k; ++i) {
            int32_t id = (int32_t)rq[i].id;
            for (uint32_t j = 0; j < cmp_k; ++j) {
                if (gq[j] == id) { hits++; break; }
            }
        }
    }
    return (double)hits / (double)((size_t)nq * cmp_k);
}

int ea_dataset_load(const char *path, EaDataset *ds) {
    memset(ds, 0, sizeof(*ds));
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    uint32_t hdr[6];
    if (fread(hdr, sizeof(uint32_t), 6, f) != 6 || hdr[0] != 0x43455645u) {
        fclose(f); return -1;
    }
    ds->n_train = hdr[2];
    ds->n_test  = hdr[3];
    ds->d       = hdr[4];
    ds->gt_k    = hdr[5];

    if (ds->d == 0 ||
        (size_t)ds->n_train > (SIZE_MAX / sizeof(float)) / ds->d ||
        (size_t)ds->n_test  > (SIZE_MAX / sizeof(float)) / ds->d ||
        (ds->gt_k > 0 && (size_t)ds->n_test > (SIZE_MAX / sizeof(int32_t)) / ds->gt_k)) {
        fclose(f); return -1;
    }
    size_t tr_n = (size_t)ds->n_train * ds->d;
    size_t te_n = (size_t)ds->n_test  * ds->d;
    size_t gt_n = (size_t)ds->n_test  * ds->gt_k;

    ds->train = (float   *)ea_alloc_aligned(tr_n * sizeof(float));
    ds->test  = (float   *)ea_alloc_aligned(te_n * sizeof(float));
    ds->gt    = (int32_t *)malloc(gt_n * sizeof(int32_t));
    if (!ds->train || !ds->test || !ds->gt) {
        ea_dataset_free(ds); fclose(f); return -1;
    }
    if (fread(ds->train, sizeof(float),   tr_n, f) != tr_n ||
        fread(ds->test,  sizeof(float),   te_n, f) != te_n ||
        fread(ds->gt,    sizeof(int32_t), gt_n, f) != gt_n) {
        ea_dataset_free(ds); fclose(f); return -1;
    }
    fclose(f);
    return 0;
}

void ea_dataset_free(EaDataset *ds) {
    ea_free_aligned(ds->train); ds->train = NULL;
    ea_free_aligned(ds->test);  ds->test  = NULL;
    free(ds->gt);               ds->gt    = NULL;
}
