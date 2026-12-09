#ifndef EVOANN_H
#define EVOANN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Distance metric */
#define EA_METRIC_L2     0
#define EA_METRIC_COSINE 1  /* Implemented via L2-normalization -> exact L2 monotonicity */

typedef struct {
    uint32_t id;
    float    dist;
} EaNeighbor;

/*
 * 3-Round Permuted 64-Point Fast Walsh-Hadamard Orthogonal Rotator
 * ----------------------------------------------------------------
 * Strictly orthogonal (P^T P = I to < 1e-5) for ANY dimension D,
 * padded only to the next multiple of 64 (0% waste for D=128, 384, 768, 1536!).
 * Zero D x D matrix RAM: stores only 3 sign vectors + 2 permutation vectors.
 */
typedef struct {
    uint32_t  d_orig;
    uint32_t  d_pad;   /* multiple of 64, >= d_orig */
    int8_t   *signs[3];
    uint32_t *perm[2];
} EaRotator;

/* Aligned alloc, monotonic timer, thermal cooldown */
void  *ea_alloc_aligned(size_t bytes);
void   ea_free_aligned(void *ptr);
double ea_now_sec(void);
void   ea_cooldown_ms(unsigned ms);

/* Orthogonal rotator API */
int  ea_rotator_init(EaRotator *rot, uint32_t d_orig, uint64_t seed);
void ea_rotator_free(EaRotator *rot);
void ea_rotator_apply(const EaRotator *rot, const float *in_d, float *out_dpad);

/* AVX2 + FMA exact kernels (src/core_math.c) */
float ea_l2_sq_avx2(const float *a, const float *b, uint32_t d);
float ea_dot_avx2(const float *a, const float *b, uint32_t d);
void  ea_exact_topk(const float *db, uint32_t n, uint32_t d,
                    const float *query, uint32_t k, EaNeighbor *out);

/* Fast k-means++ IVF trainer (src/core_math.c) */
void ea_kmeans_train(const float *data, uint32_t n, uint32_t d,
                     uint32_t nlist, uint32_t iters, uint64_t seed,
                     float *centroids_out, uint32_t *assign_out);

/* Recall@k evaluator against exact int32 ground-truth matrix [nq * gt_k] */
double ea_compute_recall(const EaNeighbor *res, uint32_t nq, uint32_t k,
                         const int32_t *gt, uint32_t gt_k);

/* Binary `.evovec` dataset loader (produced by scripts/fetch_datasets.py) */
typedef struct {
    uint32_t n_train;
    uint32_t n_test;
    uint32_t d;
    uint32_t gt_k;
    float   *train;
    float   *test;
    int32_t *gt;
} EaDataset;

int  ea_dataset_load(const char *path, EaDataset *ds);
void ea_dataset_free(EaDataset *ds);

/* =========================================================================
 * Baseline & Evolved Quantized ANN Index Structures (src/quantizers.c)
 * ========================================================================= */

/* 1. Naive Sign-Bit Binary + Hardware POPCNT (32x compression baseline) */
typedef struct {
    uint32_t  n, d, d_words;
    float    *mean;
    uint64_t *codes;    /* n * d_words */
    size_t    mem_bytes;
} EaNaiveBinIndex;

int  ea_naive_bin_build(EaNaiveBinIndex *idx, const float *db, uint32_t n, uint32_t d);
void ea_naive_bin_free(EaNaiveBinIndex *idx);
void ea_naive_bin_search(const EaNaiveBinIndex *idx, const float *q, uint32_t k,
                         const float *rerank_db, uint32_t rerank_top, EaNeighbor *out);

/* 2. Classic SQ8 Per-Dimension Scalar Quantizer + AVX2 (4x compression baseline) */
typedef struct {
    uint32_t n, d, d_pad;
    float   *vmin;
    float   *vscale;
    uint8_t *codes;     /* n * d_pad */
    size_t   mem_bytes;
} EaSQ8Index;

int  ea_sq8_build(EaSQ8Index *idx, const float *db, uint32_t n, uint32_t d);
void ea_sq8_free(EaSQ8Index *idx);
void ea_sq8_search(const EaSQ8Index *idx, const float *q, uint32_t k,
                   const float *rerank_db, uint32_t rerank_top, EaNeighbor *out);

/* 3. Textbook SIGMOD 2024 RaBitQ 1-Bit Flat Unbiased Estimator */
typedef struct {
    uint32_t  n, d, d_pad, d_words;
    EaRotator rot;
    float    *centroid; /* d_orig */
    float    *rot_c;    /* d_pad */
    uint64_t *codes;    /* n * d_words */
    float    *r2;       /* ||o||^2 per vector */
    float    *sx;       /* r2 / ||o||_1 unbiased factor */
    size_t    mem_bytes;
} EaRaBitQ1Flat;

int  ea_rabitq1_flat_build(EaRaBitQ1Flat *idx, const float *db, uint32_t n, uint32_t d, uint64_t seed);
void ea_rabitq1_flat_free(EaRaBitQ1Flat *idx);
void ea_rabitq1_flat_search(const EaRaBitQ1Flat *idx, const float *q, uint32_t k,
                            const float *rerank_db, uint32_t rerank_top, EaNeighbor *out);

/*
 * 4. EvoANN Engine A: IVF + 32-Wide AVX2 `pshufb` FastScan 1-Bit RaBitQ
 *    - 16x-29x RAM compression for the in-memory index!
 *    - Scores 32 vectors x 4 dims per single `_mm256_shuffle_epi8` instruction!
 *    - Optional exact float32 rerank on only top-R survivors (or 0-rerank pure quantized).
 */
typedef struct {
    uint32_t  count;        /* live vectors in cluster */
    uint32_t  n_blocks;     /* ceil(count / 32) */
    uint32_t *ids;          /* original vector IDs [count] */
    uint8_t  *packed_codes; /* n_blocks * (d_pad / 4) * 32 bytes (FastScan layout!) */
    float    *r2;           /* ||o||^2 [n_blocks * 32] */
    float    *sx;           /* r2 / ||o||_1 [n_blocks * 32] */
    float    *popcnt;       /* popcount(b) [n_blocks * 32] */
} EaFastScanCluster;

typedef struct {
    uint32_t           n, d, d_pad, nlist;
    int                metric;
    EaRotator          rot;
    float             *centroids;      /* nlist * d */
    float             *rot_centroids;  /* nlist * d_pad */
    EaFastScanCluster *clusters;       /* nlist */
    const float       *raw_db_ref;     /* optional non-owning pointer for rerank (may be NULL!) */
    float             *owned_raw_db;   /* optional owned copy if store_raw=1 */
    size_t             index_bytes;    /* PURE quantized index memory (excl. float32 raw!) */
    size_t             total_bytes;    /* index_bytes + owned_raw_db bytes */
} EaFastScan1bIndex;

int  ea_fastscan1b_build(EaFastScan1bIndex *idx, const float *db, uint32_t n, uint32_t d,
                         uint32_t nlist, int metric, int keep_raw_copy, uint64_t seed);
void ea_fastscan1b_free(EaFastScan1bIndex *idx);
void ea_fastscan1b_search(const EaFastScan1bIndex *idx, const float *q, uint32_t k,
                          uint32_t nprobe, uint32_t rerank_top,
                          const float *external_raw_db, EaNeighbor *out);

/*
 * 5. EvoANN Engine B: AI-Evolved 4-Bit RaBitQ Engine (SIGMOD 2025)
 *    - Opaque `impl` gives evolutionary kernels full freedom over bit-plane
 *      layouts, centroid acceleration, dynamic error bounds, and AVX2 pipelines.
 *    - ZERO float32 original vectors in RAM (~6.4x-7.6x smaller TOTAL RAM)!
 */
typedef struct {
    uint32_t  n, d, d_pad, nlist;
    int       metric;
    void     *impl;
    size_t    index_bytes;   /* Total RAM (NO float32 vectors stored!) */
} EaRaBitQ4bIndex;

int  ea_rabitq4b_build(EaRaBitQ4bIndex *idx, const float *db, uint32_t n, uint32_t d,
                       uint32_t nlist, int metric, uint64_t seed);
void ea_rabitq4b_free(EaRaBitQ4bIndex *idx);
void ea_rabitq4b_search(const EaRaBitQ4bIndex *idx, const float *q, uint32_t k,
                        uint32_t nprobe, const float *optional_rerank_db,
                        uint32_t rerank_top, EaNeighbor *out);

#ifdef __cplusplus
}
#endif

#endif /* EVOANN_H */
