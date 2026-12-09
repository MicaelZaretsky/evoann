#include "evoann.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t g_rng = UINT64_C(0x20260405DEADBEEF);
static inline uint64_t next_u64(void) {
    uint64_t z = (g_rng += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}
static float rand_gauss(void) {
    double u1 = ((double)(next_u64() >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    double u2 = ((double)(next_u64() >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    return (float)(sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2));
}

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; printf("[PASS] " fmt "\n", ##__VA_ARGS__); } \
    else      { g_fail++; printf("[FAIL] " fmt "\n", ##__VA_ARGS__); } \
} while (0)

/* Test 1: Strict FWHT orthogonality ||Px|| == ||x|| and <Px, Py> == <x, y> across arbitrary D */
static void test_fwht_orthogonality(void) {
    const uint32_t dims[] = {17, 64, 100, 128, 384, 768, 784, 1536};
    double worst_norm_err = 0.0, worst_dot_err = 0.0;
    for (size_t di = 0; di < sizeof(dims)/sizeof(dims[0]); ++di) {
        uint32_t d = dims[di];
        EaRotator rot;
        if (ea_rotator_init(&rot, d, 12345u + d) != 0) {
            CHECK(0, "rotator_init failed for D=%u", d);
            return;
        }
        float *x  = (float *)malloc(d * sizeof(float));
        float *y  = (float *)malloc(d * sizeof(float));
        float *px = (float *)malloc(rot.d_pad * sizeof(float));
        float *py = (float *)malloc(rot.d_pad * sizeof(float));
        for (int t = 0; t < 16; ++t) {
            for (uint32_t j = 0; j < d; ++j) { x[j] = rand_gauss(); y[j] = rand_gauss(); }
            ea_rotator_apply(&rot, x, px);
            ea_rotator_apply(&rot, y, py);
            double nx  = ea_dot_avx2(x, x, d);
            double npx = ea_dot_avx2(px, px, rot.d_pad);
            double dxy = ea_dot_avx2(x, y, d);
            double dpxy = ea_dot_avx2(px, py, rot.d_pad);
            double e_norm = fabs(npx - nx) / (nx + 1e-12);
            double e_dot  = fabs(dpxy - dxy) / (sqrt(nx * (double)ea_dot_avx2(y, y, d)) + 1e-12);
            if (e_norm > worst_norm_err) worst_norm_err = e_norm;
            if (e_dot  > worst_dot_err)  worst_dot_err  = e_dot;
        }
        free(x); free(y); free(px); free(py);
        ea_rotator_free(&rot);
    }
    CHECK(worst_norm_err < 1e-5 && worst_dot_err < 1e-5,
          "FWHT strict orthogonality across D={17..1536} (max norm err=%.2e, dot err=%.2e)",
          worst_norm_err, worst_dot_err);
}

/* Test 2: Unbiasedness & low relative error of RaBitQ 1-bit FastScan and Extended 4-bit RaBitQ */
static void test_rabitq_unbiasedness(void) {
    const uint32_t n = 2000, d = 768;
    float *db = (float *)ea_alloc_aligned((size_t)n * d * sizeof(float));
    for (size_t i = 0; i < (size_t)n * d; ++i) db[i] = rand_gauss();

    EaFastScan1bIndex fs;
    EaRaBitQ4bIndex   rq4;
    ea_fastscan1b_build(&fs, db, n, d, 1u, EA_METRIC_L2, 0, 777u);
    ea_rabitq4b_build(&rq4, db, n, d, 1u, EA_METRIC_L2, 888u);

    float *q = (float *)ea_alloc_aligned((size_t)d * sizeof(float));
    for (uint32_t j = 0; j < d; ++j) q[j] = rand_gauss();

    EaNeighbor *ex_all  = (EaNeighbor *)malloc(n * sizeof(EaNeighbor));
    EaNeighbor *fs_all  = (EaNeighbor *)malloc(n * sizeof(EaNeighbor));
    EaNeighbor *rq4_all = (EaNeighbor *)malloc(n * sizeof(EaNeighbor));

    ea_exact_topk(db, n, d, q, n, ex_all);
    ea_fastscan1b_search(&fs, q, n, 1u, 0u, NULL, fs_all);
    ea_rabitq4b_search(&rq4, q, n, 1u, NULL, 0u, rq4_all);

    float *exact_by_id = (float *)malloc(n * sizeof(float));
    for (uint32_t i = 0; i < n; ++i) exact_by_id[ex_all[i].id] = ex_all[i].dist;

    double bias1 = 0.0, mae1 = 0.0, bias4 = 0.0, mae4 = 0.0, mean_exact = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        double e1 = (double)fs_all[i].dist  - (double)exact_by_id[fs_all[i].id];
        double e4 = (double)rq4_all[i].dist - (double)exact_by_id[rq4_all[i].id];
        bias1 += e1; mae1 += fabs(e1);
        bias4 += e4; mae4 += fabs(e4);
        mean_exact += (double)exact_by_id[i];
    }
    bias1 /= n; mae1 /= n; bias4 /= n; mae4 /= n; mean_exact /= n;
    double rel_bias1 = fabs(bias1) / mean_exact;
    double rel_mae1  = mae1 / mean_exact;
    double rel_bias4 = fabs(bias4) / mean_exact;
    double rel_mae4  = mae4 / mean_exact;

    CHECK(rel_bias1 < 0.01 && rel_mae1 < 0.05,
          "FastScan1b unbiased on 768D (rel_bias=%.4f, rel_MAE=%.4f)", rel_bias1, rel_mae1);
    CHECK(rel_bias4 < 0.002 && rel_mae4 < 0.006,
          "RaBitQ4b high-precision unbiased on 768D (rel_bias=%.5f, rel_MAE=%.5f)", rel_bias4, rel_mae4);

    free(exact_by_id); free(ex_all); free(fs_all); free(rq4_all);
    ea_free_aligned(q); ea_free_aligned(db);
    ea_fastscan1b_free(&fs); ea_rabitq4b_free(&rq4);
}

/* Test 3: Pathological corner cases (zeros, duplicates, n<32 partial FastScan blocks, n=1, k>n, odd D) */
static void test_corner_cases(void) {
    /* 3a. All-zero vectors + query = zero + partial block n=19, odd D=73, k=30 > n */
    const uint32_t n = 19, d = 73, k = 30;
    float *db = (float *)ea_alloc_aligned((size_t)n * d * sizeof(float));
    float *q  = (float *)ea_alloc_aligned((size_t)d * sizeof(float));
    /* Mix zeros, exact duplicates, and a distinct nearest vector at id=7 */
    for (uint32_t j = 0; j < d; ++j) {
        db[(size_t)7 * d + j]  = 0.01f * (float)(j + 1);
        db[(size_t)12 * d + j] = 5.0f;
        db[(size_t)13 * d + j] = 5.0f; /* exact duplicate */
        q[j] = 0.01f * (float)(j + 1);
    }

    EaFastScan1bIndex fs;
    EaRaBitQ4bIndex   rq4;
    ea_fastscan1b_build(&fs, db, n, d, 3u, EA_METRIC_L2, 1, 111u);
    ea_rabitq4b_build(&rq4, db, n, d, 3u, EA_METRIC_L2, 222u);

    EaNeighbor r_fs[30], r_rq4[30];
    ea_fastscan1b_search(&fs, q, k, 3u, 19u, NULL, r_fs);
    ea_rabitq4b_search(&rq4, q, k, 3u, NULL, 0u, r_rq4);

    int ok_fs  = (r_fs[0].id == 7u && r_fs[0].dist < 1e-6f && r_fs[19].id == UINT32_MAX && isinf(r_fs[19].dist));
    int ok_rq4 = (r_rq4[0].id == 7u && isfinite(r_rq4[0].dist) && r_rq4[19].id == UINT32_MAX && isinf(r_rq4[19].dist));
    int finite_all = 1;
    for (uint32_t i = 0; i < n; ++i) {
        if (!isfinite(r_fs[i].dist) || !isfinite(r_rq4[i].dist)) finite_all = 0;
    }
    CHECK(ok_fs && ok_rq4 && finite_all,
          "Corner cases: zeros + duplicates + partial block (n=19<32) + odd D=73 + k=30>n");

    ea_fastscan1b_free(&fs); ea_rabitq4b_free(&rq4);
    ea_free_aligned(db); ea_free_aligned(q);

    /* 3b. Singleton n=1 */
    float one[16] = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};
    EaFastScan1bIndex fs1;
    EaRaBitQ4bIndex   rq1;
    ea_fastscan1b_build(&fs1, one, 1u, 16u, 4u, EA_METRIC_COSINE, 1, 333u);
    ea_rabitq4b_build(&rq1, one, 1u, 16u, 4u, EA_METRIC_COSINE, 444u);
    EaNeighbor o1[3], o2[3];
    ea_fastscan1b_search(&fs1, one, 3u, 4u, 1u, NULL, o1);
    ea_rabitq4b_search(&rq1, one, 3u, 4u, NULL, 0u, o2);
    CHECK(o1[0].id == 0 && fabsf(o1[0].dist) < 1e-5f && o1[1].id == UINT32_MAX &&
          o2[0].id == 0 && fabsf(o2[0].dist) < 0.05f && o2[1].id == UINT32_MAX,
          "Singleton n=1 + COSINE self-match + k>n tail sentinel");
    ea_fastscan1b_free(&fs1); ea_rabitq4b_free(&rq1);
}

/* Test 3c: CWE-190 / CWE-476 input overflow & NULL guard hardening */
static void test_cwe_hardening(void) {
    EaRotator rot;
    int r_zero = ea_rotator_init(&rot, 0u, 1u);
    int r_ovf  = ea_rotator_init(&rot, UINT32_MAX, 1u);
    int r_ovf2 = ea_rotator_init(&rot, UINT32_MAX - 10u, 1u);

    EaFastScan1bIndex fs;
    EaRaBitQ4bIndex   rq4;
    float dummy[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    int b_null_fs  = ea_fastscan1b_build(&fs, NULL, 10u, 4u, 2u, EA_METRIC_L2, 0, 1u);
    int b_null_rq4 = ea_rabitq4b_build(&rq4, NULL, 10u, 4u, 2u, EA_METRIC_L2, 1u);
    int b_ovf_rq4  = ea_rabitq4b_build(&rq4, dummy, 10u, UINT32_MAX, 2u, EA_METRIC_L2, 1u);

    CHECK(r_zero != 0 && r_ovf != 0 && r_ovf2 != 0 &&
          b_null_fs != 0 && b_null_rq4 != 0 && b_ovf_rq4 != 0,
          "CWE-190/476 hardening: d=0, d=UINT32_MAX wraparound & NULL db safely rejected");
}

/* Test 4: End-to-end Structured 384D Manifold Recall@10 (L2 & COSINE) across all 5 engines */
static void test_clustered_recall(void) {
    const uint32_t n = 10000, nq = 100, d = 384, k = 10, n_modes = 40, rank = 24;
    float *basis   = (float *)malloc((size_t)rank * d * sizeof(float));
    float *centers = (float *)malloc((size_t)n_modes * d * sizeof(float));
    for (size_t i = 0; i < (size_t)rank * d; ++i) basis[i] = rand_gauss() * (1.0f / sqrtf((float)rank));
    for (size_t i = 0; i < (size_t)n_modes * d; ++i) centers[i] = rand_gauss() * 0.9f;

    float *db = (float *)ea_alloc_aligned((size_t)n * d * sizeof(float));
    float *qs = (float *)ea_alloc_aligned((size_t)nq * d * sizeof(float));
    for (uint32_t i = 0; i < n; ++i) {
        const float *c = centers + (size_t)(i % n_modes) * d;
        float *v = db + (size_t)i * d;
        float z[24];
        for (uint32_t r = 0; r < rank; ++r) z[r] = rand_gauss();
        for (uint32_t j = 0; j < d; ++j) {
            float acc = c[j] + rand_gauss() * 0.12f;
            for (uint32_t r = 0; r < rank; ++r) acc += z[r] * basis[(size_t)r * d + j];
            v[j] = acc;
        }
    }
    for (uint32_t i = 0; i < nq; ++i) {
        const float *c = centers + (size_t)(i % n_modes) * d;
        float *v = qs + (size_t)i * d;
        float z[24];
        for (uint32_t r = 0; r < rank; ++r) z[r] = rand_gauss();
        for (uint32_t j = 0; j < d; ++j) {
            float acc = c[j] + rand_gauss() * 0.12f;
            for (uint32_t r = 0; r < rank; ++r) acc += z[r] * basis[(size_t)r * d + j];
            v[j] = acc;
        }
    }
    free(basis); free(centers);

    /* Exact L2 GT */
    int32_t *gt = (int32_t *)malloc((size_t)nq * k * sizeof(int32_t));
    EaNeighbor tmp[10];
    for (uint32_t q = 0; q < nq; ++q) {
        ea_exact_topk(db, n, d, qs + (size_t)q * d, k, tmp);
        for (uint32_t j = 0; j < k; ++j) gt[(size_t)q * k + j] = (int32_t)tmp[j].id;
    }

    EaNaiveBinIndex   nb;
    EaSQ8Index        sq8;
    EaRaBitQ1Flat     rb1;
    EaFastScan1bIndex fs;
    EaRaBitQ4bIndex   rq4;
    ea_naive_bin_build(&nb, db, n, d);
    ea_sq8_build(&sq8, db, n, d);
    ea_rabitq1_flat_build(&rb1, db, n, d, 101u);
    ea_fastscan1b_build(&fs, db, n, d, 64u, EA_METRIC_L2, 0, 202u);
    ea_rabitq4b_build(&rq4, db, n, d, 64u, EA_METRIC_L2, 303u);

    EaNeighbor *res = (EaNeighbor *)malloc((size_t)nq * k * sizeof(EaNeighbor));
    for (uint32_t q = 0; q < nq; ++q) ea_naive_bin_search(&nb, qs + (size_t)q * d, k, NULL, 0, res + (size_t)q * k);
    double r_nb = ea_compute_recall(res, nq, k, gt, k);

    for (uint32_t q = 0; q < nq; ++q) ea_sq8_search(&sq8, qs + (size_t)q * d, k, NULL, 0, res + (size_t)q * k);
    double r_sq8 = ea_compute_recall(res, nq, k, gt, k);

    for (uint32_t q = 0; q < nq; ++q) ea_rabitq1_flat_search(&rb1, qs + (size_t)q * d, k, db, 150, res + (size_t)q * k);
    double r_rb1 = ea_compute_recall(res, nq, k, gt, k);

    for (uint32_t q = 0; q < nq; ++q) ea_fastscan1b_search(&fs, qs + (size_t)q * d, k, 12u, 0, NULL, res + (size_t)q * k);
    double r_fs0 = ea_compute_recall(res, nq, k, gt, k);

    for (uint32_t q = 0; q < nq; ++q) ea_fastscan1b_search(&fs, qs + (size_t)q * d, k, 12u, 150u, db, res + (size_t)q * k);
    double r_fsr = ea_compute_recall(res, nq, k, gt, k);

    for (uint32_t q = 0; q < nq; ++q) ea_rabitq4b_search(&rq4, qs + (size_t)q * d, k, 12u, NULL, 0u, res + (size_t)q * k);
    double r_rq4 = ea_compute_recall(res, nq, k, gt, k);

    CHECK(r_sq8 > 0.98 && r_rb1 > 0.96 && r_fsr > 0.97 && r_rq4 > 0.96,
          "384D Recall@10: NaiveBin=%.3f SQ8=%.3f RaBitQ1+R=%.3f FastScan1b(0R)=%.3f FastScan1b(R150)=%.3f RaBitQ4b(0R)=%.3f",
          r_nb, r_sq8, r_rb1, r_fs0, r_fsr, r_rq4);

    /* COSINE metric check on normalized GT */
    float *db_n = (float *)ea_alloc_aligned((size_t)n * d * sizeof(float));
    float *qs_n = (float *)ea_alloc_aligned((size_t)nq * d * sizeof(float));
    for (uint32_t i = 0; i < n; ++i) {
        float inv = 1.0f / sqrtf(ea_dot_avx2(db + (size_t)i * d, db + (size_t)i * d, d) + 1e-24f);
        for (uint32_t j = 0; j < d; ++j) db_n[(size_t)i * d + j] = db[(size_t)i * d + j] * inv;
    }
    for (uint32_t i = 0; i < nq; ++i) {
        float inv = 1.0f / sqrtf(ea_dot_avx2(qs + (size_t)i * d, qs + (size_t)i * d, d) + 1e-24f);
        for (uint32_t j = 0; j < d; ++j) qs_n[(size_t)i * d + j] = qs[(size_t)i * d + j] * inv;
    }
    for (uint32_t q = 0; q < nq; ++q) {
        ea_exact_topk(db_n, n, d, qs_n + (size_t)q * d, k, tmp);
        for (uint32_t j = 0; j < k; ++j) gt[(size_t)q * k + j] = (int32_t)tmp[j].id;
    }
    EaRaBitQ4bIndex rq4_cos;
    ea_rabitq4b_build(&rq4_cos, db, n, d, 64u, EA_METRIC_COSINE, 404u);
    for (uint32_t q = 0; q < nq; ++q) ea_rabitq4b_search(&rq4_cos, qs + (size_t)q * d, k, 12u, NULL, 0u, res + (size_t)q * k);
    double r_cos = ea_compute_recall(res, nq, k, gt, k);
    CHECK(r_cos > 0.96, "COSINE metric RaBitQ4b (0-rerank) Recall@10=%.3f", r_cos);

    ea_rabitq4b_free(&rq4_cos);
    ea_free_aligned(db_n); ea_free_aligned(qs_n);
    ea_naive_bin_free(&nb); ea_sq8_free(&sq8); ea_rabitq1_flat_free(&rb1);
    ea_fastscan1b_free(&fs); ea_rabitq4b_free(&rq4);
    free(res); free(gt); ea_free_aligned(db); ea_free_aligned(qs);
}

int main(void) {
    printf("=== EvoANN Mathematical & Edge-Case Verification Oracle ===\n");
    test_fwht_orthogonality();
    test_rabitq_unbiasedness();
    test_corner_cases();
    test_cwe_hardening();
    test_clustered_recall();
    printf("SUMMARY: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
