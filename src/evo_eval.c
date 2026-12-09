/*
 * Fast thermal-clean evolutionary evaluator for `EaRaBitQ4bIndex` candidates.
 * Evaluates on REAL official Fashion-MNIST 784D:
 *   - Train split: queries 0..499  (drives evolution fitness)
 *   - Holdout split: queries 500..999 (unseen generalization check!)
 * Enforces strict memory budget (<= 27.5 MB = ZERO float32 vectors) and
 * hard Recall@10 floors (p4 >= 95.0%, p8 >= 97.0%).
 */
#include "evoann.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x < y) ? -1 : (x > y ? 1 : 0);
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const char *path = (argc > 1) ? argv[1] : "data/fashion_mnist.evovec";
    EaDataset ds;
    if (ea_dataset_load(path, &ds) != 0) {
        fprintf(stderr, "Failed to load %s\n", path);
        return 2;
    }

    EaRaBitQ4bIndex idx;
    double tb0 = ea_now_sec();
    if (ea_rabitq4b_build(&idx, ds.train, ds.n_train, ds.d, 128u, EA_METRIC_L2, 303u) != 0) {
        fprintf(stderr, "Build failed\n");
        ea_dataset_free(&ds);
        return 3;
    }
    double build_sec = ea_now_sec() - tb0;
    double index_mb  = (double)idx.index_bytes / 1048576.0;

    const uint32_t k = 10u;
    const uint32_t nq_train = 500u;
    const uint32_t nq_hold  = (ds.n_test > 500u) ? (ds.n_test - 500u) : 0u;
    EaNeighbor *res = (EaNeighbor *)malloc((size_t)ds.n_test * k * sizeof(EaNeighbor));

    /* Warmup */
    for (uint32_t q = 0; q < 20u; ++q)
        ea_rabitq4b_search(&idx, ds.test + (size_t)q * ds.d, k, 8u, NULL, 0u, res + (size_t)q * k);

    /* Interleaved 3-round thermal-clean measurement of p4 and p8 on train queries 0..499 */
    double t_p4[3], t_p8[3];
    double r_p4 = 0.0, r_p8 = 0.0;
    for (int r = 0; r < 3; ++r) {
        ea_cooldown_ms(70);
        double t0 = ea_now_sec();
        for (uint32_t q = 0; q < nq_train; ++q)
            ea_rabitq4b_search(&idx, ds.test + (size_t)q * ds.d, k, 4u, NULL, 0u, res + (size_t)q * k);
        t_p4[r] = ea_now_sec() - t0;
        if (r == 0) r_p4 = ea_compute_recall(res, nq_train, k, ds.gt, ds.gt_k);

        ea_cooldown_ms(70);
        t0 = ea_now_sec();
        for (uint32_t q = 0; q < nq_train; ++q)
            ea_rabitq4b_search(&idx, ds.test + (size_t)q * ds.d, k, 8u, NULL, 0u, res + (size_t)q * k);
        t_p8[r] = ea_now_sec() - t0;
        if (r == 0) r_p8 = ea_compute_recall(res, nq_train, k, ds.gt, ds.gt_k);
    }

    /* Unseen holdout queries 500..999 recall & speed check */
    double r_hold_p8 = 0.0, qps_hold_p8 = 0.0;
    if (nq_hold > 0) {
        ea_cooldown_ms(70);
        double t0 = ea_now_sec();
        for (uint32_t q = 0; q < nq_hold; ++q)
            ea_rabitq4b_search(&idx, ds.test + (size_t)(500u + q) * ds.d, k, 8u, NULL, 0u, res + (size_t)q * k);
        double dt = ea_now_sec() - t0;
        qps_hold_p8 = (double)nq_hold / dt;
        r_hold_p8 = ea_compute_recall(res, nq_hold, k, ds.gt + (size_t)500u * ds.gt_k, ds.gt_k);
    }

    qsort(t_p4, 3, sizeof(double), cmp_d);
    qsort(t_p8, 3, sizeof(double), cmp_d);
    double qps_p4 = (double)nq_train / t_p4[1];
    double qps_p8 = (double)nq_train / t_p8[1];

    /* Hard gates: index_mb <= 27.5 MB, p4 recall >= 95.0%, p8 recall >= 97.0% */
    int valid = (index_mb <= 27.5 && r_p4 >= 0.950 && r_p8 >= 0.970 && build_sec <= 20.0);
    double fitness = valid ? (0.45 * qps_p4 + 0.55 * qps_p8) : 0.0;

    printf("{\"valid\": %d, \"fitness\": %.2f, \"qps_p4\": %.2f, \"r_p4\": %.5f, "
           "\"qps_p8\": %.2f, \"r_p8\": %.5f, \"qps_hold_p8\": %.2f, \"r_hold_p8\": %.5f, "
           "\"index_mb\": %.3f, \"build_sec\": %.3f}\n",
           valid, fitness, qps_p4, r_p4, qps_p8, r_p8, qps_hold_p8, r_hold_p8,
           index_mb, build_sec);

    free(res);
    ea_rabitq4b_free(&idx);
    ea_dataset_free(&ds);
    return 0;
}
