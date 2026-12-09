#include "evoann.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Deterministic RNG for Part 3 (768D RAG manifold benchmark) */
static uint64_t g_rng = UINT64_C(0x20260405A1B2C3D4);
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

static int cmp_dbl(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x < y) ? -1 : (x > y ? 1 : 0);
}

typedef struct {
    char   name[96];
    char   family[32];
    uint32_t nprobe;
    uint32_t rerank;
    double recall10;
    double qps_med;
    double qps_max;
    double lat_ms_med;
    double index_mb;
    double total_mb;
    double bytes_per_vec_idx;
    double build_sec;
} BenchEntry;

typedef enum {
    M_EXACT = 0,
    M_NAIVE_BIN,
    M_SQ8,
    M_RABITQ1_FLAT,
    M_FASTSCAN1B,
    M_RABITQ4B
} MethodKind;

typedef struct {
    MethodKind kind;
    char       name[96];
    char       family[32];
    uint32_t   nprobe;
    uint32_t   rerank;
    uint32_t   nq_eval;   /* number of queries timed (e.g., 1000 or 200 for slow exact 1M) */
    double     index_mb;
    double     total_mb;
    double     build_sec;
    double     times[5];
    double     recall10;
} BenchTask;

static void run_task_once(const BenchTask *t,
                          const float *db, uint32_t n, uint32_t d,
                          const float *qs, uint32_t k,
                          const EaNaiveBinIndex   *nb,
                          const EaSQ8Index        *sq8,
                          const EaRaBitQ1Flat     *rb1,
                          const EaFastScan1bIndex *fs,
                          const EaRaBitQ4bIndex   *rq4,
                          EaNeighbor *out_buf) {
    const uint32_t nq = t->nq_eval;
    for (uint32_t q = 0; q < nq; ++q) {
        const float *qv = qs + (size_t)q * d;
        EaNeighbor *dst = out_buf + (size_t)q * k;
        switch (t->kind) {
            case M_EXACT:
                ea_exact_topk(db, n, d, qv, k, dst);
                break;
            case M_NAIVE_BIN:
                ea_naive_bin_search(nb, qv, k, t->rerank ? db : NULL, t->rerank, dst);
                break;
            case M_SQ8:
                ea_sq8_search(sq8, qv, k, t->rerank ? db : NULL, t->rerank, dst);
                break;
            case M_RABITQ1_FLAT:
                ea_rabitq1_flat_search(rb1, qv, k, t->rerank ? db : NULL, t->rerank, dst);
                break;
            case M_FASTSCAN1B:
                ea_fastscan1b_search(fs, qv, k, t->nprobe, t->rerank, t->rerank ? db : NULL, dst);
                break;
            case M_RABITQ4B:
                ea_rabitq4b_search(rq4, qv, k, t->nprobe, t->rerank ? db : NULL, t->rerank, dst);
                break;
        }
    }
}

/* Interleaved round-robin execution with thermal cooldowns between every task */
static void execute_interleaved(BenchTask *tasks, int n_tasks, int rounds, unsigned cooldown_ms,
                                const float *db, uint32_t n, uint32_t d,
                                const float *qs, uint32_t max_nq, uint32_t k,
                                const int32_t *gt, uint32_t gt_k,
                                const EaNaiveBinIndex   *nb,
                                const EaSQ8Index        *sq8,
                                const EaRaBitQ1Flat     *rb1,
                                const EaFastScan1bIndex *fs,
                                const EaRaBitQ4bIndex   *rq4,
                                BenchEntry *entries_out) {
    EaNeighbor *buf = (EaNeighbor *)malloc((size_t)max_nq * k * sizeof(EaNeighbor));

    /* Warmup pass (10 queries each) */
    for (int ti = 0; ti < n_tasks; ++ti) {
        BenchTask warm = tasks[ti];
        if (warm.nq_eval > 16u) warm.nq_eval = 16u;
        run_task_once(&warm, db, n, d, qs, k, nb, sq8, rb1, fs, rq4, buf);
    }
    ea_cooldown_ms(cooldown_ms);

    /* Interleaved round-robin rounds */
    for (int r = 0; r < rounds; ++r) {
        for (int ti = 0; ti < n_tasks; ++ti) {
            ea_cooldown_ms(cooldown_ms);
            double t0 = ea_now_sec();
            run_task_once(&tasks[ti], db, n, d, qs, k, nb, sq8, rb1, fs, rq4, buf);
            double dt = ea_now_sec() - t0;
            tasks[ti].times[r] = dt;
            if (r == 0) {
                tasks[ti].recall10 = ea_compute_recall(buf, tasks[ti].nq_eval, k, gt, gt_k);
            }
        }
    }

    for (int ti = 0; ti < n_tasks; ++ti) {
        double sorted[5];
        memcpy(sorted, tasks[ti].times, (size_t)rounds * sizeof(double));
        qsort(sorted, (size_t)rounds, sizeof(double), cmp_dbl);
        double t_med = sorted[rounds / 2];
        double t_min = sorted[0];

        BenchEntry *e = &entries_out[ti];
        strcpy(e->name, tasks[ti].name);
        strcpy(e->family, tasks[ti].family);
        e->nprobe = tasks[ti].nprobe;
        e->rerank = tasks[ti].rerank;
        e->recall10 = tasks[ti].recall10;
        e->qps_med = (double)tasks[ti].nq_eval / t_med;
        e->qps_max = (double)tasks[ti].nq_eval / t_min;
        e->lat_ms_med = (t_med * 1000.0) / (double)tasks[ti].nq_eval;
        e->index_mb = tasks[ti].index_mb;
        e->total_mb = tasks[ti].total_mb;
        e->bytes_per_vec_idx = (tasks[ti].index_mb * 1048576.0) / (double)n;
        e->build_sec = tasks[ti].build_sec;

        printf("  %-28s | R@10=%6.2f%% | QPS=%8.1f (%6.3f ms/q) | Idx=%6.1f MB (%5.1f B/v) | Tot=%6.1f MB\n",
               e->name, e->recall10 * 100.0, e->qps_med, e->lat_ms_med,
               e->index_mb, e->bytes_per_vec_idx, e->total_mb);
    }
    free(buf);
}

static void write_entries_json(FILE *jf, const char *key,
                               const char *desc, const char *provenance,
                               uint32_t n, uint32_t d, uint32_t nq,
                               const BenchEntry *entries, int count, int trailing_comma) {
    double raw_mb = ((double)n * (double)d * 4.0) / 1048576.0;
    fprintf(jf, "  \"%s\": {\n", key);
    fprintf(jf, "    \"description\": \"%s\",\n", desc);
    fprintf(jf, "    \"provenance\": \"%s\",\n", provenance);
    fprintf(jf, "    \"n\": %u, \"d\": %u, \"nq\": %u, \"raw_float32_mb\": %.2f,\n", n, d, nq, raw_mb);
    fprintf(jf, "    \"results\": [\n");
    for (int i = 0; i < count; ++i) {
        const BenchEntry *e = &entries[i];
        fprintf(jf,
            "      {\"name\": \"%s\", \"family\": \"%s\", \"nprobe\": %u, \"rerank\": %u, "
            "\"recall10\": %.5f, \"qps_med\": %.2f, \"qps_max\": %.2f, \"lat_ms_med\": %.4f, "
            "\"index_mb\": %.3f, \"total_mb\": %.3f, \"bytes_per_vec_idx\": %.2f, \"build_sec\": %.3f}%s\n",
            e->name, e->family, e->nprobe, e->rerank,
            e->recall10, e->qps_med, e->qps_max, e->lat_ms_med,
            e->index_mb, e->total_mb, e->bytes_per_vec_idx, e->build_sec,
            (i + 1 < count) ? "," : "");
    }
    fprintf(jf, "    ]\n  }%s\n", trailing_comma ? "," : "");
}

static void add_task(BenchTask *arr, int *cnt, MethodKind kind,
                     const char *name, const char *family,
                     uint32_t nprobe, uint32_t rerank, uint32_t nq_eval,
                     double idx_mb, double tot_mb, double bsec) {
    BenchTask *t = &arr[(*cnt)++];
    memset(t, 0, sizeof(*t));
    t->kind = kind;
    snprintf(t->name, sizeof(t->name), "%s", name);
    snprintf(t->family, sizeof(t->family), "%s", family);
    t->nprobe = nprobe;
    t->rerank = rerank;
    t->nq_eval = nq_eval;
    t->index_mb = idx_mb;
    t->total_mb = tot_mb;
    t->build_sec = bsec;
}

/* Part 1: Real Official Fashion-MNIST 784D (60K x 784D, 1,000 official test queries) */
static int bench_fashion_mnist(const char *path, FILE *jf, int trailing_comma) {
    EaDataset ds;
    if (ea_dataset_load(path, &ds) != 0) {
        printf("[SKIP] %s not found\n", path);
        return 0;
    }
    printf("\n=== PART 1: REAL Fashion-MNIST 784D (N=%u, Q=%u, D=%u, Official ANN-Benchmarks) ===\n",
           ds.n_train, ds.n_test, ds.d);

    const uint32_t n = ds.n_train, d = ds.d, nq = ds.n_test, k = 10;
    const double raw_mb = ((double)n * (double)d * 4.0) / 1048576.0;

    EaNaiveBinIndex   nb;
    EaSQ8Index        sq8;
    EaRaBitQ1Flat     rb1;
    EaFastScan1bIndex fs;
    EaRaBitQ4bIndex   rq4;

    double t0 = ea_now_sec(); ea_naive_bin_build(&nb, ds.train, n, d); double b_nb = ea_now_sec() - t0;
    t0 = ea_now_sec(); ea_sq8_build(&sq8, ds.train, n, d); double b_sq8 = ea_now_sec() - t0;
    t0 = ea_now_sec(); ea_rabitq1_flat_build(&rb1, ds.train, n, d, 101u); double b_rb1 = ea_now_sec() - t0;
    t0 = ea_now_sec(); ea_fastscan1b_build(&fs, ds.train, n, d, 128u, EA_METRIC_L2, 0, 202u); double b_fs = ea_now_sec() - t0;
    t0 = ea_now_sec(); ea_rabitq4b_build(&rq4, ds.train, n, d, 128u, EA_METRIC_L2, 303u); double b_rq4 = ea_now_sec() - t0;
    printf("[BUILD] NaiveBin=%.2fs | SQ8=%.2fs | RaBitQ1=%.2fs | FastScan1b(128)=%.2fs | RaBitQ4b(128)=%.2fs\n",
           b_nb, b_sq8, b_rb1, b_fs, b_rq4);

    double mb_nb  = (double)nb.mem_bytes / 1048576.0;
    double mb_sq8 = (double)sq8.mem_bytes / 1048576.0;
    double mb_rb1 = (double)rb1.mem_bytes / 1048576.0;
    double mb_fs  = (double)fs.index_bytes / 1048576.0;
    double mb_rq4 = (double)rq4.index_bytes / 1048576.0;

    BenchTask tasks[32];
    int nt = 0;
    add_task(tasks, &nt, M_EXACT,        "Exact-Float32-AVX2",       "Exact",      0,   0, 250, raw_mb, raw_mb, 0.0);
    add_task(tasks, &nt, M_NAIVE_BIN,    "Naive-Binary-Popcnt",      "NaiveBin",   0,   0, nq,  mb_nb,  mb_nb,  b_nb);
    add_task(tasks, &nt, M_SQ8,          "SQ8-AVX2",                 "SQ8",        0,   0, 250, mb_sq8, mb_sq8, b_sq8);
    add_task(tasks, &nt, M_RABITQ1_FLAT, "RaBitQ1-Flat (0R)",        "RaBitQ1",    0,   0, 250, mb_rb1, mb_rb1, b_rb1);
    add_task(tasks, &nt, M_RABITQ1_FLAT, "RaBitQ1-Flat (R200)",      "RaBitQ1+R",  0, 200, 250, mb_rb1, mb_rb1 + raw_mb, b_rb1);

    /* EvoANN Engine A: FastScan 1-bit pure quantized (0 rerank) + with top-R rerank */
    uint32_t fs_probes[] = {4, 8, 16, 24, 32};
    for (int i = 0; i < 5; ++i) {
        char nm[96];
        snprintf(nm, sizeof(nm), "FastScan1b-p%u (0R)", fs_probes[i]);
        add_task(tasks, &nt, M_FASTSCAN1B, nm, "FastScan1b-0R", fs_probes[i], 0, nq, mb_fs, mb_fs, b_fs);
    }
    for (int i = 0; i < 5; ++i) {
        char nm[96];
        snprintf(nm, sizeof(nm), "FastScan1b-p%u (R200)", fs_probes[i]);
        add_task(tasks, &nt, M_FASTSCAN1B, nm, "FastScan1b+R", fs_probes[i], 200, nq, mb_fs, mb_fs + raw_mb, b_fs);
    }

    /* EvoANN Engine B: Extended RaBitQ 4-bit (ZERO float32 vectors in RAM!) */
    uint32_t rq4_probes[] = {4, 8, 16, 24, 32, 48};
    for (int i = 0; i < 6; ++i) {
        char nm[96];
        snprintf(nm, sizeof(nm), "RaBitQ4b-p%u (0R)", rq4_probes[i]);
        add_task(tasks, &nt, M_RABITQ4B, nm, "RaBitQ4b-0R", rq4_probes[i], 0, nq, mb_rq4, mb_rq4, b_rq4);
    }

    BenchEntry entries[32];
    execute_interleaved(tasks, nt, 3, 100, ds.train, n, d, ds.test, nq, k, ds.gt, ds.gt_k,
                        &nb, &sq8, &rb1, &fs, &rq4, entries);

    write_entries_json(jf, "fashion_mnist_784d",
                       "Fashion-MNIST 784D Euclidean (60K vectors, 1K official test queries)",
                       "Real official ANN-Benchmarks HDF5 (fashion-mnist-784-euclidean.hdf5)",
                       n, d, nq, entries, nt, trailing_comma);

    ea_naive_bin_free(&nb); ea_sq8_free(&sq8); ea_rabitq1_flat_free(&rb1);
    ea_fastscan1b_free(&fs); ea_rabitq4b_free(&rq4);
    ea_dataset_free(&ds);
    return 1;
}

/* Part 2: Real Official SIFT-1M 128D (1,000,000 x 128D = 512 MB raw float32!) */
static int bench_sift1m(const char *path, FILE *jf, int trailing_comma) {
    EaDataset ds;
    if (ea_dataset_load(path, &ds) != 0) {
        printf("[SKIP] %s not found\n", path);
        return 0;
    }
    printf("\n=== PART 2: REAL SIFT-1M 128D (N=%u, Q=%u, D=%u, Official ANN-Benchmarks) ===\n",
           ds.n_train, ds.n_test, ds.d);

    const uint32_t n = ds.n_train, d = ds.d, nq = ds.n_test, k = 10;
    const double raw_mb = ((double)n * (double)d * 4.0) / 1048576.0;

    EaNaiveBinIndex   nb;
    EaSQ8Index        sq8;
    EaFastScan1bIndex fs;
    EaRaBitQ4bIndex   rq4;

    double t0 = ea_now_sec(); ea_naive_bin_build(&nb, ds.train, n, d); double b_nb = ea_now_sec() - t0;
    t0 = ea_now_sec(); ea_sq8_build(&sq8, ds.train, n, d); double b_sq8 = ea_now_sec() - t0;
    t0 = ea_now_sec(); ea_fastscan1b_build(&fs, ds.train, n, d, 512u, EA_METRIC_L2, 0, 404u); double b_fs = ea_now_sec() - t0;
    t0 = ea_now_sec(); ea_rabitq4b_build(&rq4, ds.train, n, d, 512u, EA_METRIC_L2, 505u); double b_rq4 = ea_now_sec() - t0;
    printf("[BUILD] NaiveBin=%.2fs | SQ8=%.2fs | FastScan1b(512)=%.2fs | RaBitQ4b(512)=%.2fs\n",
           b_nb, b_sq8, b_fs, b_rq4);

    double mb_nb  = (double)nb.mem_bytes / 1048576.0;
    double mb_sq8 = (double)sq8.mem_bytes / 1048576.0;
    double mb_fs  = (double)fs.index_bytes / 1048576.0;
    double mb_rq4 = (double)rq4.index_bytes / 1048576.0;

    BenchTask tasks[32];
    int nt = 0;
    add_task(tasks, &nt, M_EXACT,     "Exact-Float32-AVX2",  "Exact",         0,   0, 100, raw_mb, raw_mb, 0.0);
    add_task(tasks, &nt, M_NAIVE_BIN, "Naive-Binary-Popcnt", "NaiveBin",      0,   0, 200, mb_nb,  mb_nb,  b_nb);
    add_task(tasks, &nt, M_SQ8,       "SQ8-AVX2",            "SQ8",           0,   0, 100, mb_sq8, mb_sq8, b_sq8);

    uint32_t probes[] = {8, 16, 32, 48, 64, 96};
    for (int i = 0; i < 6; ++i) {
        char nm[96];
        snprintf(nm, sizeof(nm), "FastScan1b-p%u (0R)", probes[i]);
        add_task(tasks, &nt, M_FASTSCAN1B, nm, "FastScan1b-0R", probes[i], 0, nq, mb_fs, mb_fs, b_fs);
    }
    for (int i = 0; i < 6; ++i) {
        char nm[96];
        snprintf(nm, sizeof(nm), "FastScan1b-p%u (R250)", probes[i]);
        add_task(tasks, &nt, M_FASTSCAN1B, nm, "FastScan1b+R", probes[i], 250, nq, mb_fs, mb_fs + raw_mb, b_fs);
    }
    for (int i = 0; i < 6; ++i) {
        char nm[96];
        snprintf(nm, sizeof(nm), "RaBitQ4b-p%u (0R)", probes[i]);
        add_task(tasks, &nt, M_RABITQ4B, nm, "RaBitQ4b-0R", probes[i], 0, nq, mb_rq4, mb_rq4, b_rq4);
    }

    BenchEntry entries[32];
    execute_interleaved(tasks, nt, 3, 120, ds.train, n, d, ds.test, nq, k, ds.gt, ds.gt_k,
                        &nb, &sq8, NULL, &fs, &rq4, entries);

    write_entries_json(jf, "sift_1m_128d",
                       "SIFT-1M 128D Euclidean (1,000,000 real SIFT vectors, 1K official test queries)",
                       "Real official ANN-Benchmarks HDF5 (sift-128-euclidean.hdf5)",
                       n, d, nq, entries, nt, trailing_comma);

    ea_naive_bin_free(&nb); ea_sq8_free(&sq8);
    ea_fastscan1b_free(&fs); ea_rabitq4b_free(&rq4);
    ea_dataset_free(&ds);
    return 1;
}

/* Part 3: Realistic 768D LLM/RAG Embedding Scale (200K x 768D = 585.9 MiB float32!) */
static void bench_rag_768d(FILE *jf, int trailing_comma) {
    const uint32_t n = 200000, d = 768, nq = 200, k = 10, n_topics = 128, rank = 32;
    const double raw_mb = ((double)n * (double)d * 4.0) / 1048576.0;
    printf("\n=== PART 3: Synthetic Low-Rank+Residual 768D RAG Workload (N=%u, Q=%u, D=%u, Raw=%.1f MB) ===\n",
           n, nq, d, raw_mb);

    float *basis  = (float *)malloc((size_t)rank * d * sizeof(float));
    float *topics = (float *)malloc((size_t)n_topics * d * sizeof(float));
    for (size_t i = 0; i < (size_t)rank * d; ++i) basis[i] = rand_gauss() * (1.0f / sqrtf((float)rank));
    for (size_t i = 0; i < (size_t)n_topics * d; ++i) topics[i] = rand_gauss() * 0.75f;

    float *db = (float *)ea_alloc_aligned((size_t)n * d * sizeof(float));
    float *qs = (float *)ea_alloc_aligned((size_t)nq * d * sizeof(float));
    for (uint32_t i = 0; i < n; ++i) {
        const float *c = topics + (size_t)(next_u64() % n_topics) * d;
        float *v = db + (size_t)i * d;
        float z[32];
        for (uint32_t r = 0; r < rank; ++r) z[r] = rand_gauss();
        float norm2 = 0.0f;
        for (uint32_t j = 0; j < d; ++j) {
            float val = c[j] + rand_gauss() * 0.14f;
            for (uint32_t r = 0; r < rank; ++r) val += z[r] * basis[(size_t)r * d + j];
            v[j] = val;
            norm2 += val * val;
        }
        float inv = 1.0f / sqrtf(norm2 + 1e-12f);
        for (uint32_t j = 0; j < d; ++j) v[j] *= inv;
    }
    for (uint32_t i = 0; i < nq; ++i) {
        const float *c = topics + (size_t)(next_u64() % n_topics) * d;
        float *v = qs + (size_t)i * d;
        float z[32];
        for (uint32_t r = 0; r < rank; ++r) z[r] = rand_gauss();
        float norm2 = 0.0f;
        for (uint32_t j = 0; j < d; ++j) {
            float val = c[j] + rand_gauss() * 0.14f;
            for (uint32_t r = 0; r < rank; ++r) val += z[r] * basis[(size_t)r * d + j];
            v[j] = val;
            norm2 += val * val;
        }
        float inv = 1.0f / sqrtf(norm2 + 1e-12f);
        for (uint32_t j = 0; j < d; ++j) v[j] *= inv;
    }
    free(basis); free(topics);

    /* Exact ground truth for all 200 queries */
    int32_t *gt = (int32_t *)malloc((size_t)nq * k * sizeof(int32_t));
    EaNeighbor tmp[10];
    for (uint32_t q = 0; q < nq; ++q) {
        ea_exact_topk(db, n, d, qs + (size_t)q * d, k, tmp);
        for (uint32_t j = 0; j < k; ++j) gt[(size_t)q * k + j] = (int32_t)tmp[j].id;
    }

    EaNaiveBinIndex   nb;
    EaSQ8Index        sq8;
    EaFastScan1bIndex fs;
    EaRaBitQ4bIndex   rq4;

    double t0 = ea_now_sec(); ea_naive_bin_build(&nb, db, n, d); double b_nb = ea_now_sec() - t0;
    t0 = ea_now_sec(); ea_sq8_build(&sq8, db, n, d); double b_sq8 = ea_now_sec() - t0;
    t0 = ea_now_sec(); ea_fastscan1b_build(&fs, db, n, d, 256u, EA_METRIC_L2, 0, 606u); double b_fs = ea_now_sec() - t0;
    t0 = ea_now_sec(); ea_rabitq4b_build(&rq4, db, n, d, 256u, EA_METRIC_L2, 707u); double b_rq4 = ea_now_sec() - t0;
    printf("[BUILD] NaiveBin=%.2fs | SQ8=%.2fs | FastScan1b(256)=%.2fs | RaBitQ4b(256)=%.2fs\n",
           b_nb, b_sq8, b_fs, b_rq4);

    double mb_nb  = (double)nb.mem_bytes / 1048576.0;
    double mb_sq8 = (double)sq8.mem_bytes / 1048576.0;
    double mb_fs  = (double)fs.index_bytes / 1048576.0;
    double mb_rq4 = (double)rq4.index_bytes / 1048576.0;

    BenchTask tasks[24];
    int nt = 0;
    add_task(tasks, &nt, M_EXACT,     "Exact-Float32-AVX2",  "Exact",         0,   0,  50, raw_mb, raw_mb, 0.0);
    add_task(tasks, &nt, M_NAIVE_BIN, "Naive-Binary-Popcnt", "NaiveBin",      0,   0, 200, mb_nb,  mb_nb,  b_nb);
    add_task(tasks, &nt, M_SQ8,       "SQ8-AVX2",            "SQ8",           0,   0,  50, mb_sq8, mb_sq8, b_sq8);

    uint32_t probes[] = {8, 16, 24, 32};
    for (int i = 0; i < 4; ++i) {
        char nm[96];
        snprintf(nm, sizeof(nm), "FastScan1b-p%u (0R)", probes[i]);
        add_task(tasks, &nt, M_FASTSCAN1B, nm, "FastScan1b-0R", probes[i], 0, nq, mb_fs, mb_fs, b_fs);
    }
    for (int i = 0; i < 4; ++i) {
        char nm[96];
        snprintf(nm, sizeof(nm), "FastScan1b-p%u (R150)", probes[i]);
        add_task(tasks, &nt, M_FASTSCAN1B, nm, "FastScan1b+R", probes[i], 150, nq, mb_fs, mb_fs + raw_mb, b_fs);
    }
    for (int i = 0; i < 4; ++i) {
        char nm[96];
        snprintf(nm, sizeof(nm), "RaBitQ4b-p%u (0R)", probes[i]);
        add_task(tasks, &nt, M_RABITQ4B, nm, "RaBitQ4b-0R", probes[i], 0, nq, mb_rq4, mb_rq4, b_rq4);
    }

    BenchEntry entries[24];
    execute_interleaved(tasks, nt, 3, 120, db, n, d, qs, nq, k, gt, k,
                        &nb, &sq8, NULL, &fs, &rq4, entries);

    write_entries_json(jf, "rag_768d_200k",
                       "Structured Unit-Sphere 768D RAG Embeddings (200K x 768D = 585.9 MiB raw float32)",
                       "Synthetic 128-topic + 32D semantic subspace + Gaussian residual (exact ground truth)",
                       n, d, nq, entries, nt, trailing_comma);

    ea_naive_bin_free(&nb); ea_sq8_free(&sq8);
    ea_fastscan1b_free(&fs); ea_rabitq4b_free(&rq4);
    free(gt); ea_free_aligned(db); ea_free_aligned(qs);
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const char *data_dir = "data";
    const char *out_json = "docs/final_bench.json";
    int skip_sift = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--data-dir") == 0 && i + 1 < argc) data_dir = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_json = argv[++i];
        else if (strcmp(argv[i], "--no-sift") == 0) skip_sift = 1;
    }

    FILE *jf = fopen(out_json, "w");
    if (!jf) { fprintf(stderr, "Cannot open %s for writing\n", out_json); return 1; }
    fprintf(jf, "{\n");

    char p_fmnist[512], p_sift[512];
    snprintf(p_fmnist, sizeof(p_fmnist), "%s/fashion_mnist.evovec", data_dir);
    snprintf(p_sift,   sizeof(p_sift),   "%s/sift1m.evovec", data_dir);

    bench_fashion_mnist(p_fmnist, jf, 1);
    if (!skip_sift) {
        bench_sift1m(p_sift, jf, 1);
    }
    bench_rag_768d(jf, 0);

    fprintf(jf, "}\n");
    fclose(jf);
    printf("\n[DONE] Wrote interleaved thermal-clean benchmark JSON -> %s\n", out_json);
    return 0;
}
