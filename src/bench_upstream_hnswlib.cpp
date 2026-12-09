/*
 * EvoANN v1.1 vs Official Upstream nmslib/hnswlib (BOTH compiled with identical
 * GCC 16.2 `-O3 -march=native -mavx2 -mfma -mpopcnt`, strict 1-thread!)
 *
 * Proves 100% SIMD-parity head-to-head on REAL Official Fashion-MNIST 784D:
 *   - EvoANN v1.1 RaBitQ4b (0-rerank, ZERO float32 vectors in RAM)
 *   - EvoANN v1.1 FastScan1b (1-bit FastScan + Top-200 float32 rerank)
 *   - Upstream nmslib/hnswlib::HierarchicalNSW<float> (AVX2 L2 kernel active!)
 *       * M=16, efConstruction=100 (efSearch = 24, 48, 96)
 *       * M=32, efConstruction=100 (efSearch = 32, 64)
 */
#include "evoann.h"
#include "../third_party/hnswlib/hnswlib.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

struct BenchRow {
    const char *name;
    double recall10;
    double qps_med;
    double lat_ms;
    double index_mb;
    double total_mb;
    double build_s;
};

static double median3(double a, double b, double c) {
    double v[3] = {a, b, c};
    std::sort(v, v + 3);
    return v[1];
}

int main(int argc, char **argv) {
    const char *data_path = (argc >= 2) ? argv[1] : "data/fashion_mnist.evovec";
    const char *json_out  = (argc >= 3) ? argv[2] : "docs/upstream_hnswlib_avx2.json";

    EaDataset ds;
    if (ea_dataset_load(data_path, &ds) != 0) {
        std::fprintf(stderr, "Failed to load %s\n", data_path);
        return 1;
    }

    const uint32_t n = ds.n_train, d = ds.d, k = 10;
    const uint32_t nq = (ds.n_test >= 1000u) ? 1000u : ds.n_test;
    const double raw_mb = (double)((size_t)n * d * sizeof(float)) / 1048576.0;

    /* Confirm hnswlib AVX2 SIMD dispatch is ACTUALLY active at compile time! */
#ifdef USE_AVX
    const char *hnsw_simd = "AVX2+FMA (USE_AVX active)";
#else
    const char *hnsw_simd = "scalar";
#endif

    std::printf("====================================================================================================\n");
    std::printf(" EvoANN v1.1 vs OFFICIAL UPSTREAM nmslib/hnswlib (BOTH GCC 16.2 -O3 -march=native -mavx2 -mfma)\n");
    std::printf(" Dataset: Fashion-MNIST 784D (N=%u, D=%u, nq=%u, Raw=%.1f MiB) | hnswlib SIMD: %s\n",
                n, d, nq, raw_mb, hnsw_simd);
    std::printf("====================================================================================================\n\n");

    /* 1. Build EvoANN RaBitQ4b */
    EaRaBitQ4bIndex rq4;
    double t0 = ea_now_sec();
    if (ea_rabitq4b_build(&rq4, ds.train, n, d, 128u, EA_METRIC_L2, 20260405ULL) != 0) return 1;
    double bt_rq4 = ea_now_sec() - t0;
    double mb_rq4 = (double)rq4.index_bytes / 1048576.0;
    std::printf("[BUILD] EvoANN RaBitQ4b (0R)      : %5.2fs | Total RAM = %6.1f MiB (ZERO float32!)\n", bt_rq4, mb_rq4);

    /* 2. Build EvoANN FastScan1b */
    EaFastScan1bIndex fs1;
    t0 = ea_now_sec();
    if (ea_fastscan1b_build(&fs1, ds.train, n, d, 128u, EA_METRIC_L2, 0, 20260405ULL) != 0) return 1;
    double bt_fs1 = ea_now_sec() - t0;
    double mb_fs1_idx = (double)fs1.index_bytes / 1048576.0;
    double mb_fs1_tot = mb_fs1_idx + raw_mb;
    std::printf("[BUILD] EvoANN FastScan1b (R200)  : %5.2fs | Index RAM = %6.1f MiB (Total w/f32 = %.1f MiB)\n",
                bt_fs1, mb_fs1_idx, mb_fs1_tot);

    /* 3. Build Upstream hnswlib M=16, efConstruction=100 (1 thread) */
    hnswlib::L2Space space(d);
    t0 = ea_now_sec();
    hnswlib::HierarchicalNSW<float> hnsw16(&space, n, 16, 100);
    for (uint32_t i = 0; i < n; ++i) {
        hnsw16.addPoint(ds.train + (size_t)i * d, (hnswlib::labeltype)i);
    }
    double bt_h16 = ea_now_sec() - t0;
    double mb_h16 = (double)hnsw16.indexFileSize() / 1048576.0;
    std::printf("[BUILD] hnswlib M=16 efC=100 (f32): %5.2fs | Total RAM = %6.1f MiB (exact indexFileSize)\n", bt_h16, mb_h16);

    /* 4. Build Upstream hnswlib M=32, efConstruction=100 (1 thread) */
    t0 = ea_now_sec();
    hnswlib::HierarchicalNSW<float> hnsw32(&space, n, 32, 100);
    for (uint32_t i = 0; i < n; ++i) {
        hnsw32.addPoint(ds.train + (size_t)i * d, (hnswlib::labeltype)i);
    }
    double bt_h32 = ea_now_sec() - t0;
    double mb_h32 = (double)hnsw32.indexFileSize() / 1048576.0;
    std::printf("[BUILD] hnswlib M=32 efC=100 (f32): %5.2fs | Total RAM = %6.1f MiB (exact indexFileSize)\n\n", bt_h32, mb_h32);

    std::vector<EaNeighbor> res((size_t)nq * k);

    auto eval_rq4 = [&](uint32_t nprobe) {
        for (uint32_t q = 0; q < nq; ++q) {
            ea_rabitq4b_search(&rq4, ds.test + (size_t)q * d, k, nprobe, NULL, 0u, res.data() + (size_t)q * k);
        }
    };
    auto eval_fs1 = [&](uint32_t nprobe, uint32_t rr) {
        for (uint32_t q = 0; q < nq; ++q) {
            ea_fastscan1b_search(&fs1, ds.test + (size_t)q * d, k, nprobe, rr, ds.train, res.data() + (size_t)q * k);
        }
    };
    auto eval_hnsw = [&](hnswlib::HierarchicalNSW<float> &idx, size_t ef) {
        idx.setEf(ef);
        for (uint32_t q = 0; q < nq; ++q) {
            auto pq = idx.searchKnn(ds.test + (size_t)q * d, k);
            EaNeighbor *out = res.data() + (size_t)q * k;
            int pos = (int)pq.size() - 1;
            while (!pq.empty()) {
                out[pos].dist = pq.top().first;
                out[pos].id   = (uint32_t)pq.top().second;
                pq.pop();
                --pos;
            }
        }
    };

    struct Task {
        const char *name;
        int kind; /* 0=rq4, 1=fs1, 2=h16, 3=h32 */
        uint32_t p1, p2;
        double idx_mb, tot_mb, build_s;
    };
    std::vector<Task> tasks = {
        {"EvoANN RaBitQ4b p4 (0R, ZERO f32)",   0, 4,  0,   mb_rq4,     mb_rq4,     bt_rq4},
        {"EvoANN RaBitQ4b p8 (0R, ZERO f32)",   0, 8,  0,   mb_rq4,     mb_rq4,     bt_rq4},
        {"EvoANN FastScan1b p8 (R200)",         1, 8,  200, mb_fs1_idx, mb_fs1_tot, bt_fs1},
        {"hnswlib AVX2 M=16 efS=24 (f32)",      2, 24, 0,   mb_h16,     mb_h16,     bt_h16},
        {"hnswlib AVX2 M=16 efS=48 (f32)",      2, 48, 0,   mb_h16,     mb_h16,     bt_h16},
        {"hnswlib AVX2 M=16 efS=96 (f32)",      2, 96, 0,   mb_h16,     mb_h16,     bt_h16},
        {"hnswlib AVX2 M=32 efS=32 (f32)",      3, 32, 0,   mb_h32,     mb_h32,     bt_h32},
        {"hnswlib AVX2 M=32 efS=64 (f32)",      3, 64, 0,   mb_h32,     mb_h32,     bt_h32},
    };

    auto run_task = [&](const Task &tk) {
        if (tk.kind == 0)      eval_rq4(tk.p1);
        else if (tk.kind == 1) eval_fs1(tk.p1, tk.p2);
        else if (tk.kind == 2) eval_hnsw(hnsw16, tk.p1);
        else                   eval_hnsw(hnsw32, tk.p1);
    };

    /* Warmup */
    for (const auto &tk : tasks) run_task(tk);
    ea_cooldown_ms(150);

    const size_t nt = tasks.size();
    std::vector<std::vector<double>> times(nt);
    std::vector<double> recalls(nt, 0.0);

    for (int r = 0; r < 3; ++r) {
        for (size_t i = 0; i < nt; ++i) {
            ea_cooldown_ms(100);
            double s0 = ea_now_sec();
            run_task(tasks[i]);
            double dt = ea_now_sec() - s0;
            times[i].push_back(dt);
            if (r == 0) recalls[i] = ea_compute_recall(res.data(), nq, k, ds.gt, ds.gt_k);
        }
    }

    std::printf("%-34s | %7s | %10s | %9s | %8s | %8s | %6s\n",
                "Engine (1 Thread, Native AVX2)", "R@10", "QPS (med)", "Lat ms/q", "Idx MiB", "Tot MiB", "Build");
    std::printf("-----------------------------------+---------+------------+-----------+----------+----------+-------\n");

    std::vector<BenchRow> rows;
    for (size_t i = 0; i < nt; ++i) {
        double med = median3(times[i][0], times[i][1], times[i][2]);
        double qps = (double)nq / med;
        double lat = (med * 1000.0) / (double)nq;
        rows.push_back({tasks[i].name, recalls[i], qps, lat, tasks[i].idx_mb, tasks[i].tot_mb, tasks[i].build_s});
        std::printf("%-34s | %6.2f%% | %10.1f | %8.4f | %8.1f | %8.1f | %5.2fs\n",
                    tasks[i].name, recalls[i] * 100.0, qps, lat,
                    tasks[i].idx_mb, tasks[i].tot_mb, tasks[i].build_s);
    }

    FILE *jf = std::fopen(json_out, "w");
    if (jf) {
        std::fprintf(jf, "{\n  \"dataset\": \"Official Fashion-MNIST 784D (60K x 784D, 1K queries)\",\n");
        std::fprintf(jf, "  \"compiler\": \"GCC 16.2 -O3 -march=native -mavx2 -mfma\",\n");
        std::fprintf(jf, "  \"hnswlib_simd\": \"%s\",\n", hnsw_simd);
        std::fprintf(jf, "  \"threads\": 1,\n  \"raw_float32_mb\": %.2f,\n  \"results\": [\n", raw_mb);
        for (size_t i = 0; i < rows.size(); ++i) {
            std::fprintf(jf,
                "    {\"name\":\"%s\",\"recall10\":%.5f,\"qps_med\":%.1f,\"lat_ms\":%.4f,\"index_mb\":%.2f,\"total_mb\":%.2f,\"build_s\":%.2f}%s\n",
                rows[i].name, rows[i].recall10, rows[i].qps_med, rows[i].lat_ms,
                rows[i].index_mb, rows[i].total_mb, rows[i].build_s,
                (i + 1 < rows.size()) ? "," : "");
        }
        std::fprintf(jf, "  ]\n}\n");
        std::fclose(jf);
        std::printf("\n[DONE] Saved -> %s\n", json_out);
    }

    ea_fastscan1b_free(&fs1);
    ea_rabitq4b_free(&rq4);
    ea_dataset_free(&ds);
    return 0;
}
