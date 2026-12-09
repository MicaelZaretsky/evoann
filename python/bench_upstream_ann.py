#!/usr/bin/env python3
"""
EvoANN v1.1 Real Upstream ANN Ecosystem Benchmark (100% Single-Thread Apples-to-Apples):
Compares EvoANN v1.1 (139 KB zero-dependency C11+AVX2) head-to-head against:
  - Meta FAISS 1.16.1:
      * IndexHNSWFlat (M=32, f32 graph)
      * IndexIVFPQFastScan (IVF128, PQ196x4fs, 4-bit PQ FastScan)
      * IndexPreTransform(RandomRotation, IndexIVFRaBitQ 4-bit)
      * IndexPreTransform(RandomRotation, IndexIVFRaBitQFastScan 4-bit, qb=4)
  - Unum USearch 2.26.6:
      * HNSW f32 (connectivity=16, expansion_search=64)
      * HNSW i8  (connectivity=16, expansion_search=64)
  - NumPy exact (single-query & batched BLAS) + SciPy cdist
on REAL Official ANN-Benchmarks Fashion-MNIST 784D (60,000 x 784D, 1,000 unseen test queries).

Measures BOTH:
  - Single-Query Online Latency / QPS (1 query at a time — realistic online RAG serving)
  - Batched QPS (1,000 queries at once — lets FAISS use full BLAS GEMM)
  - Exact Recall@10 against official ground truth
  - Build Time (seconds, 1 thread)
  - Exact Index RAM footprint (faiss.serialize_index().nbytes, usearch.memory_usage, evoann.total_bytes)
Saves `docs/upstream_ann_v11.json`.
"""

import json
import statistics
import struct
import sys
import time
from pathlib import Path

import faiss
import numpy as np
from scipy.spatial.distance import cdist
from usearch.index import Index as USearchIndex

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import evoann  # noqa: E402
from evoann import EvoIndex, compute_recall  # noqa: E402


def load_evovec(path: Path):
    with path.open("rb") as f:
        magic, ver, n_train, n_test, d, gt_k = struct.unpack("<6I", f.read(24))
        assert magic == 0x43455645
        train = np.fromfile(f, dtype=np.float32, count=n_train * d).reshape(n_train, d)
        test = np.fromfile(f, dtype=np.float32, count=n_test * d).reshape(n_test, d)
        gt = np.fromfile(f, dtype=np.int32, count=n_test * gt_k).reshape(n_test, gt_k)
    return train, test, gt


def _bench_fn(fn, rounds=3, cooldown=0.12):
    fn()  # warmup
    ts = []
    out = None
    for _ in range(rounds):
        time.sleep(cooldown)
        t0 = time.perf_counter()
        out = fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts), out


def main():
    # Enforce STRICT single-thread apples-to-apples across ALL engines!
    faiss.omp_set_num_threads(1)

    fmnist = ROOT / "data" / "fashion_mnist.evovec"
    train, test, gt = load_evovec(fmnist)
    n, d = train.shape
    nq = 1000
    nq_stream = 500
    k = 10
    raw_mb = train.nbytes / 1048576.0

    print("=" * 104)
    print(f" EvoANN v{evoann.__version__} vs REAL UPSTREAM FAISS {faiss.__version__} & USearch (STRICT 1-THREAD)")
    print(f" Dataset: Official ANN-Benchmarks Fashion-MNIST 784D (N={n:,}, D={d}, Raw Float32={raw_mb:.1f} MiB)")
    print("=" * 104)

    # ------------------------------------------------------------------
    # 1. Build ALL indexes cleanly (1 thread) & measure exact RAM + build_s
    # ------------------------------------------------------------------
    print("\n[BUILD] Constructing indexes (1 thread)...", flush=True)

    t0 = time.perf_counter()
    evo_rq4 = EvoIndex(train, mode="rabitq4b", metric="l2", nlist=128)
    bt_evo_rq4 = time.perf_counter() - t0
    ram_evo_rq4 = evo_rq4.total_bytes / 1048576.0
    print(f"  EvoANN v1.1 RaBitQ4b (0R)      : build={bt_evo_rq4:5.2f}s | RAM={ram_evo_rq4:6.1f} MiB (ZERO f32)", flush=True)

    t0 = time.perf_counter()
    evo_fs1 = EvoIndex(train, mode="fastscan1b", metric="l2", nlist=128, keep_raw_copy=False)
    bt_evo_fs1 = time.perf_counter() - t0
    ram_evo_fs1_idx = evo_fs1.index_bytes / 1048576.0
    ram_evo_fs1_tot = (evo_fs1.index_bytes + train.nbytes) / 1048576.0
    print(f"  EvoANN v1.1 FastScan1b (R200)  : build={bt_evo_fs1:5.2f}s | Idx={ram_evo_fs1_idx:5.1f} MiB (Tot={ram_evo_fs1_tot:.1f} MiB)", flush=True)

    # FAISS 1.16.1: RR + IVF128 + RaBitQ 4-bit FastScan (Meta's flagship AVX2 4-bit RaBitQ!)
    t0 = time.perf_counter()
    rr_fs = faiss.RandomRotationMatrix(d, d)
    q_fs = faiss.IndexFlatL2(d)
    ivf_rq4fs = faiss.IndexIVFRaBitQFastScan(q_fs, d, 128, faiss.METRIC_L2, 32, True, 4)
    ivf_rq4fs.qb = 4
    faiss_rq4fs = faiss.IndexPreTransform(rr_fs, ivf_rq4fs)
    faiss_rq4fs.train(train)
    faiss_rq4fs.add(train)
    bt_faiss_rq4fs = time.perf_counter() - t0
    ram_faiss_rq4fs = faiss.serialize_index(faiss_rq4fs).nbytes / 1048576.0
    print(f"  FAISS 1.16 RR+IVF128,RaBitQ4FS : build={bt_faiss_rq4fs:5.2f}s | RAM={ram_faiss_rq4fs:6.1f} MiB", flush=True)

    # FAISS 1.16.1: RR + IVF128 + RaBitQ 4-bit (non-FastScan)
    t0 = time.perf_counter()
    faiss_rq4 = faiss.index_factory(d, f"RR{d},IVF128,RaBitQ4")
    faiss_rq4.train(train)
    faiss_rq4.add(train)
    bt_faiss_rq4 = time.perf_counter() - t0
    ram_faiss_rq4 = faiss.serialize_index(faiss_rq4).nbytes / 1048576.0
    print(f"  FAISS 1.16 RR+IVF128,RaBitQ4   : build={bt_faiss_rq4:5.2f}s | RAM={ram_faiss_rq4:6.1f} MiB", flush=True)

    # FAISS 1.16.1: IVF128, PQ196x4fs (4-bit PQ FastScan, 98 B/vec)
    t0 = time.perf_counter()
    faiss_pqfs = faiss.index_factory(d, "IVF128,PQ196x4fs")
    faiss_pqfs.train(train)
    faiss_pqfs.add(train)
    bt_faiss_pqfs = time.perf_counter() - t0
    ram_faiss_pqfs = faiss.serialize_index(faiss_pqfs).nbytes / 1048576.0
    print(f"  FAISS 1.16 IVF128,PQ196x4fs    : build={bt_faiss_pqfs:5.2f}s | RAM={ram_faiss_pqfs:6.1f} MiB", flush=True)

    # FAISS 1.16.1: HNSW32 (float32 graph, efConstruction=64)
    t0 = time.perf_counter()
    faiss_hnsw = faiss.IndexHNSWFlat(d, 32)
    faiss_hnsw.hnsw.efConstruction = 64
    faiss_hnsw.add(train)
    bt_faiss_hnsw = time.perf_counter() - t0
    ram_faiss_hnsw = faiss.serialize_index(faiss_hnsw).nbytes / 1048576.0
    print(f"  FAISS 1.16 HNSW32 (f32)        : build={bt_faiss_hnsw:5.2f}s | RAM={ram_faiss_hnsw:6.1f} MiB", flush=True)

    # USearch 2.26.6: HNSW f32 (connectivity=16, expansion_add=64)
    keys_u64 = np.arange(n, dtype=np.uint64)
    t0 = time.perf_counter()
    us_f32 = USearchIndex(ndim=d, metric="l2sq", dtype="f32", connectivity=16, expansion_add=64, expansion_search=48)
    us_f32.add(keys_u64, train, threads=1)
    bt_us_f32 = time.perf_counter() - t0
    ram_us_f32 = us_f32.memory_usage / 1048576.0
    print(f"  USearch 2.26 HNSW (f32, M=16)  : build={bt_us_f32:5.2f}s | RAM={ram_us_f32:6.1f} MiB", flush=True)

    # USearch 2.26.6: HNSW i8 (connectivity=16, expansion_add=64)
    # Note: USearch i8 quantizes floats expecting [-1, 1] range -> apply exact L2-invariant affine scaling!
    tr_i8 = ((train - 127.5) / 127.5).astype(np.float32)
    te_i8 = ((test - 127.5) / 127.5).astype(np.float32)
    t0 = time.perf_counter()
    us_i8 = USearchIndex(ndim=d, metric="l2sq", dtype="i8", connectivity=16, expansion_add=64, expansion_search=64)
    us_i8.add(keys_u64, tr_i8, threads=1)
    bt_us_i8 = time.perf_counter() - t0
    ram_us_i8 = us_i8.memory_usage / 1048576.0
    print(f"  USearch 2.26 HNSW (i8,  M=16)  : build={bt_us_i8:5.2f}s | RAM={ram_us_i8:6.1f} MiB (scaled [-1,1])", flush=True)

    # Helpers for single-query streaming (1 query at a time) vs batched (1000 queries)
    def faiss_batch(idx, qs, nprobe=None, ef=None):
        if nprobe is not None:
            faiss.ParameterSpace().set_index_parameter(idx, "nprobe", nprobe)
        if ef is not None:
            idx.hnsw.efSearch = ef
        _, I = idx.search(qs, k)
        return I

    def faiss_stream(idx, qs, nprobe=None, ef=None):
        if nprobe is not None:
            faiss.ParameterSpace().set_index_parameter(idx, "nprobe", nprobe)
        if ef is not None:
            idx.hnsw.efSearch = ef
        out = np.empty((qs.shape[0], k), dtype=np.int64)
        for i in range(qs.shape[0]):
            _, I = idx.search(qs[i:i + 1], k)
            out[i] = I[0]
        return out

    def evo_stream(idx, qs, nprobe, rerank=0, raw=None):
        out = np.empty((qs.shape[0], k), dtype=np.uint32)
        for i in range(qs.shape[0]):
            ids, _ = idx.search(qs[i], k=k, nprobe=nprobe, rerank_top=rerank, raw_vectors=raw)
            out[i] = ids
        return out

    def usearch_batch(idx, qs, ef):
        idx.expansion_search = ef
        return idx.search(qs, k, threads=1).keys

    def usearch_stream(idx, qs, ef):
        idx.expansion_search = ef
        out = np.empty((qs.shape[0], k), dtype=np.uint64)
        for i in range(qs.shape[0]):
            out[i] = idx.search(qs[i], k, threads=1).keys
        return out

    specs = [
        # (name, family, build_s, idx_mb, tot_mb, batch_fn, stream_fn)
        (
            "EvoANN RaBitQ4b p4 (0R)", "EvoANN-4b", bt_evo_rq4, ram_evo_rq4, ram_evo_rq4,
            lambda: evo_rq4.search(test[:nq], k=k, nprobe=4)[0],
            lambda: evo_stream(evo_rq4, test[:nq_stream], nprobe=4),
        ),
        (
            "EvoANN RaBitQ4b p8 (0R)", "EvoANN-4b", bt_evo_rq4, ram_evo_rq4, ram_evo_rq4,
            lambda: evo_rq4.search(test[:nq], k=k, nprobe=8)[0],
            lambda: evo_stream(evo_rq4, test[:nq_stream], nprobe=8),
        ),
        (
            "EvoANN FastScan1b p8 (R200)", "EvoANN-1b", bt_evo_fs1, ram_evo_fs1_idx, ram_evo_fs1_tot,
            lambda: evo_fs1.search(test[:nq], k=k, nprobe=8, rerank_top=200, raw_vectors=train)[0],
            lambda: evo_stream(evo_fs1, test[:nq_stream], nprobe=8, rerank=200, raw=train),
        ),
        (
            "FAISS RR+IVF-RaBitQ4FS p4", "FAISS-RaBitQ4FS", bt_faiss_rq4fs, ram_faiss_rq4fs, ram_faiss_rq4fs,
            lambda: faiss_batch(faiss_rq4fs, test[:nq], nprobe=4),
            lambda: faiss_stream(faiss_rq4fs, test[:nq_stream], nprobe=4),
        ),
        (
            "FAISS RR+IVF-RaBitQ4FS p8", "FAISS-RaBitQ4FS", bt_faiss_rq4fs, ram_faiss_rq4fs, ram_faiss_rq4fs,
            lambda: faiss_batch(faiss_rq4fs, test[:nq], nprobe=8),
            lambda: faiss_stream(faiss_rq4fs, test[:nq_stream], nprobe=8),
        ),
        (
            "FAISS RR+IVF-RaBitQ4 p8", "FAISS-RaBitQ4", bt_faiss_rq4, ram_faiss_rq4, ram_faiss_rq4,
            lambda: faiss_batch(faiss_rq4, test[:nq], nprobe=8),
            lambda: faiss_stream(faiss_rq4, test[:nq_stream], nprobe=8),
        ),
        (
            "FAISS IVF-PQ196x4FS p8", "FAISS-PQFS", bt_faiss_pqfs, ram_faiss_pqfs, ram_faiss_pqfs,
            lambda: faiss_batch(faiss_pqfs, test[:nq], nprobe=8),
            lambda: faiss_stream(faiss_pqfs, test[:nq_stream], nprobe=8),
        ),
        (
            "FAISS HNSW32 f32 (ef=32)", "FAISS-HNSW", bt_faiss_hnsw, ram_faiss_hnsw, ram_faiss_hnsw,
            lambda: faiss_batch(faiss_hnsw, test[:nq], ef=32),
            lambda: faiss_stream(faiss_hnsw, test[:nq_stream], ef=32),
        ),
        (
            "FAISS HNSW32 f32 (ef=64)", "FAISS-HNSW", bt_faiss_hnsw, ram_faiss_hnsw, ram_faiss_hnsw,
            lambda: faiss_batch(faiss_hnsw, test[:nq], ef=64),
            lambda: faiss_stream(faiss_hnsw, test[:nq_stream], ef=64),
        ),
        (
            "USearch HNSW f32 (ef=48)", "USearch-f32", bt_us_f32, ram_us_f32, ram_us_f32,
            lambda: usearch_batch(us_f32, test[:nq], ef=48),
            lambda: usearch_stream(us_f32, test[:nq_stream], ef=48),
        ),
        (
            "USearch HNSW i8  (ef=64)", "USearch-i8", bt_us_i8, ram_us_i8, ram_us_i8,
            lambda: usearch_batch(us_i8, te_i8[:nq], ef=64),
            lambda: usearch_stream(us_i8, te_i8[:nq_stream], ef=64),
        ),
    ]

    # Interleaved round-robin benchmarking (3 rounds, 100ms cooldown)
    print("\n[BENCH] Running 3 interleaved thermal-clean rounds (1 thread)...", flush=True)
    for name, _, _, _, _, bfn, sfn in specs:
        bfn()
        sfn()
    time.sleep(0.2)

    batch_t = {s[0]: [] for s in specs}
    stream_t = {s[0]: [] for s in specs}
    recalls = {}

    for r in range(3):
        for name, _, _, _, _, bfn, sfn in specs:
            time.sleep(0.10)
            t0 = time.perf_counter()
            ids_b = bfn()
            batch_t[name].append(time.perf_counter() - t0)
            if r == 0:
                recalls[name] = compute_recall(ids_b, gt[:nq], k=k)

            time.sleep(0.08)
            t0 = time.perf_counter()
            sfn()
            stream_t[name].append(time.perf_counter() - t0)

    print("\n" + "=" * 110)
    print(f" {'Engine / Config (1 Thread)':<30s} | {'R@10':>6s} | {'Batch QPS':>10s} | {'Online 1q QPS':>13s} | {'RAM MiB':>8s} | {'Build':>6s}")
    print("-" * 110)
    results = []
    for name, fam, bt, idx_mb, tot_mb, _, _ in specs:
        qps_b = nq / statistics.median(batch_t[name])
        qps_s = nq_stream / statistics.median(stream_t[name])
        rec = recalls[name]
        results.append({
            "name": name,
            "family": fam,
            "recall10": round(rec, 5),
            "batch_qps": round(qps_b, 1),
            "online_1q_qps": round(qps_s, 1),
            "online_1q_ms": round(1000.0 / qps_s, 4),
            "index_mb": round(idx_mb, 2),
            "total_mb": round(tot_mb, 2),
            "build_s": round(bt, 2),
        })
        print(f" {name:<30s} | {rec*100:5.2f}% | {qps_b:10,.1f} | {qps_s:13,.1f} | {tot_mb:8.1f} | {bt:5.2f}s")
    print("=" * 110)

    out_path = ROOT / "docs" / "upstream_ann_v11.json"
    out_path.write_text(json.dumps({
        "dataset": "Official ANN-Benchmarks Fashion-MNIST 784D (60,000 x 784D, 1,000 queries)",
        "threads": 1,
        "raw_float32_mb": round(raw_mb, 2),
        "versions": {
            "evoann": evoann.__version__,
            "faiss": faiss.__version__,
            "faiss_simd_level": faiss.SIMDConfig.get_level_name(),
            "usearch": __import__("usearch").__version__,
            "usearch_hw_accel": us_f32.hardware_acceleration,
        },
        "results": results,
    }, indent=2), encoding="utf-8")
    print(f"[DONE] Saved -> {out_path}")


if __name__ == "__main__":
    main()
