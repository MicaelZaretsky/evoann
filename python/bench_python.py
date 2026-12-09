#!/usr/bin/env python3
"""
Python Ecosystem Benchmark for EvoANN:
Compares EvoANN (FastScan1b + Gen-2 Bit-Plane Cascaded RaBitQ4b) vs:
  - NumPy exact single-query GEMV (`db @ q` + `argpartition`)
  - NumPy exact batched GEMM (`qs @ db.T` + `argpartition`)
  - SciPy `spatial.distance.cdist`
  - EvoANN Exact-AVX2 (`evoann.exact_search`)
on REAL official Fashion-MNIST 784D (60,000 x 784D, 250 test queries)
with thermal-clean interleaved rounds! Saves `docs/python_bench.json`.
"""

import json
import statistics
import struct
import time
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
import evoann
from evoann import EvoIndex, exact_search, compute_recall

ROOT = Path(__file__).resolve().parent.parent


def load_evovec(path: Path):
    with path.open("rb") as f:
        magic, ver, n_train, n_test, d, gt_k = struct.unpack("<6I", f.read(24))
        assert magic == 0x43455645
        train = np.fromfile(f, dtype=np.float32, count=n_train * d).reshape(n_train, d)
        test = np.fromfile(f, dtype=np.float32, count=n_test * d).reshape(n_test, d)
        gt = np.fromfile(f, dtype=np.int32, count=n_test * gt_k).reshape(n_test, gt_k)
    return train, test, gt


def numpy_exact_single(db: np.ndarray, db_norm2: np.ndarray, qs: np.ndarray, k: int) -> np.ndarray:
    nq = qs.shape[0]
    out = np.empty((nq, k), dtype=np.int32)
    for i in range(nq):
        q = qs[i]
        d2 = db_norm2 - 2.0 * (db @ q) + float(np.dot(q, q))
        part = np.argpartition(d2, k)[:k]
        out[i] = part[np.argsort(d2[part])]
    return out


def numpy_exact_batch(db: np.ndarray, db_norm2: np.ndarray, qs: np.ndarray, k: int) -> np.ndarray:
    q_norm2 = np.sum(qs * qs, axis=1, keepdims=True)
    d2 = q_norm2 + db_norm2[None, :] - 2.0 * (qs @ db.T)
    part = np.argpartition(d2, k, axis=1)[:, :k]
    rows = np.arange(qs.shape[0])[:, None]
    order = np.argsort(d2[rows, part], axis=1)
    return part[rows, order]


def scipy_cdist_single(db: np.ndarray, qs: np.ndarray, k: int) -> np.ndarray:
    nq = qs.shape[0]
    out = np.empty((nq, k), dtype=np.int32)
    for i in range(nq):
        d2 = cdist(qs[i:i + 1], db, metric="sqeuclidean")[0]
        part = np.argpartition(d2, k)[:k]
        out[i] = part[np.argsort(d2[part])]
    return out


def main():
    fmnist = ROOT / "data" / "fashion_mnist.evovec"
    train, test, gt = load_evovec(fmnist)
    n, d = train.shape
    nq_fast = 1000
    nq_slow = 100
    k = 10
    raw_mb = train.nbytes / 1048576.0
    db_norm2 = np.sum(train * train, axis=1)

    print(f"=== EvoANN Python Ecosystem Benchmark: REAL Fashion-MNIST 784D (N={n:,}, D={d}, Raw={raw_mb:.1f} MB) ===")
    idx_fs = EvoIndex(train, mode="fastscan1b", metric="l2", nlist=128, keep_raw_copy=False)
    idx_rq4 = EvoIndex(train, mode="rabitq4b", metric="l2", nlist=128)

    tasks = [
        ("SciPy cdist (sqeuclidean)", lambda: scipy_cdist_single(train, test[:nq_slow], k), nq_slow, raw_mb, raw_mb),
        ("NumPy exact (single-query)", lambda: numpy_exact_single(train, db_norm2, test[:nq_slow], k), nq_slow, raw_mb, raw_mb),
        ("NumPy exact (batched BLAS)", lambda: numpy_exact_batch(train, db_norm2, test[:nq_slow], k), nq_slow, raw_mb, raw_mb),
        ("EvoANN Exact-AVX2", lambda: exact_search(train, test[:nq_slow], k)[0], nq_slow, raw_mb, raw_mb),
        ("EvoANN FastScan1b p8 (R200)", lambda: idx_fs.search(test[:nq_fast], k=k, nprobe=8, rerank_top=200, raw_vectors=train)[0], nq_fast, idx_fs.index_bytes / 1048576.0, (idx_fs.index_bytes + train.nbytes) / 1048576.0),
        ("EvoANN RaBitQ4b p4 (0-rerank)", lambda: idx_rq4.search(test[:nq_fast], k=k, nprobe=4)[0], nq_fast, idx_rq4.index_bytes / 1048576.0, idx_rq4.total_bytes / 1048576.0),
        ("EvoANN RaBitQ4b p8 (0-rerank)", lambda: idx_rq4.search(test[:nq_fast], k=k, nprobe=8)[0], nq_fast, idx_rq4.index_bytes / 1048576.0, idx_rq4.total_bytes / 1048576.0),
        ("EvoANN FastScan1b p8 (0-rerank)", lambda: idx_fs.search(test[:nq_fast], k=k, nprobe=8, rerank_top=0)[0], nq_fast, idx_fs.index_bytes / 1048576.0, idx_fs.index_bytes / 1048576.0),
    ]

    # Warmup
    for _, fn, _, _, _ in tasks:
        fn()
    time.sleep(0.15)

    times = {name: [] for name, *_ in tasks}
    recalls = {}
    rounds = 3
    for r in range(rounds):
        for name, fn, nq_used, _, _ in tasks:
            time.sleep(0.12)
            t0 = time.perf_counter()
            ids = fn()
            dt = time.perf_counter() - t0
            times[name].append(dt)
            if r == 0:
                recalls[name] = compute_recall(ids, gt[:nq_used], k=k)

    results = []
    for name, _, nq_used, idx_mb, tot_mb in tasks:
        med = statistics.median(times[name])
        qps = nq_used / med
        lat_ms = (med * 1000.0) / nq_used
        rec = recalls[name]
        results.append({
            "name": name,
            "nq": nq_used,
            "recall10": round(rec, 5),
            "qps_med": round(qps, 2),
            "lat_ms_med": round(lat_ms, 4),
            "index_mb": round(idx_mb, 2),
            "total_mb": round(tot_mb, 2),
        })
        print(f"  {name:32s} | R@10={rec*100:6.2f}% | QPS={qps:8.1f} ({lat_ms:6.3f} ms/q) | Idx={idx_mb:5.1f} MB | Tot={tot_mb:5.1f} MB")

    out_path = ROOT / "docs" / "python_bench.json"
    out_path.write_text(json.dumps({
        "dataset": "Fashion-MNIST 784D (60,000 x 784D, Official ANN-Benchmarks)",
        "raw_float32_mb": round(raw_mb, 2),
        "results": results,
    }, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {out_path}")


if __name__ == "__main__":
    main()
