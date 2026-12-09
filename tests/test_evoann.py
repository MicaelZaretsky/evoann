#!/usr/bin/env python3
"""Comprehensive verification & edge-case test suite for EvoANN."""

from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import evoann  # noqa: E402
from evoann import EvoIndex, exact_search, compute_recall  # noqa: E402


def test_c_oracle():
    exe_name = "evoann_verify.exe" if sys.platform == "win32" else "evoann_verify"
    exe = ROOT / "build" / exe_name
    assert exe.exists(), f"Missing {exe}; run `make` (Linux/macOS) or `build.ps1` (Windows) first"
    res = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
    print(res.stdout.strip())
    assert res.returncode == 0, f"C oracle failed:\n{res.stdout}\n{res.stderr}"


def _make_structured_data(rng, n, nq, d, n_modes=32, rank=24):
    basis = rng.standard_normal((rank, d), dtype=np.float32) / np.sqrt(rank)
    centers = rng.standard_normal((n_modes, d), dtype=np.float32) * 0.9
    db = (
        centers[rng.integers(0, n_modes, size=n)]
        + rng.standard_normal((n, rank), dtype=np.float32) @ basis
        + rng.standard_normal((n, d), dtype=np.float32) * 0.12
    ).astype(np.float32)
    qs = (
        centers[rng.integers(0, n_modes, size=nq)]
        + rng.standard_normal((nq, rank), dtype=np.float32) @ basis
        + rng.standard_normal((nq, d), dtype=np.float32) * 0.12
    ).astype(np.float32)
    return db, qs


def test_python_l2_and_compression():
    rng = np.random.default_rng(42)
    n, d, nq, k = 8000, 384, 80, 10
    db, qs = _make_structured_data(rng, n, nq, d, n_modes=32, rank=24)

    gt_ids, _ = exact_search(db, qs, k=k)

    # Engine A: FastScan 1-bit (with optional rerank)
    idx_fs = EvoIndex(db, mode="fastscan1b", metric="l2", nlist=64, keep_raw_copy=False)
    ids_0r, _ = idx_fs.search(qs, k=k, nprobe=16, rerank_top=0)
    ids_rr, _ = idx_fs.search(qs, k=k, nprobe=16, rerank_top=150, raw_vectors=db)
    r_fs_0r = compute_recall(ids_0r, gt_ids)
    r_fs_rr = compute_recall(ids_rr, gt_ids)
    raw_bytes = db.nbytes
    assert idx_fs.index_bytes < raw_bytes / 14.0, f"Expected >14x compression, got {raw_bytes / idx_fs.index_bytes:.1f}x"
    assert r_fs_rr >= 0.96, f"FastScan1b+R recall too low: {r_fs_rr:.4f}"

    # Engine B: Gen-2 Bit-Plane Cascaded RaBitQ 4-bit (ZERO float32 vectors!)
    idx_rq4 = EvoIndex(db, mode="rabitq4b", metric="l2", nlist=64)
    ids_rq4, _ = idx_rq4.search(qs, k=k, nprobe=16)
    r_rq4 = compute_recall(ids_rq4, gt_ids)
    assert idx_rq4.total_bytes < raw_bytes / 6.0, f"Expected >6x RAM saving, got {raw_bytes / idx_rq4.total_bytes:.1f}x"
    assert r_rq4 >= 0.95, f"RaBitQ4b (0-rerank) recall too low: {r_rq4:.4f}"

    print(
        f"[PASS] Python L2 384D: FastScan1b idx={raw_bytes/idx_fs.index_bytes:.1f}x smaller "
        f"(R@10 0R={r_fs_0r:.3f}, R150={r_fs_rr:.3f}) | "
        f"RaBitQ4b total={raw_bytes/idx_rq4.total_bytes:.1f}x smaller (R@10 0R={r_rq4:.3f})"
    )


def test_python_cosine_rag():
    rng = np.random.default_rng(777)
    n, d, nq, k = 6000, 768, 50, 10
    db, qs = _make_structured_data(rng, n, nq, d, n_modes=24, rank=24)
    # Arbitrary vector norms to test true cosine invariance!
    db *= rng.uniform(0.2, 5.0, size=(n, 1)).astype(np.float32)
    qs *= rng.uniform(0.2, 5.0, size=(nq, 1)).astype(np.float32)

    db_norm = db / (np.linalg.norm(db, axis=1, keepdims=True) + 1e-12)
    qs_norm = qs / (np.linalg.norm(qs, axis=1, keepdims=True) + 1e-12)
    gt_ids = np.argsort(-(qs_norm @ db_norm.T), axis=1)[:, :k]

    idx_rq4 = EvoIndex(db, mode="rabitq4b", metric="cosine", nlist=48)
    ids, dists = idx_rq4.search(qs, k=k, nprobe=16)
    rec = compute_recall(ids, gt_ids)
    assert rec >= 0.95, f"Cosine RaBitQ4b recall too low: {rec:.4f}"
    assert np.all(np.isfinite(dists))

    # Also test 1D query + FastScan1b with keep_raw_copy=True
    idx_fs = EvoIndex(db, mode="fastscan1b", metric="cosine", nlist=48, keep_raw_copy=True)
    id1, dist1 = idx_fs.search(qs[0], k=k, nprobe=16, rerank_top=100)
    assert id1.shape == (k,) and dist1.shape == (k,)
    assert int(gt_ids[0, 0]) in set(int(x) for x in id1[:3])
    print(f"[PASS] Python Cosine 768D (variable norms): RaBitQ4b R@10={rec:.3f}, 1D FastScan+R OK")


def test_corner_cases():
    # Partial block (<32), odd dim (73), zero vectors, duplicates, k > n
    db = np.zeros((17, 73), dtype=np.float32)
    db[5] = np.arange(73, dtype=np.float32) * 0.02
    db[6] = db[5]  # duplicate
    q = db[5].copy()
    for mode in ("fastscan1b", "rabitq4b"):
        idx = EvoIndex(db, mode=mode, metric="l2", nlist=4, keep_raw_copy=(mode == "fastscan1b"))
        ids, dists = idx.search(q, k=25, nprobe=4, rerank_top=17 if mode == "fastscan1b" else 0)
        assert ids.shape == (25,)
        assert int(ids[0]) in (5, 6) and int(ids[1]) in (5, 6)
        assert np.all(np.isfinite(dists[:17]))
        assert np.all(ids[17:] == np.uint32(0xFFFFFFFF))
        assert np.all(np.isinf(dists[17:]))
    print("[PASS] Python corner cases (zeros, duplicates, n=17<32, odd D=73, k=25>n)")


def test_multithreaded_concurrent_search():
    rng = np.random.default_rng(2026)
    db, qs = _make_structured_data(rng, 5000, 64, 384, n_modes=24, rank=24)
    for mode in ("rabitq4b", "fastscan1b"):
        idx = EvoIndex(db, mode=mode, metric="l2", nlist=48, keep_raw_copy=(mode == "fastscan1b"))
        ref_ids, ref_dists = idx.search(qs, k=10, nprobe=12, rerank_top=80 if mode == "fastscan1b" else 0)

        def worker(chunk_i):
            sl = slice(chunk_i * 16, (chunk_i + 1) * 16)
            ids, dists = idx.search(qs[sl], k=10, nprobe=12, rerank_top=80 if mode == "fastscan1b" else 0)
            return np.array_equal(ids, ref_ids[sl]) and np.array_equal(dists, ref_dists[sl])

        with ThreadPoolExecutor(max_workers=4) as pool:
            ok = list(pool.map(worker, range(4)))
        assert all(ok), f"Concurrent search race detected in mode={mode}"
    print("[PASS] Multi-threaded concurrent search (4 threads, bit-exact deterministic across both modes)")


def test_nan_inf_and_invalid_inputs():
    db = np.ones((64, 128), dtype=np.float32)
    db_nan = db.copy()
    db_nan[3, 7] = np.nan
    db_inf = db.copy()
    db_inf[5, 2] = np.inf
    for bad in (db_nan, db_inf):
        raised = False
        try:
            EvoIndex(bad, mode="rabitq4b")
        except ValueError:
            raised = True
        assert raised, "Expected ValueError on NaN/Inf index vectors"

    idx = EvoIndex(db, mode="rabitq4b", nlist=4)
    q_nan = np.ones(128, dtype=np.float32)
    q_nan[10] = np.nan
    for call in (lambda: idx.search(q_nan, k=5), lambda: idx.search(db[0], k=0)):
        raised = False
        try:
            call()
        except ValueError:
            raised = True
        assert raised, "Expected ValueError on NaN query or k<=0"
    print("[PASS] NaN/Inf and invalid input guards (build & search)")


if __name__ == "__main__":
    test_c_oracle()
    test_python_l2_and_compression()
    test_python_cosine_rag()
    test_corner_cases()
    test_multithreaded_concurrent_search()
    test_nan_inf_and_invalid_inputs()
    print("ALL 6/6 EVOANN TESTS PASSED!")
