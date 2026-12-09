"""
EvoANN — Ultra-Compact AVX2 RaBitQ Vector Search Engine for Local AI & RAG.

Implements:
  - Engine A (`mode="fastscan1b"`): IVF + 3-round FWHT orthogonal rotation +
    32-wide AVX2 `pshufb` FastScan 1-bit RaBitQ (SIGMOD 2024) with optional exact
    top-R reranking (~16x-27x smaller in-RAM quantized index).
  - Engine B (`mode="rabitq4b"`): IVF + 3-round FWHT + Extended 4-bit RaBitQ
    (SIGMOD 2025) with 4-way AVX2 `maddubs` scoring and ZERO float32 vectors in RAM
    (~6.4x-7.7x smaller total RAM, 95%-99% Recall@10 purely from 4-bit codes!).
"""

from __future__ import annotations

import ctypes
import os
import sys
import threading
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

__version__ = "1.1.0"
__all__ = ["EvoIndex", "exact_search", "compute_recall", "MODE_FASTSCAN1B", "MODE_RABITQ4B"]

MODE_FASTSCAN1B = 0
MODE_RABITQ4B = 1
METRIC_L2 = 0
METRIC_COSINE = 1


def _load_lib() -> ctypes.CDLL:
    here = Path(__file__).resolve().parent
    names = ["evoann.dll"] if sys.platform == "win32" else ["libevoann.so", "libevoann.dylib"]
    candidates = [here / n for n in names] + [here.parent.parent / "build" / n for n in names]
    for p in candidates:
        if p.exists():
            lib = ctypes.CDLL(str(p))
            _configure_lib(lib)
            return lib
    raise RuntimeError(
        f"EvoANN native library not found (searched {[str(c) for c in candidates]}). "
        "Run build.ps1 to compile evoann.dll."
    )


def _configure_lib(lib: ctypes.CDLL) -> None:
    c_f32p = ctypes.POINTER(ctypes.c_float)
    c_u32p = ctypes.POINTER(ctypes.c_uint32)

    lib.evoann_version.argtypes = []
    lib.evoann_version.restype = ctypes.c_char_p

    lib.evoann_create.argtypes = [
        c_f32p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
    ]
    lib.evoann_create.restype = ctypes.c_void_p

    lib.evoann_destroy.argtypes = [ctypes.c_void_p]
    lib.evoann_destroy.restype = None

    lib.evoann_index_bytes.argtypes = [ctypes.c_void_p]
    lib.evoann_index_bytes.restype = ctypes.c_uint64

    lib.evoann_total_bytes.argtypes = [ctypes.c_void_p]
    lib.evoann_total_bytes.restype = ctypes.c_uint64

    lib.evoann_search_batch.argtypes = [
        ctypes.c_void_p, c_f32p, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, c_f32p, c_u32p, c_f32p,
    ]
    lib.evoann_search_batch.restype = None

    lib.evoann_exact_batch.argtypes = [
        c_f32p, ctypes.c_uint32, ctypes.c_uint32,
        c_f32p, ctypes.c_uint32, ctypes.c_uint32, c_u32p, c_f32p,
    ]
    lib.evoann_exact_batch.restype = None


_LIB: Optional[ctypes.CDLL] = None
_LIB_LOCK = threading.Lock()


def _lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        with _LIB_LOCK:
            if _LIB is None:
                _LIB = _load_lib()
    return _LIB


def _as_f32_2d(arr: np.ndarray, name: str = "array", check_finite: bool = True) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 1:
        a = a[None, :]
    if a.ndim != 2:
        raise ValueError(f"{name} must be 1D or 2D, got shape {a.shape}")
    if check_finite and a.size > 0 and not bool(np.all(np.isfinite(a))):
        raise ValueError(f"{name} must contain only finite float32 values (no NaN/Inf)")
    return np.ascontiguousarray(a, dtype=np.float32)


class EvoIndex:
    """Drop-in ultra-compact AVX2 RaBitQ vector index for NumPy embeddings."""

    def __init__(
        self,
        vectors: np.ndarray,
        mode: str = "rabitq4b",
        metric: str = "l2",
        nlist: Optional[int] = None,
        keep_raw_copy: bool = False,
        seed: int = 20260405,
    ) -> None:
        db = _as_f32_2d(vectors, "vectors")
        n, d = db.shape
        if n == 0 or d == 0:
            raise ValueError("vectors must be non-empty")

        mode_l = mode.lower()
        if mode_l in ("fastscan1b", "1bit", "fastscan", "a"):
            self._mode = MODE_FASTSCAN1B
            self.mode = "fastscan1b"
        elif mode_l in ("rabitq4b", "4bit", "rabitq4", "b"):
            self._mode = MODE_RABITQ4B
            self.mode = "rabitq4b"
        else:
            raise ValueError(f"Unknown mode {mode!r}; expected 'fastscan1b' or 'rabitq4b'")

        metric_l = metric.lower()
        if metric_l in ("l2", "euclidean"):
            self._metric = METRIC_L2
            self.metric = "l2"
        elif metric_l in ("cosine", "cos", "ip"):
            self._metric = METRIC_COSINE
            self.metric = "cosine"
        else:
            raise ValueError(f"Unknown metric {metric!r}; expected 'l2' or 'cosine'")

        if nlist is None:
            # Sensible sqrt(N) heuristic clamped to [1, 1024]
            nlist = max(1, min(1024, int(round((n ** 0.5) / 2.0))))
            if n < 256:
                nlist = 1
        nlist = max(1, min(int(nlist), n))

        self.n = n
        self.d = d
        self.nlist = nlist
        self._handle = _lib().evoann_create(
            db.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_uint32(n),
            ctypes.c_uint32(d),
            ctypes.c_uint32(nlist),
            ctypes.c_int(self._mode),
            ctypes.c_int(self._metric),
            ctypes.c_int(1 if keep_raw_copy else 0),
            ctypes.c_uint64(seed),
        )
        if not self._handle:
            raise MemoryError("Failed to build EvoANN native index")

    @property
    def index_bytes(self) -> int:
        """Pure quantized index memory in bytes (excluding optional float32 raw vectors)."""
        return int(_lib().evoann_index_bytes(self._handle)) if self._handle else 0

    @property
    def total_bytes(self) -> int:
        """Total memory owned by the index in bytes (including raw copy if keep_raw_copy=True)."""
        return int(_lib().evoann_total_bytes(self._handle)) if self._handle else 0

    def search(
        self,
        queries: np.ndarray,
        k: int = 10,
        nprobe: Optional[int] = None,
        rerank_top: int = 0,
        raw_vectors: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Search k nearest neighbors for 1D or 2D float32 query array.

        Returns (ids, distances) with shapes (nq, k) for 2D input or (k,) for 1D input.
        """
        if not self._handle:
            raise RuntimeError("Index has been closed")
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")
        single = (np.asarray(queries).ndim == 1)
        q = _as_f32_2d(queries, "queries")
        if q.shape[1] != self.d:
            raise ValueError(f"Query dim {q.shape[1]} != index dim {self.d}")
        nq = q.shape[0]
        if nprobe is None:
            nprobe = max(1, min(self.nlist, max(16, self.nlist // 8)))

        raw_ptr = ctypes.POINTER(ctypes.c_float)()
        raw_keep = None
        if raw_vectors is not None and rerank_top > 0:
            raw_keep = _as_f32_2d(raw_vectors, "raw_vectors", check_finite=False)
            if raw_keep.shape != (self.n, self.d):
                raise ValueError(f"raw_vectors shape {raw_keep.shape} != ({self.n}, {self.d})")
            raw_ptr = raw_keep.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        ids = np.empty((nq, k), dtype=np.uint32)
        dists = np.empty((nq, k), dtype=np.float32)
        _lib().evoann_search_batch(
            self._handle,
            q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_uint32(nq),
            ctypes.c_uint32(k),
            ctypes.c_uint32(nprobe),
            ctypes.c_uint32(rerank_top),
            raw_ptr,
            ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            dists.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if single:
            return ids[0], dists[0]
        return ids, dists

    def close(self) -> None:
        if getattr(self, "_handle", None):
            _lib().evoann_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def __repr__(self) -> str:
        return (
            f"EvoIndex(mode={self.mode!r}, metric={self.metric!r}, "
            f"n={self.n:,}, d={self.d}, nlist={self.nlist}, "
            f"index_mb={self.index_bytes / 1048576:.2f})"
        )


def exact_search(vectors: np.ndarray, queries: np.ndarray, k: int = 10) -> Tuple[np.ndarray, np.ndarray]:
    """Exact AVX2+FMA squared-L2 brute-force top-k search."""
    db = _as_f32_2d(vectors, "vectors")
    single = (np.asarray(queries).ndim == 1)
    q = _as_f32_2d(queries, "queries")
    if db.shape[1] != q.shape[1]:
        raise ValueError("Dimension mismatch between vectors and queries")
    ids = np.empty((q.shape[0], k), dtype=np.uint32)
    dists = np.empty((q.shape[0], k), dtype=np.float32)
    _lib().evoann_exact_batch(
        db.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_uint32(db.shape[0]),
        ctypes.c_uint32(db.shape[1]),
        q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_uint32(q.shape[0]),
        ctypes.c_uint32(k),
        ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        dists.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    if single:
        return ids[0], dists[0]
    return ids, dists


def compute_recall(pred_ids: np.ndarray, gt_ids: np.ndarray, k: Optional[int] = None) -> float:
    """Compute exact Recall@k against ground-truth integer neighbor matrix."""
    p = np.asarray(pred_ids)
    g = np.asarray(gt_ids)
    if k is None:
        k = min(p.shape[1], g.shape[1])
    hits = 0
    for i in range(p.shape[0]):
        hits += len(set(int(x) for x in p[i, :k]) & set(int(x) for x in g[i, :k]))
    return hits / float(p.shape[0] * k)
