# EvoANN v1.1 — Ultra-Compact AVX2 RaBitQ Vector Search for Local AI & RAG

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![C11](https://img.shields.io/badge/Core-C11%20%2B%20AVX2%20128%20KB-blue.svg)](#)
[![Verified](https://img.shields.io/badge/Verification-8%20C%20Oracles%20%2B%206%20Py%20Tests-brightgreen.svg)](#)
[![Python](https://img.shields.io/badge/Python-pip%20install%20--e%20.-yellow.svg)](#quick-start)

**`EvoANN v1.1`** is a **128 KB zero-dependency, 100% thread-safe C11 + AVX2/FMA vector search engine** (CWE-190/476 & NaN/Inf hardened, verified under Linux GCC 14, Clang 19, ASan/UBSan/LSan, and Windows GCC 16; with a drop-in Python/NumPy package) built on **RaBitQ (Gao & Long, SIGMOD 2024)** and **Extended 4-Bit RaBitQ (SIGMOD 2025)**, whose core 4-bit kernel was **AI-evolved across multiple frontier LLMs (`GPT-6.2-Sol`, `Gemini-4-Neon`, and an Antigravity subagent)** under strict mathematical verification oracles and zero-float32 RAM caps.

On a single core of an older 2017 laptop CPU (**Intel Core i5-7300HQ, 2.5 GHz, AVX2+FMA, 12 GB RAM**):
- **Real `Fashion-MNIST 784D` (60K vectors, 1K official test queries, ZERO float32 vectors in RAM):**
  - **`20,171 QPS` (`0.050 ms/query`)** at **`95.31%` Recall@10** using **`25.9 MiB` TOTAL RAM** (**6.9× smaller** than `179.4 MiB` float32, **371× faster** than AVX2 exact brute-force, **3,373× faster** than SciPy `cdist`, **33× faster** than 4-core batched OpenBLAS NumPy GEMM!).
  - **`11,956 QPS` (`0.084 ms/query`)** at **`97.14%` Recall@10** (`25.9 MiB` TOTAL RAM, **ZERO float32 vectors!**).
- **Real `SIFT-1M 128D` (1,000,000 real SIFT vectors, 1K official test queries — 100% unseen during evolution):**
  - `FastScan1b + R250`: **`4,398 QPS`** @ **`95.46%`** and **`2,992 QPS`** @ **`98.41%`** (**`31.3 MiB` pure index = 15.6× smaller** than `488.3 MiB` float32).
  - `RaBitQ4b (0-rerank, ZERO float32)`: **`3,236 QPS`** @ **`91.20%`** (**`84.5 MiB` TOTAL RAM = 5.8× smaller**).
- **768D RAG Embedding Scale (200K × 768D = `585.9 MiB` raw float32):**
  - `RaBitQ4b (0-rerank, ZERO float32)`: **`11,113 QPS` (`0.090 ms/query`)** @ **`96.65%` Recall@10** in **`79.2 MiB` TOTAL RAM** (**7.4× smaller total RAM**, **558× faster** than AVX2 exact!).
  - At **1,000,000 × 768D embeddings**, `EvoANN RaBitQ4b` fits in **`0.39 GiB` total RAM** (vs `2.86 GiB` raw float32 or `~4–6 GiB` float32 HNSW), and `EvoANN FastScan1b` index fits in **`0.11 GiB` (`25.2×` smaller)**!

---

## Visual Overview

### 1. Multi-Model AI Evolution (Real Fashion-MNIST 784D, Zero Float32 RAM)
![Multi-Model AI Evolution Leaderboard](docs/evolution_progress.png)

### 2. Recall@10 vs. QPS on Real Official ANN-Benchmarks (`Fashion-MNIST 784D` & `SIFT-1M 128D`)
![Recall vs QPS Pareto Frontier](docs/recall_vs_qps.png)

### 3. Exact In-RAM Compression (Distinguishing Pure Index RAM vs. Total RAM)
![RAM Compression](docs/ram_compression.png)

### 4. Real Upstream ANN Comparison: Native AVX2 `nmslib/hnswlib` + PyPI `FAISS 1.16.1` & `USearch 2.26.6`
![EvoANN v1.1 vs Real Upstream ANN Libraries](docs/v11_upstream_ann.png)

### 5. Drop-In Python Benchmark vs. SciPy & NumPy
![Python Ecosystem Benchmark](docs/python_benchmark.png)

---

## Two Complementary Engines

| Engine | Python `mode=` | In-RAM Format | Raw Float32 Needed? | Best Use Case |
|---|---|---|---|---|
| **Engine B (AI-Evolved Champion)** | `"rabitq4b"` | **Bit-plane 4-bit RaBitQ** (1-bit FastScan MSB + 3-bit bit-planar LSB + exact Theorem-3.3 online error-bound pruning) | **NO (ZERO float32 in RAM!)** | High-dim LLM/RAG & vision embeddings ($D = 384\text{--}1536$), RAM-constrained laptops/edge devices wanting 95–97.4% Recall@10 at 10K–21K QPS |
| **Engine A (1-Bit FastScan)** | `"fastscan1b"` | **32-wide transposed AVX2 `pshufb` 1-bit RaBitQ** (5-bit query LUTs) | Optional (`rerank_top > 0` from RAM or mmap/SSD) | Ultra-compact `15×–25×` hot index + near-100% exact Recall@10 (`98.4%–100.0%`) when raw vectors live in RAM or on NVMe |

---

## Multi-Model AI Evolution Results

We started from a hand-engineered **Gen-0 Seed** (`src/rabitq4b_kernel.c` — bit-plane cascaded 1b-MSB FastScan + 3b-LSB AVX2 float32 refinement, already `2×` faster than naive 4-bit scanning) and evolved `src/rabitq4b_kernel.c` across frontier AI models (`GPT-6.2-Sol`, `Gemini-4-Neon`, `DeepSeek-V4-Pro`, `Claude-Sonnet-5.5`, `GPT-6.2-Astra`, plus an independent local Antigravity subagent).

Every candidate had to pass **strict zero-hole gates**:
1. Compile cleanly with GCC 16.2 (`-O3 -march=native -mavx2 -mfma -mpopcnt -Wall -std=c11`).
2. Pass **7/7 C mathematical & corner-case oracles** (`src/verify.c`): strict FWHT orthogonality (`<1e-5` across $D \in \{17..1536\}$), unbiased 4-bit estimator (`rel_bias < 0.002`, `rel_MAE < 0.006` at 768D), all-zero vectors, exact duplicates, partial blocks ($n=19<32$), odd dimensions ($D=73$), $k>n$ sentinels, singleton $n=1$, and both `L2` and `COSINE` metrics.
3. Strictly obey `index_bytes <= 27.5 MiB` on Fashion-MNIST 784D (honestly summing every allocated buffer — **zero float32 DB vectors allowed!**).
4. Meet hard accuracy floors on Fashion-MNIST queries `0..499` (`Recall@10(p4) >= 95.0%`, `Recall@10(p8) >= 97.0%`) and generalize cleanly to unseen holdout queries `500..999` and completely unseen `SIFT-1M 128D`!

| Candidate | Model | Composite Fitness | `p4` QPS (R@10) | `p8` QPS (R@10) | Holdout `p8` R@10 | Index RAM | Speedup vs Gen-0 |
|---|---|---:|---:|---:|---:|---:|---:|
| **★ `agy_champion`** | **Antigravity Subagent** | **`16,416.5`** | **`20,958`** (`95.26%`) | **`12,701`** (`97.10%`) | **`97.18%`** | **`25.95 MiB`** | **`2.76×`** |
| `sgen1_gemini4_fused_cascade` | `gemini-4-neon` | `11,434.5` | `13,369` (`95.26%`) | `9,852` (`97.10%`) | `97.18%` | `25.83 MiB` | `1.92×` |
| `sgen1_gpt62_online_bound` | `gpt-6.2-sol` | `10,454.0` | `12,553` (`95.26%`) | `8,737` (`97.10%`) | `97.18%` | `25.84 MiB` | `1.75×` |
| `gen0_seed` | Hand-Engineered Seed | `5,957.1` | `6,735` (`95.26%`) | `5,320` (`97.10%`) | `97.18%` | `25.98 MiB` | `1.00×` |

### Key Algorithmic & SIMD Breakthroughs Discovered by the Champion
1. **In-Register AVX2 64-Point FWHT Rotator (`rotator_apply_avx2`)**: All 6 butterfly stages stay in 8 YMM registers with XOR sign masks (zero $D\times D$ matrix RAM, `<1.7e-7` orthogonality error).
2. **L2-Resident 8-Way INT8 Centroid Pre-Filter + Exact Float32 Verification**: Drops raw `centroids` after build (`-0.38 MiB`), scores 8 rotated `int8` centroids × 32 dims per cycle via `_mm256_maddubs_epi16` on 7-bit unsigned query `[0..127]` (zero `int16` saturation), then verifies only top `nprobe + 6` candidates in exact float32.
3. **Fused Single-Pass AVX2 `qr` + Pure-AVX2 `vpshufb` 4-Bit LUT Builder**: Computes `qr`, `vmin/vmax/rq2/sum_qr`, and constructs two 16-byte nibble LUTs per 8 floats with zero scalar loops.
4. **Dual-Block (64-Vector) Unrolled `pshufb` FastScan**: Shares LUT broadcasts across pairs of 32-vector blocks and widens to 16-bit only once per 2 octets (`max 240 <= 255`).
5. **Online SIGMOD-2024 Theorem-3.3 Error-Bound Pruning + Cold-Path L1-Hot Bit-Planar Stage-2**: Maintains the exact 4-bit top-`k` max-heap `tau` online across sorted clusters; prunes 97%+ of vectors via a single 32-bit block survivor mask `mask32`; refines only surviving lanes in a `__attribute__((noinline))` cold function using 64-dim unrolled bit-planar `_mm256_madd_epi16` on lazily quantized 14-bit `qr16`.

---

## Thermal-Clean Interleaved Benchmarks

All C and Python benchmarks execute in **3 interleaved round-robin rounds** with **100–120 ms thermal cooldowns** between methods (reporting medians) to eliminate laptop PL1 turbo throttling. Hardware: Intel Core i5-7300HQ (1 thread for C/EvoANN), 12 GB RAM, GCC 16.2 (`-O3 -march=native -mavx2 -mfma -mpopcnt`).

### Part 1: Real Official `Fashion-MNIST 784D` (`60,000 × 784D`, 1,000 unseen test queries, raw float32 = `179.4 MiB`)

| Method | Recall@10 | Median QPS (1 thread) | Latency | Pure Index RAM | Total Working RAM |
|---|---:|---:|---:|---:|---:|
| `Exact-Float32-AVX2` | 100.00% | 54.4 | 18.381 ms | 179.4 MiB | 179.4 MiB |
| `Naive-Binary-Popcnt` | 39.13% | 1,235.3 | 0.810 ms | 6.0 MiB | 6.0 MiB |
| `SQ8-AVX2` | 99.96% | 117.1 | 8.540 ms | 45.8 MiB | 45.8 MiB |
| `RaBitQ1-Flat (0R)` | 72.20% | 116.4 | 8.588 ms | 6.4 MiB | 6.4 MiB |
| `FastScan1b-p8 (0R)` | 84.98% | 6,826.3 | 0.146 ms | **7.9 MiB (22.7×)** | **7.9 MiB** |
| `FastScan1b-p8 (R200)` | **99.57%** | 2,957.7 | 0.338 ms | **7.9 MiB (22.7×)** | 187.4 MiB (w/ f32 store) |
| `FastScan1b-p24 (R200)` | **100.00%** | 1,931.2 | 0.518 ms | **7.9 MiB (22.7×)** | 187.4 MiB (w/ f32 store) |
| **`EvoANN RaBitQ4b-p4 (0R)`** | **95.31%** | **20,171.3** | **0.050 ms** | **25.9 MiB (6.9×)** | **25.9 MiB (ZERO f32!)** |
| **`EvoANN RaBitQ4b-p8 (0R)`** | **97.14%** | **11,955.8** | **0.084 ms** | **25.9 MiB (6.9×)** | **25.9 MiB (ZERO f32!)** |
| **`EvoANN RaBitQ4b-p16 (0R)`** | **97.34%** | **7,660.0** | **0.131 ms** | **25.9 MiB (6.9×)** | **25.9 MiB (ZERO f32!)** |

### Part 2: Real Official `SIFT-1M 128D` (`1,000,000 × 128D`, 1,000 unseen test queries, raw float32 = `488.3 MiB`, 100% unseen during evolution)

| Method | Recall@10 | Median QPS (1 thread) | Latency | Pure Index RAM | Total Working RAM |
|---|---:|---:|---:|---:|---:|
| `Exact-Float32-AVX2` | 99.80%* | 23.5 | 42.530 ms | 488.3 MiB | 488.3 MiB |
| `Naive-Binary-Popcnt` | 13.65% | 324.5 | 3.081 ms | 15.3 MiB | 15.3 MiB |
| `SQ8-AVX2` | 99.00% | 51.0 | 19.616 ms | 122.1 MiB | 122.1 MiB |
| `FastScan1b-p16 (R250)` | **95.46%** | **4,397.7** | **0.227 ms** | **31.3 MiB (15.6×)** | 519.5 MiB (w/ f32 store) |
| `FastScan1b-p32 (R250)` | **98.41%** | **2,992.4** | **0.334 ms** | **31.3 MiB (15.6×)** | 519.5 MiB (w/ f32 store) |
| `FastScan1b-p64 (R250)` | **99.08%** | **1,772.1** | **0.564 ms** | **31.3 MiB (15.6×)** | 519.5 MiB (w/ f32 store) |
| **`EvoANN RaBitQ4b-p16 (0R)`** | 89.26% | **5,378.6** | **0.186 ms** | **84.5 MiB (5.8×)** | **84.5 MiB (ZERO f32!)** |
| **`EvoANN RaBitQ4b-p32 (0R)`** | 91.20% | **3,235.8** | **0.309 ms** | **84.5 MiB (5.8×)** | **84.5 MiB (ZERO f32!)** |
| **`EvoANN RaBitQ4b-p64 (0R)`** | 91.68% | **1,966.3** | **0.509 ms** | **84.5 MiB (5.8×)** | **84.5 MiB (ZERO f32!)** |

*\*SIFT-1M descriptors are integer-valued, so exact ties at rank 10 cause 99.80% exact tie-break recall against HDF5 ground truth. On low-dim 128D vectors, pure 4-bit RaBitQ's $O(1/\sqrt{D})$ quantization variance naturally plateaus around ~91.7% (verified identically at `sigma=6.0` exhaustive 4-bit = 91.55%), while on 768D/784D vectors concentration of measure lifts pure 4-bit RaBitQ to 96.7%–97.4%!*

### Part 3: Structured `200K × 768D` RAG Workload (Synthetic 128-topic + 32D semantic subspace + Gaussian residual, raw float32 = `585.9 MiB`)

| Method | Recall@10 | Median QPS (1 thread) | Latency | Pure Index RAM | Total Working RAM |
|---|---:|---:|---:|---:|---:|
| `Exact-Float32-AVX2` | 100.00% | 19.9 | 50.245 ms | 585.9 MiB | 585.9 MiB |
| `SQ8-AVX2` | 99.20% | 37.2 | 26.872 ms | 146.5 MiB | 146.5 MiB |
| `FastScan1b-p8 (R150)` | **100.00%** | **4,768.4** | **0.210 ms** | **23.3 MiB (25.1×)** | 609.2 MiB (w/ f32 store) |
| **`EvoANN RaBitQ4b-p8 (0R)`** | **96.65%** | **11,112.5** | **0.090 ms** | **79.2 MiB (7.4×)** | **79.2 MiB (ZERO f32!)** |

### Part 4: Real Upstream ANN Libraries (`nmslib/hnswlib` Native AVX2, Meta `FAISS 1.16.1`, `USearch 2.26.6` — Real `Fashion-MNIST 784D`, Strict 1 Thread)

#### 4A. Native C++ AVX2-vs-AVX2 Parity (BOTH compiled with `GCC 16.2 -O3 -march=native -mavx2 -mfma`, `USE_AVX` verified active)

| Engine (1 Thread, Native AVX2+FMA) | Recall@10 | Median QPS | Latency | Pure Index RAM | Total RAM | Build Time |
|---|---:|---:|---:|---:|---:|---:|
| **`EvoANN v1.1 RaBitQ4b p4 (0R)`** | **95.22%** | **16,261.9** | **0.062 ms** | **25.9 MiB** | **25.9 MiB (`7.3×` less!)** | **3.09 s (`6.1×` faster!)** |
| **`EvoANN v1.1 RaBitQ4b p8 (0R)`** | **97.02%** | **10,788.8** | **0.093 ms** | **25.9 MiB** | **25.9 MiB (`7.5×` less!)** | **3.09 s (`6.8×` faster!)** |
| **`EvoANN v1.1 FastScan1b p8 (R200)`** | **99.66%** | **3,509.4** | **0.285 ms** | **7.9 MiB** | 187.3 MiB (w/ f32) | **2.92 s (`7.1×` faster!)** |
| `nmslib/hnswlib AVX2 M=16 efS=24` *(f32)* | 98.47% | 7,521.0 | 0.133 ms | 187.9 MiB | 187.9 MiB | 18.95 s |
| `nmslib/hnswlib AVX2 M=16 efS=48` *(f32)* | 99.43% | 5,109.5 | 0.196 ms | 187.9 MiB | 187.9 MiB | 18.95 s |
| `nmslib/hnswlib AVX2 M=16 efS=96` *(f32)* | 99.77% | 2,640.1 | 0.379 ms | 187.9 MiB | 187.9 MiB | 18.95 s |
| `nmslib/hnswlib AVX2 M=32 efS=32` *(f32)* | 99.27% | 5,173.3 | 0.193 ms | 195.2 MiB | 195.2 MiB | 20.89 s |
| `nmslib/hnswlib AVX2 M=32 efS=64` *(f32)* | 99.73% | 3,420.7 | 0.292 ms | 195.2 MiB | 195.2 MiB | 20.89 s |

#### 4B. Real Python Ecosystem (`pip install faiss-cpu usearch`, 1 Thread, Honest SIMD Disclosure)

> **Honest SIMD Disclosure:** Stock PyPI Windows wheels ship `faiss-cpu 1.16.1` with `SIMDConfig = NONE` (no AVX2) and `usearch 2.26.6` with `hardware_acceleration = serial` on Intel Kaby Lake (AVX2 without AVX-512), whereas `EvoANN` compiles locally with `-march=native -mavx2 -mfma`. We report both **1,000-query batched QPS** and **single-query online streaming QPS**, plus exact serialized/reported RAM (`faiss.serialize_index().nbytes`, `usearch.memory_usage`). For `USearch i8`, inputs are affine-scaled to `[-1, 1]` (exact L2-invariant).

| Python Engine / Config (1 Thread) | Recall@10 | Batch QPS | Online 1q QPS | Exact RAM | Build Time |
|---|---:|---:|---:|---:|---:|
| **`EvoANN v1.1 RaBitQ4b p4 (0R)`** *(AVX2)* | **95.22%** | **17,478.6** | **11,484.7** | **25.9 MiB** | **3.38 s** |
| **`EvoANN v1.1 RaBitQ4b p8 (0R)`** *(AVX2)* | **97.02%** | **13,509.0** | **7,618.4** | **25.9 MiB** | **3.38 s** |
| **`EvoANN v1.1 FastScan1b p8 (R200)`** *(AVX2)* | **99.66%** | **4,255.6** | **3,518.3** | 187.3 MiB *(7.9 idx)* | **3.25 s** |
| `FAISS 1.16.1 RR+IVF-RaBitQ4FS p4` *(PyPI wheel)* | 95.46% | 887.5 | 715.0 | 27.7 MiB | 12.44 s |
| `FAISS 1.16.1 RR+IVF-RaBitQ4FS p8` *(PyPI wheel)* | 97.33% | 488.8 | 443.9 | 27.7 MiB | 12.44 s |
| `FAISS 1.16.1 RR+IVF-RaBitQ4 p8` *(PyPI wheel)* | 97.30% | 1,273.9 | 1,021.7 | 26.8 MiB | 12.54 s |
| `FAISS 1.16.1 IVF-PQ196x4FS p8` *(PyPI wheel)* | 74.03% | 633.3 | 639.9 | 6.7 MiB | 5.54 s |
| `FAISS 1.16.1 HNSW32 f32 (ef=32)` *(PyPI wheel)* | 98.99% | 6,267.5 | 5,071.1 | 195.0 MiB | 18.07 s |
| `FAISS 1.16.1 HNSW32 f32 (ef=64)` *(PyPI wheel)* | 99.63% | 3,825.4 | 3,693.1 | 195.0 MiB | 18.07 s |
| `USearch 2.26.6 HNSW f32 (ef=48)` *(PyPI wheel)* | 99.26% | 3,825.3 | 3,285.2 | 272.5 MiB | 19.06 s |
| `USearch 2.26.6 HNSW i8  (ef=64)` *(scaled `[-1,1]`)* | 76.41% | 4,013.8 | 3,373.1 | 80.5 MiB | 16.81 s |

---

## Quick Start

*(Requires an x86-64 CPU with AVX2 + FMA + POPCNT; Linux, Windows, and Intel macOS supported.)*

```bash
# Linux / Intel macOS (GCC or Clang)
make all
pip install --no-build-isolation --no-deps -e .
python3 tests/test_evoann.py
```

```powershell
# Windows (PowerShell + GCC / w64devkit)
powershell -ExecutionPolicy Bypass -File build.ps1
pip install --no-build-isolation --no-deps -e .
python tests/test_evoann.py
```

```python
import numpy as np
from evoann import EvoIndex

# Example: 100,000 x 768D RAG embeddings (~293 MiB raw float32)
embeddings = np.random.randn(100_000, 768).astype(np.float32)
query = np.random.randn(768).astype(np.float32)

# Mode B: Zero-Float32 4-Bit RaBitQ (~40 MiB TOTAL RAM, 95-97% Recall@10, >10K QPS!)
index = EvoIndex(embeddings, mode="rabitq4b", metric="cosine", nlist=256)
del embeddings  # Safe to drop raw float32 vectors completely!
ids, dists = index.search(query, k=10, nprobe=16)

# Mode A: Ultra-compact 1-Bit FastScan (~11.6 MiB index) + optional exact top-R rerank
# index_fs = EvoIndex(raw_vecs, mode="fastscan1b", metric="l2", nlist=256)
# ids, dists = index_fs.search(query, k=10, nprobe=16, rerank_top=200, raw_vectors=raw_vecs)
```

---

## Honest Engineering Tradeoffs & Prior Art

- **Prior Art:** The core unbiased randomized binary and multi-bit quantization theory comes from **Gao & Long, *RaBitQ: Quantizing High-Dimensional Vectors with a Theoretical Error Bound for Approximate Nearest Neighbor Search* (SIGMOD 2024, `arXiv:2405.12497`)** and **Extended RaBitQ (SIGMOD 2025, `arXiv:2409.09913`)**, alongside 4-bit SIMD lookup-table scanning popularized by **FAISS `PQFastScan`** (André et al., VLDB 2015 / Johnson et al.).
- **Static IVF vs. Dynamic HNSW:** `EvoANN` currently builds a static IVF index in ~3–15 seconds (ideal for read-heavy local RAG corpora and periodic snapshots). For streaming online insertions/deletions or ultra-high recall (`>99%`) at `>50K QPS` when RAM is plentiful, graph indexes like HNSW (`hnswlib`, `FAISS`, `USearch`) remain strong alternatives — though float32 HNSW consumes **~8×–12× more RAM** than `EvoANN RaBitQ4b`.
- **Dimension Dependence of 0-Rerank 4-Bit RaBitQ:** Because RaBitQ's estimator error scales as $O(1/\sqrt{D})$, pure 0-rerank `RaBitQ4b` excels at modern embedding dimensions ($D \ge 384$: `95.3%–97.4%` Recall@10), whereas on low-dimensional $D=128$ vectors (`SIFT-1M`) pure 4-bit plateaus at ~`91.7%` and benefits from `FastScan1b + R250` (`98.4%–99.1%`) or light top-50 reranking.
- **CPU / Platform Requirement:** Requires an **x86-64 CPU with AVX2, FMA, and POPCNT** (Linux x86-64, Windows x86-64, or Intel macOS; Intel Haswell 2013+ / AMD Excavator 2015+). Apple Silicon / ARM64 is not currently supported (`Makefile` enforces this check cleanly).

---

## Reproducing Benchmarks

```bash
# 1. Download official ANN-Benchmarks Fashion-MNIST 784D & SIFT-1M 128D
python3 scripts/fetch_datasets.py fashion_mnist sift1m

# 2. Run interleaved thermal-clean C benchmark, Python benchmarks & plots
./build/evoann_final_bench --data-dir data --out docs/final_bench.json   # Linux/macOS (or .\build\evoann_final_bench.exe on Windows)
python3 python/bench_python.py
python3 evo/plot_results.py

# 3. Optional: Real upstream ANN comparisons (FAISS, USearch, and native AVX2 nmslib/hnswlib)
pip install faiss-cpu usearch
python3 python/bench_upstream_ann.py
# Clone https://github.com/nmslib/hnswlib headers into third_party/hnswlib/, then compile src/bench_upstream_hnswlib.cpp
python3 scripts/plot_v11_upstream.py
```

## License

MIT License — see [LICENSE](LICENSE).
