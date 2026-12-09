#!/usr/bin/env python3
"""Render EvoANN v1.1 Upstream Comparison Chart (Native AVX2 hnswlib + PyPI FAISS 1.16.1 & USearch 2.26.6)."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
hnsw = json.loads((ROOT / "docs" / "upstream_hnswlib_avx2.json").read_text(encoding="utf-8"))
pyup = json.loads((ROOT / "docs" / "upstream_ann_v11.json").read_text(encoding="utf-8"))

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.8), gridspec_kw={"width_ratios": [1.05, 1.25]})

# --- Panel 1: Native C++ AVX2 vs AVX2 Parity (EvoANN v1.1 vs Official nmslib/hnswlib) ---
h_rows = hnsw["results"]
evo4 = [r for r in h_rows if "RaBitQ4b" in r["name"]]
evo1 = [r for r in h_rows if "FastScan1b" in r["name"]]
h16  = [r for r in h_rows if "M=16" in r["name"]]
h32  = [r for r in h_rows if "M=32" in r["name"]]

ax1.plot([r["qps_med"] for r in evo4], [r["recall10"] * 100 for r in evo4],
         "o-", color="#059669", lw=2.8, ms=9, label="EvoANN RaBitQ4b (25.9 MiB ZERO f32 | 3.1s build)")
ax1.scatter([r["qps_med"] for r in evo1], [r["recall10"] * 100 for r in evo1],
            marker="s", s=95, color="#0284C7", edgecolor="#0F172A", zorder=6,
            label="EvoANN FastScan1b+R200 (7.9 MiB idx / 187 MiB | 2.9s build)")
ax1.plot([r["qps_med"] for r in h16], [r["recall10"] * 100 for r in h16],
         "^--", color="#D97706", lw=2.2, ms=8, label="hnswlib AVX2 M=16 (187.9 MiB f32 | 19.0s build)")
ax1.plot([r["qps_med"] for r in h32], [r["recall10"] * 100 for r in h32],
         "D:", color="#DC2626", lw=2.2, ms=7.5, label="hnswlib AVX2 M=32 (195.2 MiB f32 | 20.9s build)")

# Clean non-overlapping callouts
ax1.annotate("p4: 16.3K QPS\n25.9 MiB (7.3× less RAM!)",
             xy=(evo4[0]["qps_med"], evo4[0]["recall10"] * 100),
             xytext=(8600, 95.00), fontsize=8.4, fontweight="bold", color="#065F46",
             arrowprops=dict(arrowstyle="->", color="#059669", lw=1.2))
ax1.annotate("p8: 10.8K QPS\n97.02% (0 f32)",
             xy=(evo4[1]["qps_med"], evo4[1]["recall10"] * 100),
             xytext=(12000, 97.40), fontsize=8.4, fontweight="bold", color="#065F46",
             arrowprops=dict(arrowstyle="->", color="#059669", lw=1.2))
ax1.annotate("FastScan1b+R200\n3.5K QPS @ 99.66%",
             xy=(evo1[0]["qps_med"], evo1[0]["recall10"] * 100),
             xytext=(1900, 98.85), fontsize=8.1, fontweight="bold", color="#0369A1",
             arrowprops=dict(arrowstyle="->", color="#0284C7", lw=1.1))
ax1.annotate("hnswlib M=16 ef24\n7.5K QPS (188 MiB)",
             xy=(h16[0]["qps_med"], h16[0]["recall10"] * 100),
             xytext=(4800, 97.95), fontsize=8.0, color="#92400E",
             arrowprops=dict(arrowstyle="->", color="#D97706", lw=1.0))

ax1.set_xlabel("Throughput — Single-Thread QPS (Native AVX2+FMA, higher is better →)", fontsize=9.5)
ax1.set_ylabel("Recall@10 (%, higher is better ↑)", fontsize=9.5)
ax1.set_xlim(1500, 18500)
ax1.set_ylim(94.6, 100.45)
ax1.set_title("C++ AVX2 vs AVX2 Parity: EvoANN vs nmslib/hnswlib (GCC 16.2)", fontsize=10.8, fontweight="bold", pad=9)
ax1.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.95)

# --- Panel 2: Python Ecosystem (1-Thread Batch QPS & Exact RAM vs FAISS 1.16.1 & USearch 2.26.6) ---
pick_names = [
    "EvoANN RaBitQ4b p4 (0R)",
    "EvoANN RaBitQ4b p8 (0R)",
    "EvoANN FastScan1b p8 (R200)",
    "FAISS HNSW32 f32 (ef=32)",
    "USearch HNSW i8  (ef=64)",
    "USearch HNSW f32 (ef=48)",
    "FAISS RR+IVF-RaBitQ4 p8",
    "FAISS RR+IVF-RaBitQ4FS p4",
    "FAISS IVF-PQ196x4FS p8",
]
by_name = {r["name"]: r for r in pyup["results"]}
p_rows = [by_name[nm] for nm in pick_names]

y = np.arange(len(p_rows))
qps_vals = [r["batch_qps"] for r in p_rows]
cols = []
for r in p_rows:
    if "RaBitQ4b" in r["name"]: cols.append("#059669")
    elif "FastScan1b" in r["name"]: cols.append("#0284C7")
    elif "FAISS HNSW" in r["name"]: cols.append("#DC2626")
    elif "FAISS" in r["name"]: cols.append("#7C3AED")
    else: cols.append("#D97706")

bars = ax2.barh(y, qps_vals, color=cols, edgecolor="#0F172A", linewidth=0.5, height=0.66)
ax2.set_yticks(y)
ax2.set_yticklabels([r["name"] for r in p_rows], fontsize=8.8)
ax2.invert_yaxis()
ax2.set_xscale("log")
ax2.set_xlim(250, 220000)
ax2.set_xlabel("Single-Thread Batch QPS (log scale) | Label shows Recall@10 & Exact RAM", fontsize=9.5)
ax2.set_title("Python Ecosystem: EvoANN vs Stock PyPI FAISS 1.16 & USearch 2.26*", fontsize=10.8, fontweight="bold", pad=9)

for b, r in zip(bars, p_rows):
    ax2.text(r["batch_qps"] * 1.15, b.get_y() + b.get_height() / 2.0,
             f"{r['batch_qps']:,.0f} QPS  ({r['recall10']*100:.1f}%, {r['total_mb']:.0f} MiB)",
             va="center", ha="left", fontsize=8.2, fontweight="bold", color="#0F172A")

fig.suptitle("EvoANN v1.1 vs Real Upstream ANN Libraries on Official Fashion-MNIST 784D (60K × 784D, 1 Thread)",
             fontsize=12.4, fontweight="bold", y=0.985)
fig.text(0.5, 0.008,
         "*Honest SIMD Disclosure: Panel 1 compiles BOTH EvoANN and nmslib/hnswlib with identical GCC 16.2 -O3 -march=native -mavx2 -mfma (USE_AVX active).\n"
         "Panel 2 benchmarks stock PyPI win_amd64 wheels (FAISS 1.16.1 ships SIMDConfig=NONE; USearch 2.26.6 runs hw=serial on Kaby Lake).",
         ha="center", fontsize=8.0, style="italic", color="#475569")
plt.tight_layout(rect=[0, 0.055, 1, 0.945])
out = ROOT / "docs" / "v11_upstream_ann.png"
plt.savefig(out, dpi=180)
print(f"Saved -> {out}")
