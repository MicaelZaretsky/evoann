#!/usr/bin/env python3
"""
Render publication-grade charts for EvoANN into `docs/`:
  1. docs/evolution_progress.png  — Multi-model AI Evolution (TeamoRouter + AGY) QPS & Recall@10
  2. docs/recall_vs_qps.png       — Real Fashion-MNIST 784D & SIFT-1M 128D Pareto curves
  3. docs/ram_compression.png     — Exact RAM footprint (SIFT-1M 128D, 200K x 768D, 1M x 768D RAG)
  4. docs/python_benchmark.png    — Python drop-in QPS & RAM vs NumPy / SciPy on Fashion-MNIST 784D
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
EVO = ROOT / "evo"

plt.rcParams.update({
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FAFBFD",
    "axes.edgecolor": "#CBD5E1",
    "axes.grid": True,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.alpha": 0.75,
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
})

COLORS = {
    "Exact": "#475569",
    "NaiveBin": "#94A3B8",
    "SQ8": "#D97706",
    "RaBitQ1": "#8B5CF6",
    "RaBitQ1+R": "#7C3AED",
    "FastScan1b-0R": "#0284C7",
    "FastScan1b+R": "#0EA5E9",
    "RaBitQ4b-0R": "#059669",
}


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def plot_evolution_progress():
    log_path = EVO / "evolution_log.json"
    if not log_path.exists():
        print("[SKIP] evolution_log.json missing")
        return
    data = load_json(log_path)
    hist = [h for h in data["history"] if h["metrics"].get("ok")]
    if not hist:
        return

    # Sort chronologically by generation then fitness
    hist.sort(key=lambda x: (x["gen"], x["metrics"]["fitness"]))
    labels = []
    qps_p4 = []
    qps_p8 = []
    fitness = []
    rec_p8 = []
    bar_colors = []

    model_palette = {
        "seed": "#64748B",
        "gpt-6.2-sol": "#10B981",
        "gpt-6.2-astra": "#047857",
        "claude-sonnet-5-5": "#D97706",
        "claude-opus-5-5": "#B45309",
        "deepseek-v4-pro": "#2563EB",
        "gemini-4-neon": "#7C3AED",
        "antigravity-subagent": "#E11D48",
    }

    best_fit = max(h["metrics"]["fitness"] for h in hist)
    for h in hist:
        m = h["metrics"]
        short_model = h["model"].replace("antigravity-subagent", "AGY-Subagent")
        lbl = f"G{h['gen']} {short_model}"
        if m["fitness"] == best_fit:
            lbl += " ★"
        labels.append(lbl)
        qps_p4.append(m["qps_p4"])
        qps_p8.append(m["qps_p8"])
        fitness.append(m["fitness"])
        rec_p8.append(m["r_p8"] * 100.0)
        bar_colors.append(model_palette.get(h["model"], "#0EA5E9"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), gridspec_kw={"width_ratios": [1.35, 1.0]})

    y = np.arange(len(labels))
    bars = ax1.barh(y, fitness, color=bar_colors, edgecolor="#1E293B", linewidth=0.6, height=0.66)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Composite QPS Fitness (0.45·QPS@p4 + 0.55·QPS@p8, single-thread)")
    ax1.set_title("Multi-Model AI Evolution Leaderboard (Valid Candidates Only)")
    ax1.set_xlim(0, max(fitness) * 1.52)

    seed_fit = hist[0]["metrics"]["fitness"]
    ax1.axvline(seed_fit, color="#64748B", linestyle=":", linewidth=1.4, label=f"Gen-0 Seed ({seed_fit:.0f})")
    for bar, fit, r8 in zip(bars, fitness, rec_p8):
        gain = fit / seed_fit
        ax1.text(fit + max(fitness) * 0.015, bar.get_y() + bar.get_height() / 2,
                 f"{fit:,.0f} ({gain:.2f}×) | R@10={r8:.2f}%",
                 va="center", ha="left", fontsize=8.8, fontweight="bold", color="#0F172A")
    ax1.legend(loc="lower right", frameon=True)

    # Right panel: p4 & p8 QPS trajectory of running best across generations
    gens = sorted(set(h["gen"] for h in hist))
    best_p4, best_p8, best_f = [], [], []
    cur_best = None
    for g in gens:
        for h in hist:
            if h["gen"] <= g:
                if cur_best is None or h["metrics"]["fitness"] > cur_best["metrics"]["fitness"]:
                    cur_best = h
        best_p4.append(cur_best["metrics"]["qps_p4"])
        best_p8.append(cur_best["metrics"]["qps_p8"])
        best_f.append(cur_best["metrics"]["fitness"])

    ax2.plot(gens, best_p4, "o-", color="#059669", linewidth=2.6, markersize=8, label="Best QPS @ p4 (R@10 ≥ 95%)")
    ax2.plot(gens, best_p8, "s-", color="#0284C7", linewidth=2.6, markersize=8, label="Best QPS @ p8 (R@10 ≥ 97%)")
    for g, v4, v8 in zip(gens, best_p4, best_p8):
        ax2.annotate(f"{v4:,.0f}", (g, v4), textcoords="offset points", xytext=(0, 9),
                     ha="center", fontsize=9.5, fontweight="bold", color="#065F46")
        ax2.annotate(f"{v8:,.0f}", (g, v8), textcoords="offset points", xytext=(0, -15),
                     ha="center", fontsize=9.5, fontweight="bold", color="#075985")
    ax2.set_xticks(gens)
    ax2.set_xticklabels([f"Gen {g}" for g in gens])
    ax2.set_ylabel("Queries / Second (single-thread, Intel i5-7300HQ)")
    ax2.set_title("Champion QPS Progression (Zero Float32)")
    ax2.set_ylim(0, max(best_p4) * 1.22)
    ax2.legend(loc="lower right", frameon=True)

    fig.suptitle("EvoANN Multi-Model AI Evolution: Zero-Float32 4-Bit RaBitQ on Real Fashion-MNIST 784D",
                 fontsize=13.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 0.99, 0.94])
    out = DOCS / "evolution_progress.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"[PLOT] Saved {out}")


def plot_recall_vs_qps():
    bench_path = DOCS / "final_bench.json"
    if not bench_path.exists():
        print("[SKIP] final_bench.json missing")
        return
    data = load_json(bench_path)

    ds_keys = [k for k in ("fashion_mnist_784d", "sift_1m_128d") if k in data]
    if not ds_keys:
        return

    fig, axes = plt.subplots(1, len(ds_keys), figsize=(7.4 * len(ds_keys), 5.6))
    if len(ds_keys) == 1:
        axes = [axes]

    titles = {
        "fashion_mnist_784d": "Real Fashion-MNIST 784D (60K vecs, 1K queries)\nRaw Float32 = 179.4 MiB",
        "sift_1m_128d": "Real SIFT-1M 128D (1,000,000 vecs, 1K queries)\nRaw Float32 = 488.3 MiB",
    }

    for ax, key in zip(axes, ds_keys):
        res = data[key]["results"]
        by_fam = {}
        for r in res:
            by_fam.setdefault(r["family"], []).append(r)

        # Plot curves for EvoANN families
        curve_specs = [
            ("RaBitQ4b-0R", "EvoANN RaBitQ4b (0-rerank, ZERO float32!)", "o-", 2.8, 7.5),
            ("FastScan1b+R", "EvoANN FastScan1b + Top-R Float32 Rerank", "s-", 2.4, 7.0),
            ("FastScan1b-0R", "EvoANN FastScan1b (0-rerank, 1-bit only)", "^--", 2.0, 6.5),
        ]
        for fam, lbl, fmt, lw, ms in curve_specs:
            pts = sorted(by_fam.get(fam, []), key=lambda x: x["recall10"])
            if not pts:
                continue
            xs = [p["qps_med"] for p in pts]
            ys = [p["recall10"] * 100.0 for p in pts]
            mb = pts[0]["total_mb"]
            idx_mb = pts[0]["index_mb"]
            extra = f" [{mb:.1f} MiB]" if fam != "FastScan1b+R" else f" [Idx {idx_mb:.1f} MiB]"
            ax.plot(xs, ys, fmt, color=COLORS[fam], linewidth=lw, markersize=ms, label=lbl + extra)

        # Single-point baselines
        single_specs = [
            ("Exact", "Exact Float32 AVX2", "D", 9),
            ("SQ8", "SQ8 AVX2 (4× less RAM)", "P", 9.5),
            ("NaiveBin", "Naive Sign-Bit POPCNT", "X", 9),
        ]
        for fam, lbl, mk, ms in single_specs:
            pts = by_fam.get(fam, [])
            if not pts:
                continue
            p = pts[0]
            ax.scatter([p["qps_med"]], [p["recall10"] * 100.0],
                       marker=mk, s=ms * 12, color=COLORS[fam], edgecolor="#0F172A", zorder=6,
                       label=f"{lbl} [{p['total_mb']:.1f} MiB]")

        ax.axhline(95.0, color="#DC2626", linestyle=":", linewidth=1.2, alpha=0.75)
        ax.text(ax.get_xlim()[0] if ax.get_xlim()[0] > 0 else 10, 95.3, "", fontsize=8)
        ax.set_xscale("log")
        ax.set_xlabel("Throughput — Queries / Second (log scale, higher is better →)")
        ax.set_ylabel("Recall@10 (%, higher is better ↑)")
        ax.set_title(titles.get(key, key))
        ax.set_ylim(30, 102.5)
        leg_loc = "lower left" if key == "fashion_mnist_784d" else "center left"
        ax.legend(loc=leg_loc, fontsize=8.3, frameon=True, facecolor="white", framealpha=0.94)

    fig.suptitle("EvoANN Recall@10 vs. QPS Pareto Frontier on Official Real-World ANN-Benchmarks (Single-Thread AVX2)",
                 fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = DOCS / "recall_vs_qps.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"[PLOT] Saved {out}")


def plot_ram_compression():
    bench_path = DOCS / "final_bench.json"
    if not bench_path.exists():
        return
    data = load_json(bench_path)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4))

    # Left panel: Actual measured RAM across all 3 benchmarked workloads
    workloads = []
    if "fashion_mnist_784d" in data:
        workloads.append(("Fashion-MNIST\n60K × 784D", data["fashion_mnist_784d"]))
    if "sift_1m_128d" in data:
        workloads.append(("SIFT-1M\n1M × 128D", data["sift_1m_128d"]))
    if "rag_768d_200k" in data:
        workloads.append(("RAG Embeddings\n200K × 768D", data["rag_768d_200k"]))

    x = np.arange(len(workloads))
    w = 0.20
    fams = [
        ("Exact", "Raw Float32", "#475569"),
        ("SQ8", "SQ8 (8-bit)", "#D97706"),
        ("RaBitQ4b-0R", "EvoANN RaBitQ4b (0 float32!)", "#059669"),
        ("FastScan1b-0R", "EvoANN FastScan1b (index only)", "#0284C7"),
    ]
    for idx_f, (fam, lbl, col) in enumerate(fams):
        vals = []
        for _, ds in workloads:
            matches = [r["index_mb"] for r in ds["results"] if r["family"] == fam]
            vals.append(matches[0] if matches else 0.0)
        offset = (idx_f - 1.5) * w
        bars = ax1.bar(x + offset, vals, width=w, color=col, edgecolor="#0F172A", linewidth=0.5, label=lbl)
        for b, v in zip(bars, vals):
            if v > 0:
                ax1.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.015, f"{v:.0f}",
                         ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([wl[0] for wl in workloads])
    ax1.set_ylabel("Measured In-RAM Footprint (MiB, lower is better ↓)")
    ax1.set_title("Measured Index Memory Across All 3 Workloads")
    ax1.set_ylim(0, 680)
    ax1.legend(loc="upper left", fontsize=8.6, frameon=True)

    # Right panel: Projected 1,000,000 x 768D Local RAG Scale (exact bytes/vec from 200K x 768D)
    rag = data.get("rag_768d_200k", {}).get("results", [])
    b_f32 = 3072.0
    b_sq8 = next((r["bytes_per_vec_idx"] for r in rag if r["family"] == "SQ8"), 768.0)
    b_rq4 = next((r["bytes_per_vec_idx"] for r in rag if r["family"] == "RaBitQ4b-0R"), 408.0)
    b_fs1 = next((r["bytes_per_vec_idx"] for r in rag if r["family"] == "FastScan1b-0R"), 122.4)

    cats = [
        "Raw Float32\n(3,072 B/vec)",
        f"SQ8 8-Bit\n({b_sq8:.0f} B/vec)",
        f"EvoANN RaBitQ4b\n({b_rq4:.0f} B/vec, ZERO f32)",
        f"EvoANN FastScan1b\n({b_fs1:.0f} B/vec, idx only)",
    ]
    gbs = [b * 1_000_000 / (1024 ** 3) for b in (b_f32, b_sq8, b_rq4, b_fs1)]
    cols = ["#475569", "#D97706", "#059669", "#0284C7"]
    bars2 = ax2.barh(np.arange(len(cats)), gbs, color=cols, edgecolor="#0F172A", linewidth=0.6, height=0.58)
    ax2.set_yticks(np.arange(len(cats)))
    ax2.set_yticklabels(cats, fontsize=9.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("RAM Needed for 1,000,000 × 768D RAG Embeddings (GiB)")
    ax2.set_title("1M × 768D Local RAG Scale: Fits Easily on a Laptop!")
    ax2.set_xlim(0, gbs[0] * 1.40)
    for b, gb in zip(bars2, gbs):
        ratio = gbs[0] / gb
        lbl_txt = f"{gb:.2f} GiB (Baseline)" if abs(ratio - 1.0) < 0.05 else f"{gb:.2f} GiB ({ratio:.1f}× smaller)"
        ax2.text(gb + 0.06, b.get_y() + b.get_height() / 2,
                 lbl_txt, va="center", ha="left", fontsize=9.2, fontweight="bold", color="#0F172A")

    fig.suptitle("EvoANN Exact RAM Compression: Zero-Float32 4-Bit RaBitQ (~7.5×) & 1-Bit FastScan Index (~25×)",
                 fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = DOCS / "ram_compression.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"[PLOT] Saved {out}")


def plot_python_benchmark():
    p_path = DOCS / "python_bench.json"
    if not p_path.exists():
        print("[SKIP] python_bench.json missing")
        return
    data = load_json(p_path)
    res = data["results"]

    names = [r["name"] for r in res]
    qps = [r["qps_med"] for r in res]
    rec = [r["recall10"] * 100.0 for r in res]
    tot_mb = [r["total_mb"] for r in res]

    cols = []
    for n in names:
        if "RaBitQ4b" in n:
            cols.append("#059669")
        elif "FastScan1b" in n:
            cols.append("#0284C7")
        elif "Exact-AVX2" in n:
            cols.append("#64748B")
        elif "NumPy" in n:
            cols.append("#D97706")
        else:
            cols.append("#DC2626")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.4), gridspec_kw={"width_ratios": [1.35, 1.0]})
    y = np.arange(len(names))
    bars = ax1.barh(y, qps, color=cols, edgecolor="#0F172A", linewidth=0.5, height=0.64)
    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=9.3)
    ax1.invert_yaxis()
    ax1.set_xscale("log")
    ax1.set_xlabel("Queries / Second (log scale, higher is better →)")
    ax1.set_title("Python Throughput on Real Fashion-MNIST 784D")
    ax1.set_xlim(1, max(qps) * 14.0)

    for b, q, r in zip(bars, qps, rec):
        ax1.text(q * 1.18, b.get_y() + b.get_height() / 2,
                 f"{q:,.1f} QPS  (R@10={r:.1f}%)",
                 va="center", ha="left", fontsize=8.6, fontweight="bold", color="#0F172A")

    bars2 = ax2.barh(y, tot_mb, color=cols, edgecolor="#0F172A", linewidth=0.5, height=0.64)
    ax2.set_yticks(y)
    ax2.set_yticklabels(["" for _ in names])
    ax2.invert_yaxis()
    ax2.set_xlabel("Total In-RAM Working Set (MiB, lower is better ↓)")
    ax2.set_title("Total Working RAM (incl. Float32 Rerank)")
    ax2.set_xlim(0, max(tot_mb) * 1.36)
    for b, mb in zip(bars2, tot_mb):
        ax2.text(mb + 3.0, b.get_y() + b.get_height() / 2,
                 f"{mb:.1f} MiB", va="center", ha="left", fontsize=8.8, fontweight="bold", color="#0F172A")

    fig.suptitle("EvoANN Drop-In Python Engine vs. SciPy & NumPy (Real Fashion-MNIST 784D, 60K Vectors)",
                 fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 0.99, 0.94])
    out = DOCS / "python_benchmark.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"[PLOT] Saved {out}")


if __name__ == "__main__":
    plot_evolution_progress()
    plot_recall_vs_qps()
    plot_ram_compression()
    plot_python_benchmark()
