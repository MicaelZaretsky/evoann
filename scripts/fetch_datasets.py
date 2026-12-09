#!/usr/bin/env python3
"""
Download official real-world ANN-Benchmarks HDF5 datasets into EvoANN's `data/` folder
and convert them into fast memory-mappable `.bin` float32 matrices + ground-truth `.gt` files:
  - fashion_mnist : 60,000 train + 10,000 test real 784D vectors (L2, official ANN-Benchmarks)
  - sift1m        : 1,000,000 train + 10,000 test real 128D SIFT descriptors (L2, official)
"""

import argparse
import shutil
import struct
import subprocess
import time
from pathlib import Path
import h5py
import numpy as np

DATASETS = {
    "fashion_mnist": (
        "http://ann-benchmarks.com/fashion-mnist-784-euclidean.hdf5",
        "fashion-mnist-784-euclidean.hdf5",
    ),
    "sift1m": (
        "http://ann-benchmarks.com/sift-128-euclidean.hdf5",
        "sift-128-euclidean.hdf5",
    ),
}


def download(url: str, dst: Path):
    if dst.exists() and dst.stat().st_size > 1_000_000:
        print(f"[CACHE] {dst.name} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)
        return
    print(f"[GET]   {url} ...", flush=True)
    t0 = time.perf_counter()
    tmp = dst.with_suffix(dst.suffix + ".part")
    curl = shutil.which("curl.exe") or shutil.which("curl") or "curl"
    p = subprocess.run([curl, "-fSL", "-C", "-", "--connect-timeout", "20", "--max-time", "1800", "-o", str(tmp), url],
                       capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"curl failed ({p.returncode}): {p.stderr.strip()}")
    tmp.replace(dst)
    print(f"[OK]    {dst.name} ({dst.stat().st_size / 1e6:.1f} MB in {time.perf_counter() - t0:.1f}s)", flush=True)


def convert_hdf5(h5_path: Path, out_prefix: Path):
    bin_path = out_prefix.with_suffix(".evovec")
    if bin_path.exists() and bin_path.stat().st_size > 1024:
        print(f"[CACHE] {bin_path.name} already converted", flush=True)
        return
    t0 = time.perf_counter()
    with h5py.File(h5_path, "r") as f:
        train = np.ascontiguousarray(f["train"][:], dtype=np.float32)
        test = np.ascontiguousarray(f["test"][:], dtype=np.float32)
        neighbors = np.ascontiguousarray(f["neighbors"][:], dtype=np.int32)
    n_train, d = train.shape
    n_test = test.shape[0]
    gt_k = neighbors.shape[1]
    # Limit queries stored to 1000 for super-fast C benchmarks (still 1000 real unseen test queries!)
    q_keep = min(n_test, 1000)
    test = np.ascontiguousarray(test[:q_keep], dtype=np.float32)
    neighbors = np.ascontiguousarray(neighbors[:q_keep, :min(gt_k, 100)], dtype=np.int32)
    gt_k = neighbors.shape[1]

    with bin_path.open("wb") as out:
        # Magic "EVEC", version=1, n_train, n_test, d, gt_k
        out.write(struct.pack("<6I", 0x43455645, 1, n_train, q_keep, d, gt_k))
        train.tofile(out)
        test.tofile(out)
        neighbors.tofile(out)
    print(f"[PACK]  {bin_path.name}: N={n_train:,}, Q={q_keep:,}, D={d}, gt_k={gt_k} "
          f"({bin_path.stat().st_size / 1e6:.1f} MB) in {time.perf_counter() - t0:.2f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+", choices=list(DATASETS.keys()))
    ap.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent.parent / "data")
    args = ap.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    for name in args.names:
        url, fname = DATASETS[name]
        h5_path = args.data_dir / fname
        download(url, h5_path)
        convert_hdf5(h5_path, args.data_dir / name)


if __name__ == "__main__":
    main()
