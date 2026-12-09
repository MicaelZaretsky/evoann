#!/usr/bin/env python3
"""
EvoANN Multi-Model Streaming Evolutionary Kernel Optimizer (TeamoRouter + AGY)
------------------------------------------------------------------------------
Uses SSE streaming (`stream=True`) against TeamoRouter (`https://api.teamorouter.com`)
so long reasoning / code-generation responses NEVER hit Cloudflare's 100s idle timeout.

Supports:
  - OpenAI Chat Completions SSE (`gpt-6.2-sol`, `gpt-6.2-astra`, `deepseek-v4-pro`)
  - Anthropic Native Messages SSE (`claude-sonnet-5-5`, `claude-opus-5-5`)
  - Gemini Native `streamGenerateContent?alt=sse` (`gemini-4-neon`)
  - Local Antigravity Subagent champion (`evo/candidates/agy_champion.c`)
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
BUILD = ROOT / "build"
EVO_DIR = ROOT / "evo"
CAND_DIR = EVO_DIR / "candidates"
DATA_FMNIST = ROOT / "data" / "fashion_mnist.evovec"
API_BASE = "https://api.teamorouter.com"
_gcc_env = os.environ.get("CC") or shutil.which("gcc")
GCC = Path(_gcc_env) if _gcc_env else (Path.home() / "w64devkit" / "bin" / "gcc.exe")

CFLAGS = ["-O3", "-march=native", "-mavx2", "-mfma", "-mpopcnt", "-Wall", "-std=c11", f"-I{SRC}"]


def load_api_key() -> str:
    env_file = Path.home() / ".env"
    if env_file.is_file():
        for raw in env_file.read_text(encoding="utf-8-sig", errors="replace").splitlines():
            line = raw.strip()
            if line.startswith("TEAMOROUTER_API_KEY="):
                val = line.split("=", 1)[1].strip().strip('"').strip("'")
                if val:
                    return val
    return os.environ.get("TEAMOROUTER_API_KEY", "").strip()


API_KEY = load_api_key()


def get_balance() -> float:
    try:
        req = urllib.request.Request(
            f"{API_BASE}/v1/billing/balance",
            headers={"Authorization": f"Bearer {API_KEY}", "User-Agent": "EvoANN-Evo/1.0"},
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            bal = data.get("balance")
            if isinstance(bal, dict) and "value" in bal:
                return float(bal["value"])
    except Exception:
        pass
    return -1.0


def stream_model(model: str, system_prompt: str, user_prompt: str, max_tokens: int = 12000, max_wall_sec: float = 180.0) -> tuple[str, dict]:
    """Call TeamoRouter via unified OpenAI-compatible SSE with strict wall-clock deadline."""
    last_err = ""
    for attempt in range(2):
        t0 = time.perf_counter()
        try:
            url = f"{API_BASE}/v1/chat/completions"
            headers = {
                "Authorization": f"Bearer {API_KEY}",
                "content-type": "application/json",
                "Connection": "close",
                "User-Agent": "EvoANN-Evo/1.0",
            }
            body = {
                "model": model,
                "stream": True,
                "max_tokens": max_tokens,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            req = urllib.request.Request(
                url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST"
            )
            chunks = []
            with urllib.request.urlopen(req, timeout=60) as resp:
                for raw_line in resp:
                    if time.perf_counter() - t0 > max_wall_sec:
                        break
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if not payload:
                        continue
                    if payload == "[DONE]":
                        break
                    try:
                        ev = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    for ch in ev.get("choices") or []:
                        delta = ch.get("delta") or {}
                        txt = delta.get("content")
                        if txt:
                            chunks.append(txt)
                        if ch.get("finish_reason") == "stop":
                            return "".join(chunks), {"protocol": "openai-sse", "sec": round(time.perf_counter() - t0, 1)}
            return "".join(chunks), {"protocol": "openai-sse", "sec": round(time.perf_counter() - t0, 1)}
        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="replace")[:500]
            except Exception:
                pass
            last_err = f"HTTP {e.code}: {err_body}"
            if e.code in (400, 401, 402, 403, 404):
                break
            time.sleep(2.0)
        except Exception as exc:
            last_err = str(exc)[:400]
            time.sleep(2.0)
    return "", {"error": last_err, "sec": 0.0}


def eval_candidate(cand_path: Path, tag: str) -> dict:
    verify_exe = BUILD / f"verify_{tag}.exe"
    eval_exe = BUILD / f"eval_{tag}.exe"

    cmd_v = [
        str(GCC), *CFLAGS,
        str(SRC / "core_math.c"), str(SRC / "quantizers.c"),
        str(cand_path), str(SRC / "verify.c"),
        "-lm", "-o", str(verify_exe),
    ]
    pv = subprocess.run(cmd_v, capture_output=True, text=True, timeout=60)
    if pv.returncode != 0:
        return {"ok": False, "stage": "compile_verify", "error": (pv.stderr or pv.stdout)[-1000:], "fitness": 0.0}

    rv = subprocess.run([str(verify_exe)], capture_output=True, text=True, timeout=60)
    if rv.returncode != 0:
        return {"ok": False, "stage": "verify_oracle", "error": (rv.stdout + "\n" + rv.stderr)[-1000:], "fitness": 0.0}

    cmd_e = [
        str(GCC), *CFLAGS,
        str(SRC / "core_math.c"), str(cand_path), str(SRC / "evo_eval.c"),
        "-lm", "-o", str(eval_exe),
    ]
    pe = subprocess.run(cmd_e, capture_output=True, text=True, timeout=60)
    if pe.returncode != 0:
        return {"ok": False, "stage": "compile_eval", "error": (pe.stderr or pe.stdout)[-1000:], "fitness": 0.0}

    re_run = subprocess.run([str(eval_exe), str(DATA_FMNIST)], capture_output=True, text=True, timeout=180)
    if re_run.returncode != 0:
        return {"ok": False, "stage": "run_eval", "error": (re_run.stdout + "\n" + re_run.stderr)[-1000:], "fitness": 0.0}

    lines = [ln.strip() for ln in re_run.stdout.splitlines() if ln.strip().startswith("{")]
    if not lines:
        return {"ok": False, "stage": "parse_eval", "error": re_run.stdout[-600:], "fitness": 0.0}
    metrics = json.loads(lines[-1])
    metrics["ok"] = bool(metrics.get("valid", 0))
    metrics["stage"] = "passed" if metrics["ok"] else "gate_rejected"
    if not metrics["ok"]:
        metrics["error"] = (
            f"Gate fail: idx={metrics['index_mb']:.2f}MB(<=27.5) "
            f"r_p4={metrics['r_p4']:.4f}(>=0.950) r_p8={metrics['r_p8']:.4f}(>=0.970) "
            f"build={metrics['build_sec']:.2f}s(<=20s)"
        )
    for ex in (verify_exe, eval_exe):
        try:
            ex.unlink()
        except OSError:
            pass
    return metrics


def extract_c_code(text: str) -> str:
    blocks = re.findall(r"```(?:c|C|cpp)?\s*\n(.*?)```", text, flags=re.DOTALL)
    best = ""
    for b in blocks:
        if "ea_rabitq4b_build" in b and "ea_rabitq4b_search" in b and len(b) > len(best):
            best = b
    if best:
        return best.strip() + "\n"
    if "ea_rabitq4b_build" in text and "ea_rabitq4b_search" in text and "#include" in text:
        return text[text.find("#include"):].strip() + "\n"
    return ""


SYSTEM_PROMPT = """You are an elite systems & SIMD algorithm researcher (SIGMOD / VLDB level) specializing in AVX2/FMA C11 vector search (RaBitQ SIGMOD 2024/2025, 32-wide pshufb FastScan, online error-bound pruning, cache-conscious bit-plane layouts).

Write a COMPLETE, self-contained C11 replacement for `src/rabitq4b_kernel.c` compiled on Windows MinGW GCC 16.2 with:
  `-O3 -march=native -mavx2 -mfma -mpopcnt -Wall -std=c11` (Intel Kaby Lake i5-7300HQ: AVX2 + FMA + BMI2 + POPCNT, NO AVX-512!).

HARD CONTRACT:
1. `#include "evoann.h"` and implement ONLY:
   - `int ea_rabitq4b_build(EaRaBitQ4bIndex *idx, const float *db, uint32_t n, uint32_t d, uint32_t nlist, int metric, uint64_t seed);`
   - `void ea_rabitq4b_free(EaRaBitQ4bIndex *idx);`
   - `void ea_rabitq4b_search(const EaRaBitQ4bIndex *idx, const float *q, uint32_t k, uint32_t nprobe, const float *optional_rerank_db, uint32_t rerank_top, EaNeighbor *out);`
2. Store all internal state in `idx->impl`. Set `idx->n, idx->d, idx->d_pad, idx->nlist, idx->metric, idx->index_bytes` accurately.
   - ZERO float32 database vectors allowed! `index_bytes <= 27.5 MB` on Fashion-MNIST (N=60,000, D=784).
3. Must pass ALL 7 checks in `verify.c`:
   - 768D unbiasedness (`k = n = 2000`, `nlist = 1`): `rel_bias < 0.002` AND `rel_MAE < 0.006` (when `k >= n` or `hlen < stage2_k`, refine ALL vectors with exact 4-bit RaBitQ!).
   - Corner cases: zero vectors, duplicates, `n = 19 < 32` partial blocks, odd `D = 73`, `k = 30 > n` (fill tail `eff_k..k-1` with `{UINT32_MAX, INFINITY}`), singleton `n = 1`, `EA_METRIC_L2` & `EA_METRIC_COSINE` (multiply non-reranked cosine L2^2 by 0.5f), and `optional_rerank_db`.
4. Hard gates on REAL Fashion-MNIST 784D (N=60,000, D=784, nlist=128):
   - `Recall@10(nprobe=4) >= 95.0%` AND `Recall@10(nprobe=8) >= 97.0%` (aim for >= 95.2% & >= 97.1% so holdout also clears cleanly!)
   - `build_sec <= 20.0s`
5. Objective: MAXIMIZE `fitness = 0.45 * QPS(p4) + 0.55 * QPS(p8)`.
6. Return ONLY one complete ```c ... ``` code block, zero prose outside it."""


def main():
    CAND_DIR.mkdir(parents=True, exist_ok=True)
    seed_path = SRC / "rabitq4b_kernel.c"
    seed_code = seed_path.read_text(encoding="utf-8")

    bal0 = get_balance()
    print(f"=== EvoANN Multi-Model Streaming AI Evolution (TeamoRouter + AGY) | Balance: ${bal0:.4f} ===", flush=True)

    # Gen 0: Seed
    print("[GEN 0] Evaluating Gen-0 Seed (`src/rabitq4b_kernel.c`) ...", flush=True)
    seed_m = eval_candidate(seed_path, "gen0_seed")
    print(f"  -> gen0_seed: fitness={seed_m['fitness']:.1f} p4={seed_m['qps_p4']:.0f}({seed_m['r_p4']*100:.2f}%) "
          f"p8={seed_m['qps_p8']:.0f}({seed_m['r_p8']*100:.2f}%) idx={seed_m['index_mb']:.2f}MB", flush=True)
    shutil.copyfile(seed_path, CAND_DIR / "gen0_seed.c")

    history = [{
        "gen": 0, "tag": "gen0_seed", "model": "seed",
        "path": str(CAND_DIR / "gen0_seed.c"), "metrics": seed_m,
    }]
    best_entry = history[0]

    def save_log():
        (EVO_DIR / "evolution_log.json").write_text(
            json.dumps({"start_balance": bal0, "best": best_entry, "history": history}, indent=2),
            encoding="utf-8",
        )

    # ---------------- GEN 1: 4 Parallel Streaming Frontier Models from Gen-0 Seed ----------------
    gen1_islands = [
        ("gpt-6.2-sol", "gpt62_online_bound",
         "ISLAND 1 (GPT-6.2-Sol): Replace the fixed 192-candidate Stage-2 with ONLINE SIGMOD-2024 error-bound pruning (maintain live 4-bit top-k threshold `tau` across sorted clusters, precompute per-vector `err1_fac`, prune 97%+ of vectors in AVX2 with conservative sigma ~2.55 so Recall@10 stays >=95.2% @ p4 & >=97.1% @ p8!) + 4-way AVX2 rotated centroid probing + AVX2 LUT builder."),
        ("claude-sonnet-5-5", "claude55_dualblock_simd",
         "ISLAND 2 (Claude-Sonnet-5.5): Implement 2-block (64-vector) unrolled `pshufb` FastScan sharing LUT broadcasts, inline L1-hot Stage-2 with contiguous bit-planar 32-dim AVX2 `_mm256_madd_epi16` or unrolled float32 FMA, online live `tau` error-bound pruning (conservative sigma ~2.55 so Recall@10 >=95.2% @ p4 & >=97.1% @ p8!), and 4-way AVX2 centroid search. Keep index_mb <= 27.0 MB!"),
        ("deepseek-v4-pro", "deepseek4_avx2_lut",
         "ISLAND 3 (DeepSeek-V4-Pro): Optimize EVERY hot path on Kaby Lake AVX2: 4-way parallel AVX2 centroid scoring via `||c||^2 - 2<q_rot, c_rot>` (drop raw centroids after build!), pure-AVX2 LUT construction, in-register AVX2 64-pt FWHT rotation, and tight online error-bound Stage-1 -> Stage-2 pruning (sigma ~2.55 so Recall@10 >=95.2% @ p4 & >=97.1% @ p8!)."),
        ("gemini-4-neon", "gemini4_fused_cascade",
         "ISLAND 4 (Gemini-4-Neon): Fuse 4-bit LUT 2-octet-widened Dual-Block FastScan with online per-cluster error-bounded 4-bit refinement (keep live 4-bit top-k heap `tau`, skip Stage-2 when `dist1 - 2.6*err1*sqrt(rq2) >= tau`), AoSoA block metadata (`[r2, sx1, popcnt, err1]`), and 4-way rotated centroid scan. Must keep index_mb <= 27.0 MB and Recall@10 >=95.2% @ p4 & >=97.1% @ p8!"),
    ]

    def run_stream_task(gen: int, model: str, tag: str, directive: str, parent_code: str, parent_m: dict, extra: str = ""):
        cpath = CAND_DIR / f"sgen{gen}_{tag}.c"
        if cpath.exists() and cpath.stat().st_size > 2000:
            print(f"[CACHE] Reusing already-streamed {cpath.name} ({cpath.stat().st_size:,} B)", flush=True)
            return {"gen": gen, "tag": f"sgen{gen}_{tag}", "model": model,
                    "meta": {"protocol": "cached", "sec": 0.0}, "path": str(cpath), "metrics": None}
        prompt = f"""Parent Kernel Metrics (REAL Fashion-MNIST 784D, N=60,000, nlist=128):
  - fitness     = {parent_m['fitness']:.2f} (= 0.45*QPS_p4 + 0.55*QPS_p8)
  - nprobe=4    : QPS = {parent_m['qps_p4']:.1f}, Recall@10 = {parent_m['r_p4']*100:.2f}% (gate >= 95.0%)
  - nprobe=8    : QPS = {parent_m['qps_p8']:.1f}, Recall@10 = {parent_m['r_p8']*100:.2f}% (gate >= 97.0%)
  - holdout p8  : QPS = {parent_m['qps_hold_p8']:.1f}, Recall@10 = {parent_m['r_hold_p8']*100:.2f}%
  - index_bytes = {parent_m['index_mb']:.2f} MB (gate <= 27.5 MB)
  - build_sec   = {parent_m['build_sec']:.2f} s (gate <= 20.0 s)

{directive}
{extra}

Parent `src/rabitq4b_kernel.c`:
```c
{parent_code}
```
"""
        raw, meta = stream_model(model, SYSTEM_PROMPT, prompt)
        code = extract_c_code(raw)
        if not code:
            return {"gen": gen, "tag": f"sgen{gen}_{tag}", "model": model, "meta": meta,
                    "path": "", "metrics": {"ok": False, "stage": "extract_code", "error": (meta.get("error") or raw[:300]), "fitness": 0.0}}
        cpath.write_text(code, encoding="utf-8")
        print(f"[STREAMED] {cpath.name} ({len(code):,} B in {meta.get('sec',0)}s)", flush=True)
        return {"gen": gen, "tag": f"sgen{gen}_{tag}", "model": model, "meta": meta, "path": str(cpath), "metrics": None}

    print("\n=== GEN 1: 4 Parallel Streaming Frontier Islands (GPT-6.2, Claude-5.5, DeepSeek-V4, Gemini-4) ===", flush=True)
    g1_raw = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(run_stream_task, 1, m, t, d, seed_code, seed_m) for (m, t, d) in gen1_islands]
        for fut in as_completed(futs):
            g1_raw.append(fut.result())

    for rec in g1_raw:
        if rec["path"]:
            print(f"[EVAL] {rec['tag']} ({rec['model']}, {rec['meta'].get('sec',0)}s) ...", flush=True)
            rec["metrics"] = eval_candidate(Path(rec["path"]), rec["tag"])
        m = rec["metrics"]
        print(f"  -> {rec['tag']}: ok={m['ok']} stage={m.get('stage')} fitness={m.get('fitness',0):.1f} "
              f"p4={m.get('qps_p4',0):.0f}({m.get('r_p4',0)*100:.2f}%) "
              f"p8={m.get('qps_p8',0):.0f}({m.get('r_p8',0)*100:.2f}%) idx={m.get('index_mb',0):.2f}MB"
              + (f" ERR={m.get('error','')[:160]}" if not m['ok'] else ""), flush=True)
        history.append(rec)
        if m["ok"] and m["fitness"] > best_entry["metrics"]["fitness"]:
            best_entry = rec
            print(f"  *** NEW CHAMPION: {rec['tag']} ({rec['model']}) fitness={m['fitness']:.1f} ***", flush=True)
    save_log()

    # Evaluate Parallel AGY Subagent Candidate (`agy_champion.c`)
    agy_path = CAND_DIR / "agy_champion.c"
    if agy_path.exists():
        print("\n[EVAL] Evaluating Parallel AGY Subagent Champion (`agy_champion.c`) ...", flush=True)
        agy_m = eval_candidate(agy_path, "agy_champion")
        agy_rec = {"gen": 1, "tag": "agy_champion", "model": "antigravity-subagent",
                   "meta": {"protocol": "local-subagent"}, "path": str(agy_path), "metrics": agy_m}
        print(f"  -> agy_champion: ok={agy_m['ok']} stage={agy_m.get('stage')} fitness={agy_m.get('fitness',0):.1f} "
              f"p4={agy_m.get('qps_p4',0):.0f}({agy_m.get('r_p4',0)*100:.2f}%) "
              f"p8={agy_m.get('qps_p8',0):.0f}({agy_m.get('r_p8',0)*100:.2f}%) "
              f"hold_p8={agy_m.get('r_hold_p8',0)*100:.2f}% idx={agy_m.get('index_mb',0):.2f}MB"
              + (f" ERR={agy_m.get('error','')[:140]}" if not agy_m['ok'] else ""), flush=True)
        history.append(agy_rec)
        if agy_m["ok"] and agy_m["fitness"] > best_entry["metrics"]["fitness"]:
            best_entry = agy_rec
            print(f"  *** NEW CHAMPION: agy_champion fitness={agy_m['fitness']:.1f} ***", flush=True)
        save_log()

    bal1 = get_balance()
    print(f"[BUDGET] After Gen 1: Balance = ${bal1:.4f} (spent ~${bal0 - bal1:.4f})", flush=True)
    if bal1 >= 0 and bal1 < 0.15:
        print("[STOP] Low budget; stopping before Gen 2 Crossover.", flush=True)
        return

    # ---------------- GEN 2: Grandmaster Crossover (Claude-Opus-5.5 + GPT-6.2-Astra) ----------------
    print("\n=== GEN 2: Grandmaster Crossover (Claude-Opus-5.5 & GPT-6.2-Astra) ===", flush=True)
    valid_sorted = sorted([h for h in history if h["metrics"]["ok"]],
                          key=lambda x: x["metrics"]["fitness"], reverse=True)
    top1 = valid_sorted[0]
    top2 = valid_sorted[1] if len(valid_sorted) > 1 else top1
    top1_code = Path(top1["path"]).read_text(encoding="utf-8")
    top2_code = Path(top2["path"]).read_text(encoding="utf-8")

    lb_lines = ["Gen 1 Leaderboard:"]
    for h in sorted(history, key=lambda x: x["metrics"].get("fitness", 0.0), reverse=True):
        mm = h["metrics"]
        if mm["ok"]:
            lb_lines.append(
                f"  - {h['tag']} ({h['model']}): fitness={mm['fitness']:.1f} | "
                f"p4={mm['qps_p4']:.0f}({mm['r_p4']*100:.2f}%) | p8={mm['qps_p8']:.0f}({mm['r_p8']*100:.2f}%) | "
                f"hold_p8={mm['r_hold_p8']*100:.2f}% | idx={mm['index_mb']:.2f}MB"
            )
        else:
            lb_lines.append(f"  - {h['tag']} ({h['model']}): FAILED ({mm.get('stage')}): {mm.get('error','')[:140]}")

    extra_cross = "\n".join(lb_lines)
    if top2["tag"] != top1["tag"]:
        extra_cross += f"\n\nSecond Champion ({top2['tag']} — {top2['model']}) Source:\n```c\n{top2_code}\n```\n"

    cross_tasks = [
        ("claude-opus-5-5", "opus55_grandmaster",
         "GEN 2 GRANDMASTER CROSSOVER (Claude-Opus-5.5): Beat EVERY candidate on the leaderboard! Fuse the fastest innovations from Champion #1 and Champion #2 and push further (e.g., tighter AVX2 instruction scheduling, faster rotated centroid pruning, optimal Stage-1/Stage-2 fusion, minimal heap/branch overhead, zero cache-line waste). Strictly satisfy 7/7 verify tests, index_mb <= 27.5 MB, r_p4 >= 95.1%, r_p8 >= 97.1%!"),
        ("gpt-6.2-astra", "gpt62astra_grandmaster",
         "GEN 2 GRANDMASTER CROSSOVER (GPT-6.2-Astra): Beat EVERY candidate on the leaderboard! Fuse the fastest innovations from Champion #1 and Champion #2 and push further with surgical Kaby Lake AVX2/FMA micro-optimizations (prefetching, dual-block FastScan, adaptive error-bound pruning, fast Stage-2 bit-plane dot product). Strictly satisfy 7/7 verify tests, index_mb <= 27.5 MB, r_p4 >= 95.1%, r_p8 >= 97.1%!"),
    ]

    g2_raw = []
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(run_stream_task, 2, m, t, d, top1_code, top1["metrics"], extra_cross) for (m, t, d) in cross_tasks]
        for fut in as_completed(futs):
            g2_raw.append(fut.result())

    for rec in g2_raw:
        if rec["path"]:
            print(f"[EVAL] {rec['tag']} ({rec['model']}, {rec['meta'].get('sec',0)}s) ...", flush=True)
            rec["metrics"] = eval_candidate(Path(rec["path"]), rec["tag"])
        m = rec["metrics"]
        print(f"  -> {rec['tag']}: ok={m['ok']} stage={m.get('stage')} fitness={m.get('fitness',0):.1f} "
              f"p4={m.get('qps_p4',0):.0f}({m.get('r_p4',0)*100:.2f}%) "
              f"p8={m.get('qps_p8',0):.0f}({m.get('r_p8',0)*100:.2f}%) "
              f"hold_p8={m.get('r_hold_p8',0)*100:.2f}% idx={m.get('index_mb',0):.2f}MB"
              + (f" ERR={m.get('error','')[:160]}" if not m['ok'] else ""), flush=True)
        history.append(rec)
        if m["ok"] and m["fitness"] > best_entry["metrics"]["fitness"]:
            best_entry = rec
            print(f"  *** NEW GRAND CHAMPION: {rec['tag']} ({rec['model']}) fitness={m['fitness']:.1f} ***", flush=True)

    bal2 = get_balance()
    print(f"\n=== EVOLUTION COMPLETE | End Balance: ${bal2:.4f} (Spent this run: ~${bal0 - bal2:.4f}) ===", flush=True)
    print(f"WINNER: {best_entry['tag']} ({best_entry['model']}) | "
          f"fitness={best_entry['metrics']['fitness']:.1f} (vs Gen-0 {seed_m['fitness']:.1f}, "
          f"{best_entry['metrics']['fitness']/seed_m['fitness']:.2f}x!)", flush=True)
    save_log()


if __name__ == "__main__":
    main()
