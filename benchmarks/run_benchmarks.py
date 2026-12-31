#!/usr/bin/env python3
"""Parity, statistical validation, and scale benchmark runner for causalforest-rs.

Compares the compiled release `causalforest` binary against independent Python
(NumPy / SciPy / scikit-learn) reference implementations on:
1. Exact depth-2 Policy Tree global optimality vs brute-force search (max_abs_diff <= 1e-10).
2. Non-circular statistical validation (honest Causal Forest CATE corr/RMSE & BLB coverage,
   Instrumental Forest CLATE recovery, Log-Rank Survival Forest C-index, Quantile Forest coverage).
3. Large-scale N=50,000, p=20, 200-tree multi-threaded Causal Forest benchmark vs scikit-learn.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from generate_data import (
    generate_causal_dgp,
    generate_iv_dgp,
    generate_policy_dgp,
    generate_quantile_dgp,
    generate_survival_dgp,
)
from scipy.stats import pearsonr
from sklearn.ensemble import RandomForestRegressor

REPO_ROOT = Path(__file__).resolve().parent.parent
RUST_BIN = REPO_ROOT / "target" / "release" / "causalforest"
RESULTS_PATH = REPO_ROOT / "benchmarks" / "results.json"


def _brute_force_depth1(idxs: np.ndarray, x: np.ndarray, gamma: np.ndarray) -> float:
    if len(idxs) == 0:
        return 0.0
    best = float(np.max(np.sum(gamma[idxs], axis=0)))
    p = x.shape[1]
    for j in range(p):
        vals = np.unique(x[idxs, j])
        for a, b in itertools.pairwise(vals):
            thr = 0.5 * (a + b)
            mask = x[idxs, j] <= thr
            l_idx = idxs[mask]
            r_idx = idxs[~mask]
            val = float(np.max(np.sum(gamma[l_idx], axis=0)) + np.max(np.sum(gamma[r_idx], axis=0)))
            best = max(best, val)
    return best


def _brute_force_depth2(x: np.ndarray, gamma: np.ndarray) -> float:
    n = x.shape[0]
    all_idx = np.arange(n)
    best = _brute_force_depth1(all_idx, x, gamma)
    for j in range(x.shape[1]):
        vals = np.unique(x[:, j])
        for a, b in itertools.pairwise(vals):
            thr = 0.5 * (a + b)
            mask = x[:, j] <= thr
            val = _brute_force_depth1(all_idx[mask], x, gamma) + _brute_force_depth1(
                all_idx[~mask], x, gamma
            )
            best = max(best, val)
    return best


def python_scale_causal_forest(payload: dict, n_trees: int = 200) -> dict:
    """Robinson orthogonalized Causal Forest pipeline in scikit-learn (multi-threaded)."""
    x = np.asarray(payload["x"], dtype=np.float64)
    y = np.asarray(payload["y"], dtype=np.float64)
    w = np.asarray(payload["w"], dtype=np.float64)

    n = x.shape[0]
    half = n // 2
    rf_y1 = RandomForestRegressor(
        n_estimators=100, min_samples_leaf=5, max_features="sqrt", n_jobs=-1, random_state=101
    )
    rf_y2 = RandomForestRegressor(
        n_estimators=100, min_samples_leaf=5, max_features="sqrt", n_jobs=-1, random_state=102
    )
    rf_y1.fit(x[:half], y[:half])
    rf_y2.fit(x[half:], y[half:])
    y_hat = np.empty(n, dtype=np.float64)
    y_hat[half:] = rf_y1.predict(x[half:])
    y_hat[:half] = rf_y2.predict(x[:half])

    rf_w1 = RandomForestRegressor(
        n_estimators=100, min_samples_leaf=5, max_features="sqrt", n_jobs=-1, random_state=201
    )
    rf_w2 = RandomForestRegressor(
        n_estimators=100, min_samples_leaf=5, max_features="sqrt", n_jobs=-1, random_state=202
    )
    rf_w1.fit(x[:half], w[:half])
    rf_w2.fit(x[half:], w[half:])
    w_hat = np.empty(n, dtype=np.float64)
    w_hat[half:] = rf_w1.predict(x[half:])
    w_hat[:half] = rf_w2.predict(x[:half])

    y_cent = y - y_hat
    w_cent = w - w_hat
    denom = np.where(np.abs(w_cent) > 1e-3, w_cent, np.sign(w_cent) * 1e-3 + 1e-3)
    pseudo = y_cent / denom
    weights = w_cent**2

    rf_tau = RandomForestRegressor(
        n_estimators=n_trees,
        min_samples_leaf=5,
        max_samples=0.5,
        max_features="sqrt",
        n_jobs=-1,
        random_state=42,
    )
    rf_tau.fit(x, pseudo, sample_weight=weights)
    tau_hat = rf_tau.predict(x)
    return {"ate": float(np.mean(tau_hat))}


def _measure_cmd(cmd: list[str], runs: int = 3) -> tuple[float, float, bytes]:
    use_time_l = sys.platform == "darwin" and Path("/usr/bin/time").exists()
    subprocess.run(cmd, capture_output=True, check=True)

    times_ms: list[float] = []
    rss_mibs: list[float] = []
    last_stdout = b""
    for _ in range(runs):
        full_cmd = ["/usr/bin/time", "-l", *cmd] if use_time_l else cmd
        t0 = time.perf_counter()
        proc = subprocess.run(full_cmd, capture_output=True, check=True)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        times_ms.append(dt_ms)
        last_stdout = proc.stdout
        if use_time_l:
            stderr_txt = proc.stderr.decode("utf-8", errors="replace")
            m = re.search(r"(\d+)\s+maximum resident set size", stderr_txt)
            if m:
                rss_mibs.append(int(m.group(1)) / (1024.0 * 1024.0))
    return (
        float(statistics.median(times_ms)),
        float(statistics.median(rss_mibs)) if rss_mibs else 0.0,
        last_stdout,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run causalforest-rs parity & scale benchmarks")
    parser.add_argument("--check", action="store_true", help="Verify without overwriting results.json")
    parser.add_argument("--out", type=Path, default=None, help="Output JSON path")
    args = parser.parse_args()

    if not RUST_BIN.exists():
        subprocess.run(
            ["cargo", "build", "--release", "-p", "causalforest-cli"],
            cwd=REPO_ROOT,
            check=True,
        )

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)

        # 1. Exact depth-2 Policy Tree parity vs independent Python brute-force search
        pol_dgp = generate_policy_dgp(n=18, p=2, k=3, seed=20261230)
        pol_in = tmp / "policy.json"
        pol_in.write_text(json.dumps(pol_dgp), encoding="utf-8")
        pol_raw = subprocess.run(
            [str(RUST_BIN), "policy-tree", "--input", str(pol_in), "--depth", "2"],
            capture_output=True,
            check=True,
            text=True,
        )
        rust_reward = float(json.loads(pol_raw.stdout)["total_reward"])
        py_reward = _brute_force_depth2(
            np.asarray(pol_dgp["x"], dtype=np.float64),
            np.asarray(pol_dgp["gamma"], dtype=np.float64),
        )
        max_abs_diff = abs(rust_reward - py_reward)
        max_rel_diff = max_abs_diff / max(abs(py_reward), 1e-15)
        if max_abs_diff > 1e-10:
            raise RuntimeError(f"Policy tree exact parity failed: diff={max_abs_diff}")

        # 2. Statistical Validation Suite (Causal, IV, Survival, Quantile)
        causal_dgp = generate_causal_dgp(n=1200, p=6, seed=101)
        causal_in = tmp / "causal_val.json"
        causal_in.write_text(json.dumps(causal_dgp), encoding="utf-8")
        c_raw = subprocess.run(
            [str(RUST_BIN), "causal", "--input", str(causal_in), "--trees", "200", "--variance"],
            capture_output=True,
            check=True,
            text=True,
        )
        c_out = json.loads(c_raw.stdout)
        oob_tau = np.asarray(c_out["oob_predictions"], dtype=np.float64)
        oob_se = np.asarray(c_out["oob_std_errors"], dtype=np.float64)
        true_tau = np.asarray(causal_dgp["true_tau"], dtype=np.float64)
        cate_corr = float(pearsonr(oob_tau, true_tau).statistic)
        cate_rmse = float(np.sqrt(np.mean((oob_tau - true_tau) ** 2)))
        blb_cov = float(np.mean(np.abs(true_tau - oob_tau) <= 1.96 * oob_se))

        iv_dgp = generate_iv_dgp(n=1200, p=4, seed=202)
        iv_dgp["x_test"] = iv_dgp["x"][:300]
        iv_in = tmp / "iv_val.json"
        iv_in.write_text(json.dumps(iv_dgp), encoding="utf-8")
        iv_raw = subprocess.run(
            [str(RUST_BIN), "instrumental", "--input", str(iv_in), "--trees", "300", "--min-node", "15"],
            capture_output=True,
            check=True,
            text=True,
        )
        iv_out = json.loads(iv_raw.stdout)
        iv_corr = float(
            pearsonr(
                np.asarray(iv_out["predictions"], dtype=np.float64),
                np.asarray(iv_dgp["true_tau"][:300], dtype=np.float64),
            ).statistic
        )

        surv_dgp = generate_survival_dgp(n=800, p=4, seed=303)
        surv_in = tmp / "surv_val.json"
        surv_in.write_text(json.dumps(surv_dgp), encoding="utf-8")
        surv_raw = subprocess.run(
            [str(RUST_BIN), "survival", "--input", str(surv_in), "--trees", "100", "--no-honesty"],
            capture_output=True,
            check=True,
            text=True,
        )
        surv_c_idx = float(json.loads(surv_raw.stdout)["oob_c_index"])

        q_dgp = generate_quantile_dgp(n=1000, p=3, seed=404)
        q_in = tmp / "q_val.json"
        q_in.write_text(json.dumps(q_dgp), encoding="utf-8")
        q_raw = subprocess.run(
            [str(RUST_BIN), "quantile", "--input", str(q_in), "--trees", "150", "--quantiles", "0.1,0.5,0.9"],
            capture_output=True,
            check=True,
            text=True,
        )
        q_preds = np.asarray(json.loads(q_raw.stdout)["predictions"], dtype=np.float64)
        y_q = np.asarray(q_dgp["y"], dtype=np.float64)
        q_cov = float(np.mean((y_q >= q_preds[:, 0]) & (y_q <= q_preds[:, 2])))

        # 3. Large-Scale Multi-Threaded Benchmark: N=50,000, p=20, 200 trees
        scale_dgp = generate_causal_dgp(n=50000, p=20, seed=20261231)
        scale_in = tmp / "scale_50k.json"
        scale_in.write_text(
            json.dumps({"x": scale_dgp["x"], "y": scale_dgp["y"], "w": scale_dgp["w"]}),
            encoding="utf-8",
        )

        rust_ms, rust_rss, rust_stdout = _measure_cmd(
            [str(RUST_BIN), "bench", "--input", str(scale_in), "--trees", "200"],
            runs=3,
        )
        threads_used = int(json.loads(rust_stdout.decode("utf-8"))["threads"])

        py_bench_script = tmp / "py_scale.py"
        py_bench_script.write_text(
            f"""
import json, sys
sys.path.insert(0, {str(REPO_ROOT / "benchmarks")!r})
from run_benchmarks import python_scale_causal_forest
with open(sys.argv[1], "r", encoding="utf-8") as fh:
    payload = json.load(fh)
print(json.dumps(python_scale_causal_forest(payload, n_trees=200)))
""",
            encoding="utf-8",
        )
        py_ms, py_rss, _ = _measure_cmd(
            [sys.executable, str(py_bench_script), str(scale_in)],
            runs=3,
        )

        receipt = {
            "repo": "causalforest-rs",
            "crate": "causalforest",
            "domain": "econometrics",
            "measured_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "primary_host": "m5",
            "threads": threads_used,
            "engines": {
                "rust_m5": {
                    "median_ms": round(rust_ms, 3),
                    "scale_ms_median": round(rust_ms, 3),
                    "peak_rss_mib": round(rust_rss, 3),
                    "n_obs": 50000,
                    "p_features": 20,
                    "n_trees": 200,
                    "threads": threads_used,
                },
                "python_m5": {
                    "median_ms": round(py_ms, 3),
                    "scale_ms_median": round(py_ms, 3),
                    "peak_rss_mib": round(py_rss, 3),
                    "n_obs": 50000,
                    "p_features": 20,
                    "n_trees": 200,
                    "threads": os.cpu_count() or threads_used,
                },
            },
            "speedups": {
                "rust_vs_python": round(py_ms / rust_ms, 2) if rust_ms > 0 else 0.0,
            },
            "parity": {
                "max_abs_diff": max_abs_diff,
                "max_rel_diff": max_rel_diff,
            },
            "statistical_validation": {
                "cate_oob_corr": round(cate_corr, 4),
                "cate_oob_rmse": round(cate_rmse, 4),
                "blb_95_coverage": round(blb_cov, 4),
                "iv_clate_corr": round(iv_corr, 4),
                "survival_oob_c_index": round(surv_c_idx, 4),
                "quantile_80_coverage": round(q_cov, 4),
            },
        }
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        elif not args.check:
            RESULTS_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
