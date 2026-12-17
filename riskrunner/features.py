"""Leak-free feature extraction.

I build the features for commit c from outcomes of commits before c only.
I update the history after I have written the features for that commit.
"""
from __future__ import annotations

import numpy as np

from .simulate import Dataset

FEATURES = [
    "static_dep",
    "same_module",
    "cofail_max",
    "cofail_sum",
    "cofail_evidence",
    "test_rate",
    "since_fail",
    "flake_share",
    "log_runtime",
    "rt_z",
    "n_files",
    "log_lines",
    "log_runs",
]
IDX = {n: i for i, n in enumerate(FEATURES)}
RANKER_FEATURES = [n for n in FEATURES if n != "rt_z"]
RANKER_COLS = [IDX[n] for n in RANKER_FEATURES]
_PRIOR_STRENGTH = 5.0
_PRIOR_RATE = 0.02


def build_features(ds: Dataset) -> np.ndarray:
    """Return X with shape (commits, tests, len(FEATURES)), float32."""
    C, T = ds.n_commits, ds.n_tests
    F = ds.changed.shape[1]
    X = np.zeros((C, T, len(FEATURES)), np.float32)

    runs = np.zeros(T)
    fail_cnt = np.zeros(T)
    real_cnt = np.zeros(T)
    flake_ev = np.zeros(T)
    last_fail = np.full(T, -1.0)
    rt_n = np.zeros(T)
    rt_mean = np.zeros(T)
    rt_m2 = np.zeros(T)
    touch = np.zeros((F, T))
    cf = np.zeros((F, T))
    static_f = ds.static_deps.astype(np.float32)
    mod_match = (ds.file_module[None, :] == ds.test_module[:, None]).astype(np.float32)
    default_log_rt = np.log(4.0)

    for c in range(C):
        ch = np.flatnonzero(ds.changed[c])
        act = ds.active[c]

        rate = (cf[ch] + _PRIOR_STRENGTH * _PRIOR_RATE) / (touch[ch] + _PRIOR_STRENGTH)
        X[c, :, IDX["static_dep"]] = static_f[:, ch].max(1)
        X[c, :, IDX["same_module"]] = mod_match[:, ch].max(1)
        X[c, :, IDX["cofail_max"]] = rate.max(0)
        X[c, :, IDX["cofail_sum"]] = rate.sum(0)
        X[c, :, IDX["cofail_evidence"]] = cf[ch].max(0)
        X[c, :, IDX["test_rate"]] = (real_cnt + 0.5) / (runs + 50.0)
        X[c, :, IDX["since_fail"]] = np.log1p(np.where(last_fail < 0, c + 1, c - last_fail))
        X[c, :, IDX["flake_share"]] = (flake_ev + 0.2) / (fail_cnt + 2.0)
        mean_rt = np.where(rt_n > 0, rt_mean, default_log_rt)
        X[c, :, IDX["log_runtime"]] = mean_rt
        sd = np.sqrt(np.where(rt_n > 2, rt_m2 / np.maximum(rt_n - 1, 1), 0.25)) + 0.05
        cur = np.log(np.maximum(ds.runtime[c], 1e-3))
        X[c, :, IDX["rt_z"]] = np.clip((cur - mean_rt) / sd, -6, 6)
        X[c, :, IDX["n_files"]] = len(ch)
        X[c, :, IDX["log_lines"]] = np.log1p(ds.lines[c])
        X[c, :, IDX["log_runs"]] = np.log1p(runs)

        f1 = ds.fail1[c] & act
        obs_real = f1 & ds.retry_fail[c]
        runs += act
        fail_cnt += f1
        real_cnt += obs_real
        flake_ev += f1 & ~ds.retry_fail[c]
        last_fail[obs_real] = c
        touch[ch] += act[None, :]
        cf[ch] += obs_real[None, :]
        lr = np.log(np.maximum(ds.runtime[c], 1e-3))
        ok = act
        rt_n[ok] += 1
        delta = lr[ok] - rt_mean[ok]
        rt_mean[ok] += delta / rt_n[ok]
        rt_m2[ok] += delta * (lr[ok] - rt_mean[ok])
    return X


def energy_wh(ds: Dataset, X: np.ndarray) -> np.ndarray:
    """Estimated energy per (commit, test) in Wh, from past runtimes."""
    est_rt = np.exp(X[:, :, IDX["log_runtime"]])
    return est_rt * ds.power_w[None, :] / 3600.0


def actual_energy_wh(ds: Dataset) -> np.ndarray:
    return ds.runtime * ds.power_w[None, :] / 3600.0
