"""Synthetic CI-history simulator.

Why I use a simulator: public CI logs rarely include per-test energy,
hidden dependencies or ground-truth causes of failure, which I need to
evaluate safety. I plant known structure so I can check results against
the truth, and this is the main limitation of my study (see my report).

Planted structure
-----------------
* Tests depend on source files. Same-module dependencies are mostly
  visible to a static import graph; cross-module ones mostly are not.
* A share of commits are defective. A defective commit breaks affected
  tests with probability proportional to each test's fragility.
* Some tests are flaky: they fail at random on identical code.
* Some real defects are intermittent, so a rerun may pass.
* Each test has a runtime and a power draw, which gives energy.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import SimConfig


@dataclass
class Dataset:
    cfg: SimConfig
    test_module: np.ndarray
    file_module: np.ndarray
    static_deps: np.ndarray
    runtime_med: np.ndarray
    power_w: np.ndarray
    intro: np.ndarray
    is_flaky: np.ndarray
    changed: np.ndarray
    lines: np.ndarray
    hour: np.ndarray
    active: np.ndarray
    fail1: np.ndarray
    retry_fail: np.ndarray
    runtime: np.ndarray
    real: np.ndarray
    true_deps: np.ndarray

    def save(self, path: str | Path) -> None:
        arrays = {k: v for k, v in self.__dict__.items() if isinstance(v, np.ndarray)}
        np.savez_compressed(path, cfg=json.dumps(self.cfg.to_dict()), **arrays)

    @classmethod
    def load(cls, path: str | Path) -> "Dataset":
        z = np.load(path, allow_pickle=False)
        cfg = SimConfig(**json.loads(str(z["cfg"])))
        arrays = {k: z[k] for k in z.files if k != "cfg"}
        return cls(cfg=cfg, **arrays)

    @property
    def n_commits(self) -> int:
        return self.changed.shape[0]

    @property
    def n_tests(self) -> int:
        return self.static_deps.shape[0]


def simulate(cfg: SimConfig | None = None) -> Dataset:
    cfg = cfg or SimConfig()
    rng = np.random.default_rng(cfg.seed)
    T, F, M, C = cfg.n_tests, cfg.n_files, cfg.n_modules, cfg.n_commits

    test_mod = rng.integers(0, M, T)
    file_mod = rng.integers(0, M, F)
    file_mod[:M] = np.arange(M)

    true_deps = np.zeros((T, F), bool)
    for t in range(T):
        k = int(rng.integers(2, 7))
        same = np.flatnonzero(file_mod == test_mod[t])
        other = np.flatnonzero(file_mod != test_mod[t])
        n_same = min(len(same), max(1, int(round(k * 0.7))))
        deps = list(rng.choice(same, n_same, replace=False))
        deps += list(rng.choice(other, k - n_same, replace=False))
        true_deps[t, deps] = True

    same_mod = file_mod[None, :] == test_mod[:, None]
    visible = rng.random((T, F)) < np.where(same_mod, 0.75, cfg.visible_cross)
    spurious = rng.random((T, F)) < 0.004
    static_deps = (true_deps & visible) | spurious

    fragility = np.clip(rng.lognormal(np.log(0.04), 1.0, T), 0.002, 0.8)
    is_flaky = rng.random(T) < cfg.flaky_share
    flaky_rate = np.where(is_flaky, rng.beta(1.5, 40, T) + 0.005, 0.0)
    runtime_med = rng.lognormal(np.log(4.0), 1.0, T)
    runtime_cv = np.where(is_flaky, 0.5, 0.15)
    power_w = rng.uniform(20, 80, T)
    new = rng.random(T) < cfg.new_test_share
    intro = np.where(new, rng.integers(int(0.1 * C), int(0.8 * C), T), 0)

    changed = np.zeros((C, F), bool)
    lines = np.clip(rng.lognormal(3.5, 1.0, C), 1, 3000)
    for c in range(C):
        k = min(6, 1 + int(rng.poisson(1.4)))
        m = int(rng.integers(0, M))
        pool = np.flatnonzero(file_mod == m)
        n_in = min(len(pool), max(1, int(round(k * 0.7))))
        files = list(rng.choice(pool, n_in, replace=False))
        rest = np.setdiff1d(np.arange(F), files)
        files += list(rng.choice(rest, k - n_in, replace=False)) if k > n_in else []
        changed[c, files] = True

    day = np.arange(C) // cfg.commits_per_day
    hod = np.clip(rng.normal(13, 3, C), 7, 21)
    for d in np.unique(day):
        idx = np.flatnonzero(day == d)
        hod[idx] = np.sort(hod[idx])
    hour = day * 24.0 + hod

    active = np.arange(C)[:, None] >= intro[None, :]
    affected = (changed.astype(np.float32) @ true_deps.T.astype(np.float32)) > 0
    buggy = rng.random(C) < cfg.buggy_rate
    scale = np.clip(0.6 + 0.25 * np.log10(lines), 0.5, 1.6)
    p_def = buggy[:, None] * affected * fragility[None, :] * scale[:, None]
    real = (rng.random((C, T)) < p_def) & active
    env = (rng.random((C, T)) < 0.0004) & active & ~real
    flake = (rng.random((C, T)) < flaky_rate[None, :]) & active
    fail1 = real | env | flake

    intermittent = real & (rng.random((C, T)) < 0.15)
    retry_p = np.where(
        real,
        np.where(intermittent, 0.6, 0.97),
        np.where(env & ~flake, 0.1, flaky_rate[None, :]),
    )
    retry_fail = fail1 & (rng.random((C, T)) < retry_p)

    runtime = runtime_med[None, :] * np.exp(rng.normal(0, 1, (C, T)) * runtime_cv[None, :])
    timeout = flake & ~real
    runtime = runtime * np.where(timeout, np.exp(rng.normal(0.4, 0.3, (C, T))), 1.0)
    runtime = runtime * np.where(real, 0.8, 1.0)

    return Dataset(
        cfg=cfg,
        test_module=test_mod,
        file_module=file_mod,
        static_deps=static_deps,
        runtime_med=runtime_med,
        power_w=power_w,
        intro=intro,
        is_flaky=is_flaky,
        changed=changed,
        lines=lines,
        hour=hour,
        active=active,
        fail1=fail1,
        retry_fail=retry_fail,
        runtime=runtime.astype(np.float32),
        real=real,
        true_deps=true_deps,
    )
