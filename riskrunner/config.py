"""Configuration: simulator settings, grid carbon profile and safety thresholds."""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np


@dataclass
class SimConfig:
    """Settings for the synthetic CI-history simulator (see simulate.py)."""

    n_tests: int = 500
    n_files: int = 140
    n_modules: int = 18
    n_commits: int = 2400
    commits_per_day: int = 12
    buggy_rate: float = 0.35
    flaky_share: float = 0.10
    visible_cross: float = 0.25
    new_test_share: float = 0.12
    seed: int = 7

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SafetyThresholds:
    """Go/no-go thresholds used by the safety replay."""

    min_test_recall: float = 0.90
    min_commit_detection: float = 0.95
    max_false_quarantine: float = 0.02


TRAIN_END = 0.45
VAL_END = 0.60
WARMUP_COMMITS = 100
COLD_START_RUNS = 10


def grid_intensity_profile() -> np.ndarray:
    """My illustrative hourly grid carbon intensity in gCO2e/kWh.

    A solar-heavy shape: cleanest around midday, dirtiest in the evening
    peak. Replace this with real data from a grid-intensity API for
    production use.
    """
    h = np.arange(24)
    profile = (
        450
        - 170 * np.exp(-0.5 * ((h - 13) / 3.2) ** 2)
        + 70 * np.exp(-0.5 * ((h - 20) / 2.0) ** 2)
        - 40 * np.exp(-0.5 * ((h - 4) / 3.0) ** 2)
    )
    return profile.astype(float)
