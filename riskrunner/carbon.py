"""Carbon accounting: energy x grid intensity, and deferral to a clean hour."""
from __future__ import annotations

import numpy as np

from .config import grid_intensity_profile


def intensity_at(hours: np.ndarray, profile: np.ndarray | None = None) -> np.ndarray:
    """gCO2e/kWh at each timestamp given in hours since the start."""
    profile = grid_intensity_profile() if profile is None else profile
    return profile[(np.asarray(hours) % 24).astype(int)]


def grams(energy_wh: np.ndarray, intensity_g_per_kwh: np.ndarray) -> np.ndarray:
    return energy_wh / 1000.0 * intensity_g_per_kwh


def greenest_hour(profile: np.ndarray | None = None) -> int:
    profile = grid_intensity_profile() if profile is None else profile
    return int(np.argmin(profile))


def account(energy_full_wh: np.ndarray, energy_fast_wh: np.ndarray, hours: np.ndarray,
            nightly_wh: np.ndarray, profile: np.ndarray | None = None) -> dict:
    """Compare 'full suite on every commit' with fast lane + nightly full run.

    energy_full_wh / energy_fast_wh: per commit. hours: commit timestamps.
    nightly_wh: energy of one full run for each day, run at the greenest hour.
    """
    profile = grid_intensity_profile() if profile is None else profile
    inten = intensity_at(hours, profile)
    base_g = float(grams(energy_full_wh, inten).sum())
    fast_g = float(grams(energy_fast_wh, inten).sum())
    night_g = float(grams(nightly_wh, np.full(len(nightly_wh), profile.min())).sum())
    base_wh = float(energy_full_wh.sum())
    rr_wh = float(energy_fast_wh.sum() + nightly_wh.sum())
    return {
        "baseline_g": base_g,
        "risk_runner_g": fast_g + night_g,
        "fast_lane_g": fast_g,
        "nightly_g": night_g,
        "co2e_saving": 1.0 - (fast_g + night_g) / base_g,
        "baseline_kwh": base_wh / 1000.0,
        "risk_runner_kwh": rr_wh / 1000.0,
        "energy_saving": 1.0 - rr_wh / base_wh,
        "greenest_hour": greenest_hour(profile),
    }
