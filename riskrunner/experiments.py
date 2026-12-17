"""Repeat the evaluation over several seeds and a few harder scenarios."""
from __future__ import annotations

import numpy as np

from .config import SimConfig
from .pipeline import STRATEGIES, evaluate, prepare

SCENARIOS = {
    "base": {},
    "noisy_flaky": {"flaky_share": 0.25},
    "rare_defects": {"buggy_rate": 0.10},
    "hidden_deps": {"visible_cross": 0.05},
}


def _mean_std(values: list[float]) -> dict:
    a = np.asarray(values, float)
    return {"mean": float(a.mean()), "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0}


def headline(r: dict) -> dict:
    op, c, t = r["operating_point"], r["carbon"], r["triage"]
    return {
        "budget": r["chosen_budget"],
        "test_recall": op["test_recall"],
        "commit_detection": op["commit_detection"],
        "time_fraction": op["time_fraction"],
        "energy_fraction": op["energy_fraction"],
        "co2e_saving": c["co2e_saving"],
        "energy_saving": c["energy_saving"],
        "median_delay_h": c["median_delay_h"],
        "missed_failures": c["missed_failures"],
        "ranker_auc": r["ranker_quality"]["auc"],
        "go": r["replay"]["go"],
        "triage_rule_fq": t["rerun_rule"]["false_quarantine"],
        "triage_rule_recall": t["rerun_rule"]["flaky_recall"],
        "triage_model_fq": t["with_rerun"]["false_quarantine"],
        "triage_model_recall": t["with_rerun"]["flaky_recall"],
        "triage_blind_fq": t["without_rerun"]["false_quarantine"],
        "triage_blind_recall": t["without_rerun"]["flaky_recall"],
        "triage_model_auc": t["with_rerun"]["auc"],
        "triage_rule_auc": t["rerun_rule"]["auc"],
    }


def run_seeds(seeds: list[int], **overrides) -> dict:
    runs = []
    for s in seeds:
        r = evaluate(prepare(SimConfig(seed=s, **overrides)))
        runs.append(r)
    heads = [headline(r) for r in runs]
    agg = {k: _mean_std([h[k] for h in heads]) for k in heads[0] if k != "go"}
    agg["go_count"] = int(sum(h["go"] for h in heads))
    curves = {}
    for strat in STRATEGIES:
        rows = []
        for i, b in enumerate(runs[0]["curves_test"][strat]):
            rows.append({"budget": b["budget"], **{
                m: [r["curves_test"][strat][i][m] for r in runs]
                for m in ("test_recall", "commit_detection", "energy_fraction")}})
        curves[strat] = rows
    imp = {f: _mean_std([r["importance"][f] for r in runs]) for f in runs[0]["importance"]}
    return {"seeds": seeds, "overrides": overrides, "headline": agg, "per_seed": heads,
            "curves_test": curves, "importance": imp,
            "carbon_detail": [r["carbon"] for r in runs],
            "triage_detail": [r["triage"] for r in runs],
            "replay_detail": [r["replay"] for r in runs],
            "grid_profile": runs[0]["grid_profile"]}


def run_all(seeds: list[int] | None = None, scenario_seeds: list[int] | None = None) -> dict:
    seeds = seeds or [7, 11, 23, 42, 101]
    scenario_seeds = scenario_seeds or seeds[:3]
    out = {"base": run_seeds(seeds), "scenarios": {}}
    for name, ov in SCENARIOS.items():
        if name == "base":
            continue
        out["scenarios"][name] = run_seeds(scenario_seeds, **ov)
    return out
