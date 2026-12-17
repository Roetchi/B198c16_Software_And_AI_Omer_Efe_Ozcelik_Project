"""End-to-end pipeline: simulate, build features, train, evaluate.

I split the history in time order: train (first 45% of commits),
validation (next 15%, which I use to choose the operating point and
triage threshold) and test (last 40%, which I touch only for the final
numbers).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.inspection import permutation_importance

from . import carbon
from .config import (COLD_START_RUNS, TRAIN_END, VAL_END, WARMUP_COMMITS,
                     SafetyThresholds, SimConfig, grid_intensity_profile)
from .features import RANKER_COLS, RANKER_FEATURES, IDX, actual_energy_wh, build_features, energy_wh
from .models import Ranker, Triage
from .optimise import risk_per_cost, select_prefix
from .replay import safety_replay
from .simulate import Dataset, simulate

BUDGETS = np.round(np.arange(0.05, 1.0001, 0.05), 2)
STRATEGIES = ["random", "history", "static_deps", "ml_risk", "risk_runner"]
LABELS = {
    "random": "Random order",
    "history": "Past failure rate",
    "static_deps": "Static dependencies",
    "ml_risk": "ML risk, energy budget",
    "risk_runner": "Risk Runner (risk per Wh)",
}


@dataclass
class Experiment:
    ds: Dataset
    X: np.ndarray
    cost: np.ndarray
    ranker: Ranker
    triage: Triage
    triage_blind: Triage
    c_train: int
    c_val: int

    def sl(self, part: str) -> slice:
        return {"train": slice(WARMUP_COMMITS, self.c_train),
                "val": slice(self.c_train, self.c_val),
                "test": slice(self.c_val, self.ds.n_commits)}[part]

    def risk(self, part: str) -> np.ndarray:
        return self.ranker.risk(self.X[self.sl(part)])

    def forced(self, part: str) -> np.ndarray:
        runs = np.expm1(self.X[self.sl(part)][:, :, IDX["log_runs"]])
        return runs < COLD_START_RUNS


def prepare(cfg: SimConfig | None = None, ds: Dataset | None = None) -> Experiment:
    ds = ds or simulate(cfg)
    X = build_features(ds)
    C = ds.n_commits
    c_train, c_val = int(TRAIN_END * C), int(VAL_END * C)
    cost = energy_wh(ds, X)

    tr = slice(WARMUP_COMMITS, c_train)
    act = ds.active[tr]
    y = (ds.fail1[tr] & ds.retry_fail[tr])[act]
    ranker = Ranker(seed=ds.cfg.seed).fit(X[tr][act], y)

    fl = ds.fail1[tr] & act
    Xf = X[tr][fl]
    retry = ds.retry_fail[tr][fl]
    y_flaky = ~ds.real[tr][fl]
    triage = Triage(True).fit(Xf, retry, y_flaky)
    blind = Triage(False).fit(Xf, retry, y_flaky)
    return Experiment(ds, X, cost, ranker, triage, blind, c_train, c_val)


def _priority(strategy: str, exp: Experiment, part: str, risk: np.ndarray,
              rng: np.random.Generator) -> np.ndarray:
    X = exp.X[exp.sl(part)]
    if strategy == "random":
        return rng.random(risk.shape)
    if strategy == "history":
        return X[:, :, IDX["test_rate"]]
    if strategy == "static_deps":
        return X[:, :, IDX["static_dep"]] + X[:, :, IDX["test_rate"]]
    if strategy == "ml_risk":
        return risk
    return risk_per_cost(risk, exp.cost[exp.sl(part)])


def _metrics(sel: np.ndarray, part_ds: dict) -> dict:
    real, act = part_ds["real"], part_ds["active"]
    caught = (sel & real).sum() / max(real.sum(), 1)
    bad = real.any(1)
    detect = (sel & real).any(1)[bad].mean() if bad.any() else 1.0
    t_all = (part_ds["runtime"] * act).sum()
    e_all = (part_ds["energy"] * act).sum()
    return {
        "test_recall": float(caught),
        "commit_detection": float(detect),
        "time_fraction": float((part_ds["runtime"] * sel).sum() / t_all),
        "energy_fraction": float((part_ds["energy"] * sel).sum() / e_all),
        "tests_fraction": float(sel.sum() / act.sum()),
    }


def _part(exp: Experiment, part: str) -> dict:
    s, ds = exp.sl(part), exp.ds
    return {"real": ds.real[s], "active": ds.active[s], "runtime": ds.runtime[s],
            "energy": actual_energy_wh(ds)[s]}


def budget_curves(exp: Experiment, part: str, seed: int = 0) -> dict:
    """Metrics for every strategy and budget on one split."""
    rng = np.random.default_rng(seed)
    risk = exp.risk(part)
    pd_ = _part(exp, part)
    cost = exp.cost[exp.sl(part)]
    forced = exp.forced(part)
    act = pd_["active"]
    full = (cost * act).sum(1)
    out: dict[str, list[dict]] = {}
    for strat in STRATEGIES:
        pri = _priority(strat, exp, part, risk, rng)
        rows = []
        for b in BUDGETS:
            sel = select_prefix(pri, cost, b * full, act, forced)
            rows.append({"budget": float(b), **_metrics(sel, pd_)})
        out[strat] = rows
    return out


def choose_budget(val_curve: list[dict], th: SafetyThresholds) -> float:
    """Smallest budget on validation that meets both safety thresholds."""
    for r in val_curve:
        if r["test_recall"] >= th.min_test_recall and r["commit_detection"] >= th.min_commit_detection:
            return r["budget"]
    return 1.0


def selection_at(exp: Experiment, part: str, budget: float) -> np.ndarray:
    risk = exp.risk(part)
    cost = exp.cost[exp.sl(part)]
    act = exp.ds.active[exp.sl(part)]
    pri = risk_per_cost(risk, cost)
    return select_prefix(pri, cost, budget * (cost * act).sum(1), act, exp.forced(part))


def triage_eval(exp: Experiment, th: SafetyThresholds) -> dict:
    ds = exp.ds

    def rows(part):
        s = exp.sl(part)
        fl = ds.fail1[s] & ds.active[s]
        return exp.X[s][fl], ds.retry_fail[s][fl], ~ds.real[s][fl]

    Xv, rv, yv = rows("val")
    Xt, rt, yt = rows("test")

    def stats(pred_flaky, y_flaky):
        real = ~y_flaky
        tp = (pred_flaky & y_flaky).sum()
        return {
            "flaky_precision": float(tp / max(pred_flaky.sum(), 1)),
            "flaky_recall": float(tp / max(y_flaky.sum(), 1)),
            "false_quarantine": float((pred_flaky & real).sum() / max(real.sum(), 1)),
        }

    out = {"n_failures_test": int(len(yt)), "share_flaky_test": float(yt.mean())}
    out["rerun_rule"] = {**stats(~rt, yt), "auc": float(roc_auc_score(yt, ~rt))}
    for name, model in (("with_rerun", exp.triage), ("without_rerun", exp.triage_blind)):
        pv, pt = model.p_flaky(Xv, rv), model.p_flaky(Xt, rt)
        best = 1.0001
        for thr in np.round(np.arange(0.30, 1.0, 0.005), 3):
            if stats(pv >= thr, yv)["false_quarantine"] <= th.max_false_quarantine:
                best = float(thr)
                break
        out[name] = {**stats(pt >= best, yt), "auc": float(roc_auc_score(yt, pt)),
                     "threshold": best}
    out["coefficients"] = exp.triage.coefficients()
    return out


def importance(exp: Experiment, n: int = 150_000, seed: int = 0) -> dict:
    s, ds = exp.sl("val"), exp.ds
    act = ds.active[s]
    Xv = exp.X[s][act][:, RANKER_COLS]
    yv = (ds.fail1[s] & ds.retry_fail[s])[act]
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(yv), min(n, len(yv)), replace=False)
    r = permutation_importance(exp.ranker.model, Xv[idx], yv[idx], n_repeats=3,
                               scoring="average_precision", random_state=seed)
    return {f: float(v) for f, v in zip(RANKER_FEATURES, r.importances_mean)}


def evaluate(exp: Experiment, th: SafetyThresholds | None = None) -> dict:
    th = th or SafetyThresholds()
    ds = exp.ds
    val = budget_curves(exp, "val")
    test = budget_curves(exp, "test")
    budget = choose_budget(val["risk_runner"], th)

    sel = selection_at(exp, "test", budget)
    s = exp.sl("test")
    pdt = _part(exp, "test")
    op = _metrics(sel, pdt)

    risk = exp.risk("test")
    act = pdt["active"]
    y = (ds.real[s])[act]
    rank_q = {"auc": float(roc_auc_score(y, risk[act])),
              "average_precision": float(average_precision_score(y, risk[act])),
              "positive_rate": float(y.mean())}

    e_act = pdt["energy"]
    e_full = (e_act * act).sum(1)
    e_fast = (e_act * sel).sum(1)
    hours = ds.hour[s]
    days = (hours // 24).astype(int)
    nightly = np.array([e_full[days == d][-1] for d in np.unique(days)])
    prof = grid_intensity_profile()
    carb = carbon.account(e_full, e_fast, hours, nightly, prof)

    gh = carbon.greenest_hour(prof)
    ci, ti = np.nonzero(pdt["real"] & ~sel)
    delay = (days[ci] + 1) * 24.0 + gh - hours[ci]
    carb["missed_failures"] = int(len(ci))
    carb["median_delay_h"] = float(np.median(delay)) if len(delay) else 0.0
    carb["p90_delay_h"] = float(np.percentile(delay, 90)) if len(delay) else 0.0

    replay = safety_replay(sel, pdt["real"], ds.hour[s], th)
    return {
        "config": ds.cfg.to_dict(),
        "thresholds": th.__dict__,
        "chosen_budget": budget,
        "operating_point": op,
        "ranker_quality": rank_q,
        "curves_test": test,
        "curves_val": val,
        "carbon": carb,
        "triage": triage_eval(exp, th),
        "importance": importance(exp),
        "replay": replay,
        "grid_profile": prof.tolist(),
    }
