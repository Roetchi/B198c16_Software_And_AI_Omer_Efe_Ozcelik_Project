"""FastAPI service: ask what to run, triage a failure, approve a suggestion.

My service works on the simulated history (commits of the test period),
which keeps the demo self-contained. A production deployment would need an
adapter that feeds real commits and JUnit results into the same features.
"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .config import SafetyThresholds, SimConfig
from .features import IDX
from .optimise import risk_per_cost, select_prefix
from .pipeline import Experiment, prepare, selection_at
from .replay import safety_replay
from .store import AuditStore


class SelectRequest(BaseModel):
    commit: int = Field(..., description="Commit index inside the test period")
    budget: float = Field(0.25, gt=0, le=1, description="Share of full-suite energy")


class TriageRequest(BaseModel):
    commit: int
    test: int
    threshold: float = Field(0.90, gt=0, lt=1)


class DecisionRequest(BaseModel):
    suggestion_id: int
    approver: str
    decision: str
    note: str = ""


def create_app(exp: Experiment | None = None, db_path: str = ":memory:",
               cfg: SimConfig | None = None) -> FastAPI:
    exp = exp or prepare(cfg)
    store = AuditStore(db_path)
    ds = exp.ds
    lo, hi = exp.c_val, ds.n_commits
    app = FastAPI(title="Risk Runner", version="1.0.0")

    def row(commit: int) -> int:
        if not lo <= commit < hi:
            raise HTTPException(422, f"commit must be in [{lo}, {hi})")
        return commit - lo

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "test_commits": [lo, hi - 1], "tests": ds.n_tests}

    @app.post("/select")
    def select(req: SelectRequest) -> dict:
        i = row(req.commit)
        c = req.commit
        risk = exp.risk("test")[i : i + 1]
        cost = exp.cost[c : c + 1]
        act = ds.active[c : c + 1]
        forced = exp.forced("test")[i : i + 1]
        sel = select_prefix(risk_per_cost(risk, cost), cost,
                            req.budget * (cost * act).sum(1), act, forced)[0]
        full_wh = float((cost[0] * act[0]).sum())
        chosen = [int(t) for t in sel.nonzero()[0]]
        sid = store.suggest("skip_tests", c, {"budget": req.budget, "run": len(chosen),
                                               "skip": int(act.sum()) - len(chosen)})
        return {"commit": c, "run_now": chosen, "n_run": len(chosen),
                "n_deferred": int(act.sum()) - len(chosen),
                "energy_wh_run": float((cost[0] * sel).sum()), "energy_wh_full": full_wh,
                "suggestion_id": sid, "status": "pending approval"}

    @app.post("/triage")
    def triage(req: TriageRequest) -> dict:
        row(req.commit)
        c, t = req.commit, req.test
        if not (0 <= t < ds.n_tests) or not ds.active[c, t]:
            raise HTTPException(422, "unknown or inactive test")
        if not ds.fail1[c, t]:
            raise HTTPException(409, "this test did not fail on this commit")
        import numpy as np
        p = float(exp.triage.p_flaky(exp.X[c, t][None, :], np.array([ds.retry_fail[c, t]]))[0])
        flaky = p >= req.threshold
        sid = store.suggest("quarantine" if flaky else "escalate", c, {"test": t, "p_flaky": p})
        return {"commit": c, "test": t, "p_flaky": p,
                "recommendation": "quarantine as flaky" if flaky else "treat as a real regression",
                "reran_and_failed_again": bool(ds.retry_fail[c, t]),
                "suggestion_id": sid, "status": "pending approval"}

    @app.post("/decisions")
    def decide(req: DecisionRequest) -> dict:
        try:
            store.decide(req.suggestion_id, req.approver, req.decision, req.note)
        except KeyError as e:
            raise HTTPException(404, str(e))
        except ValueError as e:
            raise HTTPException(409, str(e))
        return {"suggestion_id": req.suggestion_id, "status": store.status(req.suggestion_id)}

    @app.get("/audit")
    def audit() -> list[dict]:
        return store.audit()

    @app.get("/replay")
    def replay(budget: float = 0.25) -> dict:
        sel = selection_at(exp, "test", budget)
        s = exp.sl("test")
        return safety_replay(sel, ds.real[s], ds.hour[s], SafetyThresholds())

    return app
