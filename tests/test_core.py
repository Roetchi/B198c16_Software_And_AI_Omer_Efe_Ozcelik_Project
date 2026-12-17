import numpy as np
import pytest

from riskrunner.carbon import account, greenest_hour
from riskrunner.config import SafetyThresholds, SimConfig
from riskrunner.features import FEATURES, IDX, RANKER_FEATURES, build_features
from riskrunner.optimise import select_prefix
from riskrunner.replay import safety_replay
from riskrunner.simulate import simulate
from riskrunner.store import AuditStore

SMALL = SimConfig(n_tests=60, n_files=30, n_modules=6, n_commits=300, buggy_rate=0.5, seed=3)


@pytest.fixture(scope="module")
def ds():
    return simulate(SMALL)


def test_simulation_is_deterministic_and_consistent(ds):
    again = simulate(SMALL)
    assert np.array_equal(ds.real, again.real)
    assert ds.real.shape == (300, 60)
    assert not (ds.real & ~ds.fail1).any()
    assert not (ds.fail1 & ~ds.active).any()
    assert not (ds.retry_fail & ~ds.fail1).any()
    assert (np.diff(ds.hour) >= 0).all()


def test_features_do_not_leak_the_future(ds):
    X = build_features(ds)
    assert X.shape == (300, 60, len(FEATURES))
    cut = 150
    changed = simulate(SMALL)
    changed.fail1[cut:] = ~changed.fail1[cut:]
    changed.retry_fail[cut:] = changed.fail1[cut:]
    changed.runtime[cut:] = 99.0
    X2 = build_features(changed)
    keep = [i for i, n in enumerate(FEATURES) if n != "rt_z"]
    assert np.array_equal(X[:cut][..., keep], X2[:cut][..., keep])
    assert np.array_equal(X[cut][..., keep], X2[cut][..., keep])


def test_ranker_features_exclude_the_current_runtime():
    assert "rt_z" in FEATURES and "rt_z" not in RANKER_FEATURES


def test_select_prefix_respects_budget_and_forces_cold_start():
    pri = np.array([[0.9, 0.5, 0.1, 0.8]])
    cost = np.array([[2.0, 1.0, 1.0, 2.0]])
    act = np.ones((1, 4), bool)
    sel = select_prefix(pri, cost, np.array([3.0]), act)
    assert sel.tolist() == [[True, False, False, False]]
    assert (cost * sel).sum() <= 3.0
    forced = np.array([[False, False, True, False]])
    sel2 = select_prefix(pri, cost, np.array([1.0]), act, forced)
    assert sel2[0, 2]


def test_inactive_tests_are_never_selected():
    pri = np.array([[1.0, 2.0]])
    sel = select_prefix(pri, np.ones((1, 2)), np.array([5.0]), np.array([[True, False]]))
    assert sel.tolist() == [[True, False]]


def test_carbon_accounting_and_greenest_hour():
    assert greenest_hour() == 13
    full = np.full(24, 10.0)
    hours = np.arange(24, dtype=float)
    out = account(full, full * 0.25, hours, np.array([10.0]))
    assert out["baseline_g"] > out["risk_runner_g"] > 0
    assert 0 < out["co2e_saving"] < 1
    same = account(full, full, hours, np.array([0.0]))
    assert same["co2e_saving"] == pytest.approx(0.0, abs=1e-9)


def test_safety_replay_verdicts():
    real = np.zeros((10, 5), bool)
    real[2, 1] = real[5, 3] = True
    hours = np.arange(10.0)
    all_run = np.ones_like(real)
    assert safety_replay(all_run, real, hours)["go"]
    none = np.zeros_like(real)
    r = safety_replay(none, real, hours, SafetyThresholds())
    assert not r["go"] and r["commits_fully_missed"] == 2 and r["missed"] == 2


def test_audit_store_requires_a_named_approver_and_one_decision():
    s = AuditStore()
    sid = s.suggest("quarantine", 5, {"test": 3})
    with pytest.raises(ValueError):
        s.decide(sid, "  ", "approved")
    s.decide(sid, "omer", "approved", "looks flaky")
    assert s.status(sid) == "approved"
    with pytest.raises(ValueError):
        s.decide(sid, "omer", "rejected")
    with pytest.raises(KeyError):
        s.decide(999, "omer", "approved")
    assert s.audit()[0]["approver"] == "omer"


def test_pipeline_and_api_smoke():
    from fastapi.testclient import TestClient

    from riskrunner.api import create_app
    from riskrunner.pipeline import evaluate, prepare

    exp = prepare(SMALL)
    res = evaluate(exp)
    for key in ("operating_point", "carbon", "triage", "replay", "curves_test"):
        assert key in res
    assert 0 <= res["operating_point"]["test_recall"] <= 1

    client = TestClient(create_app(exp))
    assert client.get("/health").json()["status"] == "ok"
    c = exp.c_val + 5
    r = client.post("/select", json={"commit": c, "budget": 0.3}).json()
    assert r["n_run"] > 0 and r["energy_wh_run"] <= r["energy_wh_full"] + 1e-9
    assert client.post("/select", json={"commit": 1, "budget": 0.3}).status_code == 422
    d = client.post("/decisions", json={"suggestion_id": r["suggestion_id"],
                                        "approver": "tester", "decision": "approved"})
    assert d.json()["status"] == "approved"
    assert client.post("/decisions", json={"suggestion_id": r["suggestion_id"],
                                           "approver": "tester", "decision": "approved"}).status_code == 409
    assert len(client.get("/audit").json()) >= 1
    assert "go" in client.get("/replay", params={"budget": 0.5}).json()
