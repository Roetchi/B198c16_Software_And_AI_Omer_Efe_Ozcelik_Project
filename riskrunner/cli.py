"""Command-line interface:  python -m riskrunner <command>"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import SafetyThresholds, SimConfig


def _exp(seed: int):
    from .pipeline import prepare
    return prepare(SimConfig(seed=seed))


def cmd_demo(a: argparse.Namespace) -> None:
    from .pipeline import evaluate
    r = evaluate(_exp(a.seed))
    op, c, t = r["operating_point"], r["carbon"], r["triage"]
    print(f"Risk Runner demo (seed {a.seed}, simulated CI history)")
    print(f"  budget chosen on validation : {r['chosen_budget']:.0%} of full-suite energy")
    print(f"  real failing tests caught   : {op['test_recall']:.1%}")
    print(f"  defective commits detected  : {op['commit_detection']:.1%}")
    print(f"  fast-lane time / energy     : {op['time_fraction']:.1%} / {op['energy_fraction']:.1%}")
    print(f"  CO2e saving (illustrative)  : {c['co2e_saving']:.1%}")
    print(f"  median delay if missed      : {c['median_delay_h']:.1f} h (found by nightly run)")
    print(f"  flaky triage false quarantine: {t['with_rerun']['false_quarantine']:.1%} "
          f"(rerun rule: {t['rerun_rule']['false_quarantine']:.1%})")
    print(f"  safety replay               : {r['replay']['verdict']}")


def cmd_simulate(a: argparse.Namespace) -> None:
    from .simulate import simulate
    ds = simulate(SimConfig(seed=a.seed))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    ds.save(a.out)
    print(f"wrote {a.out}: {ds.n_commits} commits x {ds.n_tests} tests, "
          f"{int(ds.real.sum())} real failures, {int((ds.fail1 & ~ds.real).sum())} flaky/env failures")


def cmd_select(a: argparse.Namespace) -> None:
    import numpy as np
    from .optimise import risk_per_cost, select_prefix
    exp = _exp(a.seed)
    ds, i = exp.ds, a.commit - exp.c_val
    if not 0 <= i < ds.n_commits - exp.c_val:
        raise SystemExit(f"commit must be in [{exp.c_val}, {ds.n_commits - 1}]")
    risk = exp.risk("test")[i : i + 1]
    cost, act = exp.cost[a.commit : a.commit + 1], ds.active[a.commit : a.commit + 1]
    sel = select_prefix(risk_per_cost(risk, cost), cost, a.budget * (cost * act).sum(1), act,
                        exp.forced("test")[i : i + 1])[0]
    top = np.argsort(-risk[0])[:5]
    print(f"commit {a.commit}: run {int(sel.sum())} of {int(act.sum())} tests now "
          f"({(cost[0]*sel).sum()/(cost[0]*act[0]).sum():.0%} of full-suite energy)")
    print("highest-risk tests:", ", ".join(f"t{t} ({risk[0][t]:.1%})" for t in top))
    print("actual real failures in this commit:", [int(t) for t in np.flatnonzero(ds.real[a.commit])])


def cmd_replay(a: argparse.Namespace) -> None:
    from .pipeline import selection_at
    from .replay import safety_replay
    exp = _exp(a.seed)
    s = exp.sl("test")
    r = safety_replay(selection_at(exp, "test", a.budget), exp.ds.real[s], exp.ds.hour[s],
                      SafetyThresholds())
    print(json.dumps(r, indent=2))


def cmd_experiments(a: argparse.Namespace) -> None:
    from .experiments import run_all
    from .reporting import make_figures, write_dashboard
    res = run_all([7, 11] if a.quick else None, [7] if a.quick else None)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=1))
    make_figures(res, Path("docs/figures"))
    write_dashboard(res, Path("docs/figures"), Path("docs/dashboard.html"))
    print(f"wrote {out/'results.json'}, figures and docs/dashboard.html")


def cmd_dashboard(a: argparse.Namespace) -> None:
    from .reporting import write_dashboard
    res = json.loads(Path(a.results).read_text())
    write_dashboard(res, Path("docs/figures"), Path(a.out))
    print(f"wrote {a.out}")


def cmd_serve(a: argparse.Namespace) -> None:
    import uvicorn
    from .api import create_app
    uvicorn.run(create_app(_exp(a.seed), a.db), host=a.host, port=a.port)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="riskrunner", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo", help="train and evaluate once, print a summary")
    d.add_argument("--seed", type=int, default=7)
    d.set_defaults(fn=cmd_demo)

    s = sub.add_parser("simulate", help="write a simulated CI history to a file")
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--out", default="data/sim.npz")
    s.set_defaults(fn=cmd_simulate)

    se = sub.add_parser("select", help="show what would run for one test-period commit")
    se.add_argument("--commit", type=int, default=1900)
    se.add_argument("--budget", type=float, default=0.25)
    se.add_argument("--seed", type=int, default=7)
    se.set_defaults(fn=cmd_select)

    r = sub.add_parser("replay", help="safety replay over the test period")
    r.add_argument("--budget", type=float, default=0.25)
    r.add_argument("--seed", type=int, default=7)
    r.set_defaults(fn=cmd_replay)

    e = sub.add_parser("experiments", help="run all experiments, figures and dashboard")
    e.add_argument("--quick", action="store_true")
    e.add_argument("--out", default="results")
    e.set_defaults(fn=cmd_experiments)

    db = sub.add_parser("dashboard", help="rebuild the HTML dashboard from results.json")
    db.add_argument("--results", default="results/results.json")
    db.add_argument("--out", default="docs/dashboard.html")
    db.set_defaults(fn=cmd_dashboard)

    sv = sub.add_parser("serve", help="start the FastAPI service")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    sv.add_argument("--seed", type=int, default=7)
    sv.add_argument("--db", default="audit.sqlite")
    sv.set_defaults(fn=cmd_serve)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
