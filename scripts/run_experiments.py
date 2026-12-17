"""Run all experiments and write results/results.json plus figures.

Usage:  python scripts/run_experiments.py [--quick]
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from riskrunner.experiments import run_all
from riskrunner.reporting import make_figures


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="2 seeds, for a fast smoke run")
    args = ap.parse_args()
    res = run_all([7, 11], [7]) if args.quick else run_all()
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=1))
    make_figures(res, ROOT / "docs" / "figures")
    h = res["base"]["headline"]
    print(f"seeds={res['base']['seeds']}")
    for k in ("budget", "test_recall", "commit_detection", "energy_fraction",
              "co2e_saving", "triage_model_fq", "triage_rule_fq"):
        print(f"{k:20s} {h[k]['mean']:.3f} +/- {h[k]['std']:.3f}")


if __name__ == "__main__":
    main()
