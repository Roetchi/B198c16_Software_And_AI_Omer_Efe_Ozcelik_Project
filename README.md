# Risk Runner

**Carbon-budgeted test selection with flaky-failure triage for CI pipelines.**

Author: Ömer Efe Özçelik (GH1040263), B198c16 Software and AI, Gisma University of Applied Sciences.

CI usually runs all tests on every commit. This is slow, wastes energy, and often results in failures due to some tests being flaky and failing intermittently. I built Risk Runner to determine which tests to run at this time, when to run others, and if a test failure is meaningful, with a human in the loop.

## Key features

This is what I implemented:

| Feature | What it does | Code |
|---|---|---|
| Failure-risk ranker | I use gradient-boosted trees to predict the chance that a test really fails for a given commit, using history, co-failure and static-dependency features | `riskrunner/models.py`, `features.py` |
| Energy-budgeted selection | I take tests in order of risk per watt-hour until the energy budget is used. New tests always run (cold start) | `riskrunner/optimise.py` |
| Carbon-aware deferral | I run skipped tests once a day in a nightly batch at the greenest grid hour | `riskrunner/carbon.py` |
| Flaky triage | A logistic regression labels each failure as flaky or real, and I can explain its coefficients | `riskrunner/models.py` |
| Safety replay | I backtest the policy on past commits and return go/no-go | `riskrunner/replay.py` |
| Approval gate and audit log | Skips and quarantines stay suggestions until a named person approves; I store every decision in SQLite | `riskrunner/store.py`, `api.py` |
| API and dashboard | A FastAPI service and a static HTML dashboard that I wrote | `riskrunner/api.py`, `docs/dashboard.html` |

![Architecture](docs/figures/architecture.png)

## Results (simulated CI history, 5 seeds, test period)

| Metric | Result |
|---|---|
| Real failing tests caught by the fast lane | 92.0% ± 3.2 |
| Fast-lane energy (share of full suite) | 23.3% ± 6.6 |
| Defective commits with a failure caught | 97.7% ± 1.6 |
| CO2e saving (illustrative grid profile) | 69.5% ± 6.6 |
| Real failures wrongly quarantined: rerun rule vs model | 8.0% vs 2.0% |
| Safety replay verdict | go in 4 of 5 seeds |

![Recall against energy](docs/figures/recall_vs_budget.png)

**Important:** I'm looking at results from a simulator with a predefined structure (riskrunner/simulate.py). Most CI logs don't report energy or the reason for failure of individual tests. The numbers reflect how this approach might work, not in practice on a real codebase. I made assumptions about energy per test and the carbon profile of that energy. I discuss the validity of these assumptions in my report.

## Install

```bash
git clone <this repository>
cd risk-runner
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.10 or newer.

## Run

```bash
python -m riskrunner demo                        # train, evaluate, print a summary (about 30 s)
python -m riskrunner select --commit 1900 --budget 0.25   # what would run for one commit
python -m riskrunner replay --budget 0.25        # safety replay (JSON)
python -m riskrunner serve                       # API on http://127.0.0.1:8000/docs
python scripts/run_experiments.py                # all experiments, figures, results.json (about 5 min)
python scripts/run_experiments.py --quick        # 2 seeds, faster
python -m riskrunner dashboard                   # rebuild docs/dashboard.html from results/results.json
python -m pytest                                 # 9 tests
```

### API example

```bash
curl -X POST localhost:8000/select -H 'content-type: application/json' \
     -d '{"commit": 1900, "budget": 0.25}'
curl -X POST localhost:8000/decisions -H 'content-type: application/json' \
     -d '{"suggestion_id": 1, "approver": "your name", "decision": "approved"}'
curl localhost:8000/audit
```

Endpoints: `GET /health`, `POST /select`, `POST /triage`, `POST /decisions`, `GET /audit`, `GET /replay`.
Commits are indices into the simulated test period (1440 to 2399 with default settings).

## Repository layout

```
riskrunner/      package: simulate, features, models, optimise, carbon, replay, store, api, cli, reporting
scripts/         run_experiments.py
tests/           pytest suite (leakage, budget, carbon, replay, audit, API)
results/         results.json from the reported run
docs/            figures and dashboard.html
```

## Method in brief

1. I model a history of CI runs: tests run, files involved, dependencies, broken and flaky runs, costs and energy of these runs.
2. My additions to that history for each run are based on everything that came before (a test verifies no leakage).
3. I train on the first 45% of history, pick the energy budget and level of risk to run at based on the next 15% and then summarize the remaining 40%.
4. I choose runs to do within that budget based on risk per unit energy and run everything else at the greenest time of day (night).
5. I run and verify this choice against the history.

## Limitations

I simulate my data and model the energy. The grid profile provided is representative. The validation budget didn't always hold. There are sporadic real issues that manifest as flake, so I need approval to quarantine these. You'd need an adapter providing real data and JUnit results to features.py to use this for other work, which I haven't provided.

## Licence

MIT, see `LICENSE`.
