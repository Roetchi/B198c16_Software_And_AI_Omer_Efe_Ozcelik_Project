"""Safety replay: would the selection have missed real failures in the past?

My replay runs the selection over historical commits and reports every
real failure the fast lane would not have run, with a go/no-go verdict
against the configured thresholds. I run this check before the tool is
allowed to skip anything.
"""
from __future__ import annotations

import numpy as np

from .config import SafetyThresholds


def safety_replay(selected: np.ndarray, real: np.ndarray, hours: np.ndarray,
                  th: SafetyThresholds | None = None, max_listed: int = 10) -> dict:
    """Summarise a replay.

    selected, real: (commits, tests) boolean arrays. hours: commit times.
    """
    th = th or SafetyThresholds()
    total = int(real.sum())
    caught = int((selected & real).sum())
    bad_commits = real.any(1)
    detected = (selected & real).any(1)
    missed_commits = np.flatnonzero(bad_commits & ~detected)
    recall = caught / total if total else 1.0
    detection = float(detected[bad_commits].mean()) if bad_commits.any() else 1.0
    verdict = recall >= th.min_test_recall and detection >= th.min_commit_detection
    listed = []
    for c in missed_commits[:max_listed]:
        listed.append({"commit": int(c), "hour": float(hours[c]),
                       "missed_tests": [int(t) for t in np.flatnonzero(real[c])]})
    return {
        "commits_replayed": int(len(real)),
        "defective_commits": int(bad_commits.sum()),
        "real_failures": total,
        "caught": caught,
        "missed": total - caught,
        "test_recall": recall,
        "commit_detection": detection,
        "commits_fully_missed": int(len(missed_commits)),
        "go": bool(verdict),
        "verdict": "GO: safe to enable" if verdict else "NO-GO: raise the budget or retrain",
        "examples_of_missed_commits": listed,
    }
