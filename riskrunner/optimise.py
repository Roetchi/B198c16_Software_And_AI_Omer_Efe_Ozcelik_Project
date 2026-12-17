"""Budgeted test selection.

I order tests by a priority and take them while the energy budget lasts
(a greedy prefix, the usual approximation for the knapsack problem).
I always run tests with too little history first (cold start).
"""
from __future__ import annotations

import numpy as np


def select_prefix(priority: np.ndarray, cost: np.ndarray, budget: np.ndarray,
                  active: np.ndarray, forced: np.ndarray | None = None) -> np.ndarray:
    """Pick tests per commit.

    priority, cost, active, forced: (N, T). budget: (N,) in the cost unit.
    Returns a boolean (N, T) mask.
    """
    pri = np.where(active, priority, -np.inf)
    if forced is not None:
        pri = np.where(forced & active, np.inf, pri)
    order = np.argsort(-pri, axis=1, kind="stable")
    cost_sorted = np.take_along_axis(np.where(active, cost, 0.0), order, axis=1)
    inside = np.cumsum(cost_sorted, axis=1) <= budget[:, None]
    if forced is not None:
        inside |= np.take_along_axis(forced & active, order, axis=1)
    sel = np.zeros_like(inside)
    np.put_along_axis(sel, order, inside, axis=1)
    return sel & active


def risk_per_cost(risk: np.ndarray, cost: np.ndarray) -> np.ndarray:
    """Priority used by Risk Runner: failure risk per unit of energy."""
    return risk / np.maximum(cost, 1e-9)


def pick_tests(test_ids: np.ndarray, risk: np.ndarray, cost_wh: np.ndarray,
               budget_wh: float, forced: np.ndarray | None = None) -> np.ndarray:
    """Single-commit convenience wrapper that returns the chosen test ids."""
    f = None if forced is None else forced[None, :]
    sel = select_prefix(risk_per_cost(risk, cost_wh)[None, :], cost_wh[None, :],
                        np.array([budget_wh]), np.ones((1, len(risk)), bool), f)[0]
    return test_ids[sel]
