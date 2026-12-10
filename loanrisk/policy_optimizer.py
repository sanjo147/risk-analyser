"""Cost-sensitive 3-tier credit policy: Auto-Approve / Manual Review / Auto-Decline.

The model only supplies calibrated default probabilities (PD); this module turns them into a policy by choosing
two cut-offs, t_low < t_high, that minimise expected cost on a *validation* set:

    PD <  t_low            -> Auto-Approve
    t_low <= PD < t_high   -> Manual Underwriting Review
    PD >= t_high           -> Auto-Decline

Cost model (per applicant, in units of "one false positive" = the margin lost by declining a good borrower):

    Auto-Approve   good: 0                      bad: cost_fn            (a missed default)
    Auto-Decline   good: cost_fp (= 1)          bad: 0
    Manual Review  every case: review_cost, then the underwriter is assumed to
                   decline `review_catch_rate` of bad applicants (the rest cost cost_fn) and to wrongly
                   decline `review_false_decline` of good applicants (each costs cost_fp).

The review assumptions are business inputs, not something the data can tell us; they are parameters so the
sensitivity can be shown. With well-calibrated PDs the cost-optimal *binary* cut-off is
cost_fp / (cost_fp + cost_fn) (e.g. 1/6 = 0.167 for a 5x cost ratio), which is why calibration matters.

The "false negative rate" constraint applies to the automated decision: the share of all defaulters that
reach Auto-Approve (defaulters routed to review are not auto-approved).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class CostModel:
    cost_fn: float = 5.0
    cost_fp: float = 1.0
    review_cost: float = 0.10
    review_catch_rate: float = 0.50
    review_false_decline: float = 0.20


def tier_outcomes(y, p, t_low: float, t_high: float, cost: CostModel) -> dict:
    """Counts, rates and expected cost of a (t_low, t_high) policy on labelled data."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    approve, decline = p < t_low, p >= t_high
    review = ~approve & ~decline
    bad, good = y == 1, y == 0
    n, n_bad = len(y), max(int(bad.sum()), 1)

    c = (cost.cost_fn * (approve & bad).sum()
         + cost.cost_fp * (decline & good).sum()
         + cost.review_cost * review.sum()
         + cost.cost_fn * (1 - cost.review_catch_rate) * (review & bad).sum()
         + cost.cost_fp * cost.review_false_decline * (review & good).sum())
    return dict(
        t_low=float(t_low), t_high=float(t_high),
        approve_rate=float(approve.mean()), review_rate=float(review.mean()), decline_rate=float(decline.mean()),
        default_rate_approved=float(y[approve].mean()) if approve.any() else float("nan"),
        default_rate_review=float(y[review].mean()) if review.any() else float("nan"),
        default_rate_declined=float(y[decline].mean()) if decline.any() else float("nan"),
        auto_fnr=float((approve & bad).sum() / n_bad),                  # defaulters auto-approved
        decline_capture=float((decline & bad).sum() / n_bad),           # defaulters auto-declined
        good_declined_rate=float((decline & good).sum() / max(int(good.sum()), 1)),
        missed_defaults=int((approve & bad).sum()),
        expected_cost_per_applicant=float(c / n),
    )


def optimise_tiers(y, p, cost: CostModel, max_auto_fnr: float | None = 0.35, max_review_rate: float | None = None,
                   grid=None) -> dict:
    """Grid-search t_low < t_high minimising expected cost subject to the FNR (and optional capacity) limits."""
    grid = np.round(np.arange(0.02, 0.605, 0.005), 3) if grid is None else np.asarray(grid)
    best, feasible = None, 0
    for i, lo in enumerate(grid):
        for hi in grid[i:]:
            r = tier_outcomes(y, p, lo, hi, cost)
            if max_auto_fnr is not None and r["auto_fnr"] > max_auto_fnr:
                continue
            if max_review_rate is not None and r["review_rate"] > max_review_rate:
                continue
            feasible += 1
            if best is None or r["expected_cost_per_applicant"] < best["expected_cost_per_applicant"]:
                best = r
    if best is None:
        return dict(feasible=False, cost_model=asdict(cost))
    return dict(feasible=True, n_feasible=feasible, cost_model=asdict(cost), **best)


def binary_cost_threshold(cost: CostModel) -> float:
    """Bayes-optimal approve/decline cut-off for calibrated probabilities (no review tier)."""
    return cost.cost_fp / (cost.cost_fp + cost.cost_fn)


def threshold_for_fnr(y, p, target_fnr: float) -> float:
    """Largest approve cut-off whose auto-approve FNR does not exceed target_fnr."""
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    bad_scores = np.sort(p[y == 1])
    k = int(np.floor(target_fnr * len(bad_scores)))  # at most k defaulters may score below the cut-off
    return float(bad_scores[k]) if k < len(bad_scores) else 1.0
