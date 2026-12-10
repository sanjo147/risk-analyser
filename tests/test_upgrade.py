"""Tests for the model-upgrade track: enhanced features, leakage guards, calibration and the 3-tier policy."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from loanrisk.config import PROCESSED_DIR  # noqa: E402
from loanrisk.experiment import POST_ORIGINATION, Calibrator, make_preprocessor  # noqa: E402
from loanrisk.feature_engineering import ENH_CATEGORICAL, ENH_NUMERIC, build_enhanced_features  # noqa: E402
from loanrisk.policy_optimizer import (  # noqa: E402
    CostModel, binary_cost_threshold, optimise_tiers, threshold_for_fnr, tier_outcomes,
)
from loanrisk.schema import PROHIBITED_FEATURES  # noqa: E402

DATA = PROCESSED_DIR / "lendingclub_canonical.csv.gz"


@pytest.fixture(scope="module")
def canon():
    if not DATA.exists():
        pytest.skip("processed training data not available")
    return pd.read_csv(DATA, nrows=3000, low_memory=False)


def test_enhanced_features_are_row_wise(canon):
    """No statistic is learned across rows, so features of a subset equal the subset of features (no leakage)."""
    full = build_enhanced_features(canon)
    part = build_enhanced_features(canon.iloc[:200])
    pd.testing.assert_frame_equal(full.iloc[:200], part)


def test_enhanced_features_exclude_outcome_and_protected(canon):
    cols = set(build_enhanced_features(canon, include_high_cardinality=True).columns)
    assert not (cols & POST_ORIGINATION)
    assert not (cols & PROHIBITED_FEATURES)
    assert set(ENH_NUMERIC + ENH_CATEGORICAL) <= cols


def test_missing_indicators(canon):
    X = build_enhanced_features(canon)
    assert ((X["never_delinquent_flag"] == 1) == X["months_since_last_delinquency"].isna()).all()
    assert set(X["bureau_detail_missing"].unique()) <= {0.0, 1.0}


def test_target_encoding_is_cross_fitted(canon):
    """fit_transform (out-of-fold encodings for training rows) must differ from fit().transform (in-sample)."""
    X = build_enhanced_features(canon)
    y = canon["default"].values
    pre = make_preprocessor(ENH_NUMERIC, ENH_CATEGORICAL, "target")
    oof = pre.fit_transform(X, y)[:, -len(ENH_CATEGORICAL):]
    insample = pre.transform(X)[:, -len(ENH_CATEGORICAL):]
    assert not np.allclose(oof, insample)


@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
def test_calibrator_monotone_and_bounded(method):
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 4000)
    y = (rng.uniform(0, 1, 4000) < p * 0.4).astype(int)
    grid = np.linspace(0.001, 0.999, 200)
    out = Calibrator(method).fit(p, y).predict(grid)
    assert ((out >= 0) & (out <= 1)).all()
    assert (np.diff(out) >= -1e-12).all()


def test_tier_outcomes_counts():
    y = np.array([0, 0, 1, 1, 0, 1])
    p = np.array([0.05, 0.15, 0.08, 0.30, 0.40, 0.18])
    r = tier_outcomes(y, p, 0.10, 0.25, CostModel(cost_fn=5, review_cost=0.0, review_catch_rate=1.0,
                                                   review_false_decline=0.0))
    assert r["approve_rate"] == pytest.approx(2 / 6)
    assert r["decline_rate"] == pytest.approx(2 / 6)
    assert r["auto_fnr"] == pytest.approx(1 / 3)          # the defaulter at 0.08 is auto-approved
    assert r["expected_cost_per_applicant"] == pytest.approx((5 + 1) / 6)  # 1 missed default + 1 good declined


def test_optimiser_respects_fnr_limit():
    rng = np.random.default_rng(1)
    p = rng.beta(2, 10, 5000)
    y = (rng.uniform(0, 1, 5000) < p).astype(int)
    r = optimise_tiers(y, p, CostModel(cost_fn=5), max_auto_fnr=0.20)
    assert r["feasible"] and r["auto_fnr"] <= 0.20 and r["t_low"] <= r["t_high"]


def test_fnr_threshold_and_bayes_cutoff():
    rng = np.random.default_rng(2)
    p = rng.uniform(0, 1, 3000)
    y = (rng.uniform(0, 1, 3000) < p).astype(int)
    t = threshold_for_fnr(y, p, 0.35)
    assert ((p < t) & (y == 1)).sum() / (y == 1).sum() <= 0.35
    assert binary_cost_threshold(CostModel(cost_fn=5)) == pytest.approx(1 / 6)
