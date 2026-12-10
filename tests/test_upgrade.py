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


# ------------------------------------------------------------------ v2 production behaviour
def test_blank_delinquency_with_recent_late_payments_is_not_never_delinquent():
    from loanrisk.features import build_model_features
    df = pd.DataFrame([dict(monthly_income=50000, loan_amount=200000, expected_emi=7000, delayed_payments_2y=2,
                            months_since_last_delinquency=np.nan),
                       dict(monthly_income=50000, loan_amount=200000, expected_emi=7000, delayed_payments_2y=0,
                            months_since_last_delinquency=np.nan)])
    X = build_model_features(df)
    assert X["months_since_last_delinquency"].tolist()[0] == 12.0
    assert X["never_delinquent_flag"].tolist() == [0.0, 1.0]


def test_income_verification_is_normalised():
    from loanrisk.features import clean_applicants
    raw = pd.DataFrame(dict(applicant_id=["a", "b", "c", "d"], income_verification=["verified", "Source verified",
                                                                                    "no", None]))
    clean, _ = clean_applicants(raw)
    assert clean["income_verification"].tolist()[:3] == ["Verified", "Source Verified", "Not Verified"]
    assert pd.isna(clean["income_verification"].iloc[3])


def test_missing_bureau_report_is_flagged_and_caps_confidence():
    from loanrisk.predictor import assess
    base = dict(applicant_id="B1", monthly_income=60000, credit_score=780, loan_amount=150000, loan_tenure_months=36,
                interest_rate=10.5, existing_emi=0, credit_utilization=15, credit_history_years=12,
                employment_years=8, residential_status="Owned", loan_purpose="car", delayed_payments_2y=0,
                previous_defaults=0, recent_inquiries=0, active_loans=3, previous_loans=8, outstanding_debt=20000,
                dti_ratio=8, bankruptcies=0, mortgage_accounts=0)
    res, issues, details = assess(pd.DataFrame([base]))
    assert issues["message"].str.contains("Extended credit-bureau data not provided").any()
    assert res["confidence"].iloc[0] in ("Medium", "Low")
    assert details["B1"]["bureau_supplied"] is False
    with_bureau = dict(base, applicant_id="B2", income_verification="Verified", accounts_opened_24m=1,
                       bankcard_utilization=12, pct_accounts_never_delinquent=100, serious_delinquencies_24m=0,
                       accounts_ever_120dpd=0, collections_12m=0, months_since_recent_inquiry=20,
                       total_credit_limit=1500000, total_current_balance=300000, revolving_credit_limit=150000)
    res2, issues2, details2 = assess(pd.DataFrame([with_bureau]))
    assert not issues2["message"].str.contains("Extended credit-bureau").any()
    assert details2["B2"]["bureau_supplied"] is True
