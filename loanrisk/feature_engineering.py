"""Enhanced credit-risk feature set (experiment track).

Everything here is a *deterministic, row-wise* transformation of application-time fields: no statistic is
learned from the data, so these features cannot leak information across the train / validation / test split.
Anything that IS learned from data (target encoding, imputation, scaling, clipping, calibration) lives in
sklearn objects that are fitted inside each training fold (see `loanrisk.experiment`).

Notes on the requested features
-------------------------------
* "Revolving balance to credit limit" is exactly LendingClub's `revol_util`, which the baseline already uses
  as `credit_utilization`; the new `bankcard_utilization` adds the card-only version.
* "Missing" in bureau recency fields usually means "the event never happened" (no delinquency on file), which
  is information, so explicit indicator flags are added for those.
* The detailed bureau fields (total limit, total balance, accounts opened in 24m, ...) only exist for loans
  issued from 2012. For older rows they are NaN; tree models route NaN natively. Be aware that in the training
  data "bureau detail missing" therefore also means "pre-2012 vintage", which a live applicant who leaves the
  field blank is not.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import build_model_features
from .schema import CATEGORICAL_FEATURES, NUMERIC_FEATURES

NEW_NUMERIC = [
    # bureau attributes
    "months_since_last_delinquency", "months_since_last_public_record", "months_since_recent_inquiry",
    "accounts_opened_24m", "bankcard_utilization", "pct_accounts_never_delinquent", "serious_delinquencies_24m",
    "accounts_ever_120dpd", "collections_12m",
    # engineered ratios / interactions
    "post_loan_dti", "total_balance_to_income", "credit_limit_to_income", "loan_to_credit_limit",
    "revolving_headroom_to_loan", "inquiry_velocity", "account_opening_velocity",
    # recency / velocity flags
    "recent_delinquency_12m", "any_delinquency_2y_and_utilization_high",
    # missing-value indicators
    "never_delinquent_flag", "no_public_record_flag", "employment_years_missing", "dti_missing",
    "utilization_missing", "bureau_detail_missing",
]
ENH_NUMERIC = NUMERIC_FEATURES + NEW_NUMERIC
ENH_CATEGORICAL = CATEGORICAL_FEATURES + ["income_verification"]
HIGH_CARDINALITY = ["job_title"]  # ablation only: free-text job titles can proxy for gender, so not shipped

# Economically expected direction, used for monotonic constraints (+1 raises risk, -1 lowers, 0 free).
ENH_MONOTONE = {
    "credit_score": -1, "interest_rate": 1, "loan_tenure_months": 1, "dti_ratio": 1, "loan_to_income": 1,
    "emi_to_income": 1, "credit_utilization": 1, "credit_history_years": -1, "delayed_payments_2y": 1,
    "recent_inquiries": 1, "previous_defaults": 1, "bankruptcies": 1,
    "months_since_last_delinquency": -1, "months_since_recent_inquiry": -1, "accounts_opened_24m": 1,
    "bankcard_utilization": 1, "pct_accounts_never_delinquent": -1, "serious_delinquencies_24m": 1,
    "accounts_ever_120dpd": 1, "collections_12m": 1, "post_loan_dti": 1, "inquiry_velocity": 1,
    "account_opening_velocity": 1, "recent_delinquency_12m": 1, "any_delinquency_2y_and_utilization_high": 1,
}


def _safe_div(a, b):
    a, b = pd.to_numeric(a, errors="coerce").astype(float), pd.to_numeric(b, errors="coerce").astype(float)
    return (a / b.where(b > 0)).replace([np.inf, -np.inf], np.nan)


def build_enhanced_features(df: pd.DataFrame, include_high_cardinality: bool = False) -> pd.DataFrame:
    """Canonical applicant table -> enhanced feature matrix (baseline features + credit-risk extensions)."""
    X = build_model_features(df)
    num = lambda c: pd.to_numeric(df[c], errors="coerce").astype(float) if c in df else pd.Series(np.nan, index=df.index)  # noqa: E731
    annual_income = (num("monthly_income") + num("additional_income").fillna(0)) * 12

    for c in ["months_since_last_delinquency", "months_since_last_public_record", "months_since_recent_inquiry",
              "accounts_opened_24m", "bankcard_utilization", "pct_accounts_never_delinquent",
              "serious_delinquencies_24m", "accounts_ever_120dpd", "collections_12m"]:
        X[c] = num(c)

    X["post_loan_dti"] = X["dti_ratio"] + 100 * X["emi_to_income"]          # payment shock after the new EMI
    X["total_balance_to_income"] = _safe_div(num("total_current_balance"), annual_income)
    X["credit_limit_to_income"] = _safe_div(num("total_credit_limit"), annual_income)
    X["loan_to_credit_limit"] = _safe_div(num("loan_amount"), num("total_credit_limit"))
    X["revolving_headroom_to_loan"] = _safe_div(num("revolving_credit_limit") - num("outstanding_debt"),
                                                num("loan_amount"))
    X["inquiry_velocity"] = X["recent_inquiries"] / X["credit_history_years"].clip(lower=0.5)
    X["account_opening_velocity"] = X["accounts_opened_24m"] / X["active_loans"].clip(lower=1)

    msld = X["months_since_last_delinquency"]
    X["recent_delinquency_12m"] = (msld <= 12).astype(float)
    X["any_delinquency_2y_and_utilization_high"] = ((X["delayed_payments_2y"] > 0)
                                                    & (X["credit_utilization"] > 75)).astype(float)

    X["never_delinquent_flag"] = msld.isna().astype(float)
    X["no_public_record_flag"] = X["months_since_last_public_record"].isna().astype(float)
    X["employment_years_missing"] = X["employment_years"].isna().astype(float)
    X["dti_missing"] = X["dti_ratio"].isna().astype(float)
    X["utilization_missing"] = X["credit_utilization"].isna().astype(float)
    X["bureau_detail_missing"] = num("total_credit_limit").isna().astype(float)

    iv = df["income_verification"] if "income_verification" in df else pd.Series(np.nan, index=df.index)
    X["income_verification"] = iv.astype(object)
    cols = ENH_NUMERIC + ENH_CATEGORICAL
    if include_high_cardinality:
        X["job_title"] = df["job_title"].astype(object) if "job_title" in df else np.nan
        cols = cols + HIGH_CARDINALITY
    X[ENH_NUMERIC] = X[ENH_NUMERIC].astype(float).replace([np.inf, -np.inf], np.nan)
    return X[cols]
