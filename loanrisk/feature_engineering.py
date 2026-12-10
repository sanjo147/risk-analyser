"""Feature-set definitions used by the experiment track (`loanrisk.experiment`).

The enhanced features were adopted into production (v2), so the formulas now live in
`loanrisk.features.build_model_features`; this module re-exports them under the names the experiment uses and
adds the high-cardinality job-title column that is only used as an ablation (job titles can proxy for gender,
so it is never shipped).
"""
from __future__ import annotations

import pandas as pd

from .features import build_model_features
from .schema import CATEGORICAL_FEATURES, EXTRA_NUMERIC_FEATURES, FEATURE_MONOTONE, NUMERIC_FEATURES

NEW_NUMERIC = EXTRA_NUMERIC_FEATURES
ENH_NUMERIC = NUMERIC_FEATURES
ENH_CATEGORICAL = CATEGORICAL_FEATURES
HIGH_CARDINALITY = ["job_title"]
ENH_MONOTONE = FEATURE_MONOTONE


def build_enhanced_features(df: pd.DataFrame, include_high_cardinality: bool = False) -> pd.DataFrame:
    X = build_model_features(df)
    if include_high_cardinality:
        X["job_title"] = df["job_title"].astype(object) if "job_title" in df else None
    return X
