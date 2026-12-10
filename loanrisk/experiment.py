"""Leak-free model-upgrade experiment: richer features, OOF target encoding, Optuna tuning of XGBoost /
LightGBM / CatBoost, class-weighting vs. post-hoc calibration, an ensemble, and a cost-sensitive 3-tier policy.

Protocol (the same 60/20/20 split as `loanrisk.train`, so the 30,000-loan test set is identical):

    train  (90k) -> feature ablation, Optuna 5-fold stratified CV (on a stratified subsample for speed),
                    final model fit. Early stopping uses a 10% slice carved out of the *training* data
                    (inside every CV fold too), never the fold's evaluation part.
    valid  (30k) -> calibrator choice (5-fold CV *within* the validation set, so the calibrated scores used for
                    selection are out-of-sample), model selection and policy-threshold tuning.
    test   (30k) -> touched once at the end, after the selection rule has picked the model and thresholds.

Every learned transformation (target encoding, calibration) is fitted on training-fold data only:
* `TargetEncoder.fit_transform` cross-fits (out-of-fold encodings) on the training rows; validation / test rows
  are encoded with `transform` using encodings learned from training rows only.
* Tree models consume NaN natively, so no imputer / scaler is needed in this track; the enhanced features are
  deterministic row-wise formulas (see `feature_engineering`).

Run:  python -m loanrisk.experiment --trials 30          (about 45-60 min on 8 cores)
      python -m loanrisk.experiment --quick              (smoke test, ~2 min)
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from datetime import datetime, timezone

import joblib
import matplotlib

matplotlib.use("Agg")
import lightgbm as lgb  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import optuna  # noqa: E402
import pandas as pd  # noqa: E402
from catboost import CatBoostClassifier  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score, brier_score_loss, log_loss, precision_recall_curve, roc_auc_score, roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, TargetEncoder  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

from .config import FIG_DIR, MODEL_DIR, PROCESSED_DIR, RANDOM_STATE, REPORT_DIR  # noqa: E402
from .feature_engineering import (  # noqa: E402
    ENH_CATEGORICAL, ENH_MONOTONE, ENH_NUMERIC, HIGH_CARDINALITY, build_enhanced_features,
)
from .features import build_base_features  # noqa: E402
from .policy_optimizer import (  # noqa: E402
    CostModel, binary_cost_threshold, optimise_tiers, threshold_for_fnr, tier_outcomes,
)
from .schema import BASE_CATEGORICAL_FEATURES, BASE_NUMERIC_FEATURES  # noqa: E402
from .train import split_indices, threshold_metrics  # noqa: E402

EXP_DIR = MODEL_DIR / "experiment"
BASELINE_MODEL = MODEL_DIR / "baseline_v1" / "model.joblib"
N_JOBS = 8
MAX_TREES = 2000
ES_ROUNDS = 100
ENSEMBLE_MIN_GAIN = 0.003  # PR-AUC an ensemble must add over the best single model to be preferred

# Columns that only exist after a loan is booked; none may ever appear in a feature matrix.
POST_ORIGINATION = {
    "out_prncp", "total_pymnt", "total_rec_prncp", "total_rec_int", "recoveries", "last_pymnt_d",
    "last_pymnt_amnt", "last_fico_range_high", "last_fico_range_low", "hardship_flag", "debt_settlement_flag",
    "grade", "sub_grade", "loan_status", "default", "issue_year", "audit_region",
}


# ----------------------------------------------------------------------------------------------- building blocks
def make_preprocessor(num_cols, cat_cols, encoding: str = "target") -> ColumnTransformer:
    if encoding == "target":
        enc = TargetEncoder(target_type="binary", cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE))
    else:
        enc = OneHotEncoder(handle_unknown="ignore", min_frequency=50, sparse_output=False)
    return ColumnTransformer([("num", "passthrough", list(num_cols)), ("cat", enc, list(cat_cols))],
                             verbose_feature_names_out=False)


def monotone_for(num_cols, cat_cols, use: bool = True) -> list[int]:
    if not use:
        return [0] * (len(num_cols) + len(cat_cols))
    return [ENH_MONOTONE.get(c, 0) for c in num_cols] + [0] * len(cat_cols)


def make_model(kind: str, params: dict, spw: float, mono: list[int], n_estimators: int = MAX_TREES,
               early_stopping: bool = True):
    if kind == "XGBoost":
        return XGBClassifier(**params, n_estimators=n_estimators, tree_method="hist", scale_pos_weight=spw,
                             monotone_constraints=tuple(mono) if any(mono) else None, eval_metric="auc",
                             early_stopping_rounds=ES_ROUNDS if early_stopping else None, n_jobs=N_JOBS,
                             random_state=RANDOM_STATE, verbosity=0)
    if kind == "LightGBM":
        return lgb.LGBMClassifier(**params, n_estimators=n_estimators, scale_pos_weight=spw,
                                  monotone_constraints=list(mono) if any(mono) else None, metric="auc",
                                  subsample_freq=1, n_jobs=N_JOBS, random_state=RANDOM_STATE, verbose=-1)
    if kind == "CatBoost":
        return CatBoostClassifier(**params, iterations=n_estimators, scale_pos_weight=spw,
                                  monotone_constraints=list(mono) if any(mono) else None, eval_metric="AUC",
                                  thread_count=N_JOBS, random_seed=RANDOM_STATE, verbose=0,
                                  allow_writing_files=False)
    raise ValueError(kind)


def fit_model(kind, model, Xa, ya, Xes=None, yes=None) -> int:
    """Fit (with early stopping when an ES set is given); returns the number of trees used."""
    if Xes is None:
        model.fit(Xa, ya) if kind != "CatBoost" else model.fit(Xa, ya, verbose=False)
        return int(model.get_params().get("n_estimators") or model.get_params().get("iterations"))
    if kind == "XGBoost":
        model.fit(Xa, ya, eval_set=[(Xes, yes)], verbose=False)
        return int(model.best_iteration) + 1
    if kind == "LightGBM":
        model.fit(Xa, ya, eval_X=(Xes,), eval_y=(yes,),
                  callbacks=[lgb.early_stopping(ES_ROUNDS, first_metric_only=True, verbose=False)])
        return int(model.best_iteration_)
    model.fit(Xa, ya, eval_set=(Xes, yes), early_stopping_rounds=ES_ROUNDS, verbose=False)
    return int(model.get_best_iteration()) + 1


def fit_with_es(kind, params, spw, X, y, rows, num_cols, cat_cols, encoding="target", mono_on=True):
    """Fit preprocessor + model on `rows` of X, holding out 10% of those rows for early stopping."""
    fit_rows, es_rows = train_test_split(rows, test_size=0.1, stratify=y[rows], random_state=RANDOM_STATE)
    pre = make_preprocessor(num_cols, cat_cols, encoding)
    Xa = pre.fit_transform(X.iloc[fit_rows], y[fit_rows])  # target encoding: out-of-fold (cross-fitted)
    Xes = pre.transform(X.iloc[es_rows])
    mono = monotone_for(num_cols, cat_cols, mono_on)[: Xa.shape[1]]
    model = make_model(kind, params, spw, mono)
    n_trees = fit_model(kind, model, Xa, y[fit_rows], Xes, y[es_rows])
    return pre, model, n_trees


def cv_evaluate(kind, params, spw, X, y, rows, num_cols, cat_cols, encoding="target", mono_on=True,
                trial: optuna.Trial | None = None, n_splits: int = 5) -> dict:
    """Stratified K-fold CV restricted to `rows` (training data); every fit happens inside the fold."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    out = dict(pr_auc=[], roc_auc=[], logloss=[], n_trees=[])
    for k, (a, b) in enumerate(skf.split(rows, y[rows])):
        tr, va = rows[a], rows[b]
        pre, model, n_trees = fit_with_es(kind, params, spw, X, y, tr, num_cols, cat_cols, encoding, mono_on)
        p = model.predict_proba(pre.transform(X.iloc[va]))[:, 1]
        out["pr_auc"].append(average_precision_score(y[va], p))
        out["roc_auc"].append(roc_auc_score(y[va], p))
        out["logloss"].append(log_loss(y[va], np.clip(p, 1e-6, 1 - 1e-6)))
        out["n_trees"].append(n_trees)
        if trial is not None:
            trial.report(float(np.mean(out["pr_auc"])), k)
            if trial.should_prune():
                raise optuna.TrialPruned()
    return {**{f"{m}_mean": float(np.mean(v)) for m, v in out.items()},
            **{f"{m}_std": float(np.std(v)) for m, v in out.items()}, "folds": out}


# ----------------------------------------------------------------------------------------------- Optuna
def suggest(trial: optuna.Trial, kind: str) -> dict:
    lr = trial.suggest_float("learning_rate", 0.02, 0.15, log=True)
    if kind == "XGBoost":
        return dict(learning_rate=lr, max_depth=trial.suggest_int("max_depth", 2, 7),
                    min_child_weight=trial.suggest_float("min_child_weight", 1, 300, log=True),
                    subsample=trial.suggest_float("subsample", 0.5, 1.0),
                    colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
                    reg_lambda=trial.suggest_float("reg_lambda", 0.1, 50, log=True),
                    reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
                    gamma=trial.suggest_float("gamma", 0.0, 5.0))
    if kind == "LightGBM":
        return dict(learning_rate=lr, num_leaves=trial.suggest_int("num_leaves", 7, 127, log=True),
                    min_child_samples=trial.suggest_int("min_child_samples", 20, 1500, log=True),
                    subsample=trial.suggest_float("subsample", 0.5, 1.0),
                    colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
                    reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 50, log=True),
                    reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10, log=True))
    return dict(learning_rate=lr, depth=trial.suggest_int("depth", 3, 6),
                l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1, 50, log=True),
                random_strength=trial.suggest_float("random_strength", 0.0, 5.0),
                rsm=trial.suggest_float("rsm", 0.4, 1.0),
                bagging_temperature=trial.suggest_float("bagging_temperature", 0.0, 2.0))


def tune(kind, X, y, rows, num_cols, cat_cols, pos_weight, n_trials, timeout) -> optuna.Study:
    def objective(trial):
        params = suggest(trial, kind)
        weighted = trial.suggest_categorical("class_weighting", [False, True])
        r = cv_evaluate(kind, params, pos_weight if weighted else 1.0, X, y, rows, num_cols, cat_cols, trial=trial)
        for m in ("roc_auc_mean", "logloss_mean", "pr_auc_std", "n_trees_mean"):
            trial.set_user_attr(m, r[m])
        return r["pr_auc_mean"]  # optimise PR-AUC; ROC-AUC and log-loss are recorded per trial

    study = optuna.create_study(direction="maximize", study_name=kind,
                                sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE, n_startup_trials=8),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=1))
    study.optimize(objective, n_trials=n_trials, timeout=timeout, gc_after_trial=True)
    return study


def best_params_by_weighting(study: optuna.Study) -> dict:
    """Best completed trial for each class-weighting choice (the requested weighted vs. unweighted test)."""
    out = {}
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    for weighted in (False, True):
        group = [t for t in done if t.params["class_weighting"] == weighted]
        if group:
            t = max(group, key=lambda t: t.value)
            out[weighted] = dict(params={k: v for k, v in t.params.items() if k != "class_weighting"},
                                 cv_pr_auc=t.value, cv_roc_auc=t.user_attrs["roc_auc_mean"],
                                 cv_logloss=t.user_attrs["logloss_mean"], trial=t.number)
    return out


# ----------------------------------------------------------------------------------------------- calibration
class Calibrator:
    """Post-hoc probability calibration fitted on validation data: 'sigmoid' (Platt), 'isotonic' or 'none'."""

    def __init__(self, method: str):
        self.method = method

    def fit(self, p, y):
        if self.method == "sigmoid":
            self.m_ = LogisticRegression(C=1e6).fit(_logit(p)[:, None], y)
        elif self.method == "isotonic":
            self.m_ = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(p, y)
        return self

    def predict(self, p):
        if self.method == "sigmoid":
            return self.m_.predict_proba(_logit(p)[:, None])[:, 1]
        if self.method == "isotonic":
            return self.m_.predict(p)
        return np.asarray(p, dtype=float)


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def oof_calibrated(p_raw, y, method: str, n_splits: int = 5) -> np.ndarray:
    """Out-of-fold calibrated validation probabilities (calibrator never scores rows it was fitted on)."""
    out = np.zeros(len(y))
    for a, b in StratifiedKFold(n_splits, shuffle=True, random_state=RANDOM_STATE).split(p_raw, y):
        out[b] = Calibrator(method).fit(p_raw[a], y[a]).predict(p_raw[b])
    return out


def prob_metrics(y, p) -> dict:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return dict(roc_auc=float(roc_auc_score(y, p)), pr_auc=float(average_precision_score(y, p)),
                brier=float(brier_score_loss(y, p)), logloss=float(log_loss(y, p)),
                ece=float(expected_calibration_error(y, p)))


def expected_calibration_error(y, p, bins: int = 20) -> float:
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    return float(sum(abs(y[idx == i].mean() - p[idx == i].mean()) * (idx == i).mean()
                     for i in range(len(edges) - 1) if (idx == i).any()))


def paired_bootstrap(y, p_new, p_old, n: int = 500, seed: int = RANDOM_STATE) -> dict:
    """95% CI of the improvement (new - old) in ROC-AUC, PR-AUC and Brier on the same resampled rows."""
    rng = np.random.default_rng(seed)
    d = {"roc_auc": [], "pr_auc": [], "brier": []}
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        d["roc_auc"].append(roc_auc_score(y[i], p_new[i]) - roc_auc_score(y[i], p_old[i]))
        d["pr_auc"].append(average_precision_score(y[i], p_new[i]) - average_precision_score(y[i], p_old[i]))
        d["brier"].append(brier_score_loss(y[i], p_new[i]) - brier_score_loss(y[i], p_old[i]))
    return {k: dict(mean=float(np.mean(v)), lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5)))
            for k, v in d.items()}


# ----------------------------------------------------------------------------------------------- leakage checks
def leakage_checks(X, y, rows, num_cols, cat_cols, idx_train, idx_val, idx_test) -> dict:
    """Structural checks plus a permuted-label canary: with shuffled targets, CV AUC must be ~0.5.
    If any feature or the target encoder leaked label information, the canary would score well above 0.5."""
    assert not (set(idx_train) & set(idx_val)) and not (set(idx_train) & set(idx_test)) \
        and not (set(idx_val) & set(idx_test)), "split overlap"
    bad = POST_ORIGINATION & set(X.columns)
    assert not bad, f"post-origination / outcome columns in features: {bad}"
    rng = np.random.default_rng(RANDOM_STATE)
    y_perm = y.copy()
    y_perm[rows] = rng.permutation(y[rows])
    params = dict(learning_rate=0.1, max_depth=4, min_child_weight=20, subsample=0.8, colsample_bytree=0.8)
    r = cv_evaluate("XGBoost", params, 1.0, X, y_perm, rows[:20000], num_cols, cat_cols, n_splits=3)
    return dict(split_disjoint=True, post_origination_columns=[], permuted_label_cv_auc=r["roc_auc_mean"],
                permuted_label_ok=bool(abs(r["roc_auc_mean"] - 0.5) < 0.02))


# ----------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=30, help="Optuna trials per model family")
    ap.add_argument("--timeout", type=int, default=1500, help="Optuna time limit per model family (s)")
    ap.add_argument("--tune-rows", type=int, default=50_000, help="training rows used for CV / tuning")
    ap.add_argument("--quick", action="store_true", help="tiny smoke-test run")
    args = ap.parse_args()
    if args.quick:
        args.trials, args.timeout, args.tune_rows = 3, 120, 8000
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    warnings.filterwarnings("ignore", category=UserWarning)
    t0 = time.time()
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(PROCESSED_DIR / "lendingclub_canonical.csv.gz", low_memory=False)
    y = data["default"].values.astype(int)
    idx_train, idx_val, idx_test = split_indices(y)
    X_all = build_enhanced_features(data, include_high_cardinality=True)
    X_base = build_base_features(data)
    pos_weight = float((y[idx_train] == 0).sum() / (y[idx_train] == 1).sum())
    tune_rows, _ = train_test_split(idx_train, train_size=min(args.tune_rows, len(idx_train) - 1),
                                    stratify=y[idx_train], random_state=RANDOM_STATE)
    log = lambda msg: print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)  # noqa: E731
    log(f"train={len(idx_train):,} valid={len(idx_val):,} test={len(idx_test):,} tune/CV rows={len(tune_rows):,} "
        f"scale_pos_weight={pos_weight:.2f}")

    # 1) leakage checks ------------------------------------------------------------------------------------
    checks = leakage_checks(X_all, y, tune_rows, ENH_NUMERIC, ENH_CATEGORICAL, idx_train, idx_val, idx_test)
    log(f"leakage canary: permuted-label CV AUC = {checks['permuted_label_cv_auc']:.4f}")

    # 2) feature-set / encoding ablation with the production XGBoost hyper-parameters ---------------------------
    prod = dict(learning_rate=0.04, max_depth=4, subsample=0.8, colsample_bytree=0.8, min_child_weight=20,
                reg_lambda=2.0)
    ablations = {
        "Baseline features, one-hot (production setup)": (X_base, BASE_NUMERIC_FEATURES, BASE_CATEGORICAL_FEATURES, "onehot", True),
        "Baseline features, OOF target encoding": (X_base, BASE_NUMERIC_FEATURES, BASE_CATEGORICAL_FEATURES, "target", True),
        "Enhanced features, OOF target encoding": (X_all, ENH_NUMERIC, ENH_CATEGORICAL, "target", True),
        "Enhanced features, no monotonic constraints": (X_all, ENH_NUMERIC, ENH_CATEGORICAL, "target", False),
        "Enhanced + job title (high-cardinality OOF TE)": (X_all, ENH_NUMERIC, ENH_CATEGORICAL + HIGH_CARDINALITY,
                                                           "target", True),
    }
    ablation = {}
    for name, (Xs, nc, cc, enc, mono) in ablations.items():
        r = cv_evaluate("XGBoost", prod, pos_weight, Xs, y, tune_rows, nc, cc, enc, mono)
        ablation[name] = {k: v for k, v in r.items() if k != "folds"} | {"fold_pr_auc": r["folds"]["pr_auc"],
                                                                        "fold_roc_auc": r["folds"]["roc_auc"]}
        log(f"ablation | {name:50s} CV ROC-AUC {r['roc_auc_mean']:.4f}±{r['roc_auc_std']:.4f} "
            f"PR-AUC {r['pr_auc_mean']:.4f}±{r['pr_auc_std']:.4f}")

    # 3) Optuna tuning on the enhanced, shippable feature set ---------------------------------------------------
    num_cols, cat_cols = ENH_NUMERIC, ENH_CATEGORICAL
    X = X_all[num_cols + cat_cols]
    tuning, finals = {}, {}
    for kind in ("XGBoost", "LightGBM", "CatBoost"):
        ts = time.time()
        study = tune(kind, X, y, tune_rows, num_cols, cat_cols, pos_weight, args.trials, args.timeout)
        groups = best_params_by_weighting(study)
        n_done = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
        n_pruned = sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)
        tuning[kind] = dict(n_trials=len(study.trials), n_complete=n_done, n_pruned=n_pruned,
                            seconds=round(time.time() - ts), best_value=study.best_value,
                            by_weighting={("weighted" if w else "unweighted"): g for w, g in groups.items()})
        log(f"optuna | {kind}: best CV PR-AUC {study.best_value:.4f} ({n_done} complete, {n_pruned} pruned, "
            f"{time.time() - ts:.0f}s)")
        # 4) final fit on the full training set for each weighting choice ------------------------------------
        for weighted, g in groups.items():
            name = f"{kind} ({'class-weighted' if weighted else 'unweighted'})"
            pre, model, n_trees = fit_with_es(kind, g["params"], pos_weight if weighted else 1.0, X, y, idx_train,
                                              num_cols, cat_cols)
            finals[name] = dict(kind=kind, weighted=weighted, pre=pre, model=model, n_trees=n_trees,
                                params=g["params"],
                                p_val_raw=model.predict_proba(pre.transform(X.iloc[idx_val]))[:, 1],
                                p_test_raw=model.predict_proba(pre.transform(X.iloc[idx_test]))[:, 1])
            log(f"final  | {name}: {n_trees} trees")

    # 5) ensemble of the best-in-family (by validation PR-AUC of raw scores) ------------------------------------
    yv, yt = y[idx_val], y[idx_test]
    members = []
    for kind in ("XGBoost", "LightGBM", "CatBoost"):
        cands = [n for n, f in finals.items() if f["kind"] == kind]
        members.append(max(cands, key=lambda n: average_precision_score(yv, finals[n]["p_val_raw"])))
    finals["Ensemble (mean of " + ", ".join(members) + ")"] = dict(
        kind="Ensemble", members=members,
        p_val_raw=np.mean([finals[m]["p_val_raw"] for m in members], axis=0),
        p_test_raw=np.mean([finals[m]["p_test_raw"] for m in members], axis=0))

    # 6) calibration choice per candidate: none / sigmoid / isotonic, scored out-of-fold on validation ---------
    validation = {}
    for name, f in finals.items():
        per = {m: prob_metrics(yv, oof_calibrated(f["p_val_raw"], yv, m) if m != "none" else f["p_val_raw"])
               for m in ("none", "sigmoid", "isotonic")}
        best_m = min(("sigmoid", "isotonic"), key=lambda m: per[m]["brier"])
        f["calibrator"] = Calibrator(best_m).fit(f["p_val_raw"], yv)
        f["p_val"] = oof_calibrated(f["p_val_raw"], yv, best_m)      # out-of-sample, for selection / policy
        f["p_val_infit"] = f["calibrator"].predict(f["p_val_raw"])
        f["p_test"] = f["calibrator"].predict(f["p_test_raw"])
        validation[name] = dict(calibration=best_m, by_calibration=per, **per[best_m])
        log(f"valid  | {name:60s} {best_m:8s} ROC-AUC {per[best_m]['roc_auc']:.4f} PR-AUC {per[best_m]['pr_auc']:.4f} "
            f"Brier {per[best_m]['brier']:.4f} (raw Brier {per['none']['brier']:.4f})")

    # 7) selection (validation only) --------------------------------------------------------------------------
    singles = [n for n in finals if finals[n]["kind"] != "Ensemble"]
    best_single = max(singles, key=lambda n: (round(validation[n]["pr_auc"], 3), validation[n]["roc_auc"],
                                              -validation[n]["brier"]))
    ens = next(n for n in finals if finals[n]["kind"] == "Ensemble")
    selected = ens if validation[ens]["pr_auc"] - validation[best_single]["pr_auc"] >= ENSEMBLE_MIN_GAIN else best_single
    log(f"selected (validation rule): {selected}")

    # 8) production baseline on the same validation / test rows ----------------------------------------------
    bundle = joblib.load(BASELINE_MODEL)  # frozen v1 production model
    base_val = bundle["calibrated"].predict_proba(X_base.iloc[idx_val])[:, 1]
    base_test = bundle["calibrated"].predict_proba(X_base.iloc[idx_test])[:, 1]
    validation["Production baseline (XGBoost, monotonic)"] = prob_metrics(yv, base_val)

    # 9) final, single test evaluation -----------------------------------------------------------------------
    test = {"Production baseline (XGBoost, monotonic)": dict(**prob_metrics(yt, base_test),
                                                             at_0_25=threshold_metrics(yt, base_test, 0.25))}
    for name, f in finals.items():
        test[name] = dict(**prob_metrics(yt, f["p_test"]), at_0_25=threshold_metrics(yt, f["p_test"], 0.25))
    p_sel = finals[selected]["p_test"]
    delta = paired_bootstrap(yt, p_sel, base_test)
    log(f"test   | baseline ROC-AUC {test['Production baseline (XGBoost, monotonic)']['roc_auc']:.4f} -> "
        f"{test[selected]['roc_auc']:.4f}; PR-AUC {test['Production baseline (XGBoost, monotonic)']['pr_auc']:.4f} -> "
        f"{test[selected]['pr_auc']:.4f}")

    # 10) cost-sensitive 3-tier policy: tuned on validation, reported on test ----------------------------------
    policy = {}
    pv_sel = finals[selected]["p_val_infit"]  # same calibrated scores production would use
    for cost_fn in (5.0, 7.5, 10.0):
        cm = CostModel(cost_fn=cost_fn)
        entry = {"cost_model": cm.__dict__, "bayes_binary_threshold": binary_cost_threshold(cm)}
        for label, pv, pt in (("selected", pv_sel, p_sel), ("baseline", base_val, base_test)):
            opt = optimise_tiers(yv, pv, cm, max_auto_fnr=0.35)
            entry[label] = dict(tuned_on_validation=opt,
                                on_test=tier_outcomes(yt, pt, opt["t_low"], opt["t_high"], cm) if opt["feasible"] else None)
            unconstrained = optimise_tiers(yv, pv, cm, max_auto_fnr=None)
            entry[label]["unconstrained_on_test"] = tier_outcomes(yt, pt, unconstrained["t_low"],
                                                                  unconstrained["t_high"], cm)
            entry[label]["proposed_0.10_0.22_on_test"] = tier_outcomes(yt, pt, 0.10, 0.22, cm)
        policy[f"FN cost {cost_fn:g}x"] = entry
        s = entry["selected"]
        fnr = f"{s['on_test']['auto_fnr']:.3f}" if s["on_test"] else "infeasible"
        log(f"policy | FN {cost_fn:g}x: t_low={s['tuned_on_validation'].get('t_low')} "
            f"t_high={s['tuned_on_validation'].get('t_high')} test auto-FNR={fnr}")
    fnr_cut = {label: threshold_for_fnr(yv, pv, 0.35) for label, pv in (("selected", pv_sel), ("baseline", base_val))}
    fnr_cut_test = {"selected": threshold_metrics(yt, p_sel, fnr_cut["selected"]),
                    "baseline": threshold_metrics(yt, base_test, fnr_cut["baseline"])}

    # 11) persist ---------------------------------------------------------------------------------------------
    sel = finals[selected]
    artefact = dict(selected=selected, num_cols=num_cols, cat_cols=cat_cols,
                    members={m: dict(pre=finals[m]["pre"], model=finals[m]["model"], kind=finals[m]["kind"])
                             for m in (sel.get("members") or [selected])},
                    calibrator=sel["calibrator"], trained_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    joblib.dump(artefact, EXP_DIR / "selected_model.joblib", compress=3)
    results = dict(
        generated=artefact["trained_at"], args=vars(args), runtime_seconds=round(time.time() - t0),
        split=dict(train=len(idx_train), valid=len(idx_val), test=len(idx_test), tune_rows=len(tune_rows)),
        scale_pos_weight=pos_weight, leakage_checks=checks, ablation=ablation, tuning=tuning,
        finals={n: dict(kind=f["kind"], weighted=f.get("weighted"), n_trees=f.get("n_trees"), params=f.get("params"),
                        members=f.get("members")) for n, f in finals.items()},
        validation=validation, selected=selected, test=test, test_delta_vs_baseline=delta, policy=policy,
        fnr_35_threshold=dict(threshold_from_validation=fnr_cut, on_test=fnr_cut_test),
    )
    (MODEL_DIR / "experiment_results.json").write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    plot_comparison(yt, base_test, p_sel, selected)
    write_report(results)
    log(f"done -> {MODEL_DIR / 'experiment_results.json'}, {REPORT_DIR / 'EXPERIMENT_RESULTS.md'}")


def plot_comparison(y, p_base, p_new, name):
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for p, label in ((p_base, "Production baseline"), (p_new, name)):
        fpr, tpr, _ = roc_curve(y, p)
        ax[0].plot(fpr, tpr, label=f"{label} (AUC {roc_auc_score(y, p):.3f})")
        pr, rc, _ = precision_recall_curve(y, p)
        ax[1].plot(rc, pr, label=f"{label} (AP {average_precision_score(y, p):.3f})")
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[0].set(title="ROC - test set", xlabel="False positive rate", ylabel="True positive rate")
    ax[1].axhline(y.mean(), color="k", ls="--", lw=0.8)
    ax[1].set(title="Precision-Recall - test set", xlabel="Recall", ylabel="Precision")
    for a in ax:
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "experiment_roc_pr.png", dpi=130)
    plt.close(fig)


def write_report(r: dict) -> None:
    base = "Production baseline (XGBoost, monotonic)"
    L = ["# Model upgrade experiment", "",
         f"*Generated {r['generated']} by `python -m loanrisk.experiment` ({r['runtime_seconds'] // 60} min). "
         "All numbers are computed by the script.*", "",
         "## Protocol", "",
         f"- Same split as production: train {r['split']['train']:,} / validation {r['split']['valid']:,} / "
         f"test {r['split']['test']:,}. CV and Optuna use a stratified {r['split']['tune_rows']:,}-row subsample "
         "of the training set (5-fold stratified K-fold).",
         "- Target encoding is out-of-fold (`TargetEncoder.fit_transform` cross-fitting) and is refitted inside every "
         "CV fold; early stopping uses a slice of the training fold, never its evaluation part.",
         "- Calibrators (sigmoid / isotonic) are compared by 5-fold CV *inside* the validation set; selection and "
         "policy thresholds use validation data only. The test set is scored once at the end.",
         f"- Leakage canary: with permuted training labels the pipeline scores CV ROC-AUC "
         f"**{r['leakage_checks']['permuted_label_cv_auc']:.4f}** (≈0.5 expected; "
         f"{'pass' if r['leakage_checks']['permuted_label_ok'] else 'FAIL'}).", "",
         "## 1. Feature and encoding ablation (XGBoost, production hyper-parameters, 5-fold CV)", "",
         "| Variant | CV ROC-AUC | CV PR-AUC |", "|---|---|---|"]
    for n, a in r["ablation"].items():
        L.append(f"| {n} | {a['roc_auc_mean']:.4f} ± {a['roc_auc_std']:.4f} | {a['pr_auc_mean']:.4f} ± {a['pr_auc_std']:.4f} |")
    L += ["", "## 2. Optuna tuning (objective: CV PR-AUC; ROC-AUC and log-loss recorded)", "",
          "| Model | Trials (complete / pruned) | Weighting | Best CV PR-AUC | CV ROC-AUC | CV log-loss |",
          "|---|---|---|---|---|---|"]
    for kind, t in r["tuning"].items():
        for w, g in t["by_weighting"].items():
            L.append(f"| {kind} | {t['n_complete']} / {t['n_pruned']} | {w} | {g['cv_pr_auc']:.4f} | "
                     f"{g['cv_roc_auc']:.4f} | {g['cv_logloss']:.4f} |")
    L += ["", "Log-loss of class-weighted models is inflated by design (their raw scores are not probabilities); "
          "compare them after calibration below.", "",
          "## 3. Validation set (out-of-fold calibrated scores)", "",
          "| Candidate | Calibration | ROC-AUC | PR-AUC | Brier | Log-loss | ECE | Raw Brier |", "|---|---|---|---|---|---|---|---|"]
    for n, v in r["validation"].items():
        if n == base:
            continue
        L.append(f"| {n}{' **(selected)**' if n == r['selected'] else ''} | {v['calibration']} | {v['roc_auc']:.4f} | "
                 f"{v['pr_auc']:.4f} | {v['brier']:.4f} | {v['logloss']:.4f} | {v['ece']:.4f} | "
                 f"{v['by_calibration']['none']['brier']:.4f} |")
    L += ["", f"Selection rule: highest validation PR-AUC (3 dp), then ROC-AUC, then Brier; the ensemble is preferred "
          f"only if it adds at least {ENSEMBLE_MIN_GAIN} PR-AUC over the best single model.", "",
          "## 4. Test set (scored once)", "",
          "| Model | ROC-AUC | PR-AUC | Brier | Log-loss | ECE | Precision@0.25 | Recall@0.25 | FNR@0.25 | FN@0.25 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for n, t in r["test"].items():
        a = t["at_0_25"]
        L.append(f"| {n}{' **(selected)**' if n == r['selected'] else ''} | {t['roc_auc']:.4f} | {t['pr_auc']:.4f} | "
                 f"{t['brier']:.4f} | {t['logloss']:.4f} | {t['ece']:.4f} | {a['precision']:.3f} | {a['recall']:.3f} | "
                 f"{a['false_negative_rate']:.3f} | {a['fn']:,} |")
    d = r["test_delta_vs_baseline"]
    L += ["", f"Selected vs. production baseline, paired bootstrap (500 resamples) on the test set: "
          f"ΔROC-AUC **{d['roc_auc']['mean']:+.4f}** (95% CI {d['roc_auc']['lo']:+.4f} to {d['roc_auc']['hi']:+.4f}), "
          f"ΔPR-AUC **{d['pr_auc']['mean']:+.4f}** ({d['pr_auc']['lo']:+.4f} to {d['pr_auc']['hi']:+.4f}), "
          f"ΔBrier **{d['brier']['mean']:+.4f}** ({d['brier']['lo']:+.4f} to {d['brier']['hi']:+.4f}).", "",
          "![ROC/PR](figures/experiment_roc_pr.png)", "",
          "## 5. Cost-sensitive 3-tier policy", "",
          "Tiers: Auto-Approve (PD < t_low), Manual Review, Auto-Decline (PD ≥ t_high). Costs in units of one wrongly "
          "declined good borrower; review costs 0.10 per case, underwriters are assumed to catch 50% of the defaulters "
          "they see and to wrongly decline 20% of good applicants they see (assumptions - edit `CostModel`). "
          "Auto-FNR = share of all defaulters that are auto-approved. Thresholds are tuned on validation with "
          "auto-FNR ≤ 35% and evaluated on test.", "",
          "| FN cost | Model | t_low | t_high | Approve | Review | Decline | Default rate in approved | Auto-FNR (test) | "
          "Defaulters auto-declined | Good applicants declined | Cost / applicant |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, e in r["policy"].items():
        for label in ("selected", "baseline"):
            o, t = e[label]["on_test"], e[label]["tuned_on_validation"]
            if o is None:
                L.append(f"| {k} | {label} | infeasible | | | | | | | | | |")
                continue
            L.append(f"| {k} | {label} | {t['t_low']:.3f} | {t['t_high']:.3f} | {o['approve_rate']:.1%} | "
                     f"{o['review_rate']:.1%} | {o['decline_rate']:.1%} | {o['default_rate_approved']:.1%} | "
                     f"**{o['auto_fnr']:.1%}** | {o['decline_capture']:.1%} | {o['good_declined_rate']:.1%} | "
                     f"{o['expected_cost_per_applicant']:.3f} |")
    L += ["", "Proposed fixed tiers (0.10 / 0.22) on the test set:", "",
          "| FN cost | Model | Approve | Review | Decline | Auto-FNR | Cost / applicant |", "|---|---|---|---|---|---|---|"]
    for k, e in r["policy"].items():
        for label in ("selected", "baseline"):
            o = e[label]["proposed_0.10_0.22_on_test"]
            L.append(f"| {k} | {label} | {o['approve_rate']:.1%} | {o['review_rate']:.1%} | {o['decline_rate']:.1%} | "
                     f"{o['auto_fnr']:.1%} | {o['expected_cost_per_applicant']:.3f} |")
    L += ["", "Unconstrained cost-optimal tiers (no FNR limit) on the test set:", "",
          "| FN cost | Model | t_low | t_high | Approve | Review | Auto-FNR | Cost / applicant |", "|---|---|---|---|---|---|---|---|"]
    for k, e in r["policy"].items():
        for label in ("selected", "baseline"):
            o = e[label]["unconstrained_on_test"]
            L.append(f"| {k} | {label} | {o['t_low']:.3f} | {o['t_high']:.3f} | {o['approve_rate']:.1%} | "
                     f"{o['review_rate']:.1%} | {o['auto_fnr']:.1%} | {o['expected_cost_per_applicant']:.3f} |")
    f = r["fnr_35_threshold"]
    L += ["", "Single cut-off that holds FNR at 35% (chosen on validation, applied to test):", "",
          "| Model | Cut-off | Test recall | Test FNR | Precision | Share flagged |", "|---|---|---|---|---|---|"]
    for label in ("selected", "baseline"):
        m = f["on_test"][label]
        flagged = (m["tp"] + m["fp"]) / (m["tp"] + m["fp"] + m["tn"] + m["fn"])
        L.append(f"| {label} | {f['threshold_from_validation'][label]:.3f} | {m['recall']:.3f} | "
                 f"{m['false_negative_rate']:.3f} | {m['precision']:.3f} | {flagged:.1%} |")
    (REPORT_DIR / "EXPERIMENT_RESULTS.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
