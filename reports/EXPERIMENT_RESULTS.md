# Model upgrade experiment

*Generated 2026-12-10T06:21:55+00:00 by `python -m loanrisk.experiment` (59 min). All numbers are computed by the script.*

## Protocol

- Same split as production: train 90,000 / validation 30,000 / test 30,000. CV and Optuna use a stratified 50,000-row subsample of the training set (5-fold stratified K-fold).
- Target encoding is out-of-fold (`TargetEncoder.fit_transform` cross-fitting) and is refitted inside every CV fold; early stopping uses a slice of the training fold, never its evaluation part.
- Calibrators (sigmoid / isotonic) are compared by 5-fold CV *inside* the validation set; selection and policy thresholds use validation data only. The test set is scored once at the end.
- Leakage canary: with permuted training labels the pipeline scores CV ROC-AUC **0.4906** (≈0.5 expected; pass).

## 1. Feature and encoding ablation (XGBoost, production hyper-parameters, 5-fold CV)

| Variant | CV ROC-AUC | CV PR-AUC |
|---|---|---|
| Baseline features, one-hot (production setup) | 0.6812 ± 0.0064 | 0.2610 ± 0.0090 |
| Baseline features, OOF target encoding | 0.6811 ± 0.0065 | 0.2615 ± 0.0082 |
| Enhanced features, OOF target encoding | 0.6871 ± 0.0045 | 0.2688 ± 0.0054 |
| Enhanced features, no monotonic constraints | 0.6855 ± 0.0054 | 0.2679 ± 0.0069 |
| Enhanced + job title (high-cardinality OOF TE) | 0.6880 ± 0.0039 | 0.2691 ± 0.0046 |

## 2. Optuna tuning (objective: CV PR-AUC; ROC-AUC and log-loss recorded)

| Model | Trials (complete / pruned) | Weighting | Best CV PR-AUC | CV ROC-AUC | CV log-loss |
|---|---|---|---|---|---|
| XGBoost | 18 / 12 | unweighted | 0.2711 | 0.6887 | 0.3915 |
| XGBoost | 18 / 12 | weighted | 0.2695 | 0.6878 | 0.6317 |
| LightGBM | 11 / 19 | unweighted | 0.2709 | 0.6883 | 0.3918 |
| LightGBM | 11 / 19 | weighted | 0.2693 | 0.6881 | 0.6280 |
| CatBoost | 12 / 3 | unweighted | 0.2704 | 0.6884 | 0.3917 |
| CatBoost | 12 / 3 | weighted | 0.2716 | 0.6889 | 0.6344 |

Log-loss of class-weighted models is inflated by design (their raw scores are not probabilities); compare them after calibration below.

## 3. Validation set (out-of-fold calibrated scores)

| Candidate | Calibration | ROC-AUC | PR-AUC | Brier | Log-loss | ECE | Raw Brier |
|---|---|---|---|---|---|---|---|
| XGBoost (unweighted) | sigmoid | 0.6937 | 0.2798 | 0.1186 | 0.3893 | 0.0067 | 0.1186 |
| XGBoost (class-weighted) | sigmoid | 0.6931 | 0.2797 | 0.1186 | 0.3894 | 0.0072 | 0.2194 |
| LightGBM (unweighted) **(selected)** | sigmoid | 0.6939 | 0.2803 | 0.1186 | 0.3892 | 0.0058 | 0.1186 |
| LightGBM (class-weighted) | sigmoid | 0.6922 | 0.2778 | 0.1188 | 0.3898 | 0.0057 | 0.2187 |
| CatBoost (unweighted) | sigmoid | 0.6928 | 0.2769 | 0.1187 | 0.3898 | 0.0065 | 0.1187 |
| CatBoost (class-weighted) | sigmoid | 0.6931 | 0.2787 | 0.1187 | 0.3895 | 0.0070 | 0.2235 |
| Ensemble (mean of XGBoost (unweighted), LightGBM (unweighted), CatBoost (class-weighted)) | sigmoid | 0.6941 | 0.2805 | 0.1186 | 0.3891 | 0.0066 | 0.1300 |

Selection rule: highest validation PR-AUC (3 dp), then ROC-AUC, then Brier; the ensemble is preferred only if it adds at least 0.003 PR-AUC over the best single model.

## 4. Test set (scored once)

| Model | ROC-AUC | PR-AUC | Brier | Log-loss | ECE | Precision@0.25 | Recall@0.25 | FNR@0.25 | FN@0.25 |
|---|---|---|---|---|---|---|---|---|---|
| Production baseline (XGBoost, monotonic) | 0.6848 | 0.2634 | 0.1196 | 0.3928 | 0.0081 | 0.293 | 0.280 | 0.720 | 3,212 |
| XGBoost (unweighted) | 0.6947 | 0.2755 | 0.1187 | 0.3896 | 0.0079 | 0.312 | 0.290 | 0.710 | 3,167 |
| XGBoost (class-weighted) | 0.6951 | 0.2754 | 0.1186 | 0.3894 | 0.0079 | 0.314 | 0.298 | 0.702 | 3,132 |
| LightGBM (unweighted) **(selected)** | 0.6940 | 0.2744 | 0.1188 | 0.3898 | 0.0093 | 0.311 | 0.289 | 0.711 | 3,171 |
| LightGBM (class-weighted) | 0.6944 | 0.2744 | 0.1187 | 0.3897 | 0.0077 | 0.307 | 0.297 | 0.703 | 3,136 |
| CatBoost (unweighted) | 0.6930 | 0.2746 | 0.1188 | 0.3901 | 0.0075 | 0.309 | 0.290 | 0.710 | 3,167 |
| CatBoost (class-weighted) | 0.6946 | 0.2760 | 0.1186 | 0.3895 | 0.0062 | 0.313 | 0.294 | 0.706 | 3,150 |
| Ensemble (mean of XGBoost (unweighted), LightGBM (unweighted), CatBoost (class-weighted)) | 0.6950 | 0.2759 | 0.1186 | 0.3894 | 0.0072 | 0.310 | 0.286 | 0.714 | 3,186 |

Selected vs. production baseline, paired bootstrap (500 resamples) on the test set: ΔROC-AUC **+0.0091** (95% CI +0.0062 to +0.0124), ΔPR-AUC **+0.0109** (+0.0059 to +0.0161), ΔBrier **-0.0008** (-0.0011 to -0.0005).

![ROC/PR](figures/experiment_roc_pr.png)

## 5. Cost-sensitive 3-tier policy

Tiers: Auto-Approve (PD < t_low), Manual Review, Auto-Decline (PD ≥ t_high). Costs in units of one wrongly declined good borrower; review costs 0.10 per case, underwriters are assumed to catch 50% of the defaulters they see and to wrongly decline 20% of good applicants they see (assumptions - edit `CostModel`). Auto-FNR = share of all defaulters that are auto-approved. Thresholds are tuned on validation with auto-FNR ≤ 35% and evaluated on test.

| FN cost | Model | t_low | t_high | Approve | Review | Decline | Default rate in approved | Auto-FNR (test) | Defaulters auto-declined | Good applicants declined | Cost / applicant |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FN cost 5x | selected | 0.115 | 0.215 | 41.4% | 37.4% | 21.2% | 7.2% | **19.9%** | 40.7% | 17.8% | 0.547 |
| FN cost 5x | baseline | 0.105 | 0.235 | 37.4% | 45.2% | 17.4% | 6.8% | **17.1%** | 33.2% | 14.7% | 0.558 |
| FN cost 7.5x | selected | 0.065 | 0.145 | 17.3% | 37.5% | 45.2% | 4.2% | **4.9%** | 68.9% | 41.1% | 0.655 |
| FN cost 7.5x | baseline | 0.075 | 0.175 | 22.5% | 43.3% | 34.2% | 5.2% | **7.8%** | 56.7% | 30.3% | 0.663 |
| FN cost 10x | selected | 0.060 | 0.120 | 15.1% | 28.6% | 56.3% | 3.8% | **3.9%** | 78.2% | 52.5% | 0.719 |
| FN cost 10x | baseline | 0.060 | 0.110 | 14.2% | 25.4% | 60.4% | 4.3% | **4.1%** | 81.1% | 56.8% | 0.726 |

Proposed fixed tiers (0.10 / 0.22) on the test set:

| FN cost | Model | Approve | Review | Decline | Auto-FNR | Cost / applicant |
|---|---|---|---|---|---|---|
| FN cost 5x | selected | 34.2% | 45.9% | 19.9% | 14.1% | 0.546 |
| FN cost 5x | baseline | 35.0% | 44.1% | 20.9% | 15.3% | 0.554 |
| FN cost 7.5x | selected | 34.2% | 45.9% | 19.9% | 14.1% | 0.686 |
| FN cost 7.5x | baseline | 35.0% | 44.1% | 20.9% | 15.3% | 0.696 |
| FN cost 10x | selected | 34.2% | 45.9% | 19.9% | 14.1% | 0.826 |
| FN cost 10x | baseline | 35.0% | 44.1% | 20.9% | 15.3% | 0.838 |

Unconstrained cost-optimal tiers (no FNR limit) on the test set:

| FN cost | Model | t_low | t_high | Approve | Review | Auto-FNR | Cost / applicant |
|---|---|---|---|---|---|---|---|
| FN cost 5x | selected | 0.115 | 0.215 | 41.4% | 37.4% | 19.9% | 0.547 |
| FN cost 5x | baseline | 0.105 | 0.235 | 37.4% | 45.2% | 17.1% | 0.558 |
| FN cost 7.5x | selected | 0.065 | 0.145 | 17.3% | 37.5% | 4.9% | 0.655 |
| FN cost 7.5x | baseline | 0.075 | 0.175 | 22.5% | 43.3% | 7.8% | 0.663 |
| FN cost 10x | selected | 0.060 | 0.120 | 15.1% | 28.6% | 3.9% | 0.719 |
| FN cost 10x | baseline | 0.060 | 0.110 | 14.2% | 25.4% | 4.1% | 0.726 |

Single cut-off that holds FNR at 35% (chosen on validation, applied to test):

| Model | Cut-off | Test recall | Test FNR | Precision | Share flagged |
|---|---|---|---|---|---|
| selected | 0.152 | 0.664 | 0.336 | 0.234 | 42.2% |
| baseline | 0.150 | 0.661 | 0.339 | 0.228 | 43.0% |