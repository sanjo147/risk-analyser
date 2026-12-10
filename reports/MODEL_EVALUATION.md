# Model Evaluation Report

*Generated 2026-12-10T06:36:54+00:00 by `python -m loanrisk.train`. All numbers below are computed, not typed.*

## Data split

- Training: 90,000 loans (model fitting and 5-fold stratified CV on a 50,000-loan subsample)
- Validation: 30,000 loans (sigmoid probability calibration and model selection)
- Test: 30,000 loans (held out; used once for the numbers in this report)
- Overall default rate: 14.87%

## Model comparison

| Model | CV ROC-AUC | CV PR-AUC | Train AUC | Valid AUC | Gap | Valid Brier (raw → calibrated) | Test ROC-AUC | Test PR-AUC | Test Brier |
|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.6881 ± 0.0061 | 0.2694 | 0.6778 | 0.6887 | -0.0109 | 0.2223 → 0.1193 | 0.6916 | 0.2718 | 0.1191 |
| Decision Tree | 0.6605 ± 0.0078 | 0.2406 | 0.6835 | 0.6716 | +0.0120 | 0.2261 → 0.1206 | 0.6685 | 0.2442 | 0.1209 |
| Random Forest | 0.6841 ± 0.0039 | 0.2652 | 0.7753 | 0.6890 | +0.0864 | 0.2034 → 0.1192 | 0.6877 | 0.2662 | 0.1194 |
| XGBoost (monotonic) | 0.6882 ± 0.0044 | 0.2693 | 0.7016 | 0.6939 | +0.0077 | 0.1186 → 0.1191 | 0.6949 | 0.2759 | 0.1193 |
| KNN | 0.6669 ± 0.0049 | 0.2473 | 0.6877 | 0.6741 | +0.0136 | 0.1206 → 0.1207 | 0.6736 | 0.2494 | 0.1209 |
| Gradient Boosting | 0.6853 ± 0.0026 | 0.2673 | 0.7019 | 0.6918 | +0.0102 | 0.2194 → 0.1189 | 0.6929 | 0.2730 | 0.1189 |
| LightGBM **(selected)** (monotonic) | 0.6879 ± 0.0044 | 0.2693 | 0.7180 | 0.6934 | +0.0246 | 0.1187 → 0.1187 | 0.6942 | 0.2751 | 0.1187 |

Selection rule: highest mean(CV ROC-AUC, validation ROC-AUC) rounded to 3dp, ties broken by lower calibrated validation Brier score; a monotonic-constrained model (LightGBM or XGBoost) is preferred if it is within 0.005 AUC of the leader (about one CV standard deviation), because its explanations are guaranteed to move in the economically expected direction.

## Selected model: LightGBM (test set)

- ROC-AUC: **0.6942** (95% bootstrap CI 0.6865 – 0.7018)
- PR-AUC: **0.2751** (baseline = default rate 0.1487)
- Brier score: **0.1187** (before calibration 0.1188)

### Policy threshold (probability > 0.25 = not auto-approved)

| Accuracy | Precision | Recall | F1 | False-negative rate | False-positive rate |
|---|---|---|---|---|---|
| 0.7994 | 0.3098 | 0.2845 | 0.2966 | 0.7155 | 0.1107 |

Confusion matrix: TN=22,713  FP=2,827  **FN=3,191**  TP=1,269

### Threshold 0.50

| Accuracy | Precision | Recall | F1 | False-negative rate | False-positive rate |
|---|---|---|---|---|---|
| 0.8516 | 0.5714 | 0.0063 | 0.0124 | 0.9937 | 0.0008 |

Confusion matrix: TN=25,519  FP=21  **FN=4,432**  TP=28

**False negatives** are actual defaulters the model scored as safe. At the 0.50 threshold most defaulters are missed, which is why the decision policy routes everything above the approve threshold to review or rejection; accuracy alone is misleading on an imbalanced dataset (a model that approves everyone would score 85.1% accuracy).

![ROC and PR](figures/roc_pr_curves.png)

![Calibration](figures/calibration_curve.png)

![Confusion](figures/confusion_matrix.png)

![Scores](figures/score_distribution.png)

## Calibration by risk decile (test)

| Predicted range | n | Mean predicted | Observed default rate (95% CI) |
|---|---|---|---|
| 0.007 – 0.036 | 1,500 | 0.026 | 0.027 (0.020 – 0.037) |
| 0.036 – 0.049 | 1,500 | 0.043 | 0.034 (0.026 – 0.044) |
| 0.049 – 0.061 | 1,500 | 0.055 | 0.052 (0.042 – 0.064) |
| 0.061 – 0.072 | 1,500 | 0.066 | 0.075 (0.063 – 0.090) |
| 0.072 – 0.082 | 1,500 | 0.077 | 0.070 (0.058 – 0.084) |
| 0.082 – 0.092 | 1,500 | 0.087 | 0.079 (0.066 – 0.093) |
| 0.092 – 0.102 | 1,500 | 0.097 | 0.102 (0.088 – 0.118) |
| 0.102 – 0.113 | 1,500 | 0.108 | 0.113 (0.098 – 0.130) |
| 0.113 – 0.123 | 1,500 | 0.118 | 0.128 (0.112 – 0.146) |
| 0.123 – 0.134 | 1,500 | 0.128 | 0.131 (0.115 – 0.149) |
| 0.134 – 0.146 | 1,500 | 0.140 | 0.127 (0.111 – 0.144) |
| 0.146 – 0.157 | 1,500 | 0.152 | 0.124 (0.108 – 0.142) |
| 0.157 – 0.171 | 1,500 | 0.164 | 0.159 (0.142 – 0.179) |
| 0.171 – 0.185 | 1,500 | 0.178 | 0.171 (0.152 – 0.191) |
| 0.185 – 0.201 | 1,500 | 0.193 | 0.195 (0.176 – 0.216) |
| 0.201 – 0.219 | 1,500 | 0.210 | 0.225 (0.204 – 0.246) |
| 0.219 – 0.243 | 1,500 | 0.230 | 0.242 (0.221 – 0.264) |
| 0.243 – 0.273 | 1,500 | 0.257 | 0.273 (0.251 – 0.296) |
| 0.273 – 0.321 | 1,500 | 0.294 | 0.279 (0.257 – 0.302) |
| 0.321 – 0.670 | 1,500 | 0.380 | 0.367 (0.343 – 0.392) |

## Global feature importance (mean |SHAP|)

Importance shows how strongly the model *relies* on a feature; it is an association learned from historical data, not proof that the feature causes default.

![Importance](figures/feature_importance.png)

- Interest rate on the loan: 0.3520
- Credit score: 0.1127
- Accounts opened in last 24 months: 0.1073
- Debt-to-income after the new EMI: 0.1021
- Residential status: 0.0852
- New accounts relative to active accounts: 0.0770
- Debt-to-income ratio (existing obligations): 0.0667
- New EMI relative to monthly income: 0.0623
- Loan amount relative to annual income: 0.0595
- Time since most recent credit inquiry: 0.0557
- Loan tenure: 0.0547
- Outstanding revolving debt relative to income: 0.0525
- Mortgage accounts: 0.0424
- Credit inquiries per year of credit history: 0.0382
- Income verification status: 0.0379
- Credit-card utilization: 0.0367
- Years in employment: 0.0329
- Loan purpose: 0.0325
- Total credit limit relative to income: 0.0313
- Time since last delinquency: 0.0311
- Number of active credit lines: 0.0305
- Length of credit history: 0.0251
- Unused revolving credit relative to the loan: 0.0245
- Loan amount relative to total credit limit: 0.0244
- Credit utilization: 0.0227
- Total credit lines held historically: 0.0206
- Total balances relative to income: 0.0205
- Time since last public record / default: 0.0124
- Accounts ever 120+ days past due: 0.0108
- Share of accounts never delinquent: 0.0095
- Employment length not provided: 0.0094
- Recent credit inquiries: 0.0074
- Delayed payments in last 2 years: 0.0064
- Delinquency within the last 12 months: 0.0018
- Accounts 90+ days past due (last 24 months): 0.0017
- No delinquency on record: 0.0013
- No public record on file: 0.0008
- Bankruptcy records: 0.0007
- Previous defaults / derogatory records: 0.0005
- Collections in last 12 months: 0.0000
- Recent late payment combined with high utilization: 0.0000
- Debt-to-income not provided: 0.0000
- Credit utilization not provided: 0.0000
- Extended bureau data not provided: 0.0000

## Fairness audit (test set, default policy thresholds)

Protected attributes (gender, religion, caste, race, age, marital status) are not in the training data and are never used as features. Geography is excluded from the model because it can proxy for protected characteristics; it is used below only to audit outcomes. Approval ratio < 0.8 (the 'four-fifths rule') flags a potential disparate impact worth investigating.

### US region (audit only - not a model feature)

| Group | n | Actual default | Mean predicted | Approval rate | Approval ratio | FNR | FPR | AUC |
|---|---|---|---|---|---|---|---|---|
| Midwest | 5,129 | 0.149 | 0.150 | 0.864 | 0.99 | 0.715 | 0.110 | 0.689 |
| Northeast | 6,187 | 0.154 | 0.148 | 0.870 | 1.00 | 0.727 | 0.104 | 0.696 |
| South | 10,554 | 0.144 | 0.150 | 0.863 | 0.99 | 0.719 | 0.112 | 0.682 |
| West | 8,130 | 0.150 | 0.152 | 0.858 | 0.99 | 0.702 | 0.114 | 0.712 |

### Residential status

| Group | n | Actual default | Mean predicted | Approval rate | Approval ratio | FNR | FPR | AUC |
|---|---|---|---|---|---|---|---|---|
| Mortgaged | 14,422 | 0.126 | 0.130 | 0.909 | 1.00 | 0.780 | 0.072 | 0.703 |
| Owned | 3,022 | 0.158 | 0.155 | 0.852 | 0.94 | 0.716 | 0.123 | 0.663 |
| Rented | 12,549 | 0.172 | 0.172 | 0.814 | 0.90 | 0.660 | 0.154 | 0.681 |

### Income quartile

| Group | n | Actual default | Mean predicted | Approval rate | Approval ratio | FNR | FPR | AUC |
|---|---|---|---|---|---|---|---|---|
| Q1 (lowest) | 7,549 | 0.191 | 0.178 | 0.802 | 0.87 | 0.675 | 0.167 | 0.654 |
| Q2 | 7,451 | 0.154 | 0.160 | 0.844 | 0.91 | 0.680 | 0.126 | 0.691 |
| Q3 | 7,562 | 0.138 | 0.143 | 0.881 | 0.95 | 0.742 | 0.097 | 0.698 |
| Q4 (highest) | 7,438 | 0.112 | 0.119 | 0.927 | 1.00 | 0.801 | 0.057 | 0.707 |

### Employment length

| Group | n | Actual default | Mean predicted | Approval rate | Approval ratio | FNR | FPR | AUC |
|---|---|---|---|---|---|---|---|---|
| <2 yrs | 4,518 | 0.145 | 0.152 | 0.869 | 0.98 | 0.703 | 0.103 | 0.714 |
| 2-4 yrs | 6,913 | 0.149 | 0.150 | 0.864 | 0.98 | 0.717 | 0.110 | 0.700 |
| 5-9 yrs | 7,487 | 0.153 | 0.150 | 0.864 | 0.98 | 0.722 | 0.110 | 0.691 |
| 10+ yrs | 9,427 | 0.135 | 0.142 | 0.885 | 1.00 | 0.756 | 0.095 | 0.687 |

## Limitations

- Trained on US peer-to-peer loans (LendingClub, 2007-2015 originations). Applicants in other markets (e.g. Indian retail lending) may behave differently; the model should be re-trained or at least re-calibrated on local outcome data before any real use.
- Credit scores in training are FICO (approx. 630-850 because LendingClub declined lower scores). Scores below that range are extrapolation; the app flags them and the policy layer escalates them.
- Only approved-and-funded loans have outcomes (reject inference / selection bias).
- Interest rate is the most influential input; LendingClub priced loans from its own grade, so the rate partly encodes the lender's risk view. Remove it and retrain if rates are set after the risk assessment.
- Extended bureau fields (delinquency recency, accounts opened, card utilisation, total limits) exist only for loans issued from 2012; applicants who do not supply them are scored like the ~10% of training loans without that report (observed default rate 15.5% vs 14.8%).
- Inputs such as savings, bank balance, monthly expenses, dependents and employment type are not in the training data, so they are used only in the rule-based affordability policy, never by the model.
- This is an educational decision-support prototype; outputs are recommendations, not lending decisions.