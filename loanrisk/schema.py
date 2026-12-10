"""Canonical applicant schema, model feature definitions and column aliases.

Every applicant (training record or new applicant) is first expressed in the
*canonical applicant schema* below.  `features.build_model_features` then turns
canonical fields into the exact model feature matrix.  Because training data and
new applicants go through the same function, there is no train/serve skew.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# --------------------------------------------------------------------------------------
# Canonical applicant fields (what the UI / upload accepts)
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Field:
    name: str
    label: str
    group: str
    kind: str  # "num", "int", "cat", "text"
    unit: str = ""
    choices: tuple = ()
    used_by_model: bool = False
    critical: bool = False  # prediction refused if missing
    min: float | None = None
    max: float | None = None
    help: str = ""
    aliases: tuple = field(default_factory=tuple)


RESIDENTIAL = ("Owned", "Mortgaged", "Rented", "Other")
EMPLOYMENT_TYPES = ("Salaried", "Self-employed", "Business")
MARITAL = ("Single", "Married", "Divorced", "Widowed", "Other")
INCOME_VERIFICATION = ("Not Verified", "Source Verified", "Verified")
LOAN_PURPOSES = (
    "debt_consolidation", "credit_card", "home_improvement", "major_purchase",
    "small_business", "car", "medical", "education", "house", "wedding",
    "vacation", "moving", "renewable_energy", "other",
)

FIELDS: list[Field] = [
    # A. Personal
    Field("applicant_id", "Applicant ID", "Personal", "text", critical=True,
          aliases=("id", "applicant", "app_id", "customer_id", "loan_id", "cust_no", "customer_no", "cust_id", "application_no")),
    Field("age", "Age", "Personal", "int", "years", min=18, max=100,
          help="Recorded for eligibility checks only - NOT used by the model (protected attribute).",
          aliases=("applicant_age",)),
    Field("marital_status", "Marital status", "Personal", "cat", choices=MARITAL,
          help="Recorded only - NOT used by the model (protected attribute).",
          aliases=("marital",)),
    Field("dependents", "Number of dependents", "Personal", "int", min=0, max=20,
          help="Used only in the affordability check, not the model.",
          aliases=("num_dependents", "no_of_dependents")),
    Field("residential_status", "Residential status", "Personal", "cat", choices=RESIDENTIAL,
          used_by_model=True, aliases=("home_ownership", "residence", "housing")),
    # B. Employment
    Field("employment_type", "Employment type", "Employment", "cat", choices=EMPLOYMENT_TYPES,
          help="Used for analytics and policy; not present in the training data.",
          aliases=("emp_type", "employment")),
    Field("employer_category", "Employer / business category", "Employment", "text",
          aliases=("employer_type", "business_category", "industry")),
    Field("employment_years", "Years of employment", "Employment", "num", "years", min=0, max=60,
          used_by_model=True, aliases=("emp_length", "years_employed", "employment_length")),
    Field("monthly_income", "Monthly income", "Employment", "num", "currency", min=0,
          used_by_model=True, critical=True,
          aliases=("income", "monthly_salary", "salary", "net_monthly_income", "net_salary", "gross_monthly_income", "take_home")),
    Field("additional_income", "Additional monthly income", "Employment", "num", "currency", min=0,
          used_by_model=True, aliases=("other_income", "extra_income")),
    Field("employment_stability", "Employment stability", "Employment", "cat",
          choices=("Stable", "Moderate", "Unstable"),
          help="Self-declared; used only in the narrative report.",
          aliases=("job_stability",)),
    # C. Financial
    Field("monthly_expenses", "Monthly expenses", "Financial", "num", "currency", min=0,
          help="Used in the affordability check, not the model.",
          aliases=("expenses", "living_expenses")),
    Field("existing_emi", "Existing EMI (monthly)", "Financial", "num", "currency", min=0,
          used_by_model=True, aliases=("current_emi", "emi_existing", "existing_loan_emi", "existing_loan_obligations")),
    Field("active_loans", "Number of active loans / credit lines", "Financial", "int", min=0, max=100,
          used_by_model=True, aliases=("num_active_loans", "open_acc", "active_credit_lines", "number_of_active_loans", "active_accounts")),
    Field("bank_balance", "Bank balance", "Financial", "num", "currency", min=0,
          help="Used in the affordability check, not the model.", aliases=("balance",)),
    Field("savings", "Savings", "Financial", "num", "currency", min=0,
          help="Used in the affordability check, not the model.", aliases=("total_savings",)),
    Field("dti_ratio", "Debt-to-income ratio (%)", "Financial", "num", "%", min=0, max=100,
          used_by_model=True,
          help="If blank it is computed as existing EMI / total monthly income x 100.",
          aliases=("dti", "debt_to_income")),
    # D. Credit
    Field("credit_score", "Credit score", "Credit", "num", "300-900", min=300, max=900,
          used_by_model=True, critical=True, aliases=("cibil", "cibil_score", "fico", "score")),
    Field("previous_loans", "Number of previous loans / credit lines (ever)", "Credit", "int",
          min=0, max=200, used_by_model=True, aliases=("num_previous_loans", "total_acc", "total_credit_lines", "number_of_previous_loans", "previous_loan_count")),
    Field("previous_defaults", "Previous defaults / derogatory records", "Credit", "int",
          min=0, max=50, used_by_model=True, aliases=("defaults", "pub_rec", "num_defaults")),
    Field("delayed_payments_2y", "Delayed payments (30+ days) in last 2 years", "Credit", "int",
          min=0, max=50, used_by_model=True, aliases=("delayed_payments", "delinq_2yrs", "late_payments", "delayed_payment_history", "dpd_count")),
    Field("recent_inquiries", "Credit inquiries in last 6 months", "Credit", "int",
          min=0, max=50, used_by_model=True, aliases=("inquiries", "inq_last_6mths", "credit_inquiries", "enquiries", "credit_enquiries")),
    Field("credit_utilization", "Credit utilization (%)", "Credit", "num", "%", min=0, max=150,
          used_by_model=True, aliases=("revol_util", "utilization", "credit_util")),
    Field("outstanding_debt", "Outstanding revolving debt", "Credit", "num", "currency", min=0,
          used_by_model=True, aliases=("revol_bal", "outstanding_balance", "total_outstanding_debt")),
    Field("credit_history_years", "Credit history length", "Credit", "num", "years", min=0, max=80,
          used_by_model=True, aliases=("credit_history", "credit_age", "credit_history_length")),
    Field("bankruptcies", "Bankruptcies", "Credit", "int", min=0, max=10, used_by_model=True,
          aliases=("pub_rec_bankruptcies",)),
    Field("mortgage_accounts", "Mortgage accounts", "Credit", "int", min=0, max=50, used_by_model=True,
          aliases=("mort_acc",)),
    # D2. Extended credit-bureau report (optional; improves accuracy when supplied)
    Field("income_verification", "Income verification", "Bureau", "cat", choices=INCOME_VERIFICATION,
          used_by_model=True, help="Whether the stated income was checked: 'Source Verified' means confirmed with "
          "the employer or bank statements.", aliases=("verification_status", "income_verified", "verification")),
    Field("months_since_last_delinquency", "Months since last delinquency (30+ days late)", "Bureau", "int", "months",
          min=0, max=240, used_by_model=True, help="Leave blank if the applicant has never been 30+ days late.",
          aliases=("mths_since_last_delinq", "months_since_delinquency", "months_since_last_dpd")),
    Field("months_since_last_public_record", "Months since last public record / default", "Bureau", "int", "months",
          min=0, max=600, used_by_model=True, help="Leave blank if there is no public record or default on file.",
          aliases=("mths_since_last_record", "months_since_last_default")),
    Field("months_since_recent_inquiry", "Months since most recent credit inquiry", "Bureau", "int", "months",
          min=0, max=120, used_by_model=True, aliases=("mths_since_recent_inq", "months_since_last_enquiry")),
    Field("accounts_opened_24m", "Accounts opened in last 24 months", "Bureau", "int", min=0, max=100,
          used_by_model=True, aliases=("acc_open_past_24mths", "new_accounts_24m", "accounts_opened_last_24_months")),
    Field("bankcard_utilization", "Credit-card utilization (%)", "Bureau", "num", "%", min=0, max=200,
          used_by_model=True, help="Card balances / card limits; credit utilization above also includes overdrafts.",
          aliases=("bc_util", "card_utilization", "credit_card_utilization")),
    Field("pct_accounts_never_delinquent", "Accounts never delinquent (%)", "Bureau", "num", "%", min=0, max=100,
          used_by_model=True, aliases=("pct_tl_nvr_dlq", "percent_never_delinquent")),
    Field("serious_delinquencies_24m", "Accounts 90+ days past due in last 24 months", "Bureau", "int", min=0, max=50,
          used_by_model=True, aliases=("num_tl_90g_dpd_24m", "dpd90_24m")),
    Field("accounts_ever_120dpd", "Accounts ever 120+ days past due", "Bureau", "int", min=0, max=50,
          used_by_model=True, aliases=("num_accts_ever_120_pd", "dpd120_ever")),
    Field("collections_12m", "Collections in last 12 months", "Bureau", "int", min=0, max=50, used_by_model=True,
          aliases=("collections_12_mths_ex_med", "collections")),
    Field("total_credit_limit", "Total credit limit (all accounts)", "Bureau", "num", "currency", min=0,
          used_by_model=True, aliases=("tot_hi_cred_lim", "total_limit", "total_sanctioned_limit")),
    Field("total_current_balance", "Total current balance (all accounts)", "Bureau", "num", "currency", min=0,
          used_by_model=True, aliases=("tot_cur_bal", "total_balance", "total_outstanding")),
    Field("revolving_credit_limit", "Revolving credit limit (cards / overdraft)", "Bureau", "num", "currency", min=0,
          used_by_model=True, aliases=("total_rev_hi_lim", "card_limit", "revolving_limit")),
    # E. Loan
    Field("loan_amount", "Loan amount requested", "Loan", "num", "currency", min=1,
          used_by_model=True, critical=True, aliases=("loan_amnt", "amount", "requested_amount", "requested_loan", "amt_requested", "loan_amt", "sanction_amount")),
    Field("loan_tenure_months", "Loan tenure", "Loan", "int", "months", min=3, max=360,
          used_by_model=True, critical=True, aliases=("tenure", "term", "loan_term", "tenure_months", "tenor", "loan_tenure")),
    Field("interest_rate", "Interest rate (% p.a.)", "Loan", "num", "%", min=0, max=60,
          used_by_model=True, critical=True, aliases=("int_rate", "rate", "roi")),
    Field("loan_purpose", "Loan purpose", "Loan", "cat", choices=LOAN_PURPOSES, used_by_model=True,
          aliases=("purpose",)),
    Field("expected_emi", "Expected monthly EMI", "Loan", "num", "currency", min=0, used_by_model=True,
          help="If blank it is computed from amount, rate and tenure.",
          aliases=("emi", "installment", "monthly_emi")),
]

FIELD_MAP = {f.name: f for f in FIELDS}
CRITICAL_FIELDS = [f.name for f in FIELDS if f.critical]
BUREAU_FIELDS = [f.name for f in FIELDS if f.group == "Bureau"]

# Protected / sensitive attributes that must never enter the model.
PROHIBITED_FEATURES = {
    "gender", "sex", "religion", "caste", "race", "ethnicity", "nationality",
    "marital_status", "age", "disability", "pregnancy", "zip_code", "pincode", "addr_state",
}

# --------------------------------------------------------------------------------------
# Model feature matrix (output of features.build_model_features)
# --------------------------------------------------------------------------------------
# Original (v1) feature set - kept for the baseline comparison in loanrisk.experiment.
BASE_NUMERIC_FEATURES = [
    "credit_score", "interest_rate", "loan_tenure_months", "dti_ratio",
    "loan_to_income", "emi_to_income", "debt_to_annual_income", "credit_utilization",
    "credit_history_years", "employment_years", "delayed_payments_2y", "recent_inquiries",
    "active_loans", "previous_loans", "previous_defaults", "bankruptcies", "mortgage_accounts",
]
BASE_CATEGORICAL_FEATURES = ["residential_status", "loan_purpose"]

# v2 additions (selected by the leak-free experiment, see reports/EXPERIMENT_RESULTS.md)
EXTRA_NUMERIC_FEATURES = [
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
NUMERIC_FEATURES = BASE_NUMERIC_FEATURES + EXTRA_NUMERIC_FEATURES
CATEGORICAL_FEATURES = BASE_CATEGORICAL_FEATURES + ["income_verification"]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Economically expected direction of each feature, enforced as a monotonic constraint on the boosted-tree
# models (+1 may only raise risk, -1 may only lower it, absent = unconstrained). Keeps explanations coherent.
FEATURE_MONOTONE = {
    "credit_score": -1, "interest_rate": 1, "loan_tenure_months": 1, "dti_ratio": 1, "loan_to_income": 1,
    "emi_to_income": 1, "credit_utilization": 1, "credit_history_years": -1, "delayed_payments_2y": 1,
    "recent_inquiries": 1, "previous_defaults": 1, "bankruptcies": 1,
    "months_since_last_delinquency": -1, "months_since_recent_inquiry": -1, "accounts_opened_24m": 1,
    "bankcard_utilization": 1, "pct_accounts_never_delinquent": -1, "serious_delinquencies_24m": 1,
    "accounts_ever_120dpd": 1, "collections_12m": 1, "post_loan_dti": 1, "inquiry_velocity": 1,
    "account_opening_velocity": 1, "recent_delinquency_12m": 1, "any_delinquency_2y_and_utilization_high": 1,
}

# Business-language names used in explanations.
FEATURE_LABELS = {
    "credit_score": "Credit score",
    "interest_rate": "Interest rate on the loan",
    "loan_tenure_months": "Loan tenure",
    "dti_ratio": "Debt-to-income ratio (existing obligations)",
    "loan_to_income": "Loan amount relative to annual income",
    "emi_to_income": "New EMI relative to monthly income",
    "debt_to_annual_income": "Outstanding revolving debt relative to income",
    "credit_utilization": "Credit utilization",
    "credit_history_years": "Length of credit history",
    "employment_years": "Years in employment",
    "delayed_payments_2y": "Delayed payments in last 2 years",
    "recent_inquiries": "Recent credit inquiries",
    "active_loans": "Number of active credit lines",
    "previous_loans": "Total credit lines held historically",
    "previous_defaults": "Previous defaults / derogatory records",
    "bankruptcies": "Bankruptcy records",
    "mortgage_accounts": "Mortgage accounts",
    "residential_status": "Residential status",
    "loan_purpose": "Loan purpose",
    "income_verification": "Income verification status",
    "months_since_last_delinquency": "Time since last delinquency",
    "months_since_last_public_record": "Time since last public record / default",
    "months_since_recent_inquiry": "Time since most recent credit inquiry",
    "accounts_opened_24m": "Accounts opened in last 24 months",
    "bankcard_utilization": "Credit-card utilization",
    "pct_accounts_never_delinquent": "Share of accounts never delinquent",
    "serious_delinquencies_24m": "Accounts 90+ days past due (last 24 months)",
    "accounts_ever_120dpd": "Accounts ever 120+ days past due",
    "collections_12m": "Collections in last 12 months",
    "post_loan_dti": "Debt-to-income after the new EMI",
    "total_balance_to_income": "Total balances relative to income",
    "credit_limit_to_income": "Total credit limit relative to income",
    "loan_to_credit_limit": "Loan amount relative to total credit limit",
    "revolving_headroom_to_loan": "Unused revolving credit relative to the loan",
    "inquiry_velocity": "Credit inquiries per year of credit history",
    "account_opening_velocity": "New accounts relative to active accounts",
    "recent_delinquency_12m": "Delinquency within the last 12 months",
    "any_delinquency_2y_and_utilization_high": "Recent late payment combined with high utilization",
    "never_delinquent_flag": "No delinquency on record",
    "no_public_record_flag": "No public record on file",
    "employment_years_missing": "Employment length not provided",
    "dti_missing": "Debt-to-income not provided",
    "utilization_missing": "Credit utilization not provided",
    "bureau_detail_missing": "Extended bureau data not provided",
}

REQUIRED_OUTPUT_COLUMNS = [
    "Applicant ID", "Requested Loan", "Monthly Income", "Credit Score", "DTI Ratio",
    "Default Probability", "Risk Category", "Recommendation", "Key Risk Factors",
]
