"""Generate SYNTHETIC test applicants for trying the app (seeded, reproducible).

These records are invented: they are not real people, they are not drawn from the training
data, they have no outcome labels and they are never used to train or evaluate the model.

Datasets written to data/sample/ (listed in the app by `loanrisk.samples`):
    sample_applicants.csv/.xlsx      250 mixed retail applicants, with deliberate data-quality errors
    sample_prime.csv                 100 strong-credit applicants with a full bureau report
    sample_subprime.csv              100 weak-credit applicants (late payments, high utilisation)
    sample_thin_file.csv              60 first-time borrowers, no bureau report, bank-style column names
    sample_applicants_small.csv       first 10 mixed applicants (quick upload test)
    sample_applicants_custom_columns.csv  first 40 mixed applicants with non-standard column names
The 30 hand-written scenario personas come from scripts/make_demo_data.py.

Run:  python scripts/make_sample_data.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from loanrisk.config import SAMPLE_DIR  # noqa: E402
from loanrisk.features import amortized_emi  # noqa: E402

BANK_STYLE_COLUMNS = {"Applicant ID": "Cust_No", "Monthly Income": "Net Salary", "Credit Score": "CIBIL",
                      "Loan Amount": "Amt Requested", "Loan Tenure (months)": "Tenor", "Interest Rate (%)": "ROI"}


def make_applicants(n: int, seed: int, id_start: int = 1001, id_prefix: str = "LA", quality_loc: float = 0.0,
                    quality_scale: float = 1.0, large_loan_share: float = 0.08, first_time: bool = False,
                    no_bureau_share: float = 0.15) -> pd.DataFrame:
    """Synthetic applicants whose attributes are driven by one latent credit-quality score.

    quality_loc shifts the population (positive = stronger credit); first_time makes applicants young with short
    credit histories and few past loans. The draw order is fixed, so the default arguments always reproduce the
    original 250-applicant sample exactly.
    """
    rng = np.random.default_rng(seed)
    N = n
    emp_type = rng.choice(["Salaried", "Self-employed", "Business"], N, p=[0.62, 0.22, 0.16])
    emp_cat = np.where(emp_type == "Salaried",
                       rng.choice(["IT / Software", "Government", "Banking & Finance", "Manufacturing", "Healthcare",
                                   "Education", "Retail"], N),
                       rng.choice(["Retail trade", "Professional services", "Transport", "Agriculture", "Hospitality",
                                   "Construction"], N))
    age = rng.integers(21, 28, N) if first_time else rng.integers(22, 62, N)
    income = np.round(np.exp(rng.normal(np.log(32000 if first_time else 55000), 0.55, N)), -2)
    income = np.clip(income, 12000, 600000)
    add_income = np.where(rng.random(N) < 0.3, np.round(income * rng.uniform(0.05, 0.3, N), -2), 0)
    quality = rng.normal(quality_loc, quality_scale, N)  # latent credit quality driving correlated attributes
    credit = np.clip(np.round(720 + 55 * quality + rng.normal(0, 25, N)), 480, 890)
    existing_emi = np.round(np.where(rng.random(N) < 0.6, income * np.clip(rng.normal(0.15 - 0.04 * quality, 0.08), 0, 0.6), 0), -2)
    expenses = np.round(income * np.clip(rng.normal(0.42, 0.12, N), 0.15, 0.9), -2)
    tenure = rng.choice([24, 36, 48, 60], N, p=[0.1, 0.5, 0.15, 0.25])
    rate = np.round(np.clip(13.5 - 2.8 * quality + rng.normal(0, 1.5, N), 8.5, 26), 2)
    # Mostly 1-5x monthly income; a share deliberately large (beyond the training range) to show extrapolation flags.
    amount = np.round(income * np.where(rng.random(N) < large_loan_share, rng.uniform(8, 14, N), rng.uniform(1, 5, N)), -4)
    emi = np.round(amortized_emi(amount, rate, tenure))
    util = np.round(np.clip(45 - 18 * quality + rng.normal(0, 15, N), 0, 110), 1)
    delayed = rng.poisson(np.clip(0.4 - 0.35 * quality, 0.02, 3))
    defaults = rng.poisson(np.clip(0.12 - 0.12 * quality, 0.01, 2))
    hist = np.round(np.clip(age - 21 - rng.uniform(0, 8, N), 0.5, 40), 1)

    df = pd.DataFrame({
        "Applicant ID": [f"{id_prefix}{id_start + i}" for i in range(N)],
        "Age": age,
        "Marital Status": rng.choice(["Single", "Married", "Divorced", "Widowed"], N, p=[0.35, 0.58, 0.05, 0.02]),
        "Dependents": rng.integers(0, 5, N),
        "Residential Status": rng.choice(["Owned", "Rented", "Mortgaged", "Other"], N, p=[0.35, 0.38, 0.2, 0.07]),
        "Employment Type": emp_type,
        "Employer Category": emp_cat,
        "Years of Employment": np.round(np.clip(rng.gamma(2.2, 3.2, N), 0, age - 20), 1),
        "Monthly Income": income,
        "Additional Income": add_income,
        "Employment Stability": rng.choice(["Stable", "Moderate", "Unstable"], N, p=[0.6, 0.3, 0.1]),
        "Monthly Expenses": expenses,
        "Existing EMI": existing_emi,
        "Number of Active Loans": np.where(existing_emi > 0, rng.integers(1, 6, N), 0) + rng.integers(1, 6, N),
        "Bank Balance": np.round(income * rng.uniform(0.2, 6, N), -2),
        "Savings": np.round(income * np.clip(rng.normal(3 + quality, 2.5, N), 0, 30), -2),
        "Credit Score": credit,
        "Number of Previous Loans": rng.integers(0, 4, N) if first_time else rng.integers(2, 35, N),
        "Previous Defaults": defaults,
        "Delayed Payments (2 yrs)": delayed,
        "Credit Inquiries (6 months)": rng.poisson(np.clip(1.0 - 0.5 * quality, 0.1, 5)),
        "Credit Utilization (%)": util,
        "Outstanding Debt": np.round(income * np.clip(rng.normal(2.5 - 0.8 * quality, 1.5, N), 0, 12), -2),
        "Credit History (years)": hist,
        "Loan Amount": amount,
        "Loan Tenure (months)": tenure,
        "Interest Rate (%)": rate,
        "Loan Purpose": rng.choice(["debt_consolidation", "home_improvement", "car", "education", "medical",
                                    "small_business", "major_purchase", "wedding", "credit_card", "other"], N),
        "Expected EMI": emi,
    })

    # Extended credit-bureau attributes (optional inputs), correlated with the same latent credit quality.
    # Drawn after the core columns so the core values do not depend on them.
    annual = (income + add_income) * 12
    mortgaged = df["Residential Status"].eq("Mortgaged").to_numpy()
    limit = np.round(annual * np.exp(rng.normal(np.log(1.6), 0.45, N)) * np.where(mortgaged, 2.2, 1.0), -3)
    outstanding = df["Outstanding Debt"].to_numpy()
    bureau = pd.DataFrame({
        "Income verification": rng.choice(["Verified", "Source Verified", "Not Verified"], N, p=[0.4, 0.3, 0.3]),
        "Months since last delinquency (30+ days late)": np.where(
            delayed > 0, rng.integers(1, 24, N),
            np.where(rng.random(N) < np.clip(0.3 - 0.15 * quality, 0.05, 0.6), rng.integers(25, 120, N), np.nan)),
        "Months since last public record / default": np.where(defaults > 0, rng.integers(12, 120, N), np.nan),
        "Months since most recent credit inquiry": rng.integers(0, 36, N),
        "Accounts opened in last 24 months": rng.poisson(np.clip(3.5 - 1.2 * quality, 0.5, 10)),
        "Credit-card utilization (%)": np.round(np.clip(util + rng.normal(5, 12, N), 0, 120), 1),
        "Accounts never delinquent (%)": np.round(np.clip(100 - np.abs(rng.normal(3 - 4 * quality, 6, N))
                                                          - 8 * delayed, 40, 100), 1),
        "Accounts 90+ days past due in last 24 months": rng.poisson(np.clip(0.08 - 0.08 * quality, 0.005, 1)),
        "Accounts ever 120+ days past due": rng.poisson(np.clip(0.15 - 0.12 * quality, 0.01, 1)),
        "Collections in last 12 months": rng.poisson(np.clip(0.03 - 0.03 * quality, 0.002, 0.5)),
        "Total credit limit (all accounts)": limit,
        "Total current balance (all accounts)": np.round(limit * np.clip(rng.normal(0.45 - 0.1 * quality, 0.2), 0.02, 1.1), -3),
        "Revolving credit limit (cards / overdraft)": np.round(outstanding / np.clip(util / 100, 0.05, 1.1), -3),
    })
    no_report = rng.random(N) < no_bureau_share  # applicants who come without an extended bureau report
    bureau.loc[no_report, :] = np.nan
    if no_bureau_share >= 1:
        return df
    return pd.concat([df, bureau], axis=1)


def main():
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Mixed retail portfolio, with deliberate data-quality problems for the validation demo
    mixed = make_applicants(250, seed=2026)
    mixed.loc[5, "Credit Score"] = np.nan                  # missing critical -> cannot assess
    mixed.loc[17, "Monthly Income"] = np.nan               # missing critical -> cannot assess
    mixed.loc[23, "Interest Rate (%)"] = 95                # out of range -> treated as missing -> cannot assess
    mixed.loc[31, "Credit Utilization (%)"] = np.nan       # optional missing -> imputed
    mixed.loc[31, "Outstanding Debt"] = np.nan
    mixed.loc[44, "Expected EMI"] = np.nan                 # derived from amount / rate / tenure
    mixed.loc[60, "Applicant ID"] = "LA1002"               # duplicate ID
    mixed.to_csv(SAMPLE_DIR / "sample_applicants.csv", index=False)
    mixed.to_excel(SAMPLE_DIR / "sample_applicants.xlsx", index=False)
    mixed.head(10).to_csv(SAMPLE_DIR / "sample_applicants_small.csv", index=False)
    mixed.head(40).rename(columns=BANK_STYLE_COLUMNS).to_csv(SAMPLE_DIR / "sample_applicants_custom_columns.csv",
                                                             index=False)

    # 2. Prime borrowers: strong credit, no oversized loans, almost all with a bureau report
    prime = make_applicants(100, seed=31, id_prefix="PR", quality_loc=1.3, quality_scale=0.45,
                            large_loan_share=0.0, no_bureau_share=0.05)
    prime.to_csv(SAMPLE_DIR / "sample_prime.csv", index=False)

    # 3. Subprime borrowers: weak scores, recent delinquencies, high utilisation
    sub = make_applicants(100, seed=47, id_prefix="SP", quality_loc=-1.4, quality_scale=0.6,
                          large_loan_share=0.05, no_bureau_share=0.10)
    sub.to_csv(SAMPLE_DIR / "sample_subprime.csv", index=False)

    # 4. First-time borrowers: young, short histories, no extended bureau report, bank export column names
    thin = make_applicants(60, seed=59, id_prefix="FT", quality_loc=0.0, quality_scale=0.8,
                           large_loan_share=0.0, first_time=True, no_bureau_share=1.0)
    thin.rename(columns=BANK_STYLE_COLUMNS).to_csv(SAMPLE_DIR / "sample_thin_file.csv", index=False)

    for name, d in [("mixed", mixed), ("prime", prime), ("subprime", sub), ("first-time", thin)]:
        score = d["Credit Score"] if "Credit Score" in d else d["CIBIL"]
        print(f"{name:10s} {len(d):4d} applicants  median score {score.median():.0f}")
    print(f"written to {SAMPLE_DIR}")


if __name__ == "__main__":
    main()
