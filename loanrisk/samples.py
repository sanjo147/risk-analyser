"""Catalogue of the bundled synthetic sample datasets shown on the home page.

All records are invented (see scripts/make_sample_data.py and scripts/make_demo_data.py); none are real people
and none were used to train or evaluate the model.
"""
from __future__ import annotations

import io
from dataclasses import dataclass

import pandas as pd

from .config import SAMPLE_DIR


@dataclass(frozen=True)
class SampleDataset:
    key: str
    title: str
    icon: str
    file: str
    description: str
    expect: str


SAMPLE_DATASETS: list[SampleDataset] = [
    SampleDataset("mixed", "Mixed retail portfolio", ":material/groups:", "sample_applicants.csv",
                  "Salaried, self-employed and business applicants across the full credit spectrum. Includes six "
                  "deliberate data errors (missing score, invalid rate, duplicate ID).",
                  "A spread of approvals, reviews and a few cannot-assess rows."),
    SampleDataset("personas", "Scenario personas", ":material/theater_comedy:", "demo_applicants.csv",
                  "30 hand-written cases, each labelled in a Scenario column: strong and weak profiles, every "
                  "policy rule, out-of-range inputs and messy formats like '₹65,000' or '3 years'.",
                  "Every decision path, one persona at a time."),
    SampleDataset("prime", "Prime borrowers", ":material/verified:", "sample_prime.csv",
                  "Strong credit scores, low utilisation, clean repayment records and a full credit-bureau report "
                  "for almost everyone.",
                  "Mostly approvals with high confidence."),
    SampleDataset("subprime", "Subprime borrowers", ":material/warning:", "sample_subprime.csv",
                  "Weak scores, recent late payments, high utilisation and many new accounts. Some scores fall "
                  "below the policy minimum.",
                  "Mostly manual reviews, a few reject recommendations and low-confidence flags."),
    SampleDataset("thin_file", "First-time borrowers", ":material/school:", "sample_thin_file.csv",
                  "Young applicants with short credit histories and no extended bureau report, exported with a "
                  "bank's own column names (Cust_No, Net Salary, CIBIL, Tenor, ROI).",
                  "Automatic column mapping and medium-confidence scores."),
]
SAMPLE_BY_KEY = {d.key: d for d in SAMPLE_DATASETS}


def load_sample(key: str) -> pd.DataFrame:
    d = SAMPLE_BY_KEY[key]
    return pd.read_csv(SAMPLE_DIR / d.file, encoding="utf-8-sig")


def to_excel_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.to_excel(buf, index=False, sheet_name="Applicants")
    return buf.getvalue()
