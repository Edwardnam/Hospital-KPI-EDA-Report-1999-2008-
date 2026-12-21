"""Load and clean diabetic_data.csv, and define the modelling cohort."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# Discharge dispositions after which a readmission cannot happen (death or hospice).
# Keeping them would teach the model that dying lowers readmission risk.
EXCLUDE_DISPOSITIONS = {11, 13, 14, 19, 20, 21}

ADMISSION_TYPE = {
    1: "Emergency", 2: "Urgent", 3: "Elective", 4: "Newborn",
    5: "Unknown", 6: "Unknown", 7: "Trauma Center", 8: "Unknown",
}

# Only the codes whose meaning is unambiguous are named; the dataset does not document the rest.
PAYER = {"MC": "Medicare", "MD": "Medicaid", "SP": "Self-pay", "HM": "HMO", "BC": "Blue Cross"}

MEDS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride", "acetohexamide",
    "glipizide", "glyburide", "tolbutamide", "pioglitazone", "rosiglitazone", "acarbose",
    "miglitol", "troglitazone", "tolazamide", "examide", "citoglipton", "insulin",
    "glyburide-metformin", "glipizide-metformin", "glimepiride-pioglitazone",
    "metformin-rosiglitazone", "metformin-pioglitazone",
]


def load_encounters(path: str | Path) -> pd.DataFrame:
    # Only "?" is missing; "None" in the lab columns means "not measured".
    raw = pd.read_csv(path, na_values=["?"], keep_default_na=False, low_memory=False)
    return clean(raw)


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    if df["encounter_id"].duplicated().any():
        raise ValueError("duplicate encounter_id")
    for col in ["race", "payer_code", "medical_specialty", "diag_1", "diag_2", "diag_3"]:
        df[col] = df[col].replace("", pd.NA)
    df["readmit_30"] = (df["readmitted"] == "<30").astype(int)
    df["admission_type"] = df["admission_type_id"].map(ADMISSION_TYPE).fillna("Unknown")
    df["payer"] = df["payer_code"].map(PAYER).fillna("Other (" + df["payer_code"] + ")")
    df.loc[df["payer_code"].isna(), "payer"] = "Not recorded"
    df["age_mid"] = df["age"].str.extract(r"\[(\d+)-").astype(float)[0] + 5
    df["died_or_hospice"] = df["discharge_disposition_id"].isin(EXCLUDE_DISPOSITIONS)
    return df


def modelling_cohort(df: pd.DataFrame) -> pd.DataFrame:
    """Encounters at risk of readmission: drop deaths/hospice and invalid gender."""
    keep = ~df["died_or_hospice"] & df["gender"].isin(["Male", "Female"])
    return df[keep].reset_index(drop=True)
