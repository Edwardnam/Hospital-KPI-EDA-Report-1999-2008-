"""Feature engineering. Everything here is known at the time of discharge."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import MEDS


# ICD-9 groups used by Strack et al. (2014)
def icd9_group(code) -> str:
    if code is None or (isinstance(code, float) and np.isnan(code)) or code is pd.NA:
        return "Missing"
    code = str(code)
    if code.startswith(("V", "E")):
        return "Other"
    try:
        x = float(code)
    except ValueError:
        return "Other"
    if 250 <= x < 251:
        return "Diabetes"
    if 390 <= x <= 459 or int(x) == 785:
        return "Circulatory"
    if 460 <= x <= 519 or int(x) == 786:
        return "Respiratory"
    if 520 <= x <= 579 or int(x) == 787:
        return "Digestive"
    if 800 <= x <= 999:
        return "Injury"
    if 710 <= x <= 739:
        return "Musculoskeletal"
    if 580 <= x <= 629 or int(x) == 788:
        return "Genitourinary"
    if 140 <= x <= 239:
        return "Neoplasms"
    return "Other"


DISCHARGE_GROUP = {
    1: "Home", 6: "Home health", 8: "Home health", 2: "Other hospital", 3: "SNF", 4: "ICF",
    5: "Other inpatient", 22: "Rehab", 23: "Long-term care", 24: "SNF", 7: "Left AMA",
    28: "Psychiatric",
}
ADMISSION_SOURCE_GROUP = {1: "Referral", 2: "Referral", 3: "Referral", 7: "Emergency room",
                          4: "Transfer", 5: "Transfer", 6: "Transfer", 10: "Transfer",
                          22: "Transfer", 25: "Transfer"}

NUMERIC = [
    "age_mid", "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
    "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses",
    "prior_visits", "n_meds_active", "n_meds_changed", "prior_encounters_in_data",
]
CATEGORICAL = [
    "gender", "admission_type", "discharge_group", "admission_source", "specialty",
    "diag_1_group", "diag_2_group", "diag_3_group", "a1c", "max_glu", "insulin",
    "metformin", "change", "diabetesMed", "payer_missing",
]
# Sensitive attributes are audited for fairness, not used as model inputs.
SENSITIVE = ["race", "gender", "age"]


def build_features(df: pd.DataFrame, top_specialties: list[str] | None = None) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    for c in ["age_mid", "time_in_hospital", "num_lab_procedures", "num_procedures",
              "num_medications", "number_outpatient", "number_emergency", "number_inpatient",
              "number_diagnoses"]:
        X[c] = df[c].astype(float)
    X["prior_visits"] = X["number_outpatient"] + X["number_emergency"] + X["number_inpatient"]
    meds = df[MEDS]
    X["n_meds_active"] = (meds != "No").sum(axis=1)
    X["n_meds_changed"] = meds.isin(["Up", "Down"]).sum(axis=1)
    # Earlier encounters of the same patient seen in the data (encounter_id is increasing in
    # time). Uses only the past, so it is available at discharge.
    order = df.sort_values("encounter_id").groupby("patient_nbr").cumcount()
    X["prior_encounters_in_data"] = order.reindex(df.index).astype(float)

    X["gender"] = df["gender"]
    X["admission_type"] = df["admission_type"]
    X["discharge_group"] = df["discharge_disposition_id"].map(DISCHARGE_GROUP).fillna("Other")
    X["admission_source"] = df["admission_source_id"].map(ADMISSION_SOURCE_GROUP).fillna("Other")
    top = top_specialties if top_specialties is not None else top_categories(df)
    spec = df["medical_specialty"].fillna("Missing")
    X["specialty"] = spec.where(spec.isin(top + ["Missing"]), "Other")
    for i in (1, 2, 3):
        X[f"diag_{i}_group"] = df[f"diag_{i}"].map(icd9_group)
    X["a1c"] = df["A1Cresult"]
    X["max_glu"] = df["max_glu_serum"]
    X["insulin"] = df["insulin"]
    X["metformin"] = df["metformin"]
    X["change"] = df["change"]
    X["diabetesMed"] = df["diabetesMed"]
    X["payer_missing"] = df["payer_code"].isna().map({True: "yes", False: "no"})
    for c in CATEGORICAL:
        X[c] = X[c].astype(str).astype("category")
    return X[NUMERIC + CATEGORICAL]


def top_categories(df: pd.DataFrame, n: int = 15) -> list[str]:
    return df["medical_specialty"].dropna().value_counts().head(n).index.tolist()
