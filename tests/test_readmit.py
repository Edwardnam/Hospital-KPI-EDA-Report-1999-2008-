import io

import numpy as np
import pandas as pd
import pytest

from readmit import evaluate
from readmit.data import clean, load_encounters, modelling_cohort
from readmit.features import build_features, icd9_group
from readmit.kpis import run_kpis
from readmit.model import make_lgbm, make_logreg, patient_split


def test_none_means_not_measured_not_missing(raw_encounters):
    buf = io.StringIO()
    raw_encounters.replace("", "?").to_csv(buf, index=False)
    buf.seek(0)
    df = load_encounters(buf)
    assert df["A1Cresult"].isna().sum() == 0
    assert (df["A1Cresult"] == "None").any()
    assert df["race"].isna().any()  # "?" is still treated as missing


def test_cohort_excludes_deaths_and_hospice(raw_encounters):
    cohort = modelling_cohort(clean(raw_encounters))
    assert not cohort["discharge_disposition_id"].isin([11, 13, 14, 19, 20, 21]).any()


@pytest.mark.parametrize("code,group", [
    ("428", "Circulatory"), ("250.83", "Diabetes"), ("786", "Respiratory"),
    ("996", "Injury"), ("V57", "Other"), (np.nan, "Missing"), ("715", "Musculoskeletal"),
])
def test_icd9_group(code, group):
    assert icd9_group(code) == group


def test_patient_split_has_no_overlap(raw_encounters):
    cohort = modelling_cohort(clean(raw_encounters))
    split = patient_split(cohort)
    train_patients = set(split.groups_train)
    test_patients = set(split.meta_test["patient_nbr"])
    assert train_patients.isdisjoint(test_patients)
    assert len(split.X_train) + len(split.X_test) == len(cohort)


def test_sensitive_attributes_not_model_inputs(raw_encounters):
    X = build_features(modelling_cohort(clean(raw_encounters)))
    assert "race" not in X.columns and "payer" not in X.columns


def test_prior_encounters_only_counts_the_past(raw_encounters):
    df = clean(raw_encounters)
    X = build_features(df)
    first = df.sort_values("encounter_id").groupby("patient_nbr").head(1).index
    assert (X.loc[first, "prior_encounters_in_data"] == 0).all()


def test_models_learn_signal(raw_encounters):
    cohort = modelling_cohort(clean(raw_encounters))
    split = patient_split(cohort)
    for model in [make_logreg(), make_lgbm(n_estimators=100)]:
        model.fit(split.X_train, split.y_train)
        p = model.predict_proba(split.X_test)[:, 1]
        assert evaluate.headline(split.y_test.to_numpy(), p)["roc_auc"] > 0.6


def test_capacity_table_math():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 1])
    p = np.linspace(1, 0, 10)
    t = evaluate.capacity_table(y, p, shares=(0.2, 0.5))
    assert t["readmissions_caught"].tolist() == [1, 2]
    assert t["recall"].iloc[0] == pytest.approx(1 / 3)
    assert t["lift"].iloc[1] == pytest.approx((2 / 5) / 0.3)


def test_fairness_table(raw_encounters):
    cohort = modelling_cohort(clean(raw_encounters))
    meta = cohort[["race", "gender", "age", "payer"]]
    p = pd.Series(np.random.default_rng(1).random(len(cohort)))
    t = evaluate.fairness(meta, cohort["readmit_30"].to_numpy(), p.to_numpy(), 0.8)
    assert set(t["attribute"]) == {"race", "gender", "age_band"}
    assert t["flag_rate"].between(0, 1).all()


def test_kpi_sql_runs(raw_encounters):
    out = run_kpis(clean(raw_encounters))
    h = out["headline"].iloc[0]
    assert h["encounters"] == len(raw_encounters)
    assert out["payer_mix"]["share_pct"].sum() == pytest.approx(100, abs=0.1)
    assert "Not recorded" in set(out["payer_mix"]["payer"])
