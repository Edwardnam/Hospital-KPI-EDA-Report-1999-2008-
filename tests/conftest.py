import numpy as np
import pandas as pd
import pytest

from readmit.data import MEDS


@pytest.fixture
def raw_encounters() -> pd.DataFrame:
    """Synthetic encounters in the raw UCI format; risk rises with prior inpatient visits."""
    rng = np.random.default_rng(0)
    n = 3000
    patients = rng.integers(0, 1800, n)
    inpatient = rng.poisson(0.6, n)
    p = 1 / (1 + np.exp(-(-2.5 + 1.2 * inpatient)))
    readmit = np.where(rng.random(n) < p, "<30", rng.choice(["NO", ">30"], n))
    df = pd.DataFrame({
        "encounter_id": np.arange(n) * 10 + 1000,
        "patient_nbr": patients,
        "race": rng.choice(["Caucasian", "AfricanAmerican", ""], n, p=[0.7, 0.25, 0.05]),
        "gender": rng.choice(["Female", "Male"], n),
        "age": rng.choice(["[30-40)", "[50-60)", "[70-80)", "[80-90)"], n),
        "weight": "",
        "admission_type_id": rng.choice([1, 2, 3, 6], n),
        "discharge_disposition_id": rng.choice(
            [1, 3, 6, 11, 22], n, p=[0.6, 0.15, 0.15, 0.05, 0.05]
        ),
        "admission_source_id": rng.choice([1, 7, 4], n),
        "time_in_hospital": rng.integers(1, 14, n),
        "payer_code": rng.choice(["MC", "SP", ""], n),
        "medical_specialty": rng.choice(["InternalMedicine", "Cardiology", ""], n),
        "num_lab_procedures": rng.integers(1, 80, n),
        "num_procedures": rng.integers(0, 6, n),
        "num_medications": rng.integers(1, 40, n),
        "number_outpatient": rng.poisson(0.3, n),
        "number_emergency": rng.poisson(0.2, n),
        "number_inpatient": inpatient,
        "diag_1": rng.choice(["428", "250.83", "V57", "786", "996", ""], n),
        "diag_2": rng.choice(["427", "250", "599"], n),
        "diag_3": rng.choice(["401", "E888", "250.01"], n),
        "number_diagnoses": rng.integers(1, 10, n),
        "max_glu_serum": rng.choice(["None", ">200", "Norm"], n),
        "A1Cresult": rng.choice(["None", ">8", "Norm"], n),
        "change": rng.choice(["Ch", "No"], n),
        "diabetesMed": rng.choice(["Yes", "No"], n),
        "readmitted": readmit,
    })
    for m in MEDS:
        df[m] = rng.choice(["No", "Steady", "Up", "Down"], n, p=[0.7, 0.2, 0.05, 0.05])
    return df
