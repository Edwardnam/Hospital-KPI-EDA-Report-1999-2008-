# Diabetic Inpatient Readmissions: KPI Report and 30-Day Risk Model (130 US Hospitals, 1999–2008)

[![CI](https://github.com/Edwardnam/Hospital-KPI-EDA-Report-1999-2008-/actions/workflows/ci.yml/badge.svg)](https://github.com/Edwardnam/Hospital-KPI-EDA-Report-1999-2008-/actions/workflows/ci.yml)

**Stack:** Python (pandas, scikit-learn, LightGBM, SHAP) · SQL (DuckDB, BigQuery-compatible) · pytest + GitHub Actions · Tableau

**What this project does:** turns 101,766 diabetic inpatient encounters into (1) a SQL KPI layer for hospital operations, and (2) a calibrated model that flags patients at high risk of returning within 30 days, sized to what a care-transitions team can actually follow up, with an explainability and fairness audit.

![Hospital Dashboard](dashboard.png)

---

## Results at a glance

| Question | Answer |
|---|---|
| How common are 30-day readmissions? | **11.2%** of encounters (46.1% return at some point). |
| What predicts them best? | **Prior inpatient stays**: 8.4% readmission with none in the past year vs. **25.7%** with 3 or more. Discharge destination is next (rehab: 27.7%, home: 9.3%). |
| How good is the model? | **ROC-AUC 0.690**, PR-AUC 0.250 (2.2x the 0.114 base rate) on patients it never saw; predicted risks match observed rates across deciles. |
| What does that buy a hospital? | Following up with the **top 10%** riskiest discharges reaches **27% of all readmissions** at 30% precision (2.6x random). Top 20% reaches **42%**. |
| Is it fair? | Similar performance across race and gender. Weakest for patients **80+** (AUC 0.63, recall 36% vs. 42% overall); see the audit below. |

---

## 1. Background

Hospitals are penalized under the CMS Hospital Readmissions Reduction Program when patients return within 30 days, and diabetic patients are a large, high-risk share of inpatients. Care teams can't call or visit every patient after discharge, so the question is **who to prioritize**.

**Data:** [Diabetes 130-US Hospitals for Years 1999–2008 (UCI)](https://archive.ics.uci.edu/dataset/296): 101,766 encounters for 71,518 diabetic patients, with demographics, admission and discharge details, diagnoses (ICD-9), labs, 23 diabetes medications and readmission outcome. These are **real, de-identified records** from the Cerner Health Facts database (Strack et al., 2014). See [data/README.md](data/README.md).

---

## 2. KPI report (SQL)

All KPIs are in [`sql/kpis.sql`](sql/kpis.sql) and run on DuckDB (`make kpis`); outputs are in [`reports/`](reports/).

| KPI | Value |
|---|---|
| Encounters / unique patients | 101,766 / 71,518 |
| 30-day readmission rate | **11.16%** |
| Any readmission | 46.09% |
| Average length of stay | 4.40 days (4.77 for patients readmitted within 30 days vs. 4.25 for not readmitted) |
| HbA1c measured during stay | **16.7%** of encounters |

### Admissions
| Admission type | Share | Avg LOS | 30-day readmit |
|---|---|---|---|
| Emergency | **53.1%** | 4.38 | 11.5% |
| Elective | 18.5% | 4.32 | 10.4% |
| Urgent | 18.2% | 4.61 | 11.2% |
| Unknown / not mapped | 10.2% | 4.24 | 10.7% |
| Trauma center, Newborn | 31 encounters | | |

### Readmission by age
Readmission rates are fairly flat (10–12%) from age 30 up. The highest rate is in **20–29 year-olds (14.2%)**, a small group (1.6% of encounters), followed by 80–89 (12.1%). By volume, **patients 60+ account for 70% of all 30-day readmissions** because they are 67% of encounters.

### Prior utilization is the strongest signal
| Inpatient stays in prior year | Share of encounters | 30-day readmit |
|---|---|---|
| 0 | 66.5% | 8.4% |
| 1 | 19.2% | 12.9% |
| 2 | 7.4% | 17.4% |
| 3+ | 6.9% | **25.7%** |

### Payer
| Payer | Share | 30-day readmit |
|---|---|---|
| **Not recorded** | 39.6% | 11.5% |
| Medicare | 31.9% | 11.7% |
| HMO | 6.2% | 10.3% |
| Self-pay | 4.9% | 10.2% |
| Blue Cross | 4.6% | 9.2% |
| Medicaid | 3.5% | 11.8% |

A blank payer code means the field was **not recorded**, not that the patient was uninsured. Self-pay (the closest proxy for uninsured) is 4.9%.

---

## 3. 30-day readmission model

### Design choices
- **Cohort:** 99,340 encounters. Discharges to hospice or death (2,423) are removed, since those patients cannot be readmitted and would teach the model that dying lowers risk.
- **Split by patient, not by row.** 23% of patients have more than one stay, and those patients account for 46% of encounters. Train and test sets share no patients (80/20), and model selection uses 5-fold patient-grouped stratified CV on the training set only.
- **Only discharge-time information.** Features ([`features.py`](src/readmit/features.py)) include prior-year visits, earlier stays seen in the data, length of stay, discharge destination, admission source and type, ICD-9 diagnosis groups (Strack et al. grouping), lab testing, and medication counts and changes.
- **Sensitive attributes are audited, not used.** Race is not a model input; it is used only to check performance across groups.
- **Two models:** a regularized logistic regression baseline, and LightGBM.

### Performance (held-out patients)

| Model | CV ROC-AUC (5-fold) | Test ROC-AUC | Test PR-AUC | Brier score |
|---|---|---|---|---|
| Base rate (no model) | | 0.500 | 0.114 | 0.1006 |
| Logistic regression | 0.661 ± 0.004 | 0.673 | 0.226 | 0.0959 |
| **LightGBM** | **0.682 ± 0.003** | **0.690** | **0.250** | **0.0945** |

![ROC and PR curves](reports/figures/roc_pr.png)

An AUC near 0.69 is typical for this dataset: claims-style data without vitals, social factors or post-discharge information limits how well any model can do. The value is in **ranking** and **calibration**, below.

### Calibration
Predicted risk matches observed readmission rates across all ten risk deciles, so a predicted 25% can be read as about 1 in 4.

<img src="reports/figures/calibration.png" width="380">

### Turning scores into a work list
A care-transitions team has limited capacity. If it follows up with the highest-risk discharges first:

![Capacity](reports/figures/capacity.png)

| Follow up with top… | Readmissions reached | Precision | Lift vs. random |
|---|---|---|---|
| 5% | 15% | 34% | 3.0x |
| 10% | 27% | 30% | 2.6x |
| 20% | 42% | 24% | 2.1x |
| 30% | 55% | 21% | 1.8x |

### What drives risk (SHAP)
![SHAP](reports/figures/shap_beeswarm.png)

1. **Discharge destination**: transfers to rehab, other inpatient care and skilled nursing carry the most risk; discharge home the least.
2. **Prior inpatient stays** and **earlier stays in this data**: risk climbs steeply with each prior admission.
3. **Primary diagnosis group**, **payer recorded or not**, and **admitting specialty**. Payer missingness most likely reflects which hospital or system recorded the stay, so it is a site effect to monitor, not a clinical driver.
4. Older age, more diagnoses and longer stays add smaller amounts of risk.

### Fairness audit
At the top-20% operating point ([`reports/fairness_audit.csv`](reports/fairness_audit.csv)):

| Group | n (test) | Actual rate | Mean predicted | AUC | Recall |
|---|---|---|---|---|---|
| African American | 3,697 | 10.8% | 11.4% | 0.685 | 41.6% |
| Caucasian | 14,813 | 11.7% | 11.4% | 0.689 | 41.9% |
| Female | 10,726 | 11.5% | 11.4% | 0.699 | 43.9% |
| Male | 9,047 | 11.2% | 11.2% | 0.680 | 39.2% |
| Age < 40 | 1,289 | 12.2% | 11.2% | 0.796 | 62.4% |
| Age 60–79 | 9,277 | 11.4% | 11.6% | 0.677 | 40.8% |
| Age 80+ | 3,831 | 12.2% | 12.4% | **0.625** | **36.0%** |

The model is well calibrated and performs about equally across race and gender. It is **weakest for patients 80+**, who have the highest readmission rate. Before deployment I would add age-specific features (functional status, living situation) or a separate review queue for that group.

---

## 4. Recommendations

1. **Run a risk-ranked follow-up list.** Calling the top 10–20% of discharges by model risk reaches 27–42% of readmissions, 2–2.6x more efficiently than random or rule-free outreach.
2. **Make prior admissions a hard trigger.** Patients with 3+ inpatient stays in the past year readmit at 25.7%, three times the rate of first-time patients. That rule alone is simple to put in an EHR.
3. **Strengthen handoffs to post-acute care.** Discharges to rehab (27.7%) and other inpatient facilities (20.9%) have the highest readmission rates; coordinate medication reconciliation and follow-up with those facilities.
4. **Test HbA1c more often.** It was measured in only 16.7% of stays, which limits both diabetes management and the model.
5. **Fix payer recording.** 40% of encounters have no payer on file, which blocks cost analysis and shows up as a site effect in the model.

---

## 5. Reproduce it

```bash
pip install -e ".[dev]"
make data     # downloads diabetic_data.csv from UCI into data/
make kpis     # SQL KPIs -> reports/kpi_*.csv
make train    # CV, test metrics, calibration, capacity, SHAP, fairness -> reports/  (~30s)
make test     # unit tests (patient-split, cohort rules, ICD-9 mapping, KPI SQL)
```

```
├── src/readmit/
│   ├── data.py       # load ('?' = missing, 'None' = test not done), cohort rules
│   ├── features.py   # discharge-time features, ICD-9 grouping
│   ├── model.py      # patient-grouped split + CV, logistic regression, LightGBM
│   ├── evaluate.py   # AUC/PR/Brier, calibration, capacity table, fairness audit
│   ├── plots.py      # figures incl. SHAP
│   ├── kpis.py       # runs sql/kpis.sql on DuckDB
│   └── cli.py
├── sql/kpis.sql
├── tests/            # pytest suite, runs in CI
└── reports/          # generated metrics, tables, figures
```

---

## Corrections to the earlier version of this report

Rebuilding the analysis as code surfaced errors in the first write-up, corrected above:

| Earlier claim | Corrected |
|---|---|
| Emergency = 35%, Elective = 26%, Urgent = 25% | Emergency **53.1%**, Elective 18.5%, Urgent 18.2% |
| 14% readmitted within 30 days | **11.2%** |
| Readmission rates peak at 60–80; ages 0–40 lowest | Rates are flat at 10–12% above 30; the peak rate is ages 20–29 (14.2%). 60+ drive volume (70% of readmissions) |
| 40% of patients are uninsured | 40% have **no payer recorded**; self-pay is 4.9% |
| Dataset is synthetic | **Real, de-identified** EHR records (Cerner Health Facts) |

## Caveats
- Data is from 1999–2008; care patterns, coding (ICD-9 → ICD-10) and payer mix have changed.
- No cost, vitals, social or post-discharge data.
- `encounter_id` is assumed to increase over time (used to count earlier stays per patient).
- Readmission is to any of the 130 hospitals in the network; returns elsewhere are not observed.

---

For more of my projects, see my **[LinkedIn](https://www.linkedin.com/in/nam-ngo-b48780206/)**.
