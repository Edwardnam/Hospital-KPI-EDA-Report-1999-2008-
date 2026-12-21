-- Hospital KPI layer. Runs on DuckDB (`readmit kpis`) and ports to BigQuery/Snowflake.
-- Input table `encounters`: one row per inpatient encounter, cleaned by src/readmit/data.py
-- (adds readmit_30, admission_type, payer, died_or_hospice).

-- name: headline
SELECT
    COUNT(*)                                                    AS encounters,
    COUNT(DISTINCT patient_nbr)                                 AS patients,
    ROUND(100 * AVG(readmit_30), 2)                             AS readmit_30d_pct,
    ROUND(100 * AVG(CASE WHEN readmitted <> 'NO' THEN 1 ELSE 0 END), 2) AS readmit_any_pct,
    ROUND(AVG(time_in_hospital), 2)                             AS avg_los_days,
    ROUND(100 * AVG(CASE WHEN A1Cresult <> 'None' THEN 1 ELSE 0 END), 2) AS a1c_tested_pct
FROM encounters;

-- name: readmit_by_age
SELECT
    age,
    COUNT(*)                                       AS encounters,
    ROUND(100 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS share_pct,
    ROUND(100 * AVG(readmit_30), 2)                AS readmit_30d_pct,
    SUM(readmit_30)                                AS readmissions
FROM encounters GROUP BY age ORDER BY age;

-- name: admission_type_mix
SELECT
    admission_type,
    COUNT(*)                                         AS encounters,
    ROUND(100 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS share_pct,
    ROUND(AVG(time_in_hospital), 2)                  AS avg_los_days,
    ROUND(100 * AVG(readmit_30), 2)                  AS readmit_30d_pct
FROM encounters GROUP BY admission_type ORDER BY encounters DESC;

-- name: los_by_outcome
SELECT
    readmitted,
    COUNT(*)                          AS encounters,
    ROUND(AVG(time_in_hospital), 2)   AS avg_los_days,
    MEDIAN(time_in_hospital)          AS median_los_days,
    ROUND(AVG(num_medications), 1)    AS avg_medications
FROM encounters GROUP BY readmitted ORDER BY readmitted;

-- name: payer_mix
-- payer_code is blank for ~40% of encounters. Blank means "not recorded", not "uninsured";
-- self-pay is its own code (SP).
SELECT
    payer,
    COUNT(*)                                         AS encounters,
    ROUND(100 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS share_pct,
    ROUND(100 * AVG(readmit_30), 2)                  AS readmit_30d_pct
FROM encounters GROUP BY payer ORDER BY encounters DESC;

-- name: prior_inpatient_visits
-- Prior-year inpatient stays are the strongest single risk signal.
SELECT
    CASE WHEN number_inpatient >= 3 THEN '3+' ELSE CAST(number_inpatient AS VARCHAR) END
                                                     AS prior_inpatient_visits,
    COUNT(*)                                         AS encounters,
    ROUND(100 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS share_pct,
    ROUND(100 * AVG(readmit_30), 2)                  AS readmit_30d_pct
FROM encounters GROUP BY 1 ORDER BY 1;

-- name: discharge_destination
SELECT
    discharge_disposition_id,
    COUNT(*)                         AS encounters,
    ROUND(100 * AVG(readmit_30), 2)  AS readmit_30d_pct,
    BOOL_OR(died_or_hospice)         AS excluded_from_model
FROM encounters GROUP BY discharge_disposition_id
HAVING COUNT(*) >= 500 ORDER BY encounters DESC;

-- name: a1c_testing
-- HbA1c was measured in under 1 in 5 diabetic inpatient stays.
SELECT
    A1Cresult                                        AS a1c_result,
    COUNT(*)                                         AS encounters,
    ROUND(100 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS share_pct,
    ROUND(100 * AVG(readmit_30), 2)                  AS readmit_30d_pct
FROM encounters GROUP BY A1Cresult ORDER BY encounters DESC;
