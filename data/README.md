# Data

Source: [UCI ML Repository, Diabetes 130-US Hospitals for Years 1999-2008](https://archive.ics.uci.edu/dataset/296)
(CC BY 4.0). Run `make data` to download `diabetic_data.csv` and `IDs_mapping.csv` here; they are not committed.

- 101,766 inpatient encounters, 71,518 unique patients, 50 columns.
- Real, de-identified records extracted from the Cerner Health Facts database
  (Strack et al., *BioMed Research International*, 2014, [doi:10.1155/2014/781670](https://doi.org/10.1155/2014/781670)).
- Missing values are coded as `?`. In `max_glu_serum` and `A1Cresult`, the string `None` means
  "test not performed", not missing.
- `readmitted` is `<30`, `>30` or `NO`. This project predicts `<30` (30-day readmission).
