# Datasheet: EHR 30-Day Readmission Dataset (`ehr_readmission.csv`)

## Motivation
- **Purpose:** To support predicting whether a patient will be readmitted to hospital within 30 days of discharge, so that at-risk patients could get extra support. In this project it is used to practise model tuning as a black-box optimisation problem. [If the original creators stated a purpose, add it here.]
- **Creator / funding:** [Add who created the dataset and for whom, e.g. the organisation or course that provided it, and a link. State whether it is real de-identified data or synthetic data. Funding: add if known, otherwise "Unknown".]

## Composition
- **Instances:** Each row is one hospital stay (encounter) of one adult patient.
- **Counts:** 19,153 stays from 12,000 patients, admitted between 1 January 2019 and 30 December 2023. 7,877 patients have one stay, and the rest have 2–9 stays. 15.1% of stays were followed by a readmission within 30 days.
- **Columns (27):**
  - IDs: `encounter_id`, `patient_id`
  - dates: admission and discharge
  - demographics: age 18–98 and sex
  - stay details: service line (6 types), admission type (Emergency, Elective, Urgent) and length of stay
  - 6 chronic condition flags and the Charlson index (0–14)
  - prior admissions and ED visits in the past 12 months, and the number of discharge medications
  - labs: haemoglobin, creatinine and albumin
  - discharge destination (6 types), insurance type (4 types) and coding system
  - targets: `readmitted_30d` and `days_to_readmission`
- **Missing data:**
  - albumin 37.2%
  - creatinine 15.3%
  - insurance type 10.1%
  - haemoglobin 3.9%
  - discharge destination 2.6%
  - `days_to_readmission` is empty for everyone who was not readmitted, by design.

  The missingness is **not random**: stays with missing albumin had a lower readmission rate (12.5% vs 16.6%), probably because sicker patients get more tests.
- **Errors found:**
  - `sex` had 6 spellings.
  - 30 stays had a negative length of stay (discharge date before admission date).
- **Confidential data:** Yes, potentially. The data contains patient-level health information and dates. Even without names, dates combined with rare conditions could help re-identify people. It should be handled as sensitive, and it is **not** stored in this repository.

## Collection process
- **Acquisition:** [Add how the data was collected, e.g. extracted from a hospital EHR system, or generated synthetically.]
- **Sampling:** [Unknown. Add it if the source says whether this covers all admissions or a sample.]
- **Time frame:** Admissions from January 2019 to December 2023. **Important:** the coding system changed from ICD-10-v2019 to ICD-10-v2021 on 1 July 2021. The readmission rate was 16.9% before the change and 13.3% after. This could reflect a real change in care or just a change in how things were recorded. Either way, it means the data distribution shifts over time.

## Preprocessing/cleaning/labelling
- Standardised `sex` to M/F.
- Removed 30 rows with a negative length of stay.
- Filled missing categorical values with "Unknown". For logistic regression, missing numbers were filled with the median plus a "was missing" flag. Gradient boosting handles missing values natively.
- **Excluded from model inputs:**
  - `days_to_readmission`, which leaks the target
  - IDs and dates
  - `coding_system`, which only identifies the time period
- **Splitting:** cross-validation groups all stays of a patient in the same fold. The final test uses the whole of 2023.
- The raw data is kept unchanged. All cleaning happens in code (`readmission_bbo.py`), so it can be reproduced.

## Uses
- **Other possible uses:**
  - predicting time to readmission (survival analysis)
  - predicting length of stay
  - studying comorbidity patterns
  - teaching about data leakage and dataset shift
- **Risks and things to know:**
  - **Leakage:** `days_to_readmission` must never be used as an input for predicting readmission.
  - **Repeat patients:** random row-level splits give over-optimistic results. Always split by patient.
  - **Dataset shift:** the 2021 coding change means older data may not reflect current practice. Check performance on the most recent period.
  - **Fairness:** insurance type relates to income and could act as a proxy for social disadvantage. The model performs worse for younger patients (AUC 0.70 for ages 18–49), so their risk could be underestimated. Check subgroup performance before any use.
  - **Readmission to other hospitals** may not be captured, which could make some patients look lower-risk than they are.
- **Should not be used for:** making automatic decisions about an individual patient's care or insurance without clinical review, or for denying care or coverage.

## Distribution
- **How distributed:** [Add where you obtained it, e.g. a course platform, Kaggle or PhysioNet, with a link.]
- **License / terms of use:** [Add the license from the source. If unknown, write "Unknown – not redistributed".] The data file is not redistributed in this repository.

## Maintenance
- **Maintainer:** [The original source/owner. Add it here.] This repository's code and documentation are maintained by [your name].
