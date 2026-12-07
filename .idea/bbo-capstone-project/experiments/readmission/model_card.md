# Model Card: 30-Day Readmission Risk Model

See the [example Google model cards](https://modelcards.withgoogle.com/model-reports) for inspiration.

## Model Description

**Input:** Information available at discharge for one hospital stay:
- age and sex
- service line, admission type and length of stay
- 6 chronic condition flags and the Charlson index
- prior admissions and ED visits in the past 12 months
- number of discharge medications
- haemoglobin, creatinine and albumin (missing values allowed)
- discharge destination and insurance type

**Output:** A probability (0–1) that the patient will be readmitted within 30 days.

**Model Architecture:**
- **Main model:** `HistGradientBoostingClassifier` (scikit-learn). Tuned settings:
  - learning rate 0.048
  - 337 trees
  - 4 leaves per tree
  - `min_samples_leaf` 225
  - L2 regularisation 7.4
- **Tuning method:** Bayesian optimisation with a Gaussian-process surrogate (Matérn kernel) and Expected Improvement, over 25 trainings × 3 seeds. The objective was 3-fold patient-grouped cross-validated ROC AUC.
- **Baseline:** logistic regression with median imputation, missing-value flags, scaling and one-hot encoding.

## Performance
The model was trained on 2019–2022 stays (15,450) and tested on 2023 stays (3,673; 14.8% readmitted). It never saw the test data during training or tuning.

| Metric (2023 test) | Tuned boosting | Logistic regression |
|---|---|---|
| ROC AUC | 0.819 | 0.819 |
| Average precision | 0.509 | 0.509 |
| Brier score | 0.0965 | 0.0967 |

For reference, a model that guesses randomly has an ROC AUC of 0.5 and an average precision of 0.148 (the readmission rate). Calibration is shown in `results/readmission/calibration.png`.

**Subgroups (test ROC AUC):**
- **Sex:** F 0.821, M 0.816
- **Age:** 18–49 0.703, 50–64 0.789, 65–79 0.790, 80+ 0.818
- **Insurance:** 0.799 (Public) – 0.858 (Mixed)
- **Service line:** 0.779 (Respiratory) – 0.853 (Surgical)

## Limitations
- The model was tested on one dataset from one source and time period. It has not been validated at any other hospital.
- It is weaker for younger patients and respiratory patients.
- It relies on past utilisation (prior admissions and ED visits). Patients with little history, or whose history is at other hospitals, may be under-predicted.
- It only predicts risk. It does not say *why* a patient is at risk or what would help.
- Readmissions to other hospitals may be missing from the labels.
- The 2021 coding change shows the data distribution can shift. Performance should be monitored over time.

## Trade-offs
- **Complexity vs explainability:** The tuned boosting model performed the same as logistic regression. Since logistic regression is much easier to explain and audit, it is the better choice for real use. The boosting model is kept to document the tuning experiment.
- **Choosing a threshold:** A lower threshold catches more readmissions but flags more patients who would have been fine. The right threshold depends on the cost and capacity of the follow-up intervention.
- **Using insurance type:** It improves prediction slightly, but it could encode social inequality. Consider testing the model without it.
- **Tuning cost vs gain:** Bayesian optimisation gave only a small improvement over random search (about 0.001 AUC), because the "good" region of settings is broad.
