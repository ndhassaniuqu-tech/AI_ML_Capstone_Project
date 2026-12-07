# Tuning a Hospital Readmission Model as a Black-Box Optimisation Problem (Supplementary Experiment)

## NON-TECHNICAL EXPLANATION OF YOUR PROJECT
About one in seven hospital patients in this dataset returns within 30 days of going home. Predicting who is at risk could help hospitals offer extra support, such as follow-up calls or home visits, before discharge. I trained a computer model to estimate each patient's risk from information like age, existing illnesses and past hospital visits. Models have "settings" that change how well they work, and testing each setting is slow. So I used a search method that learns from each try to pick the next one wisely. The final model correctly ranks a readmitted patient above a non-readmitted one about 82% of the time. Interestingly, a much simpler model did just as well.

## DATA
**Dataset:** `ehr_readmission.csv`: 19,153 hospital stays from 12,000 adult patients admitted between January 2019 and December 2023. [Add the source here: where you downloaded it, the author/organisation, a link and a citation. If it is synthetic, say so.]

Each row is one hospital stay. It includes age, sex, service line, admission type, length of stay, six chronic conditions, the Charlson comorbidity index, prior admissions and ED visits in the past 12 months, the number of discharge medications, three lab results (haemoglobin, creatinine, albumin), discharge destination and insurance type. The target is `readmitted_30d`: 15.1% of stays in 2019–2022 and 14.8% in 2023.

**Cleaning and key decisions** (full details in [data_sheet.md](data_sheet.md)):
- **Dropped `days_to_readmission`.** It is only filled in for readmitted patients, so using it would leak the answer.
- **Standardised `sex`**, which appeared in 6 spellings (M, m, male, F, f, FEMALE).
- **Removed 30 stays with a negative length of stay** (discharge date before admission date).
- **Split by patient in cross-validation**, because 34% of patients have more than one stay.
- **Split by time for the final test:** train on 2019–2022, test on 2023. The coding system changed in July 2021 and readmission rates shifted, so a random split would give an overly optimistic score.

The data file is not included in this repository because it is patient-level data. Place it at `experiments/readmission/data/ehr_readmission.csv` to run the code.

## MODEL
The main model is a **gradient-boosted tree classifier** (`HistGradientBoostingClassifier`). I chose it because it:
- handles missing lab values natively (37% of albumin values are missing)
- handles categorical inputs natively
- can capture interactions between inputs

A **logistic regression** serves as a simple, explainable baseline. See [model_card.md](model_card.md).

## HYPERPARAMETER OPTIMSATION
This is where Stage 1 connects to the BBO challenge. The mapping from *hyperparameters* to *cross-validated AUC* is a black-box function. It has no formula, each evaluation means training the model 3 times, and results are slightly noisy. I tuned 5 hyperparameters, each scaled to [0, 1] just like the Stage 2 inputs:

| Hyperparameter | Range searched |
|---|---|
| `learning_rate` | 0.005 – 0.3 (log scale) |
| `max_iter` (number of trees) | 50 – 400 |
| `max_leaf_nodes` (tree size) | 4 – 128 (log scale) |
| `min_samples_leaf` | 5 – 400 (log scale) |
| `l2_regularization` | 0.0001 – 10 (log scale) |

I compared two search methods with a budget of **25 model trainings**, repeated over 3 seeds:
- **Bayesian optimisation:** a Gaussian process (Matérn kernel) with Expected Improvement (ξ = 0.1). This was the best setting from my [Stage 1 synthetic experiment](../../stage1/README.md).
- **Random search.**

The objective was 3-fold patient-grouped cross-validated ROC AUC on 2019–2022 data.

## RESULTS

| Model | CV AUC (2019–22) | Test AUC (2023) | Test avg. precision | Test Brier |
|---|---|---|---|---|
| Logistic regression | **0.799** | **0.819** | 0.509 | 0.0967 |
| Gradient boosting, default settings | 0.786 | – | – | – |
| Gradient boosting, random search (best, mean of 3) | 0.794 | – | – | – |
| Gradient boosting, Bayesian opt. (best, mean of 3) | 0.795 | **0.819** | 0.509 | 0.0965 |

![Search convergence](results/search_convergence.png)

**What I learned**
1. **Tuning helped, and Bayesian optimisation was slightly better than random search.** Tuning lifted gradient boosting from 0.786 to 0.795 CV AUC. BO beat random search in 2 of 3 seeds, but the gap was small (about 0.001).
2. **The search pointed toward simplicity.** The best settings were tiny trees (4 leaves), strong regularisation and a slow learning rate. Two of them sat at the edge of the search range. The data seems to have mostly simple, additive relationships, which explains why **logistic regression matched the tuned model** on the 2023 test set. For deployment, I would choose logistic regression: it performs equally well and is far easier to explain to clinicians.
3. **Results carried over to unseen future data.** Test AUC (0.819) was *higher* than CV AUC, so there is no sign of overfitting despite the coding change.
4. **The most important inputs** were the Charlson comorbidity index, prior ED visits and prior admissions.

![Feature importance](results/feature_importance.png)

5. **Performance is uneven across groups.** AUC is similar for women (0.82) and men (0.82), but lower for patients aged 18–49 (0.70) and respiratory patients (0.78). Full table: [subgroup_auc.csv](results/subgroup_auc.csv).

**Lessons for Stage 2**
- When the best points sit on the edge of the search space, the true optimum may lie beyond it.
- Gains from optimisation can be small and noisy, so compare against simple baselines.
- Repeating runs over several seeds shows how much of a result is luck.

### Warm-up: BO on a synthetic function
Before using real data, I tested BO on a 2D function whose true maximum I knew (my [Stage 1 project](../../stage1/README.md)). With 30 queries, BO got about 4.5× closer to the maximum than random search. That experiment showed that too little exploration gets stuck on a local peak, which is why ξ = 0.1 was used above. Plots are in `stage1/results/`.

### How to run
```
pip install -r requirements.txt
# from the repository folder; needs experiments/readmission/data/ehr_readmission.csv
python experiments/readmission/readmission_bbo.py   # about 10–15 minutes on one CPU
```

## (OPTIONAL: CONTACT DETAILS)
[Your name] – [GitHub / LinkedIn / email]
