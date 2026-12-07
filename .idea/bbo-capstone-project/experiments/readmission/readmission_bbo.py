# BBO Capstone - Stage 1: Hospital readmission
# --------------------------------------------
# Goal: predict whether a patient will be readmitted to hospital within 30 days.
#
# Where is the "black box"?
#   A machine-learning model has settings (hyperparameters) such as the
#   learning rate or the tree size. We can't write down a formula for
#   "how good is the model for these settings" - we can only try a setting,
#   train the model and measure the score. That is a black-box function:
#
#       score = f(hyperparameters)      <- expensive, no formula, no gradients
#
#   So we use Bayesian optimisation (BO) to find good settings in as few
#   tries as possible, and compare it with random search.
#   This is exactly the skill we need for Stage 2.
#
# Steps:
#   1. Load and clean the data
#   2. Split by time: train on 2019-2022, test on 2023
#   3. Baselines: logistic regression and a default gradient-boosting model
#   4. Tune the gradient-boosting model with BO and with random search
#   5. Final check on the 2023 test set (overall and for patient subgroups)
#
# To run:  python readmission_bbo.py      (takes about 10-15 minutes on one CPU)

import os
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")


# ===== SETTINGS =====
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(HERE, "data", "ehr_readmission.csv")
RESULTS_FOLDER = os.path.join(HERE, "results")
TEST_YEAR = 2023            # train on earlier years, test on this year
NUM_FOLDS = 3               # cross-validation folds (grouped by patient)
BUDGET = 25                 # model trainings allowed per search run
NUM_START_POINTS = 5        # random tries before BO starts
NUM_SEEDS = 3               # repeat each search 3 times to average out luck
XI = 0.1                    # EI exploration setting (best in our synthetic warm-up)
# ====================

os.makedirs(RESULTS_FOLDER, exist_ok=True)

NUMERIC_COLUMNS = ["age", "length_of_stay", "diabetes", "heart_failure", "ckd", "copd",
                   "cancer", "dementia", "charlson_index", "n_prior_admissions_12m",
                   "n_prior_ed_visits_12m", "n_medications_discharge",
                   "haemoglobin_g_dl", "creatinine_mg_dl", "albumin_g_l"]
CATEGORY_COLUMNS = ["sex", "service_line", "admission_type",
                    "discharge_destination", "insurance_type"]
TARGET = "readmitted_30d"


# ---------------------------------------------------------------
# 1. Load and clean the data
# ---------------------------------------------------------------
def load_and_clean(path):
    df = pd.read_csv(path)
    print("Rows loaded:", len(df))

    # Sex is written in 6 different ways (M, m, male, F, f, FEMALE) -> make it M or F
    df["sex"] = df["sex"].str.strip().str.upper().str[0]

    # 30 stays have a negative length of stay (discharged before admitted) -> data error, remove
    bad_rows = df["length_of_stay"] < 0
    print("Removed rows with negative length of stay:", bad_rows.sum())
    df = df[~bad_rows].copy()

    # Missing categories become their own group "Unknown"
    for column in CATEGORY_COLUMNS:
        df[column] = df[column].fillna("Unknown").astype("category")

    df["year"] = pd.to_datetime(df["admission_date"]).dt.year

    # IMPORTANT - columns we must NOT use as inputs:
    #   days_to_readmission: only filled in if the patient WAS readmitted,
    #                        so it gives away the answer (target leakage)
    #   encounter_id, patient_id, dates: identifiers, not patient information
    #   coding_system: just tells us the time period (v2019 vs v2021)
    return df


def get_features(df):
    return df[NUMERIC_COLUMNS + CATEGORY_COLUMNS]


# ---------------------------------------------------------------
# 2. The black-box function: hyperparameters -> cross-validated AUC
# ---------------------------------------------------------------
# BO works best when every input is between 0 and 1 (just like Stage 2),
# so each hyperparameter is stored as a number u in [0, 1] and converted here.
HYPERPARAMETER_NAMES = ["learning_rate", "max_iter", "max_leaf_nodes",
                        "min_samples_leaf", "l2_regularization"]


def to_hyperparameters(u):
    """Convert a point u (5 numbers between 0 and 1) into real model settings."""
    return {
        "learning_rate": 10 ** (-2.3 + 1.8 * u[0]),          # 0.005 to 0.3
        "max_iter": int(round(50 + 350 * u[1])),             # 50 to 400 trees
        "max_leaf_nodes": int(round(2 ** (2 + 5 * u[2]))),   # 4 to 128 leaves
        "min_samples_leaf": int(round(10 ** (0.7 + 1.9 * u[3]))),  # 5 to 400
        "l2_regularization": 10 ** (-4 + 5 * u[4]),          # 0.0001 to 10
    }


def make_model(settings):
    return HistGradientBoostingClassifier(categorical_features="from_dtype",
                                          random_state=0, **settings)


def black_box(u, X, y, groups):
    """Train the model with these settings and return the mean cross-validated AUC.
    GroupKFold keeps all stays of the same patient in the same fold."""
    model = make_model(to_hyperparameters(u))
    scores = cross_val_score(model, X, y, groups=groups,
                             cv=GroupKFold(NUM_FOLDS), scoring="roc_auc")
    return scores.mean()


# ---------------------------------------------------------------
# 3. Search methods: random search and Bayesian optimisation
# ---------------------------------------------------------------
def random_search(seed, X, y, groups):
    rng = np.random.default_rng(seed)
    points = []
    scores = []
    for i in range(BUDGET):
        u = rng.uniform(0, 1, size=5)
        points.append(u)
        scores.append(black_box(u, X, y, groups))
    return np.array(points), np.array(scores)


def expected_improvement(mean, std, best_so_far, xi):
    std = np.maximum(std, 1e-9)
    improvement = mean - best_so_far - xi
    z = improvement / std
    return improvement * norm.cdf(z) + std * norm.pdf(z)


def bayesian_optimisation(seed, X, y, groups):
    rng = np.random.default_rng(seed)

    # Step 1: a few random tries to get started
    points = []
    scores = []
    for i in range(NUM_START_POINTS):
        u = rng.uniform(0, 1, size=5)
        points.append(u)
        scores.append(black_box(u, X, y, groups))

    # Step 2: repeat - fit a GP to the scores so far, pick the most promising next try
    for step in range(BUDGET - NUM_START_POINTS):
        kernel = (ConstantKernel(1.0) * Matern(length_scale=[0.3] * 5,
                                               length_scale_bounds=(0.01, 10), nu=2.5)
                  + WhiteKernel(1e-4, (1e-8, 0.1)))
        gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                      n_restarts_optimizer=3, random_state=seed)
        gp.fit(np.array(points), np.array(scores))

        candidates = rng.uniform(0, 1, size=(5000, 5))
        mean, std = gp.predict(candidates, return_std=True)
        # xi is scaled by the spread of the scores so it works for any metric
        ei = expected_improvement(mean, std, max(scores), XI * np.std(scores))

        u = candidates[np.argmax(ei)]
        points.append(u)
        scores.append(black_box(u, X, y, groups))

    return np.array(points), np.array(scores)


# ---------------------------------------------------------------
# 4. Main program
# ---------------------------------------------------------------
df = load_and_clean(DATA_FILE)

train = df[df["year"] < TEST_YEAR]
test = df[df["year"] == TEST_YEAR]
X_train, y_train, groups = get_features(train), train[TARGET], train["patient_id"]
X_test, y_test = get_features(test), test[TARGET]

print(f"Train: {len(train)} stays ({train[TARGET].mean():.1%} readmitted), years < {TEST_YEAR}")
print(f"Test:  {len(test)} stays ({test[TARGET].mean():.1%} readmitted), year {TEST_YEAR}")
print()

# --- Baseline 1: logistic regression (simple, easy to explain)
logistic = make_pipeline(
    ColumnTransformer([
        ("numbers", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                  StandardScaler()), NUMERIC_COLUMNS),
        ("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORY_COLUMNS),
    ]),
    LogisticRegression(max_iter=2000),
)
logistic_cv = cross_val_score(logistic, X_train, y_train, groups=groups,
                              cv=GroupKFold(NUM_FOLDS), scoring="roc_auc").mean()

# --- Baseline 2: gradient boosting with default settings
default_cv = cross_val_score(make_model({}), X_train, y_train, groups=groups,
                             cv=GroupKFold(NUM_FOLDS), scoring="roc_auc").mean()
print(f"Logistic regression CV AUC:      {logistic_cv:.4f}")
print(f"Default gradient boosting CV AUC: {default_cv:.4f}")
print()

# --- Hyperparameter search
all_runs = {"bayesian": [], "random": []}
best_score = -1
best_u = None

for seed in range(NUM_SEEDS):
    for method in ["bayesian", "random"]:
        if method == "bayesian":
            points, scores = bayesian_optimisation(seed, X_train, y_train, groups)
        else:
            points, scores = random_search(seed, X_train, y_train, groups)

        all_runs[method].append(np.maximum.accumulate(scores))   # best score so far
        print(f"seed {seed} {method:9s} best CV AUC {scores.max():.4f} "
              f"(first reached at try {np.argmax(scores) + 1})")

        if scores.max() > best_score:
            best_score = scores.max()
            best_u = points[np.argmax(scores)]

best_settings = to_hyperparameters(best_u)
print()
print("Best settings found:", best_settings)

# ---------------------------------------------------------------
# 5. Final test on 2023 (data the model has never seen)
# ---------------------------------------------------------------
final_model = make_model(best_settings).fit(X_train, y_train)
logistic.fit(X_train, y_train)

test_prob = final_model.predict_proba(X_test)[:, 1]
logistic_prob = logistic.predict_proba(X_test)[:, 1]

test_results = {
    "tuned_gradient_boosting": {
        "auc": roc_auc_score(y_test, test_prob),
        "average_precision": average_precision_score(y_test, test_prob),
        "brier": brier_score_loss(y_test, test_prob),
    },
    "logistic_regression": {
        "auc": roc_auc_score(y_test, logistic_prob),
        "average_precision": average_precision_score(y_test, logistic_prob),
        "brier": brier_score_loss(y_test, logistic_prob),
    },
    "readmission_rate": float(y_test.mean()),
}
print()
print("2023 test results:", json.dumps(test_results, indent=2))

# Does the model work equally well for different groups of patients?
test = test.copy()
test["probability"] = test_prob
test["age_group"] = pd.cut(test["age"], bins=[17, 49, 64, 79, 120],
                           labels=["18-49", "50-64", "65-79", "80+"])
subgroups = []
for column in ["sex", "age_group", "insurance_type", "service_line"]:
    for group_name, part in test.groupby(column, observed=True):
        if part[TARGET].nunique() == 2:      # AUC needs both outcomes present
            subgroups.append({
                "column": column,
                "group": str(group_name),
                "n": len(part),
                "readmission_rate": round(part[TARGET].mean(), 3),
                "auc": round(roc_auc_score(part[TARGET], part["probability"]), 3),
            })
subgroups = pd.DataFrame(subgroups)
subgroups.to_csv(os.path.join(RESULTS_FOLDER, "subgroup_auc.csv"), index=False)
print()
print(subgroups.to_string(index=False))

# Which inputs matter most? (shuffle one column at a time and see how much AUC drops)
importance = permutation_importance(final_model, X_test, y_test, scoring="roc_auc",
                                    n_repeats=5, random_state=0)
importance = pd.Series(importance.importances_mean, index=X_test.columns).sort_values()

# Save a summary
bo_final = np.array(all_runs["bayesian"])[:, -1]
rs_final = np.array(all_runs["random"])[:, -1]
summary = {
    "cv_auc": {
        "logistic_regression": logistic_cv,
        "default_gradient_boosting": default_cv,
        "bayesian_opt_mean_best": float(bo_final.mean()),
        "bayesian_opt_std_best": float(bo_final.std()),
        "random_search_mean_best": float(rs_final.mean()),
        "random_search_std_best": float(rs_final.std()),
    },
    "best_settings": best_settings,
    "test_2023": test_results,
    "top_features": importance.sort_values(ascending=False).head(8).round(4).to_dict(),
}
with open(os.path.join(RESULTS_FOLDER, "summary.json"), "w") as f:
    json.dump(summary, f, indent=2)


# ---------------------------------------------------------------
# 6. Plots
# ---------------------------------------------------------------
# Plot 1: best CV AUC so far vs number of models trained
plt.figure(figsize=(7, 4))
tries = np.arange(1, BUDGET + 1)
for method, colour in [("bayesian", "tab:blue"), ("random", "tab:orange")]:
    curves = np.array(all_runs[method])
    plt.plot(tries, curves.mean(axis=0), color=colour, label=method)
    plt.fill_between(tries, curves.min(axis=0), curves.max(axis=0), color=colour, alpha=0.2)
plt.axhline(default_cv, color="grey", linestyle=":", label="default settings")
plt.axhline(logistic_cv, color="black", linestyle="--", label="logistic regression")
plt.axvline(NUM_START_POINTS, color="grey", linewidth=0.8)
plt.xlabel("Number of models trained")
plt.ylabel("Best cross-validated AUC so far")
plt.title(f"Hyperparameter search ({NUM_SEEDS} seeds, shaded = min-max)")
plt.legend()
plt.savefig(os.path.join(RESULTS_FOLDER, "search_convergence.png"), dpi=120, bbox_inches="tight")
plt.close()

# Plot 2: feature importance
plt.figure(figsize=(7, 5))
plt.barh(importance.index, importance.values)
plt.xlabel("Drop in test AUC when the column is shuffled")
plt.title("Which inputs matter most")
plt.savefig(os.path.join(RESULTS_FOLDER, "feature_importance.png"), dpi=120, bbox_inches="tight")
plt.close()

# Plot 3: calibration - when the model says 30%, are ~30% really readmitted?
plt.figure(figsize=(5, 5))
for name, prob in [("tuned boosting", test_prob), ("logistic", logistic_prob)]:
    true_rate, predicted = calibration_curve(y_test, prob, n_bins=10, strategy="quantile")
    plt.plot(predicted, true_rate, marker="o", label=name)
plt.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="perfect")
plt.xlim(0, 0.7)
plt.ylim(0, 0.7)
plt.xlabel("Predicted readmission probability")
plt.ylabel("Actual readmission rate")
plt.title(f"Calibration on {TEST_YEAR} test data")
plt.legend()
plt.savefig(os.path.join(RESULTS_FOLDER, "calibration.png"), dpi=120, bbox_inches="tight")
plt.close()

print()
print("Done. Results saved in", RESULTS_FOLDER)
