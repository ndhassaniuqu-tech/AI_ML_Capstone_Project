# BBO Capstone - Stage 2, Week 2: linear and logistic regression check
# --------------------------------------------------------------------
# This script does NOT choose queries (bbo_stage2.py does that).
# It fits simple linear and logistic regression models to each function
# so we can answer the Week 2 reflection questions with real evidence:
#   - Does a straight-line (linear) model fit the data?
#   - Which inputs seem to push the output up or down?
#   - Could a simple "good vs bad" boundary separate the points?
#
# Before running: fill in the outputs in data/observations.csv
# (and optionally add the course's initial files - see data/README.md).
# To run (from the repository folder):  python stage2/regression_check.py

import warnings

import numpy as np
from scipy.stats import shapiro
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.metrics import r2_score

from bbo_data import NUM_FUNCTIONS, EXPECTED_DIMENSIONS, load_data

warnings.filterwarnings("ignore")

TOP_FRACTION = 0.3      # for logistic regression: top 30% of outputs = "good"


for k in range(1, NUM_FUNCTIONS + 1):
    X, y = load_data(k)
    n, d = X.shape
    print("=" * 70)
    print(f"Function {k}: {n} points, {d} inputs")

    # --- Safety check: is this the right data?
    if d != EXPECTED_DIMENSIONS[k - 1]:
        print(f"  WARNING: expected {EXPECTED_DIMENSIONS[k - 1]} inputs - check your data files!")
        continue

    # --- What do the outputs look like?
    print(f"  Output range: {y.min():.4g} to {y.max():.4g}   (median {np.median(y):.4g})")
    near_zero = np.mean(np.abs(y) < 1e-6)
    if near_zero > 0.5:
        print(f"  {near_zero:.0%} of outputs are ~0 -> flat 'plateau', a linear model will struggle")
    best = np.argmax(y)
    print("  Best point so far:", np.round(X[best], 3), f"-> {y[best]:.4g}")

    # --- Linear regression
    linear = LinearRegression().fit(X, y)
    r2_train = linear.score(X, y)
    # Leave-one-out: predict each point from a model trained on all the others.
    # This is a much more honest test when we only have ~11 points.
    loo_pred = cross_val_predict(LinearRegression(), X, y, cv=LeaveOneOut())
    r2_loo = r2_score(y, loo_pred)
    print(f"  Linear R2 on training data: {r2_train:.3f}   leave-one-out R2: {r2_loo:.3f}")
    if r2_train - r2_loo > 0.3:
        print("  -> big gap: the linear model is overfitting (too many inputs for too few points)")

    # Effect of each input (change in output when that input goes from 0 to 1)
    for i, coef in enumerate(linear.coef_):
        direction = "up" if coef > 0 else "down"
        print(f"    x{i + 1}: {coef:+.4g}  (output goes {direction} as x{i + 1} increases)")

    # Are the errors roughly normal? (a linear-regression assumption)
    residuals = y - linear.predict(X)
    if n >= 3:
        p_value = shapiro(residuals).pvalue
        verdict = "looks OK" if p_value > 0.05 else "NOT normal"
        print(f"  Residual normality (Shapiro p = {p_value:.3f}): {verdict}")

    # --- Logistic regression: can a straight boundary separate "good" from the rest?
    threshold = np.quantile(y, 1 - TOP_FRACTION)
    labels = (y >= threshold).astype(int)
    num_good = labels.sum()
    if 2 <= num_good <= n - 2:
        loo_labels = cross_val_predict(LogisticRegression(C=1.0), X, labels, cv=LeaveOneOut())
        accuracy = np.mean(loo_labels == labels)
        baseline = max(np.mean(labels), 1 - np.mean(labels))
        print(f"  Logistic 'top {TOP_FRACTION:.0%}' classifier: leave-one-out accuracy "
              f"{accuracy:.0%} vs {baseline:.0%} by always guessing the majority")
    else:
        print("  Logistic regression: not enough 'good' points to fit a boundary")

print("=" * 70)
print("Reminder: with ~11 points these are rough clues, not proof.")
