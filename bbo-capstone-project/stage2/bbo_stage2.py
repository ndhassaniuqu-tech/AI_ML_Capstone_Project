# BBO Capstone - Stage 2: model-based query suggestions (version 2.0)
# -------------------------------------------------------------------
# This script suggests the next point to query for each of the 8 functions.
#
# How it works (for each function):
#   1. Load all the data we have so far and check its dimensions (bbo_data.py)
#   2. Fit a Gaussian Process (GP) model to the data
#   3. Try lots of candidate points and ask the GP how good each one might be
#   4. Pick the best one using UCB = predicted value + kappa * uncertainty
#   5. Print it in the format the portal wants, e.g. 0.123456-0.654321
#
# Before running:
#   - Fill in the "output" column of data/observations.csv from the portal
#   - (Optional) put the course's initial files in data/function_1/ ... data/function_8/
#   - Change ROUND below, then run from the repository folder:
#         python stage2/bbo_stage2.py
#
# Rounds 1-10 used a fixed Sobol design instead (see generate_queries.py).

import os
import warnings

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from bbo_data import NUM_FUNCTIONS, REPO_FOLDER, load_data, make_query_string

# Hide warnings from the GP fitting so the output is easier to read
warnings.filterwarnings("ignore")


# ===== SETTINGS - change these =====
ROUND = 11               # which submission round this is (1 = Module 12)
TOTAL_ROUNDS = 13        # Modules 12 to 24
MIN_POINTS = 5           # don't trust a GP fitted to fewer points than this
RANDOM_SEED = 42
RESULTS_FOLDER = os.path.join(REPO_FOLDER, "results", "stage2")
# ===================================


def fit_model(X, y):
    """Fit a Gaussian Process to our data."""
    num_dimensions = X.shape[1]

    # Matern kernel: assumes the function is fairly smooth.
    # Each input gets its own length scale (ARD), so the model can learn
    # which inputs matter more (small length scale = more important).
    #
    # The starting length scale grows with the square root of the number of
    # inputs, following the idea of Hvarfner et al. (2024): in high dimensions,
    # assuming short length scales makes the GP too complex for so few points.
    # (scikit-learn has no length-scale priors, so this is an approximation.)
    start = 0.3 * np.sqrt(num_dimensions / 2)
    kernel = ConstantKernel(1.0) * Matern(length_scale=[start] * num_dimensions,
                                          length_scale_bounds=(0.01, 10.0 * np.sqrt(num_dimensions)),
                                          nu=2.5)
    # WhiteKernel lets the model allow for a bit of noise in the outputs
    kernel = kernel + WhiteKernel(noise_level=0.0001, noise_level_bounds=(1e-8, 0.1))

    model = GaussianProcessRegressor(kernel=kernel,
                                     normalize_y=True,
                                     n_restarts_optimizer=10,
                                     random_state=0)
    model.fit(X, y)
    return model


def get_kappa(round_number, num_dimensions):
    """
    kappa controls exploration vs exploitation.
      - Big kappa   = explore (try places we know little about)
      - Small kappa = exploit (try near the best points so far)
    We start at 2.0 in round 1 and go down to 0.3 by the last round.
    Higher-dimensional functions get a bit more exploration.
    """
    progress = (round_number - 1) / (TOTAL_ROUNDS - 1)   # 0 at the start, 1 at the end
    progress = min(max(progress, 0), 1)
    kappa = 2.0 - (2.0 - 0.3) * progress
    kappa = kappa * (1 + 0.05 * (num_dimensions - 2))
    return kappa


def make_candidates(X, y, rng):
    """Create lots of possible points to choose from."""
    num_dimensions = X.shape[1]

    # 1) Random points spread over the whole space (including the edges,
    #    which the Sobol design in rounds 1-10 never sampled)
    num_random = 20000 + 5000 * num_dimensions
    candidates = rng.uniform(0, 0.999999, size=(num_random, num_dimensions))

    # 2) Points close to our 3 best results so far (small random nudges)
    best_three = X[np.argsort(y)[-3:]]
    for best_point in best_three:
        for step_size in [0.02, 0.05, 0.1]:
            nearby = best_point + rng.normal(0, step_size, size=(2000, num_dimensions))
            nearby = np.clip(nearby, 0, 0.999999)
            candidates = np.vstack([candidates, nearby])

    # 3) Remove candidates that are almost the same as a point we already tried
    distances = cdist(candidates, X)                 # distance to every known point
    closest = distances.min(axis=1)
    candidates = candidates[closest > 0.01]

    return candidates


def suggest_next_point(X, y, model, kappa, rng):
    """Pick the candidate with the highest UCB score."""
    candidates = make_candidates(X, y, rng)

    mean, std = model.predict(candidates, return_std=True)
    ucb = mean + kappa * std

    best_index = np.argmax(ucb)
    return candidates[best_index], mean[best_index], std[best_index]


# ===== MAIN PROGRAM =====
if __name__ == "__main__":
    rng = np.random.default_rng(RANDOM_SEED + ROUND)
    all_queries = []

    print("Round", ROUND, "suggestions")
    print("=" * 60)

    for function_number in range(1, NUM_FUNCTIONS + 1):
        X, y = load_data(function_number, verbose=True)
        num_dimensions = X.shape[1]

        if len(y) < MIN_POINTS:
            print(f"Function {function_number}: only {len(y)} points with outputs - "
                  f"need at least {MIN_POINTS}. Fill in data/observations.csv first.")
            print()
            continue

        model = fit_model(X, y)
        kappa = get_kappa(ROUND, num_dimensions)
        next_point, predicted_mean, predicted_std = suggest_next_point(X, y, model, kappa, rng)

        query = make_query_string(next_point)
        all_queries.append("Function " + str(function_number) + ": " + query)

        # Print a short summary so we can check the suggestion makes sense
        length_scales = model.kernel_.k1.k2.length_scale
        print(f"Function {function_number} ({num_dimensions}D, {len(y)} points)")
        print(f"  Best output so far: {y.max():.6f}")
        print(f"  kappa: {kappa:.2f}")
        print(f"  Predicted at new point: {predicted_mean:.4f} +/- {predicted_std:.4f}")
        print(f"  Length scales: {np.round(length_scales, 3)}  (small = that input matters more)")
        print(f"  QUERY: {query}")
        print()

    # Save the queries to a text file so they are easy to copy into the portal
    if all_queries:
        os.makedirs(RESULTS_FOLDER, exist_ok=True)
        output_file = os.path.join(RESULTS_FOLDER, f"queries_round_{ROUND}.txt")
        with open(output_file, "w") as f:
            for line in all_queries:
                f.write(line + "\n")
        print("Saved queries to", output_file)
