# BBO Capstone - Stage 1 (Practice)
# ---------------------------------
# In this project we make our own "black-box" function, pretend we can't
# see inside it, and try to find its highest point using as few guesses
# (queries) as possible.
#
# We compare two methods:
#   - Random search: just guess random points (our baseline)
#   - Bayesian optimisation (BO): fit a Gaussian Process (GP) to the points
#     we have, then use it to choose the next point smartly
#
# We also try different BO settings (hyperparameters) to see which works best.
#
# To run:  python bbo_stage1.py
# The plots and results are saved in the "results" folder.

import os
import json
import warnings

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern, ConstantKernel, WhiteKernel

# Hide warnings from the GP fitting so the output is easier to read
warnings.filterwarnings("ignore")


# ===== SETTINGS =====
RESULTS_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
LOWER = 0.0              # smallest allowed value for x and y
UPPER = 20.0             # largest allowed value for x and y
NOISE = 0.02             # how much random noise is added to every query
NUM_START_POINTS = 5     # random guesses before BO starts
NUM_BO_STEPS = 25        # smart guesses made by BO
NUM_SEEDS = 10           # repeat every experiment 10 times to average out luck
# ====================

os.makedirs(RESULTS_FOLDER, exist_ok=True)


# ---------------------------------------------------------------
# 1. The black-box function
# ---------------------------------------------------------------
def true_function(points):
    """
    Our hidden function. It has ripples, two hills and one valley.
    'points' is an array where each row is one (x, y) point.
    """
    points = np.atleast_2d(points)
    x = points[:, 0]
    y = points[:, 1]

    ripples = 0.12 * np.sin(0.9 * x) * np.cos(0.7 * y)
    big_hill = 0.30 * np.exp(-((x - 17) ** 2 + (y - 16) ** 2) / 8.0)    # the highest point
    small_hill = 0.22 * np.exp(-((x - 4) ** 2 + (y - 14) ** 2) / 6.0)  # a "trap" peak
    valley = -0.35 * np.exp(-((x - 11) ** 2 + (y - 7) ** 2) / 10.0)

    return ripples + big_hill + small_hill + valley


def query(points, rng):
    """What the optimiser sees: the true value plus some random noise."""
    points = np.atleast_2d(points)
    noise = rng.normal(0, NOISE, size=len(points))
    return true_function(points) + noise


# Find the real maximum by checking a very fine grid.
# The optimisers never use this - we only use it to score them afterwards.
grid_values = np.linspace(LOWER, UPPER, 401)
grid_x, grid_y = np.meshgrid(grid_values, grid_values)
grid_points = np.column_stack([grid_x.ravel(), grid_y.ravel()])
grid_outputs = true_function(grid_points)

TRUE_MAX = grid_outputs.max()
TRUE_BEST_POINT = grid_points[np.argmax(grid_outputs)]


# ---------------------------------------------------------------
# 2. Acquisition functions (how BO decides where to look next)
# ---------------------------------------------------------------
def expected_improvement(mean, std, best_so_far, xi):
    """
    EI: how much better than our current best do we expect this point to be?
    xi is an extra "exploration" setting - bigger xi = explore more.
    """
    std = np.maximum(std, 1e-9)   # avoid dividing by zero
    improvement = mean - best_so_far - xi
    z = improvement / std
    return improvement * norm.cdf(z) + std * norm.pdf(z)


def upper_confidence_bound(mean, std, kappa):
    """UCB: predicted value plus kappa times the uncertainty."""
    return mean + kappa * std


def make_kernel(kernel_name):
    """Build the GP kernel. 'matern' or 'rbf'."""
    if kernel_name == "rbf":
        shape = RBF(length_scale=3.0, length_scale_bounds=(0.3, 30))
    else:
        shape = Matern(length_scale=3.0, length_scale_bounds=(0.3, 30), nu=2.5)

    # ConstantKernel scales the height, WhiteKernel allows for noise
    return ConstantKernel(0.1, (0.001, 10)) * shape + WhiteKernel(0.001, (1e-6, 0.1))


# ---------------------------------------------------------------
# 3. The two optimisers
# ---------------------------------------------------------------
def random_search(seed):
    """Guess random points - uses the same total number of queries as BO."""
    rng = np.random.default_rng(seed)
    total_queries = NUM_START_POINTS + NUM_BO_STEPS

    X = rng.uniform(LOWER, UPPER, size=(total_queries, 2))
    y = query(X, rng)
    return X, y


def bayesian_optimisation(seed, kernel_name="matern", acquisition="ei", setting=0.01):
    """
    Run BO once.
      kernel_name: "matern" or "rbf"
      acquisition: "ei" or "ucb"
      setting:     xi for EI, or kappa for UCB
    """
    rng = np.random.default_rng(seed)

    # Step 1: start with a few random points
    X = rng.uniform(LOWER, UPPER, size=(NUM_START_POINTS, 2))
    y = query(X, rng)

    # Step 2: repeat - fit GP, pick the best next point, query it
    for step in range(NUM_BO_STEPS):
        model = GaussianProcessRegressor(kernel=make_kernel(kernel_name),
                                         normalize_y=True,
                                         n_restarts_optimizer=2,
                                         random_state=seed)
        model.fit(X, y)

        # Try 3000 random candidate points and score each one
        candidates = rng.uniform(LOWER, UPPER, size=(3000, 2))
        mean, std = model.predict(candidates, return_std=True)

        if acquisition == "ei":
            best_so_far = model.predict(X).max()
            scores = expected_improvement(mean, std, best_so_far, setting)
        else:
            scores = upper_confidence_bound(mean, std, setting)

        # Pick the candidate with the highest score and query it
        next_point = candidates[np.argmax(scores)]
        next_point = next_point.reshape(1, 2)

        X = np.vstack([X, next_point])
        y = np.append(y, query(next_point, rng))

    return X, y, model


def regret_curve(X):
    """
    Regret = true maximum minus the best TRUE value found so far.
    0 means we found the top. We calculate it after every query.
    """
    true_values = true_function(X)
    best_so_far = np.maximum.accumulate(true_values)
    return TRUE_MAX - best_so_far


# ---------------------------------------------------------------
# 4. Run the experiments
# ---------------------------------------------------------------
print(f"True maximum: {TRUE_MAX:.4f} at {TRUE_BEST_POINT}")
print()

# Each setting is (kernel, acquisition function, xi or kappa)
settings_to_test = [
    ("matern", "ei", 0.0),
    ("matern", "ei", 0.01),
    ("matern", "ei", 0.1),
    ("rbf", "ei", 0.01),
    ("matern", "ucb", 1.0),
    ("matern", "ucb", 2.0),
    ("matern", "ucb", 4.0),
]

all_results = {}   # name -> array of regret curves (one row per seed)

for kernel_name, acquisition, setting in settings_to_test:
    name = f"{kernel_name}-{acquisition}-{setting}"
    curves = []
    for seed in range(NUM_SEEDS):
        X, y, model = bayesian_optimisation(seed, kernel_name, acquisition, setting)
        curves.append(regret_curve(X))
    curves = np.array(curves)
    all_results[name] = curves

    final = curves[:, -1]
    print(f"{name:22s} final regret {final.mean():.4f} +/- {final.std():.4f}")

# Baseline: random search
curves = []
for seed in range(NUM_SEEDS):
    X, y = random_search(seed)
    curves.append(regret_curve(X))
all_results["random-search"] = np.array(curves)
final = all_results["random-search"][:, -1]
print(f"{'random-search':22s} final regret {final.mean():.4f} +/- {final.std():.4f}")


# Save a summary of the results to a JSON file
summary = {}
for name, curves in all_results.items():
    final = curves[:, -1]
    summary[name] = {
        "mean_final_regret": float(final.mean()),
        "std_final_regret": float(final.std()),
        "success_rate_regret_lt_0.02": float((final < 0.02).mean()),
    }

with open(os.path.join(RESULTS_FOLDER, "summary.json"), "w") as f:
    json.dump({"true_max": float(TRUE_MAX),
               "true_argmax": TRUE_BEST_POINT.tolist(),
               "budget": NUM_START_POINTS + NUM_BO_STEPS,
               "seeds": NUM_SEEDS,
               "results": summary}, f, indent=2)

# Find the best BO setting (lowest average final regret)
best_name = None
best_score = None
for name, curves in all_results.items():
    if name == "random-search":
        continue
    score = curves[:, -1].mean()
    if best_score is None or score < best_score:
        best_name = name
        best_score = score


# ---------------------------------------------------------------
# 5. Plots
# ---------------------------------------------------------------

# Plot 1: 3D picture of the hidden function
values = np.linspace(LOWER, UPPER, 100)
plot_x, plot_y = np.meshgrid(values, values)
plot_points = np.column_stack([plot_x.ravel(), plot_y.ravel()])
plot_z = true_function(plot_points).reshape(plot_x.shape)

fig = plt.figure(figsize=(8, 5))
ax = fig.add_subplot(projection="3d")
surface = ax.plot_surface(plot_x, plot_y, plot_z, cmap="viridis")
fig.colorbar(surface, shrink=0.6)
ax.set_title("Hidden black-box function")
plt.savefig(os.path.join(RESULTS_FOLDER, "true_function.png"), dpi=120, bbox_inches="tight")
plt.close()

# Plot 2: how regret goes down as we make more queries
plt.figure(figsize=(7, 4))
for name in [best_name, "matern-ucb-1.0", "random-search"]:
    mean_curve = all_results[name].mean(axis=0)
    std_curve = all_results[name].std(axis=0)
    query_numbers = np.arange(1, len(mean_curve) + 1)

    plt.plot(query_numbers, mean_curve, label=name)
    plt.fill_between(query_numbers,
                     np.maximum(mean_curve - std_curve, 0.0001),
                     mean_curve + std_curve,
                     alpha=0.2)

plt.axvline(NUM_START_POINTS, linestyle="--", color="grey", linewidth=0.8)
plt.yscale("log")
plt.xlabel("Number of queries")
plt.ylabel("Simple regret (log)")
plt.title(f"Convergence over {NUM_SEEDS} seeds")
plt.legend()
plt.savefig(os.path.join(RESULTS_FOLDER, "convergence.png"), dpi=120, bbox_inches="tight")
plt.close()

# Plot 3: where the best BO setting chose to look (seed 0)
kernel_name, acquisition, setting = best_name.split("-")
X, y, model = bayesian_optimisation(0, kernel_name, acquisition, float(setting))
gp_mean = model.predict(plot_points).reshape(plot_x.shape)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
panels = [(axes[0], plot_z, "True function"),
          (axes[1], gp_mean, "GP surrogate mean")]

for ax, data, title in panels:
    contour = ax.contourf(plot_x, plot_y, data, levels=30, cmap="viridis")
    ax.scatter(X[:NUM_START_POINTS, 0], X[:NUM_START_POINTS, 1],
               c="white", edgecolor="k", label="initial")
    ax.scatter(X[NUM_START_POINTS:, 0], X[NUM_START_POINTS:, 1],
               c="red", s=18, label="BO queries")
    ax.scatter(TRUE_BEST_POINT[0], TRUE_BEST_POINT[1],
               marker="*", s=250, c="gold", edgecolor="k", label="true max")
    ax.set_title(title)
    fig.colorbar(contour, ax=ax)

axes[0].legend(loc="lower left", fontsize=8)
plt.savefig(os.path.join(RESULTS_FOLDER, "queries.png"), dpi=120, bbox_inches="tight")
plt.close()

print()
print(f"Best BO setting: {best_name}")
print(f"Plots and summary saved to the '{RESULTS_FOLDER}' folder")
