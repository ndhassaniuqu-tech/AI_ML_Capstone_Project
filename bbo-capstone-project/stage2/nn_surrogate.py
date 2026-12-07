# BBO Capstone - Stage 2, Week 4: neural network surrogate
# --------------------------------------------------------
# This script trains a small neural network (NN) to imitate each black-box
# function, then uses BACKPROPAGATION to find the gradient of the NN's
# prediction with respect to the inputs:
#
#       gradient = d(predicted output) / d(input)
#
# A big gradient for an input means "changing this input changes the output a lot".
# The sign tells us which direction to move to go UP (we are maximising).
#
# It also compares the NN with simpler models:
#   - Regression:     linear regression vs NN vs Gaussian Process (GP)
#   - Classification: logistic regression vs SVM (RBF kernel) vs NN
#                     on "good" (top 30%) vs "bad" outputs
#
# Two modes:
#   DEMO = True   -> test everything on the Stage 1 function, where the true
#                    answer is known, so we can check if the NN is right
#   DEMO = False  -> run on the 8 course functions (needs the data folder)
#
# To run (from the repository folder):  python stage2/nn_surrogate.py

import warnings

import numpy as np
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.svm import SVC
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.metrics import r2_score, balanced_accuracy_score

from bbo_data import NUM_FUNCTIONS, EXPECTED_DIMENSIONS, load_data

warnings.filterwarnings("ignore")


# ===== SETTINGS =====
DEMO = True              # True = test on the Stage 1 function, False = course data
NUM_NETWORKS = 5         # train 5 NNs with different seeds; their spread = uncertainty
HIDDEN_LAYERS = (32, 32)
TOP_FRACTION = 0.3       # top 30% of outputs = "good"
DEMO_POINTS = 13         # same number of points we have per function in week 4
DEMO_REPEATS = 10        # repeat the demo with 10 different random samples
# ====================


# ---------------------------------------------------------------
# Neural network surrogate
# ---------------------------------------------------------------
def train_networks(X, y):
    """Train several small NNs. y is standardised so all functions look similar."""
    y_mean, y_std = y.mean(), y.std() + 1e-12
    y_scaled = (y - y_mean) / y_std

    networks = []
    for seed in range(NUM_NETWORKS):
        net = MLPRegressor(hidden_layer_sizes=HIDDEN_LAYERS,
                           activation="relu",
                           solver="lbfgs",       # works better than Adam on tiny datasets
                           alpha=0.01,           # L2 penalty: stops the NN fitting noise
                           max_iter=3000,
                           random_state=seed)
        net.fit(X, y_scaled)
        networks.append(net)
    return networks, y_mean, y_std


def predict(networks, y_mean, y_std, X):
    """Average prediction of all networks, plus their disagreement (std)."""
    all_preds = np.array([net.predict(X) for net in networks]) * y_std + y_mean
    return all_preds.mean(axis=0), all_preds.std(axis=0)


def input_gradient(net, x):
    """
    Backpropagation by hand: how does the NN output change with each input?
    Forward pass: keep every layer's values.
    Backward pass: apply the chain rule from the output back to the inputs.
    """
    # Forward pass
    activation = np.array(x, dtype=float)
    pre_activations = []
    for i in range(len(net.coefs_) - 1):                 # hidden layers
        z = activation @ net.coefs_[i] + net.intercepts_[i]
        pre_activations.append(z)
        activation = np.maximum(z, 0)                     # ReLU

    # Backward pass (the output layer is linear)
    grad = net.coefs_[-1][:, 0]
    for i in reversed(range(len(net.coefs_) - 1)):
        grad = grad * (pre_activations[i] > 0)            # ReLU derivative is 0 or 1
        grad = net.coefs_[i] @ grad
    return grad


def average_gradient(networks, y_std, x):
    grads = np.array([input_gradient(net, x) for net in networks]) * y_std
    return grads.mean(axis=0), grads.std(axis=0)


def fit_gp(X, y):
    d = X.shape[1]
    kernel = (ConstantKernel(1.0) * Matern(length_scale=[0.3] * d,
                                           length_scale_bounds=(0.01, 10), nu=2.5)
              + WhiteKernel(1e-4, (1e-8, 0.1)))
    return GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                    n_restarts_optimizer=5, random_state=0).fit(X, y)


def make_labels(y, threshold):
    return (y >= threshold).astype(int)


def classifiers():
    return {
        "logistic": LogisticRegression(C=1.0),
        "SVM (RBF)": SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced"),
        "NN": MLPClassifier(hidden_layer_sizes=(16,), solver="lbfgs", alpha=0.1,
                            max_iter=3000, random_state=0),
    }


# ---------------------------------------------------------------
# DEMO: Stage 1 function rescaled to [0, 1]
# ---------------------------------------------------------------
def demo_function(U):
    U = np.atleast_2d(U)
    x, y = 20 * U[:, 0], 20 * U[:, 1]
    return (0.12 * np.sin(0.9 * x) * np.cos(0.7 * y)
            + 0.30 * np.exp(-((x - 17) ** 2 + (y - 16) ** 2) / 8.0)
            + 0.22 * np.exp(-((x - 4) ** 2 + (y - 14) ** 2) / 6.0)
            - 0.35 * np.exp(-((x - 11) ** 2 + (y - 7) ** 2) / 10.0))


def true_gradient(x, step=1e-5):
    grad = []
    for i in range(len(x)):
        up, down = x.copy(), x.copy()
        up[i] += step
        down[i] -= step
        grad.append((demo_function(up)[0] - demo_function(down)[0]) / (2 * step))
    return np.array(grad)


def run_demo():
    g = np.linspace(0, 1, 60)
    gx, gy = np.meshgrid(g, g)
    test_X = np.column_stack([gx.ravel(), gy.ravel()])
    test_y = demo_function(test_X)

    r2 = {"linear": [], "NN": [], "GP": []}
    accuracy = {name: [] for name in classifiers()}
    cosine = []
    sign_match = []

    for seed in range(DEMO_REPEATS):
        rng = np.random.default_rng(seed)
        X = rng.uniform(0, 1, size=(DEMO_POINTS, 2))
        y = demo_function(X) + rng.normal(0, 0.02, DEMO_POINTS)

        # Regression: how well does each model reproduce the whole surface?
        r2["linear"].append(r2_score(test_y, LinearRegression().fit(X, y).predict(test_X)))
        networks, y_mean, y_std = train_networks(X, y)
        r2["NN"].append(r2_score(test_y, predict(networks, y_mean, y_std, test_X)[0]))
        r2["GP"].append(r2_score(test_y, fit_gp(X, y).predict(test_X)))

        # Gradient at the best observed point: does the NN point the right way?
        best = X[np.argmax(y)]
        nn_grad, _ = average_gradient(networks, y_std, best)
        real_grad = true_gradient(best.copy())
        cosine.append(nn_grad @ real_grad /
                      (np.linalg.norm(nn_grad) * np.linalg.norm(real_grad) + 1e-12))
        sign_match.append(np.mean(np.sign(nn_grad) == np.sign(real_grad)))

        # Classification: good (top 30%) vs bad
        threshold = np.quantile(y, 1 - TOP_FRACTION)
        labels = make_labels(y, threshold)
        test_labels = make_labels(test_y, threshold)
        for name, model in classifiers().items():
            model.fit(X, labels)
            accuracy[name].append(balanced_accuracy_score(test_labels, model.predict(test_X)))

    print(f"DEMO: Stage 1 function, {DEMO_POINTS} noisy points, {DEMO_REPEATS} repeats")
    print("=" * 66)
    print("How well does each model reproduce the WHOLE surface? (R2, 1 = perfect)")
    for name, values in r2.items():
        print(f"  {name:8s} mean {np.mean(values):+.2f}   range {np.min(values):+.2f} to {np.max(values):+.2f}")
    print()
    print("NN gradient at the best observed point vs the TRUE gradient")
    print(f"  cosine similarity: mean {np.mean(cosine):+.2f} (1 = same direction, 0 = unrelated)")
    print(f"  inputs with the correct sign: {np.mean(sign_match):.0%}")
    print()
    print("Good vs bad classification on the whole surface (balanced accuracy, 50% = guessing)")
    for name, values in accuracy.items():
        print(f"  {name:10s} {np.mean(values):.0%}")


# ---------------------------------------------------------------
# COURSE DATA
# ---------------------------------------------------------------
def run_course_data():
    for k in range(1, NUM_FUNCTIONS + 1):
        X, y = load_data(k)
        d = X.shape[1]
        print("=" * 66)
        print(f"Function {k}: {len(y)} points, {d} inputs")
        if d != EXPECTED_DIMENSIONS[k - 1]:
            print(f"  WARNING: expected {EXPECTED_DIMENSIONS[k - 1]} inputs - check your data!")
            continue

        networks, y_mean, y_std = train_networks(X, y)
        best = X[np.argmax(y)]
        grad, grad_spread = average_gradient(networks, y_std, best)

        print(f"  Best point so far: {np.round(best, 3)} -> {y.max():.4g}")
        print("  Gradient at the best point (which way is UP?):")
        order = np.argsort(-np.abs(grad))
        for i in order:
            agree = "networks agree" if abs(grad[i]) > grad_spread[i] else "networks DISAGREE"
            direction = "increase" if grad[i] > 0 else "decrease"
            print(f"    x{i + 1}: {grad[i]:+.4g}  -> {direction} x{i + 1}  ({agree})")

        # Leave-one-out check of the NN: is it learning or just memorising?
        errors = []
        for i in range(len(y)):
            keep = np.arange(len(y)) != i
            nets, m, s = train_networks(X[keep], y[keep])
            errors.append(predict(nets, m, s, X[i:i + 1])[0][0] - y[i])
        loo_r2 = 1 - np.sum(np.square(errors)) / np.sum(np.square(y - y.mean()))
        print(f"  NN leave-one-out R2: {loo_r2:.2f}  (below 0 = worse than guessing the mean)")

        # A small step uphill from the best point, if the networks agree
        step = 0.05 * grad / (np.linalg.norm(grad) + 1e-12)
        candidate = np.clip(best + step, 0, 0.999999)
        print("  Gradient-step candidate: " + "-".join(f"{v:.6f}" for v in candidate))


if DEMO:
    run_demo()
else:
    run_course_data()
