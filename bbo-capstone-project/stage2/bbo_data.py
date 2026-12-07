# BBO Capstone - Stage 2: shared data loading
# -------------------------------------------
# Every Stage 2 script uses these functions, so the data is always loaded
# and checked in the same way.
#
# Data folder layout (inside the repository):
#   data/observations.csv               <- every query I submitted + its output
#   data/function_1/initial_inputs.npy  <- the course's 10 starting points (optional)
#   data/function_1/initial_outputs.npy
#   ...
#   data/function_8/...
#
# If the course's initial files are missing, we still load our own queries
# from observations.csv (only the rows where the output has been filled in).

import os
import csv

import numpy as np

REPO_FOLDER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_FOLDER = os.path.join(REPO_FOLDER, "data")
OBSERVATIONS_FILE = os.path.join(DATA_FOLDER, "observations.csv")

NUM_FUNCTIONS = 8
EXPECTED_DIMENSIONS = [2, 2, 3, 4, 4, 5, 6, 8]   # functions 1 to 8


def parse_query(text):
    """Turn '0.123456-0.654321' into [0.123456, 0.654321]."""
    values = []
    for number in text.strip().split("-"):
        values.append(float(number))
    return values


def make_query_string(point):
    """Turn [0.12, 0.65] into '0.120000-0.650000' for the portal."""
    parts = []
    for value in point:
        value = min(max(value, 0.0), 0.999999)   # every value must start with "0."
        parts.append(f"{value:.6f}")
    return "-".join(parts)


def load_data(function_number, verbose=False):
    """
    Load all known points for one function and check their dimensions.
    Returns X (one row per point) and y (one output per point).
    """
    d = EXPECTED_DIMENSIONS[function_number - 1]
    X = np.empty((0, d))
    y = np.empty(0)

    # 1) The course's initial points, if we have them
    folder = os.path.join(DATA_FOLDER, "function_" + str(function_number))
    inputs_file = os.path.join(folder, "initial_inputs.npy")
    outputs_file = os.path.join(folder, "initial_outputs.npy")
    if os.path.exists(inputs_file) and os.path.exists(outputs_file):
        X = np.load(inputs_file)
        y = np.load(outputs_file).flatten()
        # Safety check - this is the mistake that happened in Round 1
        if X.ndim != 2 or X.shape[1] != d:
            raise ValueError(f"Function {function_number}: the course file has inputs of shape "
                             f"{X.shape}, but each point should have {d} values. "
                             "Check the files in " + folder)
    elif verbose:
        print(f"  (Function {function_number}: no initial course data found - "
              "using only my own queries)")

    # 2) My weekly queries, but only rows where the output has been filled in
    if os.path.exists(OBSERVATIONS_FILE):
        with open(OBSERVATIONS_FILE) as f:
            for row in csv.DictReader(f):
                if int(row["function"]) == function_number and row["output"].strip() != "":
                    point = parse_query(row["query"])
                    if len(point) != d:
                        raise ValueError(f"Function {function_number}, round {row['week']}: query "
                                         f"has {len(point)} values but should have {d}.")
                    X = np.vstack([X, point])
                    y = np.append(y, float(row["output"]))

    # 3) Every input must have exactly one output
    if len(X) != len(y):
        raise ValueError(f"Function {function_number}: {len(X)} inputs but {len(y)} outputs.")

    return X, y
