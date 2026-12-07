# BBO Capstone - Stage 2: space-filling query generator (Rounds 1-10)
# -------------------------------------------------------------------
# Regenerates every query submitted so far, digit for digit.
# Each function has its own scrambled Sobol sequence (seed = function number).
# Round r uses point number r-1 of that sequence, scaled to [0.15, 0.85].
#
# To run:  python stage2/generate_queries.py          -> prints all rounds
#          python stage2/generate_queries.py 11       -> prints round 11 only

import sys
from scipy.stats import qmc

DIMENSIONS = [2, 2, 3, 4, 4, 5, 6, 8]   # functions 1-8
LOW, HIGH = 0.15, 0.85                   # keep queries away from corners
MAX_ROUNDS = 16                          # a Sobol block of 16 points


def query(function_number, round_number):
    d = DIMENSIONS[function_number - 1]
    sequence = qmc.Sobol(d, scramble=True, seed=function_number).random(MAX_ROUNDS)
    point = LOW + (HIGH - LOW) * sequence[round_number - 1]
    return "-".join(f"{v:.6f}" for v in point)


if __name__ == "__main__":
    rounds = [int(sys.argv[1])] if len(sys.argv) > 1 else range(1, 11)
    for r in rounds:
        for k in range(1, 9):
            print(f"Round {r}, Function {k}: {query(k, r)}")
