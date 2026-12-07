# Strategy Log: Rounds 1–10

One row per submission round. Each round's queries can be regenerated with `python stage2/generate_queries.py <round>` and are listed in [`data/observations.csv`](../data/observations.csv).

| Round | Module | Module theme | What I submitted | Why / key insight |
|---|---|---|---|---|
| 1 | 12 | Introduction to the BBO challenge | Sobol point 1 for each function | My GP pipeline had loaded data with the wrong dimensions (every function appeared as 2D with 5 points). I rejected its suggestions and used a space-filling design instead. |
| 2 | 13 | Linear and logistic regression | Sobol point 2 | Built `regression_check.py`. A linear model cannot represent a peak, and an 8-input linear model with 11 points overfits. |
| 3 | 14 | Support vector machines | Sobol point 3 | A soft-margin RBF SVM could separate "good" and "bad" regions, but with about 4 "good" points per function it is only useful as a filter for candidates. Drafted the README. |
| 4 | 15 | Neural networks and backpropagation | Sobol point 4 (completes the coarse layer) | Tested a 5-network ensemble on my Stage 1 function with 13 points: worse than a flat average (R² −0.88), and its gradients pointed in essentially random directions (cosine +0.03). |
| 5 | 16 | Deep learning breakthroughs | Sobol point 5 (starts the finer layer) | Saw my design as coarse-to-fine, like a CNN's feature hierarchy. Hyperparameter experiment: the L2 penalty dominated, and the best setting changed with data size. |
| 6 | 17 | CNNs | Sobol point 6 | Recognised that six rounds without a model had become the main weakness of my approach. |
| 7 | 18 | Hyperparameter tuning | Sobol point 7 | Read the HEBO paper: output transforms and acquisition ensembles matter most for noisy problems. |
| 8 | 19 | Prompting and decoding | Sobol point 8 (completes the finer layer) | Continued the design. |
| 9 | 20 | Scaling and emergent behaviour | Sobol point 9 | Coverage follows n^(−1/d): doubling points shrinks gaps by about 29% in 2D but only 8% in 8D, so more coverage cannot solve F8. |
| 10 | 21 | Transparency and interpretability | Sobol point 10 | Wrote the datasheet and model card. Stated openly that no query so far has used a returned output. |

## Plan for Rounds 11–13

1. Copy every returned output from the portal into `data/observations.csv`.
2. Run `python stage2/bbo_stage2.py` (GP with Matérn kernel, ARD and UCB; κ decreasing towards exploitation).
3. Exploit near the best observed points in the 2D and 3D functions, keep one hedged exploratory query for F1, and use the fitted length scales to focus F6–F8 on the inputs that matter.
