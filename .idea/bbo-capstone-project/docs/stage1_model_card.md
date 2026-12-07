# Model Card: Gaussian Process Bayesian Optimiser (BBO Stage 1)

See the [example Google model cards](https://modelcards.withgoogle.com/model-reports) for inspiration.

## Model Description

**Input:** The history of queried points: 2D inputs in [0, 20]² and their noisy outputs. To make a prediction, the model takes any 2D location.

**Output:** (1) The GP surrogate gives a predicted mean and uncertainty (standard deviation) at any location. (2) The optimiser outputs the next point to query and, at the end, the best point found.

**Model Architecture:**
- Surrogate: `GaussianProcessRegressor` with kernel `Constant × Matérn(ν = 2.5) + White noise`. Kernel parameters are fitted by maximum marginal likelihood (2 restarts). Outputs are normalised.
- Acquisition: Expected Improvement with xi = 0.1 (best configuration). UCB was also tested.
- Acquisition maximisation: the acquisition is scored on 3,000 random candidate points and the best one is picked.
- Budget: 5 random initial queries + 25 BO queries.

## Performance
The metric is **simple regret** = true maximum − true (noise-free) value of the best queried point. Lower is better; 0 is perfect. The model is evaluated on the synthetic function described in the datasheet, over 10 random seeds, with a 30-query budget.

| Method | Mean final regret ± std |
|---|---|
| BO (Matérn, EI, xi = 0.1) | 0.022 ± 0.017 |
| Random search | 0.101 ± 0.065 |

The function's range is about 0.75, so the best configuration ends within about 3% of the optimum on average. See `stage1/results/convergence.png` for regret against the number of queries.

## Limitations
- Tested on one 2D, smooth, synthetic function. Performance on other functions is unknown.
- GPs scale as O(n³) in the number of points. This is fine for tens or hundreds of queries but slow for thousands.
- Random-candidate acquisition maximisation becomes weak in higher dimensions. It would need a proper optimiser (e.g. L-BFGS with restarts).
- The model assumes stationarity (the same smoothness everywhere) and Gaussian noise.
- Results vary a lot between seeds: roughly half of the runs finish more than 0.02 from the optimum.

## Trade-offs
- **Exploration vs exploitation:** Low xi or kappa converges quickly but can get stuck on the local peak near (4, 14). Higher values are more reliable but spend queries on uninformative regions.
- **Kernel choice:** RBF assumes very smooth functions and can be overconfident. Matérn is more flexible and performed better here.
- **Cost vs benefit:** BO spends much more compute per query than random search. This is only worth it when queries are expensive, as in the capstone.
