# Model Card: Space-Filling Search with Planned Bayesian Optimisation (BBO Stage 2)

See the [example Google model cards](https://modelcards.withgoogle.com/model-reports) for inspiration.

## Overview

| | |
|---|---|
| **Name** | Sobol space-filling search → Gaussian Process Bayesian optimisation |
| **Type** | Black-box optimisation strategy (query selection) |
| **Version** | 1.0 (Rounds 1–10: model-free Sobol design). Version 2.0 (GP + UCB) planned for Rounds 11–13 |
| **Code** | [`stage2/generate_queries.py`](../stage2/generate_queries.py) (Rounds 1–10); [`stage2/bbo_stage2.py`](../stage2/bbo_stage2.py) (GP + UCB, from Round 11); [`stage2/regression_check.py`](../stage2/regression_check.py), [`stage2/nn_surrogate.py`](../stage2/nn_surrogate.py), [`stage2/nn_hyperparameter_experiment.py`](../stage2/nn_hyperparameter_experiment.py) (supporting experiments) |
| **Author** | [Your name] |

## Model Description

**Input:** For version 1.0, only the function number and round number. The query does not depend on any observed output. For version 2.0, all queried points and their outputs for one function.

**Output:** One query per function per round, as `x1-x2-...-xn` with six decimal places, every value in [0.15, 0.85] (version 1.0) or [0, 1) (version 2.0).

**Model Architecture:**
- **Version 1.0 (Rounds 1–10):** each function has a scrambled Sobol sequence seeded with its function number. Round `r` takes point `r − 1`, scaled to [0.15, 0.85]. This is a deterministic, non-adaptive space-filling design.
- **Version 2.0 (planned):** a Gaussian Process surrogate with a Matérn (ν = 2.5) kernel, one length scale per input (ARD) and a white-noise term, fitted by maximum marginal likelihood. The next query maximises the Upper Confidence Bound μ + κσ, with κ decreasing over the rounds. Starting length scales grow with √d, approximating the dimension-scaled prior of Hvarfner et al. (2024). Every data load checks each function's dimensions first, and a GP is fitted only when at least 5 points have outputs.

## Intended use

**Suitable for:**
- The initial design phase of any expensive optimisation problem, where broad, even coverage matters most
- Situations where the data or pipeline cannot yet be trusted, since the design needs no model
- Teaching and auditing, since every query can be reproduced exactly

**Should be avoided for:**
- Version 1.0 as a complete optimisation strategy: it never uses feedback, so it cannot home in on a maximum
- Problems where the optimum may lie near the boundary of the search space
- High-dimensional problems (6D and above) with very few queries, unless combined with a model that identifies the important inputs

## Strategy across Rounds 1–10

| Rounds | What I did | Why |
|---|---|---|
| 1 | Rejected GP suggestions; switched to Sobol space-filling | My pipeline had loaded data with the wrong dimensions |
| 2–4 | Continued Sobol (coarse layer: one query per quarter of each range) | Data still not validated; built a shape check and regression diagnostics |
| 5–8 | Continued Sobol (finer layer: eighths) | Tested neural-network surrogates and SVM classifiers on my Stage 1 function |
| 9–10 | Continued Sobol (sixteenths) | Recognised diminishing returns; documented the gap between plans and practice |

**Supporting experiments that shaped version 2.0** (on my Stage 1 test function, where the true answer is known):
- **Stage 1:** BO with Matérn + EI (ξ = 0.1) reduced regret about 4.5× compared with random search. Greedy settings got stuck on a decoy peak.
- **Neural-network surrogate (13 points):** worse than a flat average (mean R² −0.88), and its gradient directions were essentially unrelated to the true gradients. Conclusion: use only as a cross-check.
- **Classification of good vs bad regions:** RBF SVM 62%, NN 58%, logistic regression 50% balanced accuracy. Conclusion: an SVM is only useful as a filter for candidate points.
- **NN hyperparameters:** the L2 penalty dominated, and the best setting changed with data size.

## Performance

**Metric:** the best output observed per function, and the round in which it was found. I cannot use regret (distance from the true maximum), because the true maxima are unknown.

| Function | Dimensions | Best output so far | Round found |
|---|---|---|---|
| F1 | 2 | [from portal] | [ ] |
| F2 | 2 | [from portal] | [ ] |
| F3 | 3 | [from portal] | [ ] |
| F4 | 4 | [from portal] | [ ] |
| F5 | 4 | [from portal] | [ ] |
| F6 | 5 | [from portal] | [ ] |
| F7 | 6 | [from portal] | [ ] |
| F8 | 8 | [from portal] | [ ] |

**Interpreting these results:** because version 1.0 never used returned outputs, any good values reflect where a fixed design happened to land, not learning from data. The best comparison is with the 10 initial points per function: improvement over those shows only the value of extra coverage.

## Assumptions and limitations

**Assumptions**
- Even coverage of the space is valuable in itself. This holds early on, but fails when a function's maximum lies in a small region, as is likely for F1.
- The maximum lies inside [0.15, 0.85]. Boundary regions are never sampled.
- For version 2.0: the functions are smooth enough for a Matérn kernel, and noise is roughly constant across the space.

**Limitations and failure modes**
- **No feedback (the main limitation).** Version 1.0 ignores every output, which is the core of black-box optimisation.
- **Curse of dimensionality.** With 10 queries, the typical gap between points is about 0.23 in 2D but about 0.69 in 8D.
- **Boundary blindness.** No queries near the edges of any input.
- **Version 2.0 risks:** with fewer than 25 points, GP length scales may be unstable in 6D and 8D, and noisy functions may mislead the model.

## Trade-offs

- **Robustness vs performance:** the Sobol design is never badly misled, but it rarely excels. It traded the chance of high outputs for safety against bad data.
- **Simplicity vs adaptivity:** a fixed design is easy to reproduce and explain, but it cannot respond to what it learns.
- **Exploration vs exploitation:** after ten rounds of pure exploration, the remaining budget (three rounds) favours exploitation in 2D and 3D, with a hedged exploratory query for F1.

## Ethical considerations

Transparency supports reproducibility: anyone can regenerate every query from `generate_queries.py` and check my claims. It also makes the strategy's weaknesses visible. This card states openly that the queries were non-adaptive, so readers do not mistake a fixed design for successful optimisation. In real-world uses of black-box optimisation, such as drug or materials discovery, this matters: an undocumented assumption, such as never sampling the boundaries, could cause a team to miss the best option without realising it.

## Is this card detailed enough?

The structure is sufficient for a strategy this simple: version 1.0 is fully defined by three settings (seed, scaling range and round number). The card will need more detail when version 2.0 is used, especially the GP hyperparameters chosen each round, the κ schedule and the performance table completed with real outputs.
