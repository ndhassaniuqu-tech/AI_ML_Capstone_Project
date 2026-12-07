# Datasheet: BBO Capstone Query History (Stage 2)

This datasheet documents the dataset I built during Stage 2 of the black-box optimisation (BBO) capstone: every query I submitted to the eight hidden functions and the output each one returned.

## Motivation

**Why was this dataset created?**
To record my attempt to find the maximum of eight unknown functions, with one query per function per week. In black-box optimisation the data is not given in advance: it is created by the optimiser's own decisions. A complete record of those decisions is therefore the main evidence of how the optimisation was carried out.

**What task does it support?**
- Fitting surrogate models (for example Gaussian Processes) to choose future queries
- Evaluating and reproducing my optimisation strategy
- Reflecting on exploration versus exploitation across rounds

**Who created it?**
[Your name], as part of the capstone project for [programme name]. The hidden functions and the 10 initial data points per function were provided by the course. No external funding.

## Composition

**What does each instance represent?**
One query and its result: an input point `x` (2 to 8 numbers, each between 0 and 1) and the single output value returned by the hidden function.

**Size and format**

| | |
|---|---|
| Functions | 8 (dimensions 2, 2, 3, 4, 4, 5, 6, 8) |
| Initial points (from the course) | 10 per function, as `initial_inputs.npy` and `initial_outputs.npy` |
| My queries so far | 10 per function (Rounds 1–10), 80 in total |
| Planned total | 13 queries per function by Module 24, giving 23 points each |
| Format | [`data/observations.csv`](../data/observations.csv) with columns `week, function, query, output` |

Queries are stored as strings in the portal format `x1-x2-...-xn`, each value with six decimal places, for example `0.258826-0.562123`.

**Is there missing data?**
Yes, and it is important:
- **Returned outputs are not yet recorded** in `data/observations.csv`. The portal holds them, and they still need to be transcribed into the `output` column.
- **The course's initial data is not yet validated or included.** Early in Stage 2 my pipeline loaded data with the wrong dimensions, so I chose not to rely on it until it is checked.

**Gaps and biases in the sampling**
- **No samples near the boundaries.** Every coordinate lies between 0.15 and 0.85, so the outer 15% of each input's range is unexplored.
- **No local refinement.** All queries came from a fixed space-filling design, so none were placed near the best observed outputs. The data describes each function broadly but says little about the shape near any peak.
- **Uneven coverage by dimension.** Ten well-spread points cover a 2D space reasonably, but leave an 8D space almost empty.

**Does it contain confidential data?**
No. The inputs and outputs are synthetic numbers with no link to people.

## Collection process

**How were the queries generated?**
Each query is one point from a scrambled Sobol sequence, a low-discrepancy sequence that spreads points more evenly than random sampling:
- Each function has its own sequence, with the function number as the random seed (1 to 8).
- Round `r` uses point number `r − 1` of that function's sequence.
- Each coordinate is scaled to [0.15, 0.85].

[`stage2/generate_queries.py`](../stage2/generate_queries.py) regenerates every query exactly. The design works in layers: the first 4 points place one query in each quarter of every input's range, the first 8 in each eighth, and the first 16 in each sixteenth.

**Why this strategy?**
In Round 1 my modelling pipeline loaded data with the wrong dimensions, so I rejected its suggestions and used a space-filling design instead. I continued this design while the data remained unvalidated. This means **the queries did not depend on any returned output**: they are a fixed, non-adaptive design.

**Time frame**
One round per week, from Module 12 (Round 1) to Module 21 (Round 10). Rounds 11–13 follow in Modules 22–24.

## Preprocessing/cleaning/labelling

- No transformations have been applied to the outputs yet.
- Inputs are stored exactly as submitted. Values are rounded to six decimal places, as the portal requires.
- Every load runs a dimension check ([`stage2/bbo_data.py`](../stage2/bbo_data.py)) and stops if a function's inputs have the wrong number of dimensions.
- **Planned:** consider a power or log transform for skewed outputs (for example, F1 may be zero almost everywhere).
- The raw portal outputs will be kept unchanged; any transformation will happen in code.

## Uses

**Intended uses**
- Fitting surrogate models to choose the remaining queries
- Reproducing and auditing my optimisation decisions
- Teaching examples of space-filling designs and their limits

**Things users should know**
- **The data is not a random sample.** It is a deterministic design restricted to [0.15, 0.85]. Models fitted to it should not be trusted near the boundaries.
- **Small sample size.** With 10–23 points per function, any model is highly uncertain, especially in 6D and 8D.
- Outputs from a black box may contain noise (F2 is described as noisy), so a single high value may not be repeatable.

**Inappropriate uses**
- Claiming the true maximum of any function has been found
- Comparing my results directly with other participants without accounting for different strategies and starting data
- Drawing conclusions about the real-world tasks the functions simulate (radiation detection, drug discovery and so on): the functions are synthetic

## Distribution

- Available in this public GitHub repository: [repository URL], in the `data/` folder.
- License: [choose one, for example MIT for the code and CC BY 4.0 for the query log].
- The hidden functions and initial data belong to the course and are not redistributed here.

## Maintenance

- Maintained by [your name] through this repository.
- `data/observations.csv` is updated after each round until Round 13 (Module 24), after which the dataset is final.
