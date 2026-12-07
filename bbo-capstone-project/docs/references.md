# References

The three studies below shaped the design of my Stage 2 approach. Each entry notes what I took from it.

1. **Turner, R., Eriksson, D., McCourt, M., Kiili, J., Laaksonen, E., Xu, Z. and Guyon, I. (2021)** 'Bayesian optimization is superior to random search for machine learning hyperparameter tuning: Analysis of the Black-Box Optimization Challenge 2020', *Proceedings of the NeurIPS 2020 Competition and Demonstration Track*, PMLR 133, pp. 3–26. [Link](https://proceedings.mlr.press/v133/turner21a.html)
   - **What I used:** the challenge had the same structure as this capstone (hidden objectives, automated optimisers, random search as a baseline), and Bayesian optimisation came out ahead. This supports my choice of a GP-based method and my habit of always comparing against random search.

2. **Cowen-Rivers, A.I. et al. (2022)** 'HEBO: Pushing the limits of sample-efficient hyper-parameter optimisation', *Journal of Artificial Intelligence Research*, 74. [Link](https://jair.org/index.php/jair/article/view/13643)
   - **What I used:** HEBO won the 2020 challenge. Its ablation study showed that transforming noisy or skewed outputs (power transforms) and warping inputs gave most of its advantage, and that individual acquisition functions often disagree. This motivated my plan to transform F1's outputs, take extra care with the noisy F2 and compare EI with UCB instead of trusting one blindly.

3. **Hvarfner, C., Hellsten, E.O. and Nardi, L. (2024)** 'Vanilla Bayesian optimization performs great in high dimensions', *Proceedings of the 41st International Conference on Machine Learning (ICML)*, PMLR 235. [Link](https://arxiv.org/abs/2402.02229)
   - **What I used:** standard BO works well in high dimensions if the GP's length-scale prior grows with the number of dimensions. `stage2/bbo_stage2.py` approximates this by starting each length scale at 0.3 × √(d/2), instead of the same value for every function.

## Software

- **scikit-learn:** Gaussian Processes, linear and logistic regression, SVMs, small neural networks
- **SciPy:** scrambled Sobol sequences (`scipy.stats.qmc`) and the normal distribution for Expected Improvement
- **NumPy, Matplotlib:** arrays and figures
- **pandas:** the readmission experiment only
