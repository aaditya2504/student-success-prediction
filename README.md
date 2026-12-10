# Student Success Prediction

Flagging students at risk of failing a course (final grade below 10/20) from demographic, family, and study-habit data, so support can reach them before the final exam. Built for CS5100 Foundations of AI at Northeastern University.

**Authors:** Aaditya Kumar Singh and Keerthana Lokesh

The core models are written from scratch in NumPy: a CART decision tree, a random forest, and a multilayer perceptron with hand-derived backpropagation. These are then extended with feature selection and a stacked ensemble.

## Results (full dataset, 395 students, 25-fold repeated stratified CV)

| Model | F1 (at-risk) | ROC-AUC | Recall |
|---|---|---|---|
| Majority-class baseline | 0.000 | 0.500 | 0.000 |
| Gradient Boosting (sklearn) | 0.435 ± 0.081 | 0.686 ± 0.058 | 0.346 |
| Random Forest, from scratch | 0.450 ± 0.075 | **0.703** ± 0.047 | 0.348 |
| Random Forest + feature selection | 0.479 ± 0.066 | 0.699 ± 0.048 | 0.375 |
| MLP, from scratch | 0.505 ± 0.068 | 0.674 ± 0.057 | 0.578 |
| MLP + feature selection | 0.515 ± 0.070 | 0.690 ± 0.062 | 0.566 |
| **Stacking (GB + RF + MLP) + feature selection** | **0.519** ± 0.062 | 0.696 ± 0.057 | 0.552 |

![Phase 2 metrics](results/phase2_metrics.png)

Key findings, from paired Wilcoxon tests over the same 25 folds (`results/phase2_summary.md`):

- **Stacking vs the Phase 1 random forest:** F1 rises by +0.068 (wins 21 of 25 folds, p = 0.0001). The stack catches 55% of at-risk students versus 35%.
- **Neural network:** F1 is +0.079 over gradient boosting (20/25 folds, p = 0.0004) at the same ROC-AUC. The gain comes mainly from the class-weighted loss trading some precision for much higher recall. Ranking quality (AUC) is unchanged.
- **Feature selection:** cuts the features from 43 to 16. F1 rises for both tree models (+0.019 GB, +0.029 RF, winning 17/25 and 15/25 folds). Gradient boosting's AUC drops slightly (-0.014). So it is a modest gain in F1 and a large gain in interpretability.
- **Stacking vs its individual bases (with FS):** it beats GB by +0.064 F1 and +0.024 AUC (p = 0.0004) and RF by +0.040 F1 (p = 0.009). It ties the MLP on F1 with slightly higher AUC and lower variance. Adding the MLP to the stack raises AUC over a GB+RF-only stack (18/25 folds, p = 0.04).
- **Most predictive features**, by the from-scratch forest: past class failures, absences, going out with friends, age, free time, health, and father's education.

**Honest caveat:** with 395 students, every model's ROC-AUC sits in a narrow 0.67 to 0.70 band. Most of the F1 improvement comes from choosing a better operating point for the imbalanced at-risk class, not from fundamentally better ranking.

## What's implemented

| Component | File | Notes |
|---|---|---|
| Preprocessing | `student_project/student_project.py` | Target created before dropping G1/G2/G3 (no label leakage); imputation, one-hot, min-max scaling |
| Decision tree, from scratch | same | CART with Gini impurity; vectorised split search, O(n log n) per feature via sorted cumulative counts |
| Random forest, from scratch | same | Bootstrap sampling, majority vote, out-of-bag accuracy, optional √d feature subsampling |
| Gradient boosting pipeline | same | sklearn `Pipeline` with a dtype-based `ColumnTransformer` |
| MLP neural network, from scratch | `student_project/phase2.py` | Backprop, Adam, inverted dropout, L2, He init, class-weighted BCE, early stopping, 5-network ensemble |
| Feature selection | same | Mean decrease in impurity from the scratch forest (beat mutual information in tuning); fit on training folds only |
| Stacking | same | Out-of-fold base-model probabilities feeding a logistic-regression meta-learner |
| Evaluation | same | Repeated stratified K-fold, paired Wilcoxon signed-rank tests |

### Experimental rigor
- **No tuning on reported folds.** Hyperparameters were chosen on separate CV folds (seed 7, `scripts/tune_phase2.py`). Reported results use seed 42.
- **No leakage.** Every learned step (scaling, feature selection, base models, meta-learner) is fit on the training fold only.
- **Verified correctness.** There are 28 tests, including a finite-difference gradient check of the MLP's backpropagation. Another test confirms the vectorised tree split matches brute-force search.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-phase2.txt

pytest tests -q                      # 28 tests
python scripts/run_phase1.py --full  # Phase 1: GB vs scratch RF
python scripts/run_phase2.py         # Phase 2: all results + figures (~8 min)
python scripts/tune_phase2.py        # hyperparameter search on tuning folds
```

## Data
UCI Student Performance dataset (Cortez & Silva, 2008): 395 students in a Portuguese secondary-school math course, 30 attributes. `at_risk = 1 if G3 < 10` (32.9% of students). Grade columns G1, G2, G3 are excluded from the features.

## References
- P. Cortez and A. Silva. *Using Data Mining to Predict Secondary School Student Performance.* 2008.
- S. Russell and P. Norvig. *Artificial Intelligence: A Modern Approach*, 4th ed. Sections 19.3 (decision trees), 19.8 (ensembles, stacking), 21 (neural networks).
- L. Breiman. *Random Forests.* Machine Learning, 2001.
- D. Wolpert. *Stacked Generalization.* Neural Networks, 1992.
- D. Kingma and J. Ba. *Adam: A Method for Stochastic Optimization.* 2015.
