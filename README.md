# Student Success Prediction

Flagging students at risk of failing a course (final grade below 10/20) from demographic, family, and study-habit data, so support can reach them before the final exam. Built for CS5100 Foundations of AI at Northeastern University.

**Authors:** Aaditya Kumar Singh and Keerthana Lokesh

The core models are written from scratch in NumPy: a CART decision tree, a random forest, and a multilayer perceptron with hand-derived backpropagation. These are then extended with feature selection, a stacked ensemble, and online learning so the model keeps improving as new students' data arrives.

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

## Online learning: updating the model as students arrive

In practice student data arrives over time, term by term, not all at once. To simulate this, each of 20 random runs holds out 20% of students as a fixed test set. The remaining students arrive in a random order: 60 first, then batches of 32. Four strategies are compared after each batch:

| Strategy | Final test AUC | Final F1 | Training compute (vs full retrain) |
|---|---|---|---|
| Static: trained once on the first 60 | 0.568 ± 0.068 | 0.374 | 4.6% |
| Online: update the MLP on each new batch | 0.619 ± 0.065 | 0.465 | 6.4% |
| **Online + replay buffer of 128 past students** | **0.651** ± 0.053 | **0.478** | **12.9%** |
| Full retrain on everything seen so far | 0.653 ± 0.041 | 0.478 | 100% |

![Online learning curve](results/online_learning_curve.png)

- **Online updates beat the static model:** +0.051 AUC and +0.090 F1, winning 17 of 20 runs (p < 0.001).
- **Replay fixes forgetting:** updating only on the newest batch levels off and then dips, as older students fade from the model. Mixing in a reservoir sample of past students adds +0.032 AUC over plain online updates (16/20 runs, p = 0.03).
- **Replay matches full retraining at about one eighth of the compute:** the difference is -0.002 AUC (p = 0.87, not significant).

Settings (20 epochs per batch, buffer of 128) were picked on separate tuning seeds 100 to 109 (`scripts/tune_online.py`). Full tables are in `results/online_summary.md`.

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
| Online learning | same | `partial_fit` keeps weights and Adam state between batches, running class weights, reservoir-sampled replay buffer, warm start from a fitted model |
| Evaluation | same | Repeated stratified K-fold, paired Wilcoxon signed-rank tests |

### Experimental rigor
- **No tuning on reported folds.** Hyperparameters were chosen on separate CV folds (seed 7, `scripts/tune_phase2.py`) and separate streaming runs (seeds 100 to 109, `scripts/tune_online.py`). Reported results use seed 42 and seeds 0 to 19.
- **No leakage.** Every learned step (scaling, feature selection, base models, meta-learner) is fit on the training fold only.
- **Verified correctness.** There are 32 tests, including a finite-difference gradient check of the MLP's backpropagation. Another test confirms the vectorised tree split matches brute-force search.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-phase2.txt
pytest tests -q
python scripts/run_phase1.py --full
python scripts/run_phase2.py
python scripts/run_online.py
```

`pytest` runs 32 tests. `run_phase1.py` compares GB with the scratch forest. `run_phase2.py` regenerates the cross-validation results and figures (about 8 minutes), and `run_online.py` the online-learning results (about 4 minutes). `tune_phase2.py` and `tune_online.py` rerun the hyperparameter searches.

## Data
UCI Student Performance dataset (Cortez & Silva, 2008): 395 students in a Portuguese secondary-school math course, 30 attributes. `at_risk = 1 if G3 < 10` (32.9% of students). Grade columns G1, G2, G3 are excluded from the features.

## References
- P. Cortez and A. Silva. *Using Data Mining to Predict Secondary School Student Performance.* 2008.
- S. Russell and P. Norvig. *Artificial Intelligence: A Modern Approach*, 4th ed. Sections 19.3 (decision trees), 19.8 (ensembles, stacking, online learning), 21 (neural networks).
- L. Breiman. *Random Forests.* Machine Learning, 2001.
- D. Wolpert. *Stacked Generalization.* Neural Networks, 1992.
- D. Kingma and J. Ba. *Adam: A Method for Stochastic Optimization.* 2015.
- L.-J. Lin. *Self-Improving Reactive Agents Based on Reinforcement Learning, Planning and Teaching.* Machine Learning, 1992 (experience replay).
- J. S. Vitter. *Random Sampling with a Reservoir.* ACM Transactions on Mathematical Software, 1985.
