# Phase 2 results (full dataset, 5x5 repeated stratified CV, seed 42)

395 students, 43 features after preprocessing, at-risk rate 0.329. Threshold 0.5 for F1/recall/precision. FS = top 16 features by scratch-RF importance, fit on each training fold.

## Mean ± std over folds

| model                | f1            | auc           | recall        | precision     |
|:---------------------|:--------------|:--------------|:--------------|:--------------|
| Majority baseline    | 0.0 ± 0.0     | 0.5 ± 0.0     | 0.0 ± 0.0     | 0.0 ± 0.0     |
| GB (Phase 1)         | 0.435 ± 0.081 | 0.686 ± 0.058 | 0.346 ± 0.082 | 0.601 ± 0.091 |
| RF scratch (Phase 1) | 0.45 ± 0.075  | 0.703 ± 0.047 | 0.348 ± 0.082 | 0.673 ± 0.109 |
| GB + FS              | 0.455 ± 0.082 | 0.672 ± 0.063 | 0.372 ± 0.095 | 0.603 ± 0.079 |
| RF + FS              | 0.479 ± 0.066 | 0.699 ± 0.048 | 0.375 ± 0.072 | 0.683 ± 0.106 |
| MLP                  | 0.505 ± 0.068 | 0.674 ± 0.057 | 0.578 ± 0.093 | 0.452 ± 0.065 |
| MLP + FS             | 0.515 ± 0.07  | 0.69 ± 0.062  | 0.566 ± 0.108 | 0.477 ± 0.06  |
| Stack GB+RF + FS     | 0.52 ± 0.063  | 0.691 ± 0.054 | 0.545 ± 0.105 | 0.503 ± 0.043 |
| Stack GB+RF+MLP + FS | 0.519 ± 0.062 | 0.696 ± 0.057 | 0.552 ± 0.103 | 0.495 ± 0.045 |


## Paired comparisons (Wilcoxon signed-rank over the same folds)

| baseline             | model                | metric   |   mean_diff |   wins |   losses |   folds |   p_value |
|:---------------------|:---------------------|:---------|------------:|-------:|---------:|--------:|----------:|
| GB (Phase 1)         | GB + FS              | f1       |      0.0192 |     17 |        7 |      25 |    0.0789 |
| GB (Phase 1)         | GB + FS              | auc      |     -0.0144 |      8 |       17 |      25 |    0.0273 |
| RF scratch (Phase 1) | RF + FS              | f1       |      0.0287 |     15 |        9 |      25 |    0.0865 |
| RF scratch (Phase 1) | RF + FS              | auc      |     -0.004  |     12 |       12 |      25 |    0.475  |
| MLP                  | MLP + FS             | f1       |      0.0096 |     12 |       13 |      25 |    0.751  |
| MLP                  | MLP + FS             | auc      |      0.0156 |     14 |       10 |      25 |    0.1985 |
| GB (Phase 1)         | MLP + FS             | f1       |      0.0793 |     20 |        5 |      25 |    0.0004 |
| GB (Phase 1)         | MLP + FS             | auc      |      0.0032 |     12 |       13 |      25 |    0.9578 |
| RF scratch (Phase 1) | MLP + FS             | f1       |      0.0644 |     20 |        5 |      25 |    0.0001 |
| RF scratch (Phase 1) | MLP + FS             | auc      |     -0.0134 |      8 |       17 |      25 |    0.0634 |
| GB + FS              | Stack GB+RF+MLP + FS | f1       |      0.064  |     21 |        3 |      25 |    0.0004 |
| GB + FS              | Stack GB+RF+MLP + FS | auc      |      0.0238 |     21 |        4 |      25 |    0.0004 |
| RF + FS              | Stack GB+RF+MLP + FS | f1       |      0.0396 |     16 |        9 |      25 |    0.0088 |
| RF + FS              | Stack GB+RF+MLP + FS | auc      |     -0.0031 |     10 |       15 |      25 |    0.4926 |
| MLP + FS             | Stack GB+RF+MLP + FS | f1       |      0.0039 |     13 |       10 |      25 |    0.6265 |
| MLP + FS             | Stack GB+RF+MLP + FS | auc      |      0.0063 |     17 |        8 |      25 |    0.1425 |
| Stack GB+RF + FS     | Stack GB+RF+MLP + FS | f1       |     -0.0011 |      9 |        9 |      25 |    0.6791 |
| Stack GB+RF + FS     | Stack GB+RF+MLP + FS | auc      |      0.0045 |     18 |        7 |      25 |    0.0408 |
| RF scratch (Phase 1) | Stack GB+RF+MLP + FS | f1       |      0.0683 |     21 |        4 |      25 |    0.0001 |
| RF scratch (Phase 1) | Stack GB+RF+MLP + FS | auc      |     -0.0071 |     10 |       15 |      25 |    0.3746 |


## Top 16 features by scratch-RF importance (full data)

failures, absences, goout, age, freetime, health, Fedu, studytime, famrel, Walc, Medu, schoolsup_yes, Dalc, higher_yes, guardian_other, traveltime


## Stacking meta-learner

```
Meta-learner (logistic regression) coefficients on base-model probabilities:
{'GB': np.float64(0.528), 'RF': np.float64(2.161), 'MLP': np.float64(1.986)}
intercept: -1.930

Correlation of out-of-fold base-model probabilities:
        GB     RF    MLP
GB   1.000  0.892  0.799
RF   0.892  1.000  0.782
MLP  0.799  0.782  1.000
```
