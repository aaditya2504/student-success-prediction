# Online learning results (full dataset, 20 seeds)

Fixed 20% test set per seed (79 students). The other students arrive 60 first, then in batches of 32. Online updates: 20 epochs per batch; replay buffer of 128 students. Training cost counts sample-gradient evaluations; the full-retrain total is 1.0.

## After all students have arrived

| strategy                | final AUC     | final F1      |   mean AUC over stream |   training cost vs retrain |
|:------------------------|:--------------|:--------------|-----------------------:|---------------------------:|
| Static (base data only) | 0.568 ± 0.068 | 0.374 ± 0.092 |                  0.568 |                      0.046 |
| Online updates          | 0.619 ± 0.065 | 0.465 ± 0.085 |                  0.613 |                      0.064 |
| Online + replay buffer  | 0.651 ± 0.053 | 0.478 ± 0.074 |                  0.635 |                      0.129 |
| Full retrain each batch | 0.653 ± 0.041 | 0.478 ± 0.066 |                  0.639 |                      1     |


## Paired comparisons on the final model (Wilcoxon signed-rank over seeds)

| baseline                | model                  | metric   |   mean_diff |   wins |   losses |   seeds |   p_value |
|:------------------------|:-----------------------|:---------|------------:|-------:|---------:|--------:|----------:|
| Static (base data only) | Online updates         | auc      |      0.0511 |     17 |        3 |      20 |    0.0007 |
| Static (base data only) | Online updates         | f1       |      0.0902 |     14 |        6 |      20 |    0.0023 |
| Static (base data only) | Online + replay buffer | auc      |      0.0833 |     17 |        3 |      20 |    0.0001 |
| Static (base data only) | Online + replay buffer | f1       |      0.1034 |     16 |        3 |      20 |    0.0008 |
| Online updates          | Online + replay buffer | auc      |      0.0322 |     16 |        4 |      20 |    0.0328 |
| Online updates          | Online + replay buffer | f1       |      0.0132 |     11 |        9 |      20 |    0.6477 |
| Full retrain each batch | Online + replay buffer | auc      |     -0.0022 |     12 |        8 |      20 |    0.8666 |
| Full retrain each batch | Online + replay buffer | f1       |     -0.0001 |     10 |        9 |      20 |    0.9359 |


## Mean test AUC as students arrive

|   seen |   Static (base data only) |   Online updates |   Online + replay buffer |   Full retrain each batch |
|-------:|--------------------------:|-----------------:|-------------------------:|--------------------------:|
|     60 |                     0.568 |            0.568 |                    0.568 |                     0.568 |
|     92 |                     0.568 |            0.579 |                    0.583 |                     0.602 |
|    124 |                     0.568 |            0.601 |                    0.609 |                     0.628 |
|    156 |                     0.568 |            0.612 |                    0.628 |                     0.63  |
|    188 |                     0.568 |            0.617 |                    0.641 |                     0.64  |
|    220 |                     0.568 |            0.627 |                    0.652 |                     0.652 |
|    252 |                     0.568 |            0.626 |                    0.656 |                     0.651 |
|    284 |                     0.568 |            0.626 |                    0.656 |                     0.655 |
|    316 |                     0.568 |            0.619 |                    0.651 |                     0.653 |

