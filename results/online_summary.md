# Online learning results (full dataset, 20 seeds)

Fixed 20% test set per seed (79 students). The other students arrive 60 first, then in batches of 32. Online updates: 20 epochs per batch; replay buffer of 128 students. With feature selection, the scratch-forest selector is fit on the first 60 students only; the full retrain refits it on everyone seen. Training cost counts the network's sample-gradient evaluations on the rows it actually trains on (selector fitting not counted); the full-retrain total is 1.0.

## Features: top 16 (scratch-RF selection)

### After all students have arrived

| strategy                | final AUC     | final F1      |   mean AUC over stream |   training cost vs retrain |
|:------------------------|:--------------|:--------------|-----------------------:|---------------------------:|
| Static (base data only) | 0.595 ± 0.056 | 0.425 ± 0.086 |                  0.595 |                      0.042 |
| Online updates          | 0.643 ± 0.056 | 0.473 ± 0.076 |                  0.624 |                      0.055 |
| Online + replay buffer  | 0.660 ± 0.055 | 0.482 ± 0.067 |                  0.636 |                      0.1   |
| Full retrain each batch | 0.662 ± 0.055 | 0.492 ± 0.076 |                  0.662 |                      1     |


### Paired comparisons on the final model (Wilcoxon signed-rank over seeds)

| baseline                | model                  | metric   |   mean_diff |   wins |   losses |   seeds |   p_value |
|:------------------------|:-----------------------|:---------|------------:|-------:|---------:|--------:|----------:|
| Static (base data only) | Online updates         | auc      |      0.0485 |     18 |        2 |      20 |    0      |
| Static (base data only) | Online updates         | f1       |      0.0474 |     12 |        8 |      20 |    0.0637 |
| Static (base data only) | Online + replay buffer | auc      |      0.0651 |     17 |        3 |      20 |    0.0003 |
| Static (base data only) | Online + replay buffer | f1       |      0.0563 |     15 |        4 |      20 |    0.0055 |
| Online updates          | Online + replay buffer | auc      |      0.0166 |     12 |        6 |      20 |    0.0451 |
| Online updates          | Online + replay buffer | f1       |      0.0089 |     11 |        9 |      20 |    0.7012 |
| Full retrain each batch | Online + replay buffer | auc      |     -0.002  |      8 |       12 |      20 |    0.6215 |
| Full retrain each batch | Online + replay buffer | f1       |     -0.0103 |      6 |       13 |      20 |    0.1842 |


### Mean test AUC as students arrive

|   seen |   Static (base data only) |   Online updates |   Online + replay buffer |   Full retrain each batch |
|-------:|--------------------------:|-----------------:|-------------------------:|--------------------------:|
|     60 |                     0.595 |            0.595 |                    0.595 |                     0.595 |
|     92 |                     0.595 |            0.601 |                    0.6   |                     0.631 |
|    124 |                     0.595 |            0.607 |                    0.616 |                     0.651 |
|    156 |                     0.595 |            0.612 |                    0.628 |                     0.662 |
|    188 |                     0.595 |            0.622 |                    0.636 |                     0.667 |
|    220 |                     0.595 |            0.631 |                    0.643 |                     0.674 |
|    252 |                     0.595 |            0.635 |                    0.648 |                     0.671 |
|    284 |                     0.595 |            0.638 |                    0.659 |                     0.677 |
|    316 |                     0.595 |            0.643 |                    0.66  |                     0.662 |


## Features: all 43

### After all students have arrived

| strategy                | final AUC     | final F1      |   mean AUC over stream |   training cost vs retrain |
|:------------------------|:--------------|:--------------|-----------------------:|---------------------------:|
| Static (base data only) | 0.568 ± 0.068 | 0.374 ± 0.092 |                  0.568 |                      0.046 |
| Online updates          | 0.619 ± 0.065 | 0.465 ± 0.085 |                  0.613 |                      0.069 |
| Online + replay buffer  | 0.651 ± 0.053 | 0.478 ± 0.074 |                  0.635 |                      0.15  |
| Full retrain each batch | 0.653 ± 0.041 | 0.478 ± 0.066 |                  0.639 |                      1     |


### Paired comparisons on the final model (Wilcoxon signed-rank over seeds)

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


### Mean test AUC as students arrive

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


## Feature selection vs all features (final model, paired over seeds)

| baseline                        | model                                                  | metric   |   mean_diff |   wins |   losses |   seeds |   p_value |
|:--------------------------------|:-------------------------------------------------------|:---------|------------:|-------:|---------:|--------:|----------:|
| Static (base data only), all 43 | Static (base data only), top 16 (scratch-RF selection) | auc      |      0.0269 |     15 |        5 |      20 |    0.0304 |
| Static (base data only), all 43 | Static (base data only), top 16 (scratch-RF selection) | f1       |      0.051  |     16 |        3 |      20 |    0.0022 |
| Online + replay buffer, all 43  | Online + replay buffer, top 16 (scratch-RF selection)  | auc      |      0.0087 |      8 |       12 |      20 |    0.9273 |
| Online + replay buffer, all 43  | Online + replay buffer, top 16 (scratch-RF selection)  | f1       |      0.0039 |     10 |       10 |      20 |    0.7795 |
| Full retrain each batch, all 43 | Full retrain each batch, top 16 (scratch-RF selection) | auc      |      0.0084 |     14 |        6 |      20 |    0.3488 |
| Full retrain each batch, all 43 | Full retrain each batch, top 16 (scratch-RF selection) | f1       |      0.0141 |     14 |        6 |      20 |    0.1327 |

