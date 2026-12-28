### Main result (5 seeds, test set, mean ± std)

| Input | Balanced acc | F1 | AUROC |
|---|---|---|---|
| rgb | 0.845 ± 0.006 | 0.822 ± 0.008 | 0.967 ± 0.003 |
| residual | 0.880 ± 0.007 | 0.871 ± 0.009 | 0.964 ± 0.002 |
| both | 0.851 ± 0.017 | 0.831 ± 0.023 | 0.967 ± 0.004 |

### Leave-one-generator-out (AUROC on the generator never seen in training)

| Held-out generator | rgb | residual | both |
|---|---|---|---|
| generator 1 | 0.947 | 0.919 | 0.951 |
| generator 2 | 0.975 | 0.946 | 0.965 |
| generator 3 | 0.870 | 0.856 | 0.888 |
| generator 4 | 0.812 | 0.806 | 0.813 |
| generator 5 | 0.885 | 0.947 | 0.909 |
| **mean** | **0.898** | **0.895** | **0.905** |