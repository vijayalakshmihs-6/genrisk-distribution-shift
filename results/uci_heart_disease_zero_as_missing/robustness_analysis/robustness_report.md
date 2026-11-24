# Statistical uncertainty and robustness analysis

This analysis quantifies conditional test-sample uncertainty for the source-held-out predictions and describes variability across the fixed random-split seeds. It does not replace external validation or quantify training/model-selection uncertainty.

## Bootstrap method

A 2,000-replicate 95% percentile bootstrap was applied separately within each held-out source and model. Duplicate groups were sampled as clusters, and clusters were sampled separately within each class. Undefined metric replicates were counted as invalid rather than imputed. This preserves class representation but conditions the interval on the observed class composition and does not capture training or source-selection uncertainty.

## Random-split uncertainty

The random-split intervals summarize the ten fixed seeds. They describe split-to-split variability, not ten independent datasets and not an independent external-validation interval.

## Source robustness

| Model | Metric | Random mean | Source-held-out mean | Source range | All sources worse than random mean |
|---|---|---:|---:|---:|---|
| logistic_regression | roc_auc | 0.8609 | 0.8363 | 0.0304 | True |
| logistic_regression | balanced_accuracy | 0.7928 | 0.7579 | 0.0629 | True |
| logistic_regression | sensitivity | 0.7773 | 0.8371 | 0.0592 | False |
| logistic_regression | specificity | 0.8083 | 0.6787 | 0.0945 | True |
| logistic_regression | brier_score | 0.1511 | 0.1663 | 0.0544 | False |
| random_forest | roc_auc | 0.8517 | 0.8329 | 0.0616 | False |
| random_forest | balanced_accuracy | 0.7661 | 0.7379 | 0.0611 | True |
| random_forest | sensitivity | 0.7443 | 0.7834 | 0.0654 | False |
| random_forest | specificity | 0.7878 | 0.6924 | 0.1037 | True |
| random_forest | brier_score | 0.1586 | 0.1769 | 0.0245 | True |

## Interpretation

logistic_regression has a smaller source-held-out ROC-AUC range (0.0304) than random_forest (0.0616) across three held-out sources, one seed and one fitted model per fold. This is a descriptive observation, not evidence of general robustness. Metric-specific patterns differ: discrimination, threshold classification, and calibration should not be conflated.

## Limitations

The intervals are conditional on fixed fitted-model predictions and the observed held-out samples. They do not include uncertainty from model training, feature selection, hyperparameter selection, source selection, or dataset shift itself. Stratified cluster resampling preserves class representation and duplicate records, but it conditions on the observed prevalence and may not represent future-source prevalence uncertainty. No causal or clinical claim is made.
