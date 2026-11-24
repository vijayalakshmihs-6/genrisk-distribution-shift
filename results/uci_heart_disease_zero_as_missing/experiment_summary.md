# UCI Heart Disease experiment summary

Experiment A is the repeated grouped-stratified development-source baseline. Experiment B is the source-held-out Long Beach VA evaluation.

## Experiment A: mean +/- standard deviation

| Model | ROC-AUC | PR-AUC | Balanced accuracy | Sensitivity | Specificity | Brier score |
|---|---:|---:|---:|---:|---:|---:|
| logistic_regression | 0.8609 +/- 0.0301 | 0.8461 +/- 0.0379 | 0.7928 +/- 0.0391 | 0.7773 +/- 0.0629 | 0.8083 +/- 0.0467 | 0.1511 +/- 0.0200 |
| random_forest | 0.8517 +/- 0.0262 | 0.8537 +/- 0.0305 | 0.7661 +/- 0.0268 | 0.7443 +/- 0.0498 | 0.7878 +/- 0.0485 | 0.1586 +/- 0.0149 |

## Experiment B: Long Beach VA

| Model | Class counts | ROC-AUC | PR-AUC | Balanced accuracy | Sensitivity | Specificity | Brier score |
|---|---|---:|---:|---:|---:|---:|---:|
| logistic_regression | {'0': 51, '1': 149} | 0.6884 | 0.8263 | 0.6091 | 0.8456 | 0.3725 | 0.1774 |
| random_forest | {'0': 51, '1': 149} | 0.6847 | 0.8474 | 0.6163 | 0.8993 | 0.3333 | 0.1720 |

Bootstrap confidence intervals and invalid replicate counts are recorded in `confidence_intervals.json`.
