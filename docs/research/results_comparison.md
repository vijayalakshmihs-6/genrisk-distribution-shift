# Results: as-recorded versus zero-as-missing (matched comparison)

Two missing-value policies are compared:

- **as_recorded**: zero `chol` and `trestbps` are kept as measurements (the original study).
- **zero_as_missing**: those zeros are set to missing before preprocessing.

The UCI documentation does not state that zero means missing, so this is a scenario rooted in
physiological validity, not a documented correction (see `data_correction_report.md`).

## What is matched

Duplicate-group identity is the hash of the **as-recorded** features and target, so it is the same
under both policies. Consequently, for Design A (all 10 seeds) and Design B the test records,
labels, seeds, groups, models, hyperparameters and 0.5 threshold are identical; this is asserted in
`policy_comparison/matched_policy_comparison.json` and in the tests. The only difference is the
treatment of the zeros. LOSO folds are defined by source, so membership is identical by construction.

Sources of output (all under `results/`):

| Label | Directory |
|---|---|
| Original study (as recorded) | `uci_heart_disease/` (preserved, never modified) |
| as_recorded rerun with the extended metrics | `uci_heart_disease_as_recorded_rerun/` |
| zero_as_missing | `uci_heart_disease_zero_as_missing/` |

The as_recorded rerun reproduces the original predictions and metrics to within 1.5e-13 (floating-point
noise in the Logistic Regression fits; Random Forest and all predicted classes are identical).
An earlier version of this project reported a Design A improvement for Logistic Regression; that
comparison used different test folds (the group hash had been computed after recoding) and is
withdrawn.

## Design A: repeated grouped hold-out, pooled Cleveland+Hungary+Switzerland (10 seeds, 143–144 test records each)

Mean over seeds. "Higher in" counts seeds where the zero_as_missing value is higher. The SD is of the
10 paired differences; folds overlap across seeds, so it is dispersion, not a confidence interval.

| Model | Metric | as_recorded | zero_as_missing | Paired difference (SD) | Higher in |
|---|---|---|---|---|---|
| LR | ROC-AUC | 0.8646 | 0.8609 | −0.0037 (0.0111) | 4/10 |
| LR | PR-AUC | 0.8669 | 0.8461 | −0.0207 (0.0193) | 1/10 |
| LR | Balanced accuracy | 0.8011 | 0.7928 | −0.0083 (0.0219) | 4/10 |
| LR | Sensitivity | 0.7772 | 0.7773 | +0.0001 (0.0356) | 3/10 |
| LR | Specificity | 0.8249 | 0.8083 | −0.0166 (0.0216) | 1/10 |
| LR | Brier | 0.1501 | 0.1511 | +0.0010 (0.0054) | 8/10 |
| RF | ROC-AUC | 0.8589 | 0.8517 | −0.0071 (0.0063) | 1/10 |
| RF | PR-AUC | 0.8571 | 0.8537 | −0.0034 (0.0092) | 4/10 |
| RF | Balanced accuracy | 0.7808 | 0.7661 | −0.0147 (0.0156) | 1/10 |
| RF | Sensitivity | 0.7454 | 0.7443 | −0.0011 (0.0317) | 3/10 |
| RF | Specificity | 0.8162 | 0.7878 | −0.0284 (0.0236) | 1/10 |
| RF | Brier | 0.1539 | 0.1586 | +0.0048 (0.0033) | 10/10 |

Under matched splits the zero handling has a small effect on Design A: ROC-AUC moves by less than
0.01 for both models, and the changes in the Logistic Regression ROC-AUC, sensitivity and Brier score
are within the seed-to-seed spread. For Random Forest the direction is consistent (lower AUC, lower
specificity and higher Brier in nearly every seed), but the size is small.

Other zero_as_missing Design A means: LR accuracy 0.792, precision 0.804, F1 0.789; RF accuracy 0.766,
precision 0.782, F1 0.761. The original run did not compute accuracy, precision or F1.

### Design A with and without Switzerland (zero_as_missing, same folds)

| Model | ROC-AUC, all three sources | ROC-AUC, Cleveland+Hungary test records only |
|---|---|---|
| LR | 0.861 | 0.846 |
| RF | 0.852 | 0.829 |

Test records overlap across seeds: 355 of the 484 distinct records that ever appear in a test fold
appear in two or more test folds (mean pairwise Jaccard 0.21). Switzerland has a median of one
non-event per test fold; its source-level metrics are `not_reliable` (LR ROC-AUC 0.88 with SD 0.14
across seeds). Cleveland (median 28 minority-class records per fold) and Hungary (24) are also below
the 50-record threshold and are labelled `not_reliable`; read them as descriptive.

## Design B: pooled development model on Long Beach VA (n = 200; 51 non-events, 149 events)

One fitted model per type per policy. Intervals are percentile bootstrap of the 200 test patients
(2000 resamples, duplicate groups as clusters) and cover test-sample uncertainty only.

| Model | Metric | as_recorded | zero_as_missing |
|---|---|---|---|
| LR | ROC-AUC [95%] | 0.6668 [0.570, 0.756] | 0.6884 [0.590, 0.771] |
| LR | Brier | 0.1851 | 0.1774 |
| LR | Balanced accuracy | 0.629 | 0.609 |
| LR | Sensitivity / specificity | 0.866 / 0.392 | 0.846 / 0.373 |
| RF | ROC-AUC [95%] | 0.6556 [0.548, 0.743] | 0.6847 [0.583, 0.766] |
| RF | Brier | 0.1770 | 0.1720 |
| RF | Balanced accuracy | 0.646 | 0.616 |
| RF | Sensitivity / specificity | 0.899 / 0.392 | 0.899 / 0.333 |

zero_as_missing, other metrics: LR accuracy 0.725, precision 0.798, F1 0.821, PR-AUC 0.826; RF accuracy
0.755, precision 0.798, F1 0.845, PR-AUC 0.847. The intervals for the two policies overlap almost
entirely; the AUC shift (+0.02 to +0.03) is small relative to the test-sample uncertainty.

### Calibration on Long Beach (95% bootstrap intervals)

Intercept is calibration-in-the-large with the slope fixed at 1; slope is from a logistic regression of
the outcome on the logit of the predicted probability. Both are estimated from the same 200 patients.

| Model | Policy | Intercept | Slope |
|---|---|---|---|
| LR | zero_as_missing | 0.180 [−0.043, 0.405] | 0.553 [0.294, 0.833] |
| RF | zero_as_missing | 0.139 [−0.055, 0.328] | 0.601 [0.343, 0.926] |
| LR | as_recorded (point estimates) | 0.188 | 0.498 |
| RF | as_recorded (point estimates) | 0.124 | 0.464 |

Slopes are well below 1 under both policies (predicted risks are too extreme for this hospital). The
Brier scores 0.177 (LR) and 0.172 (RF) are lower than a constant at the development prevalence
(0.250) and numerically lower than a constant at the Long Beach prevalence (0.190, an oracle reference
that uses the held-out labels and is not a deployable baseline). No interval was computed for the
comparison against the oracle constant, so it is not described as a significant difference.

Paired comparison on the same 200 patients (LR − RF, zero_as_missing, paired bootstrap 95%): ROC-AUC
+0.004 [−0.049, 0.058]; Brier +0.005 [−0.010, 0.021]; balanced accuracy −0.007 [−0.057, 0.042]. The data
do not distinguish the two models on this hospital.

## LOSO: train on two development sources, test on the third (one seed, one fitted model per fold)

| Held-out source (n) | Model | ROC-AUC as_recorded → zero_as_missing | Brier as_recorded → zero_as_missing |
|---|---|---|---|
| Cleveland (303) | LR | 0.8287 → 0.8478 | 0.1687 → 0.1590 |
| Cleveland (303) | RF | 0.8116 → 0.8053 | 0.1774 → 0.1815 |
| Hungary (294) | LR | 0.8244 → 0.8437 | 0.1809 → 0.1971 |
| Hungary (294) | RF | 0.8269 → 0.8265 | 0.1772 → 0.1869 |
| Switzerland (123) | LR | 0.8174 → 0.8174 | 0.3021 → 0.1428 |
| Switzerland (123) | RF | 0.7804 → 0.8668 | 0.2160 → 0.1624 |
| Mean of three folds | LR | 0.8235 → 0.8363 | 0.2173 → 0.1663 |
| Mean of three folds | RF | 0.8063 → 0.8329 | 0.1902 → 0.1769 |

The original LOSO figures (0.8235, 0.8063) are verified as the as_recorded result. They are means of
three fold AUCs, not pooled AUCs, and the Switzerland fold has 8 non-events, so it is not a reliable
estimate (the large RF change there, 0.780 → 0.867, should not be interpreted). Long Beach is in no LOSO
fold. The two models are similar under zero_as_missing (0.836 vs 0.833); with three folds and one seed
no model ranking is supported.

## Missingness and complete cases

Complete records on the seven features: Cleveland 303 → 303; Hungary 269 → 269; Switzerland 120 → 0;
Long Beach VA 140 → 102. The complete-case sensitivity population falls from 832 to 674 records. The
original distribution-shift analysis already treated the zeros as missing for its own descriptive
tables, so those tables do not change.

## What the evidence supports

- **Holds under both policies**: discrimination on the held-out hospital (ROC-AUC about 0.66–0.69) is
  far below pooled random-split discrimination (about 0.85–0.86), and LOSO falls in between (about
  0.81–0.84). Calibration on Long Beach is poor under both (slope about 0.5–0.6). The two models are
  not distinguishable on Long Beach.
- **Changes**: Design B and LOSO ROC-AUC and Brier values move modestly under zero_as_missing; Design A
  hardly moves. Statements that Logistic Regression outperforms Random Forest in source-held-out
  testing are not supported (0.836 vs 0.833).
- **Not established**: that the drop on Long Beach is caused by covariate, prevalence or concept shift.
  Prevalence (0.745 vs 0.50), missingness (28% of Long Beach `trestbps`/`chol`, 26.5% of `thalach`,
  imputed), referral and labelling processes, and the feature selection are confounded. The
  analysis describes performance differences; it does not estimate the causal effect of any shift.
