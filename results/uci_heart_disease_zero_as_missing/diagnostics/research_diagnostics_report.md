# Phase 2 diagnostic investigation: UCI Heart Disease

## Summary of the first study

The primary study (missing-value policy `zero_as_missing`) found mean random-split ROC-AUC of 0.8609 for Logistic Regression and 0.8517 for Random Forest, versus 0.6884 and 0.6847 on the held-out Long Beach VA source. This phase investigates descriptive explanations without changing the protocol or results.

## Feature distribution shift

The machine-readable distribution comparisons are in `distribution_shift.json`. Numeric summaries include means, standard deviations, medians, interquartile ranges, and standardized mean differences. Categorical summaries include proportions, absolute differences, and Jensen-Shannon divergence.

The largest standardized differences and categorical divergences should be interpreted as source-associated distribution differences, not causal explanations. Source is not used as a model feature.


| Numeric feature | VA versus pooled-development SMD |
|---|---:|
| age | 0.8746 |
| trestbps | 0.1566 |
| chol | -0.1611 |
| thalach | -0.7438 |

| Categorical feature | VA versus pooled-development JS divergence |
|---|---:|
| sex | 0.0872 |
| cp | 0.0377 |
| restecg | 0.1104 |
## Missingness differences

Missingness counts, percentages, complete-record percentages, and missingness patterns are in `missingness_analysis.json`. The analysis identifies whether VA missingness differs from pooled development missingness, but cannot establish that missingness caused performance deterioration.


Largest absolute VA versus pooled-development missingness differences:

| Feature | Difference in missingness percentage points |
|---|---:|
| trestbps | 28.08 |
| thalach | 26.22 |
| chol | 7.72 |
## Source-specific performance

Source-specific Experiment A results use the existing repeated-split predictions. Because records appear in multiple repeated test splits, these descriptive rows are not independent observations. The small Switzerland source should not be treated as conclusive.


| Source | Model | Unique records | Class counts | ROC-AUC | PR-AUC | Brier |
|---|---|---:|---|---:|---:|---:|
| Cleveland | logistic_regression | 210 | {'0': 315, '1': 302} | 0.8714 | 0.8590 | 0.1442 |
| Cleveland | random_forest | 210 | {'0': 315, '1': 302} | 0.8258 | 0.8234 | 0.1710 |
| Hungary | logistic_regression | 201 | {'0': 387, '1': 245} | 0.8240 | 0.7188 | 0.1728 |
| Hungary | random_forest | 201 | {'0': 387, '1': 245} | 0.8262 | 0.7441 | 0.1671 |
| Switzerland | logistic_regression | 73 | {'0': 11, '1': 173} | 0.8660 | 0.9904 | 0.0997 |
| Switzerland | random_forest | 73 | {'0': 11, '1': 173} | 0.8182 | 0.9873 | 0.0878 |
## Reliability analysis

Saved probability distributions, ROC/PR metrics, calibration bins, Brier scores, prevalence-only Brier references, and prevalence PR baselines are in `reliability_analysis.json`. VA prevalence is 74.5%, so a prevalence-only Brier reference is 0.1900 and the PR baseline is 0.7450. These baselines make the high VA PR-AUC values less informative than they appear without prevalence context.

| Model | VA ROC-AUC | VA PR-AUC | VA Brier | VA prevalence-only Brier |
|---|---:|---:|---:|---:|
| logistic_regression | 0.6884 | 0.8263 | 0.1774 | 0.1900 |
| random_forest | 0.6847 | 0.8474 | 0.1720 | 0.1900 |

## Complete-case sensitivity analysis

The complete-case sensitivity analysis retained 674 of 920 records and excluded 246 records only for this sensitivity analysis. The primary imputation-based study was not changed, and VA was not used to select a preferred approach.


| Model | Complete-case VA records | Class counts | ROC-AUC | PR-AUC | Balanced accuracy | Brier |
|---|---:|---|---:|---:|---:|---:|
| logistic_regression | 102 | {'0': 23, '1': 79} | 0.7105 | 0.8437 | 0.6450 | 0.1568 |
| random_forest | 102 | {'0': 23, '1': 79} | 0.7113 | 0.8675 | 0.7138 | 0.1468 |
## What the evidence supports

The results support that the held-out VA source differs in feature distributions and missingness patterns from development sources, and that external discrimination and threshold performance are lower than the random development-source benchmark. Reliability and prevalence-aware baselines must be considered when interpreting VA PR-AUC and Brier scores.

## What remains uncertain

Source, population, measurement, missingness, and label processes are confounded. These diagnostics cannot identify which factor caused deterioration. The small VA sample and small Switzerland source also produce unstable subgroup estimates.

## Limitations

The dataset is historical, the target is observed disease status rather than prospective risk, and duplicate records reduce effective sample size. Complete-case results change the analysis population and are sensitivity evidence only. No clinical validity claim is made.

## Follow-up hypotheses

1. Source-level feature and missingness shifts jointly explain a material portion of the external reliability deterioration.
2. Calibration degradation under source shift is more pronounced than ranking degradation for at least one classical model.
3. Source-aware, leakage-safe missingness handling may improve cross-source reliability, but this requires a separately pre-registered experiment and must not use VA for selection.
