# Experimental protocol

Two policies are run. `zero_as_missing` writes to `results/uci_heart_disease_zero_as_missing/` and
`as_recorded` (rerun with the extended metrics) to `results/uci_heart_disease_as_recorded_rerun/`.
Original results in `results/uci_heart_disease/` are preserved and untouched; the code refuses to
write there.

## Data and target
UCI Heart Disease, four sources (Cleveland 303, Hungary 294, Switzerland 123,
Long Beach VA 200; 920 records). Target: 0 → 0, 1–4 → 1. Features: `age`, `sex`,
`cp`, `trestbps`, `chol`, `restecg`, `thalach`. Under `zero_as_missing`, zero `chol`/`trestbps` →
missing; under `as_recorded` they are kept (see data_correction_report.md). Prevalence: Cleveland 0.459, Hungary 0.361,
Switzerland 0.935 (8 non-events), Long Beach VA 0.745; development pool 0.500.

## Designs
- **Design A, repeated grouped stratified hold-out**, pooled Cleveland+Hungary+
  Switzerland. For seeds 0–9, the first fold of a 5-fold `StratifiedGroupKFold`
  (about 143–144 test records). Folds overlap across seeds (355 of 484 test-covered
  records appear in two or more test folds; mean pairwise Jaccard 0.21). Duplicate
  groups never cross partitions (0 crossings). Group identity is the SHA-256 of the as-recorded
  features and target, so it and every split are identical under both policies; this makes the
  policy comparison matched.
- **Design B, external source**: models fitted once on all 720 development
  records, evaluated on Long Beach VA (200 records: 51 non-events, 149 events).
  Long Beach is excluded from every fitting stage including imputation and scaling;
  no duplicate group is shared with development.
- **LOSO (internal-external)**: train on two of Cleveland/Hungary/Switzerland, test
  on the third. Long Beach is in no fold.

## Models and preprocessing (unchanged from the original study)
Logistic Regression (lbfgs, max_iter 2000) and Random Forest (300 trees),
unweighted, no tuning, threshold 0.5. Numeric median imputation; categorical
mode imputation and one-hot encoding (`handle_unknown="ignore"`); standard scaling
for LR only; everything fitted on the training rows inside a pipeline. RF seed =
split seed in Design A, 42 in Design B and LOSO.

## Metrics
ROC-AUC, PR-AUC, balanced accuracy, accuracy, sensitivity, specificity, precision,
F1, Brier, log loss. Precision is undefined without predicted positives; F1 also
needs an actual positive; undefined values are `None` and are not counted as zero.

## Uncertainty
- Design B: stratified duplicate-group percentile bootstrap, 2000 resamples, of the
  test set for the fixed fitted models. Covers test-sample uncertainty only; not
  training-set, model-selection or between-hospital uncertainty.
- Paired bootstrap for LR − RF on identical Long Beach patients (same caveat).
- Design A: mean and SD across seeds are descriptive dispersion, not confidence
  intervals.
- Calibration intercept (slope fixed at 1) and slope from logistic recalibration,
  with bootstrap intervals for Design B only; Design A values are per-seed and
  descriptive.

## Reproducibility
Pinned versions: numpy 1.26.4, pandas 2.2.3, scikit-learn 1.5.2, scipy 1.13.1, Python 3.12.
`StratifiedGroupKFold` membership differs in scikit-learn 1.9.1: random-split
numbers reproduce only under the pinned versions (LOSO fold metrics reproduce in
both). Run from the repository root with `PYTHONPATH=src`:

```
python -m genrisk_research.uci_heart_disease
python -m genrisk_research.uci_heart_diagnostics
python -m genrisk_research.source_generalization
python -m genrisk_research.distribution_shift
python -m genrisk_research.robustness_analysis
python -c "from genrisk_research.uci_heart_disease import run_study; run_study(missing_value_policy='as_recorded')"
python -m genrisk_research.evaluation_reporting   # also writes policy_comparison/ (needs both runs)
python -m genrisk_research.feature_associations
python -m pytest -q
```
Raw-data checksums: `cd data/raw/uci_heart_disease && sha256sum -c checksums.sha256`.
