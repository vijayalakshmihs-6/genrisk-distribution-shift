# Statistical limitations

1. **Overlapping hold-out folds.** The ten Design A test folds overlap (355 of 484 covered
   records appear in at least two). Seed-to-seed SD is dispersion of one procedure; it is
   not a confidence interval or standard error, and ten seeds are not ten independent
   experiments.
2. **Switzerland.** 115 of 123 records are events; only 8 non-events. Its source-level
   specificity, balanced accuracy and AUC are unreliable. It also has 100% missing
   cholesterol under zero_as_missing. Pooled metrics partly reflect predicting a
   source's high prevalence; they are reported with and without Switzerland.
3. **One external source.** Design B has a single hospital (n=200, 51 non-events). Bootstrap
   intervals reflect resampling of that test set for two fitted models. They exclude
   training-set variability, hyperparameter/model choice, and hospital-to-hospital
   variability; nothing here estimates how a model behaves at a new hospital in general.
4. **Paired comparison.** The paired bootstrap is appropriate for asking whether two
   models differ on these same 200 patients; it does not generalise to other hospitals.
5. **Calibration.** Intercept and slope are estimated from 200 patients (51 non-events);
   slope intervals are wide. Design A calibration values are per-seed and descriptive.
   Brier comparison against the oracle prevalence uses held-out labels and is not a
   deployable baseline.
6. **Duplicates.** Only two duplicate groups (four records) exist, both within-source.
   Grouping prevents leakage and the cluster bootstrap is correct but has
   negligible practical influence here.
7. **Missingness and imputation.** Median/mode imputation is used and is not a missing-data
   solution; Long Beach has 28% missing `trestbps`, `chol` and 26.5% `thalach`. Missingness
   may be informative and source-specific. No multiple imputation was attempted.
8. **Zero-as-missing** rests on domain validity, not source documentation. The policy comparison is
   matched (identical test records, seeds and groups), so it isolates the effect of the policy for
   these data and models; it does not show which representation is closer to the truth.
9. **Feature selection** used availability from all four sources including Long Beach, with no
   pre-specified rule; Long Beach is therefore not completely untouched.
10. **Fixed configurations.** No tuning, one threshold (0.5), one RF seed in B and LOSO.
    LOSO has three folds with different training pools.
11. **Reproducibility.** Random-split outputs depend on scikit-learn 1.5.2 fold generation.
12. **Associations (Phase 6).** Complete-case, univariable, uncorrected for multiple
    comparisons, per source. Differences between sources do not prove concept
    shift: populations, measurement and referral differ. Switzerland categorical estimates are
    `not_reliable` and numeric ones are not produced.
13. **Clinical.** Nothing here is a clinical claim, causal claim, or evidence of utility.
