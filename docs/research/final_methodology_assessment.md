# Final methodology assessment

## 1. What has been demonstrated
Under these four UCI cohorts, seven features and two untuned classical models, discrimination on a
held-out hospital (Long Beach VA, ROC-AUC about 0.67–0.69, 95% test-sample interval roughly
0.57–0.77) is much lower than on random grouped hold-out within the development pool (about
0.85–0.86). Leave-one-source-out sits between (about 0.81–0.84). Predictions on Long Beach are too
extreme (calibration slope about 0.5–0.6) and prevalence differs sharply (0.745 vs 0.50). This
pattern holds under both missing-value policies. LR and RF are not distinguishable on Long Beach
(zero_as_missing paired ROC-AUC difference +0.004, interval −0.049 to +0.058). These are statements
about performance in these data, not about the cause of the differences.

## 2. What remains uncertain
Why performance drops. Prevalence, covariate and missingness differences (28% of Long Beach
`trestbps` and `chol`, 26.5% of `thalach`, all imputed), labelling and referral processes, and the
feature selection are confounded. Whether the result applies to any other hospital. Whether two
models and one threshold represent classical ML.

## 3. Robust to the missing-value policy
The existence and approximate size of the external-versus-random gap; no model difference on Long
Beach; the unreliability of Switzerland metrics; the two duplicate groups. Under matched splits,
Design A moves by less than 0.01 ROC-AUC between policies.

## 4. Claims to withdraw
- LR beats RF in source-held-out testing (0.8235 vs 0.8063) as a current finding.
- That recoding zeros improves Design A performance (an earlier comparison used different folds).
- Any claim of a fully untouched external source or a pre-specified feature set.
- Seed SD as a confidence interval; between-hospital uncertainty from one external hospital.
- Any statement of proven concept shift, causal effect of distribution shift, or clinical usefulness.

## 5. Overlap with Bagale and related work
The Bagale technical report uses the same four cohorts and is the closest prior art; this study is a
methodological variation or incremental extension of that kind of source-wise evaluation, adding a
matched missing-value sensitivity analysis, audited preprocessing and uncertainty reporting. No
broader literature comparison was completed here, so no novelty claim can be made.

## 6. Defensible contribution
A transparent, reproducible case study of how source-held-out evaluation, missing-value handling and
undisclosed selection steps affect reported performance, with tests and a matched sensitivity
analysis. It is a careful replication and extension, not a new finding about distribution shift.

## 7. Is the dataset sufficient?
Not for strong claims. One external source (51 non-events), one development source (Switzerland) with 8
non-events and no cholesterol, three development sources of differing prevalence, and many missing
values limit inference to descriptive statements.

## 8. Is another dataset necessary?
For anything beyond a case study, yes: additional independent hospitals or time-split cohorts with a
common feature definition would be needed to estimate between-source variability.

## 9. Most valuable next step
Pre-specify a feature set and a missing-data rule, then run (a) a source-wise evaluation with every
source held out in turn including Long Beach and (b) a prevalence-aware analysis (recalibrating
intercept and slope on a small target sample) to separate calibration shift from loss of
discrimination; replicate on at least one non-UCI multi-site cohort.

## Suitability for reporting
Suitable as a transparent undergraduate methodological case study or portfolio project with the
limitations above stated. Not suitable as evidence of new distribution-shift findings or of any
clinical statement.
