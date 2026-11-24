# Data-coding report: the zero-as-missing scenario

Status: implemented in `load_uci_heart_sources(missing_value_policy="zero_as_missing")` (default).
The original behaviour remains available as `missing_value_policy="as_recorded"`. This is a
scenario justified by physiological validity, **not** a correction documented by the data source;
both policies are reported side by side in `results_comparison.md`.
Raw files under `data/raw/uci_heart_disease/` are unchanged (23/23 checksums verified).

## Rule applied (zero_as_missing)

| Feature | Rule | Everything else |
|---|---|---|
| `chol` (serum cholesterol, mg/dl) | value `0` → missing | unchanged |
| `trestbps` (resting blood pressure, mm Hg) | value `0` → missing | unchanged |

No other feature is recoded. Zeros are valid codes or values for `sex`, `restecg`
and the binary target, and were not touched. The recode happens in the loader,
after the duplicate hash is computed. The hash is always taken from the as-recorded features and
target, so duplicate-group identity, and with it every grouped split, is identical under both
policies (2 groups / 4 records, both within-source). This is what makes the policy comparison matched.

## Evidence and its limits

1. UCI `heart-disease.names` states that missing values are coded `-9`; the
   processed files use `?`. The raw 76-attribute files confirm that `?`/`-9`
   correspond to missing and that zeros are literal values. **The documentation
   is silent on zeros, so the rule is not documented by the source.**
2. The justification is domain validity: a serum cholesterol of 0 mg/dl or a
   resting systolic blood pressure of 0 mm Hg is not compatible with a living
   patient. After recoding, observed minima are chol 85–126 and trestbps 80–96,
   with no value implausibly small.
3. The pattern is source-structured: all 123 Switzerland cholesterol values are 0
   (a whole-column coding, not scattered measurement error), and Cleveland and
   Hungary contain no zero in either feature.

## Counts

| Source | Feature | Missing as recorded | Missing under zero_as_missing | Zeros recoded |
|---|---|---|---|---|
| Switzerland | chol | 0 | 123 (100%) | 123 |
| Long Beach VA | chol | 7 | 56 (28.0%) | 49 |
| Long Beach VA | trestbps | 56 | 57 (28.5%) | 1 |
| Cleveland, Hungary | chol, trestbps | unchanged | unchanged | 0 |

Complete records on the seven features: Cleveland 303 → 303; Hungary 269 → 269;
Switzerland 120 → **0**; Long Beach VA 140 → **102**. The complete-case sensitivity
population falls from 832 to 674 records (Cleveland 303, Hungary 269, Long Beach 102; Switzerland drops out entirely).

## Consequences

- Switzerland now contributes no observed cholesterol. Imputation gives its rows
  the training median, so cholesterol carries no Switzerland-specific information.
  Any cholesterol association is learned from Cleveland and Hungary only.
- The `distribution_shift` analysis in the original study already treated these zeros
  as missing for its own descriptive purposes; modelling, missingness, calibration, complete-case
  and reliability results did not.

## Remaining ambiguities

- The recode is a domain-validity judgement, not a documented source convention. The alternative
  (a serum cholesterol of 0 mg/dl as a real measurement) is not physiologically defensible, so
  as_recorded is kept only as a comparison.
- Zeros recoded to missing are then median-imputed in modelling; imputation
  cannot recover information and is a sensitivity concern for Long Beach
  (about 28% missing in `trestbps`, `chol`, `thalach`).
- Other implausible values (for example the cholesterol maxima of about 560–600)
  were not altered; no rule was justified for them.
