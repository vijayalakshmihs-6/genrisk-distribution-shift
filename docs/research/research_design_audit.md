# Research-design audit and status of findings

Repository inspected: `vijayalakshmihs-6/genrisk-distribution-shift`, commit
`c980dcb5df043f0d1eb3e9e0ea67ceac79706ad5`. No history was changed; all work is
uncommitted in the working tree.

## Findings from the methodological audit and their status

| Finding | Status |
|---|---|
| Zero-coded `chol`/`trestbps` treated as measurements | **Addressed as a zero-as-missing scenario** (not a documented source convention); both policies are reported (see data_correction_report.md) |
| Leave-one-source-out figures (0.8235 / 0.8063) had no visible implementation | **Resolved**: implementation exists in c980dcb (`source_generalization.py`), reproduces exactly, Long Beach never enters any fold. Re-run under zero_as_missing; original figures preserved and verified as the as_recorded result |
| Seven-feature set described as "explicitly documented" | **Wording corrected**; selection process documented below |
| Feature selection used availability across all four sources, including Long Beach | **Documented as a limitation**; not reversible |
| SD across overlapping seeds read as uncertainty | **Addressed**: labelled as dispersion, overlap quantified |
| Switzerland source-level metrics presented alongside others | **Addressed**: labelled `not_reliable`; pooled results reported with and without Switzerland |
| Long Beach intervals conditional on one fitted model | **Documented**; paired bootstrap added for the LR–RF comparison |
| No calibration intercept/slope; Brier baselines | **Added**, including an explicitly labelled oracle baseline |
| Cluster bootstrap overstated | **Qualified**: only 2 duplicate groups exist; effect is negligible |
| Hard-coded interpretation text in generated reports | **Addressed** in the generators: the diagnostics and robustness report sentences are now computed from the saved results. The original reports are preserved unmodified and still contain the original text |
| Per-source feature–outcome associations | **Added** descriptively (Phase 6) |
| Duplicate-group hash computed after recoding changed Design A folds | **Fixed**: the hash uses the as-recorded values, so splits are identical under both policies; asserted by tests |
| `scipy` imported but not declared | **Fixed**: `scipy==1.13.1` pinned in `requirements.txt` and recorded in run metadata |

## Feature-selection process (honest account)

The seven features were chosen by inspecting how many records had each of the
13 commonly used attributes in the four source files. Raw missingness of the
excluded candidates (percent of source records, `?` values):

| Feature | Cleveland | Hungary | Switzerland | Long Beach VA |
|---|---|---|---|---|
| fbs | 0.0 | 2.7 | 61.0 | 3.5 |
| exang | 0.0 | 0.3 | 0.8 | 26.5 |
| oldpeak | 0.0 | 0.0 | 4.9 | 28.0 |
| slope | 0.0 | 64.6 | 13.8 | 51.0 |
| ca | 1.3 | 99.0 | 95.9 | 99.0 |
| thal | 0.7 | 90.5 | 42.3 | 83.0 |

The exact selection rule cannot be reconstructed from the repository. It was
not pre-specified, and it was not applied transparently: by availability alone
`exang` (0.3-0.8% missing in the development sources, 26.5% in Long Beach) is as
available as `thalach` (same figures) yet was excluded, and `fbs` is
well observed in three of four sources (61% missing only in Switzerland). The selection looked at
Long Beach availability. The study therefore **cannot claim a completely
untouched external source**: Long Beach labels and predictions were not used for
fitting, but its feature availability shaped the feature set.
After correction the seven features remain usable but are weaker than before
for Switzerland (no cholesterol). The set was **not changed**, to keep the
zero_as_missing results comparable with the original ones; a revised set would be a
separate sensitivity analysis and is listed as next work.
