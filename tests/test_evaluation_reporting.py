from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from genrisk_research.evaluation_reporting import (
    calibration_intercept_slope,
    external_paired_analysis,
    reliability_label,
)
from genrisk_research.feature_associations import (
    auc_mann_whitney,
    odds_ratio_woolf,
    risk_difference_newcombe,
    standardized_difference,
)
from genrisk_research.source_generalization import SOURCE_HOLDOUT_FOLDS, source_holdout_partitions
from genrisk_research.uci_heart_disease import (
    DEVELOPMENT_SOURCES,
    FEATURES,
    TARGET,
    build_model_pipeline,
    classification_metrics,
    development_data,
    external_data,
    fit_model,
    load_uci_heart_sources,
    repeated_group_stratified_splits,
    results_root,
    run_study,
    stratified_group_bootstrap_ci,
)


def test_classification_metrics_hand_computed_example() -> None:
    y = [0, 0, 1, 1]
    p = [0.1, 0.6, 0.4, 0.9]  # predictions at 0.5: 0,1,0,1 -> TP=1 FP=1 TN=1 FN=1
    m = classification_metrics(y, p)
    assert m["roc_auc"] == 0.75
    assert m["accuracy"] == 0.5 and m["sensitivity"] == 0.5 and m["specificity"] == 0.5
    assert m["precision"] == 0.5 and m["f1_score"] == 0.5 and m["balanced_accuracy"] == 0.5
    assert m["brier_score"] == pytest.approx((0.01 + 0.36 + 0.36 + 0.01) / 4)


def test_undefined_precision_and_f1_are_none_not_zero() -> None:
    m = classification_metrics([0, 0, 1, 1], [0.1, 0.2, 0.3, 0.4])
    assert m["precision"] is None and m["f1_score"] is None and m["sensitivity"] == 0.0


def test_bootstrap_is_reproducible_and_seed_dependent() -> None:
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.1, 0.4, 0.6, 0.35, 0.7, 0.9])
    g = np.array(list("abcdef"))
    one = stratified_group_bootstrap_ci(y, p, g, n_resamples=50, seed=3)
    two = stratified_group_bootstrap_ci(y, p, g, n_resamples=50, seed=3)
    three = stratified_group_bootstrap_ci(y, p, g, n_resamples=50, seed=4)
    assert one == two and one != three


def test_bootstrap_of_constant_scores_has_hand_computable_interval() -> None:
    # Perfectly separated data: every stratified resample has AUC exactly 1.
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.8, 0.9])
    result = stratified_group_bootstrap_ci(y, p, np.array(list("abcd")), n_resamples=30, seed=1)
    assert result["intervals"]["roc_auc"] == {"lower": 1.0, "upper": 1.0}


def test_bootstrap_keeps_duplicate_groups_whole() -> None:
    y = np.array([0, 0, 1, 1])
    # group "a" holds two identical-score records; AUC bootstrap must never separate them
    p = np.array([0.2, 0.2, 0.8, 0.8])
    result = stratified_group_bootstrap_ci(y, p, np.array(["a", "a", "b", "b"]), n_resamples=20, seed=0)
    assert result["resamples_valid"] == 20


def test_calibration_slope_one_and_intercept_zero_for_perfectly_calibrated_logit() -> None:
    rng = np.random.default_rng(0)
    z = rng.normal(size=20000)
    y = rng.binomial(1, 1 / (1 + np.exp(-z)))
    cal = calibration_intercept_slope(y, 1 / (1 + np.exp(-z)))
    assert abs(cal["intercept"]) < 0.06 and abs(cal["slope"] - 1) < 0.06


def test_calibration_detects_overconfidence() -> None:
    rng = np.random.default_rng(1)
    z = rng.normal(size=20000)
    y = rng.binomial(1, 1 / (1 + np.exp(-z)))
    assert calibration_intercept_slope(y, 1 / (1 + np.exp(-2 * z)))["slope"] < 0.7


def test_feature_association_helpers_hand_computed() -> None:
    assert auc_mann_whitney(np.array([3.0, 4.0]), np.array([1.0, 2.0])) == 1.0
    assert auc_mann_whitney(np.array([1.0, 2.0]), np.array([1.0, 2.0])) == 0.5
    assert standardized_difference(np.array([2.0, 4.0]), np.array([0.0, 2.0])) == pytest.approx(2 / np.sqrt(2))
    rd = risk_difference_newcombe(8, 10, 2, 10)
    assert rd["risk_difference"] == pytest.approx(0.6) and rd["lower"] < 0.6 < rd["upper"]
    assert odds_ratio_woolf(8, 2, 2, 8)["odds_ratio"] == pytest.approx(16.0)
    assert odds_ratio_woolf(5, 0, 2, 8)["continuity_correction_applied"] is True


def test_reliability_labels() -> None:
    assert (reliability_label(8), reliability_label(60), reliability_label(150)) == ("not_reliable", "limited", "adequate")


def test_target_harmonisation_is_binary_from_any_positive_grade() -> None:
    raw = load_uci_heart_sources()
    assert set(raw[TARGET]) == {0, 1}
    assert raw.groupby("source")[TARGET].sum().to_dict() == {"Cleveland": 139, "Hungary": 106, "Long Beach VA": 149, "Switzerland": 115}


def test_long_beach_never_enters_development_or_any_loso_fold() -> None:
    data = load_uci_heart_sources()
    assert "Long Beach VA" not in set(development_data(data)["source"])
    for train, test in source_holdout_partitions(data).values():
        assert "Long Beach VA" not in set(train["source"]) | set(test["source"])
    assert {held for _, held in SOURCE_HOLDOUT_FOLDS.values()} == set(DEVELOPMENT_SOURCES)


def test_preprocessing_statistics_come_from_training_rows_only() -> None:
    data = load_uci_heart_sources()
    dev, ext = development_data(data), external_data(data)
    model = fit_model("logistic_regression", dev)
    num = model.named_steps["preprocess"].transformers_[0][1]
    expected_median = dev["age"].median()
    assert num.named_steps["imputer"].statistics_[0] == pytest.approx(expected_median)
    # scaler mean equals the development (training) mean of imputed age, not the pooled-with-Long-Beach mean
    pooled_mean = pd.concat([dev, ext])["age"].mean()
    assert num.named_steps["scaler"].mean_[0] == pytest.approx(dev["age"].mean())
    assert abs(num.named_steps["scaler"].mean_[0] - pooled_mean) > 1e-6
    cat = model.named_steps["preprocess"].transformers_[1][1]
    unseen = pd.DataFrame({"sex": [9.0], "cp": [9.0], "restecg": [9.0]})
    assert cat.named_steps["onehot"].transform(cat.named_steps["imputer"].transform(unseen)).sum() == 0


def test_fitted_model_is_independent_of_long_beach_labels() -> None:
    data = load_uci_heart_sources()
    dev, ext = development_data(data), external_data(data)
    flipped = ext.copy(); flipped[TARGET] = 1 - flipped[TARGET]
    p1 = fit_model("random_forest", dev).predict_proba(ext[list(FEATURES)])[:, 1]
    p2 = fit_model("random_forest", development_data(pd.concat([dev, flipped]))).predict_proba(ext[list(FEATURES)])[:, 1]
    assert np.array_equal(p1, p2)  # development_data() filters Long Beach out entirely


def test_duplicate_groups_never_cross_splits_or_development_external_boundary() -> None:
    data = load_uci_heart_sources()
    dev, ext = development_data(data), external_data(data)
    assert set(dev["duplicate_group"]).isdisjoint(ext["duplicate_group"])
    for _, tr, te in repeated_group_stratified_splits(dev, seeds=range(10)):
        assert set(dev.iloc[tr]["duplicate_group"]).isdisjoint(dev.iloc[te]["duplicate_group"])


def test_external_paired_analysis_uses_identical_records_and_is_reproducible() -> None:
    rng = np.random.default_rng(5)
    n = 60
    y = rng.binomial(1, 0.6, n)
    base = pd.DataFrame({"experiment": "B_external_va", "record_id": [f"r{i}" for i in range(n)],
                         "duplicate_group": [f"g{i}" for i in range(n)], "true_target": y})
    frames = []
    for model, noise in (("logistic_regression", 0.8), ("random_forest", 1.2)):
        f = base.copy(); f["model"] = model
        f["predicted_probability"] = 1 / (1 + np.exp(-(y - 0.5 + rng.normal(0, noise, n))))
        frames.append(f)
    preds = pd.concat(frames, ignore_index=True)
    a = external_paired_analysis(preds, 0.5, n_resamples=100, seed=1)
    b = external_paired_analysis(preds, 0.5, n_resamples=100, seed=1)
    assert a == b
    d = a["paired_differences_lr_minus_rf"]["auc_diff"]
    assert d["lower"] <= d["observed"] + 0.2 and d["valid_resamples"] == 100
    assert a["per_model"]["logistic_regression"]["brier_constant_development_prevalence"] == pytest.approx(
        np.mean((y - 0.5) ** 2))


def test_zero_as_missing_run_is_reproducible_and_never_writes_to_original_results(tmp_path) -> None:
    first = run_study(output_dir=tmp_path / "a", seeds=(0, 1), bootstrap_resamples=20)
    second = run_study(output_dir=tmp_path / "b", seeds=(0, 1), bootstrap_resamples=20)
    assert first["metrics"] == second["metrics"]
    assert first["metadata"]["missing_value_policy"] == "zero_as_missing"
    with pytest.raises(ValueError):
        run_study(output_dir=results_root().parent / "uci_heart_disease", seeds=(0,), bootstrap_resamples=5)
