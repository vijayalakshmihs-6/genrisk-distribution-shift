from __future__ import annotations

import numpy as np
import pandas as pd

from genrisk_research.uci_heart_disease import (
    CATEGORICAL_FEATURES,
    DEVELOPMENT_SOURCES,
    FEATURES,
    METRIC_NAMES,
    TARGET,
    build_model_pipeline,
    classification_metrics,
    development_data,
    duplicate_audit,
    external_data,
    load_uci_heart_sources,
    repeated_group_stratified_splits,
    stratified_group_bootstrap_ci,
)


def test_dataset_schema_target_mapping_and_source_counts() -> None:
    data = load_uci_heart_sources()
    assert tuple(FEATURES) == ("age", "sex", "cp", "trestbps", "chol", "restecg", "thalach")
    assert data.groupby("source").size().to_dict() == {
        "Cleveland": 303,
        "Hungary": 294,
        "Long Beach VA": 200,
        "Switzerland": 123,
    }
    assert set(data[TARGET].unique()) == {0, 1}
    assert data[TARGET].isna().sum() == 0


def test_duplicate_audit_retains_records_and_finds_internal_duplicates() -> None:
    data = load_uci_heart_sources()
    audit = duplicate_audit(data)
    assert audit["record_count"] == 920
    assert audit["duplicate_group_count"] == 2
    assert audit["duplicate_record_count"] == 4
    assert audit["within_source_duplicate_groups"] == 2
    assert audit["cross_source_duplicate_groups"] == 0


def test_experiment_a_keeps_duplicate_groups_together() -> None:
    development = development_data(load_uci_heart_sources())
    for _, train_index, test_index in repeated_group_stratified_splits(development, seeds=(1, 2, 3)):
        train_groups = set(development.iloc[train_index]["duplicate_group"])
        test_groups = set(development.iloc[test_index]["duplicate_group"])
        assert train_groups.isdisjoint(test_groups)
        assert set(development.iloc[train_index][TARGET]) == {0, 1}
        assert set(development.iloc[test_index][TARGET]) == {0, 1}


def test_group_stratified_splits_are_reproducible() -> None:
    development = development_data(load_uci_heart_sources())
    first = repeated_group_stratified_splits(development, seeds=(11, 12))
    second = repeated_group_stratified_splits(development, seeds=(11, 12))
    assert [(seed, train.tolist(), test.tolist()) for seed, train, test in first] == [
        (seed, train.tolist(), test.tolist()) for seed, train, test in second
    ]


def test_preprocessing_is_fitted_on_training_rows_only() -> None:
    data = development_data(load_uci_heart_sources())
    train = data.iloc[:200].copy()
    test = data.iloc[200:220].copy()
    train.loc[train.index[0], "age"] = np.nan
    test.loc[test.index[0], "age"] = 999.0
    pipeline = build_model_pipeline("logistic_regression")
    pipeline.fit(train[list(FEATURES)], train[TARGET])
    transformed = pipeline.named_steps["preprocess"].transform(test[list(FEATURES)])
    assert transformed.shape[0] == len(test)
    assert float(pipeline.named_steps["preprocess"].transformers_[0][1].named_steps["imputer"].statistics_[0]) != 999.0


def test_model_pipelines_are_unweighted_and_have_expected_preprocessing() -> None:
    logistic = build_model_pipeline("logistic_regression")
    forest = build_model_pipeline("random_forest")
    assert logistic.named_steps["model"].class_weight is None
    assert forest.named_steps["model"].class_weight is None
    assert set(CATEGORICAL_FEATURES) == {"sex", "cp", "restecg"}
    assert logistic.named_steps["preprocess"].transformers[0][0] == "numeric"


def test_external_data_isolated_from_development_sources() -> None:
    data = load_uci_heart_sources()
    development = development_data(data)
    external = external_data(data)
    assert set(development["source"]) == set(DEVELOPMENT_SOURCES)
    assert set(external["source"]) == {"Long Beach VA"}
    assert set(development["record_id"]).isdisjoint(external["record_id"])


def test_group_bootstrap_does_not_split_duplicate_groups() -> None:
    y = np.array([0, 0, 1, 1, 1])
    probabilities = np.array([0.1, 0.2, 0.7, 0.8, 0.9])
    groups = np.array(["a", "a", "b", "c", "c"])
    result = stratified_group_bootstrap_ci(y, probabilities, groups, n_resamples=20, seed=9)
    assert result["resamples_valid"] == 20
    assert set(result["intervals"]) == set(METRIC_NAMES)


def test_metrics_are_reproducible() -> None:
    y = [0, 0, 1, 1]
    probabilities = [0.1, 0.2, 0.8, 0.9]
    assert classification_metrics(y, probabilities) == classification_metrics(y, probabilities)


def test_zero_coded_chol_and_trestbps_are_recoded_only_under_zero_as_missing_policy() -> None:
    recorded = load_uci_heart_sources(missing_value_policy="as_recorded")
    zero_missing = load_uci_heart_sources()
    expected = {("Switzerland", "chol"): 123, ("Long Beach VA", "chol"): 49, ("Long Beach VA", "trestbps"): 1}
    for source in ("Cleveland", "Hungary", "Switzerland", "Long Beach VA"):
        for feature in ("chol", "trestbps"):
            zeros = int((recorded.loc[recorded["source"] == source, feature] == 0).sum())
            assert zeros == expected.get((source, feature), 0)
            added_missing = int(zero_missing.loc[zero_missing["source"] == source, feature].isna().sum()) - int(
                recorded.loc[recorded["source"] == source, feature].isna().sum()
            )
            assert added_missing == zeros
    assert not (zero_missing[["chol", "trestbps"]] == 0).any().any()


def test_correction_leaves_other_columns_and_zero_valued_features_unchanged() -> None:
    recorded = load_uci_heart_sources(missing_value_policy="as_recorded")
    zero_missing = load_uci_heart_sources()
    unchanged = [c for c in recorded.columns if c not in ("chol", "trestbps", "duplicate_group")]
    pd.testing.assert_frame_equal(recorded[unchanged], zero_missing[unchanged])
    # zero is a valid value for e.g. restecg/cp coding and must not be touched
    assert (zero_missing["restecg"] == 0).sum() == (recorded["restecg"] == 0).sum()


def test_unknown_missing_value_policy_is_rejected() -> None:
    import pytest

    with pytest.raises(ValueError):
        load_uci_heart_sources(missing_value_policy="drop_zeros")


def test_bootstrap_reports_undefined_precision_per_metric() -> None:
    result = stratified_group_bootstrap_ci(
        np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.3, 0.4]), np.array(list("abcd")), n_resamples=10, seed=1
    )
    assert result["intervals"]["precision"] == {"lower": None, "upper": None}
    assert result["metric_valid_resamples"]["roc_auc"] == 10


def test_duplicate_groups_are_derived_from_as_recorded_values_and_invariant_across_policies() -> None:
    recorded = load_uci_heart_sources(missing_value_policy="as_recorded")
    zero_missing = load_uci_heart_sources(missing_value_policy="zero_as_missing")
    assert recorded["duplicate_group"].tolist() == zero_missing["duplicate_group"].tolist()
    assert duplicate_audit(recorded) == duplicate_audit(zero_missing)
    # the identity is the hash of the as-recorded features and target, never of recoded values
    from genrisk_research.uci_heart_disease import _record_key

    assert zero_missing["duplicate_group"].tolist() == recorded.apply(_record_key, axis=1).tolist()


def test_design_a_splits_are_identical_across_missing_value_policies_for_every_seed() -> None:
    seeds = tuple(range(10))
    splits = {}
    for policy in ("as_recorded", "zero_as_missing"):
        development = development_data(load_uci_heart_sources(missing_value_policy=policy))
        splits[policy] = repeated_group_stratified_splits(development, seeds)
        for _, train_index, test_index in splits[policy]:
            assert set(development.iloc[train_index]["duplicate_group"]).isdisjoint(
                development.iloc[test_index]["duplicate_group"]
            )
    for (seed_a, train_a, test_a), (seed_b, train_b, test_b) in zip(splits["as_recorded"], splits["zero_as_missing"]):
        assert seed_a == seed_b
        assert train_a.tolist() == train_b.tolist()
        assert test_a.tolist() == test_b.tolist()


def test_matched_policy_runs_use_identical_test_records(tmp_path) -> None:
    from genrisk_research.uci_heart_disease import run_study

    recorded = run_study(output_dir=tmp_path / "r", seeds=(0, 1), bootstrap_resamples=5, missing_value_policy="as_recorded")
    zero_missing = run_study(output_dir=tmp_path / "z", seeds=(0, 1), bootstrap_resamples=5)
    key = ["experiment", "model", "seed", "record_id", "true_target"]
    left = pd.read_csv(tmp_path / "r" / "predictions.csv")[key]
    right = pd.read_csv(tmp_path / "z" / "predictions.csv")[key]
    assert left.equals(right)
    assert recorded["metadata"]["missing_value_policy"] == "as_recorded"
    assert zero_missing["metadata"]["missing_value_policy"] == "zero_as_missing"


def test_default_output_roots_are_policy_specific_and_never_the_original() -> None:
    from genrisk_research.uci_heart_disease import original_results_root, results_root

    roots = {results_root("as_recorded"), results_root("zero_as_missing")}
    assert len(roots) == 2 and original_results_root() not in roots
