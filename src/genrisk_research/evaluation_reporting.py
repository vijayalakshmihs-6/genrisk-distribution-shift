"""Post-hoc evaluation analyses on the zero-as-missing results (Phase 5).

Everything here reads the saved ``predictions.csv`` / ``run_metadata.json`` of the
zero-as-missing run; it fits no models. Every interval quantifies *test-sample*
uncertainty for one fitted model per scheme only, never training-set,
model-selection or between-hospital uncertainty.
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import brier_score_loss, roc_auc_score

from .uci_heart_disease import (
    AS_RECORDED_RERUN_DIRNAME,
    original_results_root,
    DEVELOPMENT_SOURCES,
    EXTERNAL_SOURCE,
    MODEL_NAMES,
    TARGET,
    classification_metrics,
    load_uci_heart_sources,
    results_root,
)

EXP_A = "A_random_group_stratified"
EXP_B = "B_external_va"
EPS = 1e-6
# Reliability labels by minority-class count (heuristic, see statistical_limitations.md).
ADEQUATE, LIMITED = 100, 50


def reliability_label(minority_count: int) -> str:
    if minority_count >= ADEQUATE:
        return "adequate"
    if minority_count >= LIMITED:
        return "limited"
    return "not_reliable"


def calibration_intercept_slope(y: np.ndarray, p: np.ndarray) -> dict[str, float | None]:
    """Calibration-in-the-large (slope fixed at 1, offset model) and calibration slope."""

    y = np.asarray(y, dtype=float)
    z = logit(np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS))

    def nll(beta: np.ndarray, with_slope: bool) -> float:
        eta = beta[0] + (beta[1] * z if with_slope else z)
        return float(np.sum(np.logaddexp(0, eta) - y * eta))

    if len(np.unique(y)) < 2:
        return {"intercept": None, "slope": None}
    intercept = minimize(lambda b: nll(b, False), x0=[0.0], method="BFGS").x[0]
    both = minimize(lambda b: nll(b, True), x0=[0.0, 1.0], method="BFGS").x
    return {"intercept": float(intercept), "slope": float(both[1]), "slope_model_intercept": float(both[0])}


def _group_strata(y: np.ndarray, groups: np.ndarray) -> list[list[np.ndarray]]:
    strata: list[list[np.ndarray]] = []
    for label in (0, 1):
        members = []
        for group in np.unique(groups[y == label]):
            members.append(np.flatnonzero(groups == group))
        strata.append(members)
    return strata


def _resample_indices(strata: list[list[np.ndarray]], rng: np.random.Generator) -> np.ndarray:
    chosen: list[np.ndarray] = []
    for members in strata:
        picks = rng.integers(0, len(members), size=len(members))
        chosen.extend(members[i] for i in picks)
    return np.concatenate(chosen)


def _interval(values: list[float]) -> dict[str, Any]:
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return {"lower": None, "upper": None, "valid_resamples": 0}
    return {
        "lower": float(np.percentile(arr, 2.5)),
        "upper": float(np.percentile(arr, 97.5)),
        "valid_resamples": int(len(arr)),
    }


def external_paired_analysis(
    predictions: pd.DataFrame, development_prevalence: float, n_resamples: int = 2000, seed: int = 2026
) -> dict[str, Any]:
    """Design B: paired LR-vs-RF differences, calibration and Brier baselines on Long Beach.

    The bootstrap resamples Long Beach test patients (duplicate groups as clusters,
    class-stratified) and applies the *same* resample to both models, so the
    interval reflects test-sample variability of a fixed pair of fitted models.
    """

    b = predictions[predictions["experiment"] == EXP_B]
    wide = {m: b[b["model"] == m].sort_values("record_id").reset_index(drop=True) for m in MODEL_NAMES}
    lr, rf = wide["logistic_regression"], wide["random_forest"]
    if not (lr["record_id"].tolist() == rf["record_id"].tolist()):
        raise ValueError("models were not evaluated on identical records")
    y = lr["true_target"].to_numpy(int)
    groups = lr["duplicate_group"].to_numpy(str)
    probs = {m: wide[m]["predicted_probability"].to_numpy(float) for m in MODEL_NAMES}
    strata = _group_strata(y, groups)
    rng = np.random.default_rng(seed)

    def brier_const(y_: np.ndarray, c: float) -> float:
        return float(np.mean((y_ - c) ** 2))

    point: dict[str, Any] = {}
    oracle = float(y.mean())
    for m in MODEL_NAMES:
        cal = calibration_intercept_slope(y, probs[m])
        point[m] = {
            "metrics": classification_metrics(y, probs[m]),
            "calibration": cal,
            "brier_constant_development_prevalence": brier_const(y, development_prevalence),
            "brier_constant_oracle_heldout_prevalence": brier_const(y, oracle),
            "brier_skill_vs_development_constant": 1 - float(brier_score_loss(y, probs[m])) / brier_const(y, development_prevalence),
        }
    samples: dict[str, list[float]] = {k: [] for k in (
        "auc_diff", "brier_diff", "bal_acc_diff", "lr_cal_intercept", "lr_cal_slope", "rf_cal_intercept", "rf_cal_slope")}
    for _ in range(n_resamples):
        idx = _resample_indices(strata, rng)
        yy = y[idx]
        m_lr = classification_metrics(yy, probs["logistic_regression"][idx])
        m_rf = classification_metrics(yy, probs["random_forest"][idx])
        samples["auc_diff"].append(m_lr["roc_auc"] - m_rf["roc_auc"])
        samples["brier_diff"].append(m_lr["brier_score"] - m_rf["brier_score"])
        samples["bal_acc_diff"].append(m_lr["balanced_accuracy"] - m_rf["balanced_accuracy"])
        for tag, name in (("lr", "logistic_regression"), ("rf", "random_forest")):
            cal = calibration_intercept_slope(yy, probs[name][idx])
            samples[f"{tag}_cal_intercept"].append(cal["intercept"])
            samples[f"{tag}_cal_slope"].append(cal["slope"])
    observed = {
        "auc_diff": point["logistic_regression"]["metrics"]["roc_auc"] - point["random_forest"]["metrics"]["roc_auc"],
        "brier_diff": point["logistic_regression"]["metrics"]["brier_score"] - point["random_forest"]["metrics"]["brier_score"],
        "bal_acc_diff": point["logistic_regression"]["metrics"]["balanced_accuracy"] - point["random_forest"]["metrics"]["balanced_accuracy"],
    }
    return {
        "scope": "Long Beach VA only; conditional on one fitted LR and one fitted RF (seed 42); test-sample uncertainty only",
        "n_records": int(len(y)),
        "class_counts": {"0": int((y == 0).sum()), "1": int((y == 1).sum())},
        "development_prevalence": development_prevalence,
        "oracle_heldout_prevalence": oracle,
        "oracle_note": "Uses the held-out labels; a reference benchmark, not a deployable baseline.",
        "per_model": point,
        "paired_differences_lr_minus_rf": {
            k: {"observed": observed[k], **_interval(samples[k])} for k in observed
        },
        "calibration_bootstrap_intervals": {k: _interval(v) for k, v in samples.items() if k.startswith(("lr_", "rf_"))},
        "resamples_requested": n_resamples,
        "seed": seed,
        "limitations": [
            "Intervals do not include training-set, model-selection or between-hospital variability.",
            "Calibration slope with ~200 patients (about 150 events) is imprecise; intervals are descriptive.",
            "A paired bootstrap that excludes zero for a single hospital does not show the models differ elsewhere.",
        ],
    }


def random_split_analysis(predictions: pd.DataFrame, split_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Design A: overlap of test folds, pooled vs source-specific vs excluding Switzerland."""

    a = predictions[predictions["experiment"] == EXP_A]
    seeds = sorted(a["seed"].dropna().astype(int).unique())
    test_sets = {s["seed"]: set(s["test_indices"]) for s in split_records}
    n_dev = int(len(set().union(*test_sets.values())))
    jaccard = [len(test_sets[i] & test_sets[j]) / len(test_sets[i] | test_sets[j]) for i, j in combinations(seeds, 2)]
    appearance = pd.Series([i for s in test_sets.values() for i in s]).value_counts()
    overlap = {
        "test_fold_size_mean": float(np.mean([len(t) for t in test_sets.values()])),
        "unique_records_in_any_test_fold": n_dev,
        "records_in_two_or_more_test_folds": int((appearance >= 2).sum()),
        "mean_pairwise_jaccard": float(np.mean(jaccard)),
        "note": "Test folds overlap across seeds, so per-seed metrics are positively correlated; "
        "the SD across seeds is a dispersion of one procedure, not a confidence interval and not a sampling SE.",
    }
    out: dict[str, Any] = {"test_fold_overlap": overlap, "duplicate_groups_crossing_partitions": int(sum(s["duplicate_groups_overlap"] for s in split_records))}
    variants = {
        "pooled_all_three_sources": list(DEVELOPMENT_SOURCES),
        "excluding_switzerland": ["Cleveland", "Hungary"],
    }
    summary: dict[str, Any] = {}
    for label, sources in variants.items():
        summary[label] = {}
        for model in MODEL_NAMES:
            rows = []
            for seed in seeds:
                sub = a[(a["model"] == model) & (a["seed"] == seed) & a["source"].isin(sources)]
                rows.append(classification_metrics(sub["true_target"], sub["predicted_probability"]))
            summary[label][model] = _seed_summary(rows)
    out["pooled_vs_excluding_switzerland"] = summary
    per_source: dict[str, Any] = {}
    for source in DEVELOPMENT_SOURCES:
        per_source[source] = {}
        for model in MODEL_NAMES:
            rows, minority = [], []
            for seed in seeds:
                sub = a[(a["model"] == model) & (a["seed"] == seed) & (a["source"] == source)]
                counts = sub["true_target"].value_counts()
                minority.append(int(counts.min()) if len(counts) == 2 else 0)
                rows.append(classification_metrics(sub["true_target"], sub["predicted_probability"]) if len(counts) == 2 else {})
            usable = [r for r in rows if r]
            label = reliability_label(int(np.median(minority)))
            per_source[source][model] = {
                "median_minority_class_count_per_test_fold": int(np.median(minority)),
                "reliability": label,
                "seeds_with_both_classes": len(usable),
                "descriptive_summary": _seed_summary(usable) if usable else None,
            }
    out["source_specific_descriptive"] = per_source
    out["switzerland_note"] = (
        "Switzerland has 123 records of which 8 are non-events; per-fold test sets contain at most ~2 non-events. "
        "Its specificity, balanced accuracy and ROC-AUC are not reliable performance estimates and are reported descriptively only."
    )
    return out


def _seed_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in ("roc_auc", "balanced_accuracy", "accuracy", "sensitivity", "specificity", "precision", "f1_score", "brier_score"):
        vals = [r[name] for r in rows if r.get(name) is not None]
        out[name] = {
            "mean": float(np.mean(vals)) if vals else None,
            "sd_across_seeds": float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
            "defined_runs": len(vals),
        }
    return out


def development_calibration(predictions: pd.DataFrame, split_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Descriptive calibration of Design A per seed (pooled test folds) with Brier baselines."""

    a = predictions[predictions["experiment"] == EXP_A]
    res: dict[str, Any] = {}
    for model in MODEL_NAMES:
        rows = []
        for rec in split_records:
            sub = a[(a["model"] == model) & (a["seed"] == rec["seed"])]
            y, p = sub["true_target"].to_numpy(int), sub["predicted_probability"].to_numpy(float)
            cal = calibration_intercept_slope(y, p)
            base = rec["train_prevalence"]
            rows.append({
                "seed": rec["seed"], **cal,
                "brier": float(brier_score_loss(y, p)),
                "brier_constant_train_prevalence": float(np.mean((y - base) ** 2)),
            })
        df = pd.DataFrame(rows)
        res[model] = {
            "per_seed": rows,
            "mean_intercept": float(df["intercept"].mean()), "mean_slope": float(df["slope"].mean()),
            "mean_brier": float(df["brier"].mean()),
            "mean_brier_constant_train_prevalence": float(df["brier_constant_train_prevalence"].mean()),
            "note": "Seed-level values from overlapping folds; descriptive only, no interval claimed.",
        }
    return res


def run_evaluation_reporting(output_dir: Path | None = None, n_resamples: int = 2000) -> dict[str, Any]:
    root = results_root()
    output = output_dir or root / "evaluation_reporting"
    output.mkdir(parents=True, exist_ok=True)
    predictions = pd.read_csv(root / "predictions.csv")
    metadata = json.loads((root / "run_metadata.json").read_text(encoding="utf-8"))
    data = load_uci_heart_sources(missing_value_policy=metadata["missing_value_policy"])
    dev_prevalence = float(data[data["source"].isin(DEVELOPMENT_SOURCES)][TARGET].mean())
    result = {
        "missing_value_policy": metadata["missing_value_policy"],
        "design_a": random_split_analysis(predictions, metadata["split_records"]),
        "design_a_calibration": development_calibration(predictions, metadata["split_records"]),
        "design_b": external_paired_analysis(predictions, dev_prevalence, n_resamples=n_resamples),
        "duplicate_groups_shared_between_development_and_external": int(
            len(set(data[data["source"].isin(DEVELOPMENT_SOURCES)]["duplicate_group"]) & set(data[data["source"] == EXTERNAL_SOURCE]["duplicate_group"]))
        ),
    }
    (output / "evaluation_reporting.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result

COMPARED_METRICS = ("roc_auc", "pr_auc", "balanced_accuracy", "sensitivity", "specificity", "brier_score")
MEMBERSHIP_KEY = ["experiment", "model", "seed", "record_id", "true_target"]


def matched_policy_comparison(output_dir: Path | None = None) -> dict[str, Any]:
    """Compare as_recorded and zero_as_missing runs that share identical splits.

    Design A and B test records are asserted identical across the two policies
    (the duplicate-group identity does not depend on the policy), so differences
    isolate the effect of the missing-value policy on preprocessing and fitting.
    LOSO is compared against the preserved original LOSO output (as recorded).
    """

    zero_root = results_root()
    recorded_root = zero_root.parent / AS_RECORDED_RERUN_DIRNAME
    output = output_dir or zero_root / "policy_comparison"
    output.mkdir(parents=True, exist_ok=True)
    zero_pred = pd.read_csv(zero_root / "predictions.csv")
    rec_pred = pd.read_csv(recorded_root / "predictions.csv")
    identical = bool(zero_pred[MEMBERSHIP_KEY].equals(rec_pred[MEMBERSHIP_KEY]))
    if not identical:
        raise ValueError("test-fold membership differs between policies; comparison would not be matched")
    zero = json.loads((zero_root / "metrics.json").read_text(encoding="utf-8"))
    rec = json.loads((recorded_root / "metrics.json").read_text(encoding="utf-8"))
    result: dict[str, Any] = {
        "test_membership_identical_across_policies": identical,
        "seeds": sorted({int(r["seed"]) for r in zero["experiment_a"]}),
        "design_a": {},
        "design_b": {},
        "loso": {},
        "notes": [
            "Design A and B use identical test records, seeds, groups and hyperparameters under both policies.",
            "Per-seed differences come from overlapping folds; their SD is dispersion, not a confidence interval.",
            "Design B and LOSO use one fitted model per scheme; no between-hospital uncertainty is estimated.",
        ],
    }
    for model in MODEL_NAMES:
        a_rec = {r["seed"]: r for r in rec["experiment_a"] if r["model"] == model}
        a_zero = {r["seed"]: r for r in zero["experiment_a"] if r["model"] == model}
        block: dict[str, Any] = {}
        for metric in COMPARED_METRICS:
            diffs = [a_zero[s][metric] - a_rec[s][metric] for s in sorted(a_rec) if a_zero[s][metric] is not None and a_rec[s][metric] is not None]
            block[metric] = {
                "as_recorded_mean": float(np.mean([a_rec[s][metric] for s in a_rec])),
                "zero_as_missing_mean": float(np.mean([a_zero[s][metric] for s in a_zero])),
                "paired_difference_mean": float(np.mean(diffs)),
                "paired_difference_sd_across_seeds": float(np.std(diffs, ddof=1)),
                "seeds_with_higher_value": int(sum(d > 0 for d in diffs)),
                "n_seeds": len(diffs),
            }
        result["design_a"][model] = block
        b_rec, b_zero = rec["experiment_b"][model], zero["experiment_b"][model]
        pr = rec_pred[(rec_pred["experiment"] == EXP_B) & (rec_pred["model"] == model)]
        pz = zero_pred[(zero_pred["experiment"] == EXP_B) & (zero_pred["model"] == model)]
        result["design_b"][model] = {
            "n": b_rec["metrics"]["record_count"],
            "as_recorded": {m: b_rec["metrics"][m] for m in COMPARED_METRICS},
            "zero_as_missing": {m: b_zero["metrics"][m] for m in COMPARED_METRICS},
            "roc_auc_interval_as_recorded": b_rec["confidence_intervals"]["intervals"]["roc_auc"],
            "roc_auc_interval_zero_as_missing": b_zero["confidence_intervals"]["intervals"]["roc_auc"],
            "calibration_as_recorded": calibration_intercept_slope(pr["true_target"].to_numpy(), pr["predicted_probability"].to_numpy()),
            "calibration_zero_as_missing": calibration_intercept_slope(pz["true_target"].to_numpy(), pz["predicted_probability"].to_numpy()),
        }
    original_loso = pd.read_csv(original_results_root() / "source_generalization" / "fold_metrics.csv")
    new_loso = pd.read_csv(zero_root / "source_generalization" / "fold_metrics.csv")
    for model in MODEL_NAMES:
        o, n = original_loso[original_loso["model"] == model].set_index("held_out_source"), new_loso[new_loso["model"] == model].set_index("held_out_source")
        result["loso"][model] = {
            "original_as_recorded": {src: {"roc_auc": float(o.loc[src, "roc_auc"]), "brier_score": float(o.loc[src, "brier_score"]), "held_out_n": int(o.loc[src, "record_count"])} for src in o.index},
            "zero_as_missing": {src: {"roc_auc": float(n.loc[src, "roc_auc"]), "brier_score": float(n.loc[src, "brier_score"]), "held_out_n": int(n.loc[src, "record_count"])} for src in n.index},
            "mean_roc_auc_original": float(o["roc_auc"].mean()),
            "mean_roc_auc_zero_as_missing": float(n["roc_auc"].mean()),
            "mean_brier_original": float(o["brier_score"].mean()),
            "mean_brier_zero_as_missing": float(n["brier_score"].mean()),
        }
    (output / "matched_policy_comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result



if __name__ == "__main__":
    run_evaluation_reporting()
    matched_policy_comparison()
