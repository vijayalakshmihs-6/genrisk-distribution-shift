"""Descriptive, source-specific, univariable feature-outcome associations (Phase 6).

Complete cases per feature only (no imputation); no pooling across sources; no
multivariable model. Differences between sources are observed differences in
association, not evidence of concept shift: sources differ in population,
measurement, missingness and referral/labelling.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .uci_heart_disease import CATEGORICAL_FEATURES, FEATURES, TARGET, load_uci_heart_sources, results_root

NUMERIC = [f for f in FEATURES if f not in CATEGORICAL_FEATURES]
MIN_PER_CLASS_ESTIMATE = 10   # below this a numeric estimate is not produced
RELIABLE_MINORITY = 30        # >= this minority-class count: estimate labelled adequate for description
SPARSE_CELL = 5


def auc_mann_whitney(event: np.ndarray, nonevent: np.ndarray) -> float:
    """P(event value > non-event value) + 0.5 P(tie); equals ROC-AUC with the feature as score."""

    values = np.concatenate([event, nonevent])
    ranks = rankdata(values)
    n1, n0 = len(event), len(nonevent)
    return float((ranks[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def standardized_difference(event: np.ndarray, nonevent: np.ndarray) -> float | None:
    n1, n0 = len(event), len(nonevent)
    if n1 < 2 or n0 < 2:
        return None
    pooled = ((n1 - 1) * event.var(ddof=1) + (n0 - 1) * nonevent.var(ddof=1)) / (n1 + n0 - 2)
    return float((event.mean() - nonevent.mean()) / np.sqrt(pooled)) if pooled > 0 else None


def _wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    p = k / n
    d = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return centre - half, centre + half


def risk_difference_newcombe(k1: int, n1: int, k0: int, n0: int) -> dict[str, float]:
    """Newcombe hybrid-score 95% interval for p1 - p0."""

    p1, p0 = k1 / n1, k0 / n0
    l1, u1 = _wilson(k1, n1)
    l0, u0 = _wilson(k0, n0)
    return {
        "risk_difference": p1 - p0,
        "lower": p1 - p0 - np.sqrt((p1 - l1) ** 2 + (u0 - p0) ** 2),
        "upper": p1 - p0 + np.sqrt((u1 - p1) ** 2 + (p0 - l0) ** 2),
    }


def odds_ratio_woolf(a: int, b: int, c: int, d: int) -> dict[str, Any]:
    """OR for (a=exposed events, b=exposed non-events, c=unexposed events, d=unexposed non-events).

    A Haldane-Anscombe 0.5 correction is applied only when a cell is zero and is flagged.
    """

    corrected = min(a, b, c, d) == 0
    if corrected:
        a, b, c, d = (x + 0.5 for x in (a, b, c, d))
    log_or = np.log((a * d) / (b * c))
    se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    return {
        "odds_ratio": float(np.exp(log_or)),
        "lower": float(np.exp(log_or - 1.959964 * se)),
        "upper": float(np.exp(log_or + 1.959964 * se)),
        "continuity_correction_applied": bool(corrected),
    }


def numeric_association(values: pd.Series, y: pd.Series, n_boot: int, rng: np.random.Generator) -> dict[str, Any]:
    mask = values.notna()
    x, t = values[mask].to_numpy(float), y[mask].to_numpy(int)
    event, nonevent = x[t == 1], x[t == 0]
    out: dict[str, Any] = {
        "records": int(len(values)), "usable_n": int(mask.sum()), "missing_n": int((~mask).sum()),
        "events_usable": int(len(event)), "non_events_usable": int(len(nonevent)),
    }
    minority = int(min(len(event), len(nonevent)))
    if minority < MIN_PER_CLASS_ESTIMATE:
        out.update({"status": "not_estimated", "reason": f"fewer than {MIN_PER_CLASS_ESTIMATE} usable records in a class"})
        return out
    boots_auc, boots_d = [], []
    for _ in range(n_boot):
        e = rng.choice(event, len(event)); n = rng.choice(nonevent, len(nonevent))
        boots_auc.append(auc_mann_whitney(e, n))
        sd = standardized_difference(e, n)
        if sd is not None:
            boots_d.append(sd)
    out.update({
        "status": "estimated",
        "reliability": "adequate_for_description" if minority >= RELIABLE_MINORITY else "limited",
        "event_mean": float(event.mean()), "non_event_mean": float(nonevent.mean()),
        "within_source_auc": auc_mann_whitney(event, nonevent),
        "within_source_auc_ci": [float(np.percentile(boots_auc, 2.5)), float(np.percentile(boots_auc, 97.5))],
        "standardized_difference_event_minus_nonevent": standardized_difference(event, nonevent),
        "standardized_difference_ci": [float(np.percentile(boots_d, 2.5)), float(np.percentile(boots_d, 97.5))],
        "ci_method": "percentile bootstrap of usable records within each outcome class (test-sample variability only)",
    })
    return out


def categorical_association(values: pd.Series, y: pd.Series) -> list[dict[str, Any]]:
    mask = values.notna()
    x, t = values[mask], y[mask].astype(int)
    rows = []
    for level in sorted(x.unique()):
        inn = x == level
        a, b = int(t[inn].sum()), int((1 - t[inn]).sum())
        c, d = int(t[~inn].sum()), int((1 - t[~inn]).sum())
        row: dict[str, Any] = {
            "level": float(level), "usable_n": int(mask.sum()), "missing_n": int((~mask).sum()),
            "level_n": a + b, "level_events": a, "rest_n": c + d, "rest_events": c,
            "sparse": bool(min(a, b, c, d) < SPARSE_CELL),
        }
        if a + b == 0 or c + d == 0:
            row["status"] = "not_estimated"
        else:
            row["status"] = "estimated"
            row["risk_in_level"], row["risk_in_rest"] = a / (a + b), c / (c + d)
            row.update({f"rd_{k}" if k != "risk_difference" else k: v for k, v in risk_difference_newcombe(a, a + b, c, c + d).items()})
            row["odds_ratio"] = odds_ratio_woolf(a, b, c, d)
        rows.append(row)
    return rows


def run_feature_associations(output_dir: Path | None = None, n_boot: int = 2000, seed: int = 2026) -> dict[str, Any]:
    output = output_dir or results_root() / "feature_associations"
    output.mkdir(parents=True, exist_ok=True)
    data = load_uci_heart_sources()  # zero_as_missing policy: zero chol/trestbps are missing, never imputed
    rng = np.random.default_rng(seed)
    result: dict[str, Any] = {
        "design": "per-source univariable descriptive associations on complete cases for each feature; no imputation, no pooling, no multivariable model",
        "interpretation_warning": "Differences between sources are observed differences in association. They are not proof of concept shift.",
        "sources": {},
    }
    for source, frame in data.groupby("source"):
        counts = frame[TARGET].value_counts()
        minority = int(counts.min())
        entry: dict[str, Any] = {
            "records": int(len(frame)), "events": int(counts.get(1, 0)), "non_events": int(counts.get(0, 0)),
            "source_level_reliability": "not_reliable" if minority < 50 else ("limited" if minority < 100 else "adequate"),
            "numeric": {}, "categorical": {},
        }
        for feature in NUMERIC:
            entry["numeric"][feature] = numeric_association(frame[feature], frame[TARGET], n_boot, rng)
        for feature in CATEGORICAL_FEATURES:
            entry["categorical"][feature] = categorical_association(frame[feature], frame[TARGET])
        if minority < 50:
            for levels in entry["categorical"].values():
                for lv in levels:
                    if lv["status"] == "estimated":
                        lv["status"] = "estimated_unreliable"
            entry["warning"] = (
                f"Only {minority} records in the minority outcome class: estimates are unstable and must not be read as reliable associations."
            )
        result["sources"][source] = entry
    rows = []
    for source, entry in result["sources"].items():
        for feature, est in entry["numeric"].items():
            rows.append({"source": source, "feature": feature, "level": "", "usable_n": est["usable_n"], "missing_n": est["missing_n"],
                         "status": est["status"], "reliability": est.get("reliability", entry["source_level_reliability"]),
                         "auc": est.get("within_source_auc"), "auc_lo": (est.get("within_source_auc_ci") or [None, None])[0], "auc_hi": (est.get("within_source_auc_ci") or [None, None])[1],
                         "std_diff": est.get("standardized_difference_event_minus_nonevent")})
        for feature, levels in entry["categorical"].items():
            for lv in levels:
                rows.append({"source": source, "feature": feature, "level": lv["level"], "usable_n": lv["usable_n"], "missing_n": lv["missing_n"],
                             "status": lv["status"], "reliability": entry["source_level_reliability"], "sparse": lv["sparse"],
                             "risk_difference": lv.get("risk_difference"), "rd_lower": lv.get("rd_lower"), "rd_upper": lv.get("rd_upper"),
                             "odds_ratio": (lv.get("odds_ratio") or {}).get("odds_ratio")})
    pd.DataFrame(rows).to_csv(output / "feature_associations.csv", index=False)
    (output / "feature_associations.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    run_feature_associations()
