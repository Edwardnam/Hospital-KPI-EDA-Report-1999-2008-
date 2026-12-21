"""Test-set evaluation: discrimination, calibration, capacity-based lift, fairness."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def headline(y: np.ndarray, p: np.ndarray) -> dict:
    return {
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "pr_auc_baseline": round(float(np.mean(y)), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
        "brier_baseline": round(float(brier_score_loss(y, np.full_like(p, np.mean(y)))), 4),
    }


def capacity_table(y: np.ndarray, p: np.ndarray, shares=(0.05, 0.1, 0.2, 0.3)) -> pd.DataFrame:
    """If a care-transitions team can follow up with the top-k% riskiest discharges,
    how many readmissions does it reach?"""
    order = np.argsort(-p)
    y_sorted = np.asarray(y)[order]
    base = y_sorted.mean()
    rows = []
    for s in shares:
        k = int(round(s * len(y_sorted)))
        hit = y_sorted[:k]
        rows.append({
            "flag_top_pct": int(s * 100),
            "patients_flagged": k,
            "readmissions_caught": int(hit.sum()),
            "recall": hit.sum() / y_sorted.sum(),
            "precision": hit.mean(),
            "lift": hit.mean() / base,
            "risk_threshold": float(np.sort(p)[::-1][k - 1]),
        })
    return pd.DataFrame(rows)


def calibration(y: np.ndarray, p: np.ndarray, bins: int = 10) -> pd.DataFrame:
    frac, mean = calibration_curve(y, p, n_bins=bins, strategy="quantile")
    return pd.DataFrame({"predicted": mean, "observed": frac})


def fairness(meta: pd.DataFrame, y: np.ndarray, p: np.ndarray, threshold: float) -> pd.DataFrame:
    """Per-group AUC, calibration-in-the-large and recall at the operating threshold."""
    d = meta.assign(y=np.asarray(y), p=np.asarray(p), flag=np.asarray(p) >= threshold)
    d["age_band"] = pd.cut(
        d["age"].str.extract(r"\[(\d+)-")[0].astype(int),
        bins=[0, 40, 60, 80, 100], right=False, labels=["<40", "40-59", "60-79", "80+"],
    )
    d["race"] = d["race"].fillna("Unknown")
    rows = []
    for attr in ["race", "gender", "age_band"]:
        for grp, g in d.groupby(attr, observed=True):
            if len(g) < 200:
                continue
            pos = g[g["y"] == 1]
            rows.append({
                "attribute": attr,
                "group": str(grp),
                "n": len(g),
                "readmit_rate": g["y"].mean(),
                "mean_predicted": g["p"].mean(),
                "auc": roc_auc_score(g["y"], g["p"]) if g["y"].nunique() == 2 else np.nan,
                "flag_rate": g["flag"].mean(),
                "recall": pos["flag"].mean() if len(pos) else np.nan,
            })
    return pd.DataFrame(rows)
