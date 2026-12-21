"""Report figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False})
INK, MUTED, ACCENT, BASE = "#1f2937", "#9ca3af", "#2563eb", "#f59e0b"


def roc_pr(y, preds: dict[str, np.ndarray], out: Path) -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
    colors = [ACCENT, BASE, INK]
    for (name, p), c in zip(preds.items(), colors, strict=False):
        fpr, tpr, _ = roc_curve(y, p)
        prec, rec, _ = precision_recall_curve(y, p)
        a.plot(fpr, tpr, color=c, label=name)
        b.plot(rec, prec, color=c, label=name)
    a.plot([0, 1], [0, 1], color=MUTED, ls="--", lw=1)
    b.axhline(np.mean(y), color=MUTED, ls="--", lw=1, label="Base rate")
    a.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
    b.set(xlabel="Recall", ylabel="Precision", title="Precision-recall")
    a.legend(frameon=False, fontsize=8)
    b.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def calibration(tbl: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    hi = max(tbl["predicted"].max(), tbl["observed"].max()) * 1.1
    ax.plot([0, hi], [0, hi], color=MUTED, ls="--", lw=1, label="Perfect calibration")
    ax.plot(tbl["predicted"], tbl["observed"], "o-", color=ACCENT, label="LightGBM (deciles)")
    ax.set(xlabel="Predicted 30-day readmission risk", ylabel="Observed rate",
           xlim=(0, hi), ylim=(0, hi))
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def capacity(tbl: pd.DataFrame, base_rate: float, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    x = tbl["flag_top_pct"].astype(str) + "%"
    ax.bar(x, tbl["recall"] * 100, color=ACCENT, label="Share of all readmissions reached")
    ax.plot(x, tbl["flag_top_pct"], "o--", color=MUTED, label="Random selection")
    for i, r in tbl.reset_index(drop=True).iterrows():
        ax.text(i, r["recall"] * 100 + 1, f"{r['recall']:.0%}\n(prec. {r['precision']:.0%})",
                ha="center", fontsize=8)
    ax.set(xlabel="Share of discharges the care team follows up with (highest risk first)",
           ylabel="% of readmissions reached")
    ax.set_ylim(0, max(tbl["recall"].max() * 100 + 12, 40))
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title(f"Base 30-day readmission rate: {base_rate:.1%}", loc="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def shap_summary(model, X: pd.DataFrame, out_bar: Path, out_bee: Path, n: int = 4000,
                 seed: int = 42) -> pd.Series:
    import shap

    sample = X.sample(min(n, len(X)), random_state=seed)
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(sample)
    if isinstance(values, list):
        values = values[1]
    imp = pd.Series(np.abs(values).mean(axis=0), index=sample.columns).sort_values(ascending=False)

    top = imp.head(15)[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.barh(top.index, top.values, color=ACCENT)
    ax.set_xlabel("Mean |SHAP| (log-odds)")
    ax.set_title("Top drivers of predicted readmission risk", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_bar)
    plt.close(fig)

    plt.figure()
    shap.summary_plot(values, sample, max_display=12, show=False, plot_size=(8, 5))
    plt.tight_layout()
    plt.savefig(out_bee)
    plt.close("all")
    return imp
