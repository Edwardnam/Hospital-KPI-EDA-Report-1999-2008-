"""Command line entry point: `readmit {kpis,train}`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from . import evaluate, plots
from .data import load_encounters, modelling_cohort
from .kpis import run_kpis
from .model import cross_validate, make_lgbm, make_logreg, patient_split


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="readmit")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ["kpis", "train"]:
        s = sub.add_parser(name)
        s.add_argument("--data", default="data/diabetic_data.csv")
        s.add_argument("--out", default="reports")
    sub.choices["train"].add_argument("--capacity", type=float, default=0.2,
                                      help="share of discharges the team can follow up")
    args = p.parse_args(argv)

    df = load_encounters(args.data)
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 160)

    if args.cmd == "kpis":
        for name, tbl in run_kpis(df).items():
            print(f"\n== {name}\n{tbl.to_string(index=False)}")
            tbl.to_csv(out / f"kpi_{name}.csv", index=False)
        return

    cohort = modelling_cohort(df)
    split = patient_split(cohort)
    cv = cross_validate(split)
    cv_summary = cv.groupby("model")["roc_auc"].agg(["mean", "std"]).round(4)
    print("Patient-grouped 5-fold CV (train set):\n", cv_summary)

    logreg = make_logreg().fit(split.X_train, split.y_train)
    lgbm = make_lgbm().fit(split.X_train, split.y_train)
    y = split.y_test.to_numpy()
    p_lr = logreg.predict_proba(split.X_test)[:, 1]
    p_gb = lgbm.predict_proba(split.X_test)[:, 1]

    cap = evaluate.capacity_table(y, p_gb)
    thr = float(cap.loc[cap["flag_top_pct"] == int(args.capacity * 100), "risk_threshold"].iloc[0])
    fair = evaluate.fairness(split.meta_test, y, p_gb, thr)
    calib = evaluate.calibration(y, p_gb)

    metrics = {
        "cohort": {
            "encounters": len(cohort),
            "patients": int(cohort["patient_nbr"].nunique()),
            "excluded_death_or_hospice": int(df["died_or_hospice"].sum()),
            "readmit_30_rate": round(float(cohort["readmit_30"].mean()), 4),
            "train_encounters": len(split.X_train),
            "test_encounters": len(split.X_test),
            "test_patients": int(split.meta_test["patient_nbr"].nunique()),
        },
        "cv_roc_auc": cv_summary.to_dict(orient="index"),
        "test": {"logreg": evaluate.headline(y, p_lr), "lightgbm": evaluate.headline(y, p_gb)},
        "operating_point": {"flag_top_share": args.capacity, "risk_threshold": round(thr, 4)},
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    cap.round(4).to_csv(out / "capacity_table.csv", index=False)
    fair.round(4).to_csv(out / "fairness_audit.csv", index=False)
    calib.round(4).to_csv(out / "calibration.csv", index=False)
    cv.round(4).to_csv(out / "cv_scores.csv", index=False)

    figs = out / "figures"
    plots.roc_pr(y, {"LightGBM": p_gb, "Logistic regression": p_lr}, figs / "roc_pr.png")
    plots.calibration(calib, figs / "calibration.png")
    plots.capacity(cap, float(y.mean()), figs / "capacity.png")
    imp = plots.shap_summary(lgbm, split.X_test, figs / "shap_importance.png",
                             figs / "shap_beeswarm.png")
    imp.round(5).to_csv(out / "shap_importance.csv", header=["mean_abs_shap"])

    print(json.dumps(metrics, indent=2))
    print(cap.round(3).to_string(index=False))
    print(fair.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
