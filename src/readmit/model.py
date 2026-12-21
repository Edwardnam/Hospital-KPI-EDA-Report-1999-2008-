"""Patient-grouped train/test split, a logistic-regression baseline and a LightGBM model."""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .features import CATEGORICAL, NUMERIC, build_features, top_categories

LGB_PARAMS = {
    "n_estimators": 400,
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_child_samples": 100,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.7,
    "reg_lambda": 5.0,
    "verbose": -1,
}


@dataclass
class Split:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    groups_train: pd.Series
    meta_test: pd.DataFrame


def patient_split(cohort: pd.DataFrame, test_size: float = 0.2, seed: int = 42) -> Split:
    """Hold out 20% of *patients*, not encounters.

    46% of encounters belong to patients with several stays. A random row split puts
    the same patient on both sides and inflates test scores.
    """
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr, te = next(gss.split(cohort, groups=cohort["patient_nbr"]))
    top = top_categories(cohort.iloc[tr])
    X = build_features(cohort, top_specialties=top)
    y = cohort["readmit_30"]
    meta = cohort[["encounter_id", "patient_nbr", "race", "gender", "age", "payer"]]
    return Split(X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te],
                 cohort["patient_nbr"].iloc[tr], meta.iloc[te])


def make_logreg():
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), CATEGORICAL),
    ])
    return make_pipeline(pre, LogisticRegression(max_iter=2000))


def make_lgbm(seed: int = 42, **params):
    return lgb.LGBMClassifier(**{**LGB_PARAMS, **params, "random_state": seed})


def cross_validate(split: Split, n_folds: int = 5, seed: int = 42) -> pd.DataFrame:
    """Patient-grouped, stratified CV on the training set for model comparison."""
    cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    rows = []
    X, y, g = split.X_train, split.y_train, split.groups_train
    for fold, (tr, va) in enumerate(cv.split(X, y, groups=g)):
        for name, model in [("logreg", make_logreg()), ("lightgbm", make_lgbm(seed))]:
            model.fit(X.iloc[tr], y.iloc[tr])
            p = model.predict_proba(X.iloc[va])[:, 1]
            rows.append({"fold": fold, "model": name, "roc_auc": roc_auc_score(y.iloc[va], p)})
    return pd.DataFrame(rows)

