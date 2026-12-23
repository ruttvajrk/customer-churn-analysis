"""Preprocessing and model candidates, all wrapped in scikit-learn Pipelines."""
import lightgbm as lgb
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CATEGORICAL_COLS, CATEGORY_VALUES, NUMERIC_COLS

SEED = 42


def make_pipeline(model, scale: bool) -> Pipeline:
    steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        steps.append(("scale", StandardScaler()))
    prep = ColumnTransformer([
        ("num", Pipeline(steps), NUMERIC_COLS),
        ("cat", OneHotEncoder(categories=[CATEGORY_VALUES[c] for c in CATEGORICAL_COLS],
                              handle_unknown="ignore", sparse_output=False), CATEGORICAL_COLS),
    ])
    return Pipeline([("prep", prep), ("model", model)])


def candidates(quick: bool = False) -> dict:
    out = {"baseline_prior": make_pipeline(DummyClassifier(strategy="prior"), True)}
    for c in ([0.1] if quick else [0.01, 0.1, 1]):
        out[f"logistic_c{c}"] = make_pipeline(LogisticRegression(C=c, max_iter=2000), True)
    for leaves, trees in ([(7, 100)] if quick else [(7, 200), (15, 200), (15, 400)]):
        out[f"lgbm_{leaves}leaves_{trees}trees"] = make_pipeline(lgb.LGBMClassifier(
            num_leaves=leaves, n_estimators=trees, learning_rate=0.03, min_child_samples=200,
            random_state=SEED, verbose=-1), False)
    return out
