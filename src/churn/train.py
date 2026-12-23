"""Train, compare and save the churn model (simulated broadband data).

    python -m churn.train

1. load + validate the time-split feature tables, run data and leakage checks
2. fit every candidate on the training months, compare on the validation months (MLflow logs each)
3. keep logistic regression unless another model wins by more than the noise
4. score the later test months once; save metrics, calibration, lift, segments, importance
"""
import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import lightgbm
import mlflow
import numpy as np
import pandas as pd
import sklearn
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from . import __version__
from .data import CATEGORICAL_COLS, DATE_COL, FEATURES, ID_COL, NUMERIC_COLS, TARGET, load
from .features import SEED, candidates

# Business ASSUMPTIONS - change them and re-run
OFFER_COST = 200        # rupees per customer contacted
SAVE_RATE = 0.30        # share of would-be churners the offer keeps
MONTHS_SAVED = 6        # months of revenue kept for each saved customer


def offer_value(price_per_month):
    return SAVE_RATE * MONTHS_SAVED * price_per_month


def scores(df, p):
    y = df[TARGET].to_numpy()
    top = np.argsort(-p)[: len(p) // 10]
    value = offer_value(df["price_per_month"].to_numpy())
    pick = p * value > OFFER_COST          # contact only if expected saving beats the cost
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "brier": brier_score_loss(y, p), "churners_in_top10pct": y[top].sum() / y.sum(),
            "contacted": int(pick.sum()),
            "net_rupees": float((value * y)[pick].sum() - OFFER_COST * pick.sum())}


def data_checks(train, valid, test):
    auc = {}
    for col in NUMERIC_COLS:
        a = roc_auc_score(train[TARGET], train[col].fillna(train[col].median()))
        auc[col] = round(float(max(a, 1 - a)), 3)
    checks = {
        "rows": {"train": len(train), "valid": len(valid), "test": len(test)},
        "duplicate_customer_month_rows": int(sum(
            d.duplicated([ID_COL, DATE_COL]).sum() for d in (train, valid, test))),
        "months_do_not_overlap": bool(train[DATE_COL].max() < valid[DATE_COL].min()
                                      and valid[DATE_COL].max() < test[DATE_COL].min()),
        "highest_single_feature_auc": dict(sorted(auc.items(), key=lambda kv: -kv[1])[:5]),
        "single_feature_auc_above_0.90": [c for c, a in auc.items() if a > 0.90],
    }
    assert checks["duplicate_customer_month_rows"] == 0 and checks["months_do_not_overlap"]
    return checks


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default="data/features")
    ap.add_argument("--out", default=".", help="folder for models/ and reports/")
    ap.add_argument("--mlflow-uri", default="sqlite:///mlflow.db")
    ap.add_argument("--quick", action="store_true", help="fewer candidates (CI smoke test)")
    args = ap.parse_args(argv)

    data = Path(args.data)
    train, valid, test = (load(data / f"{n}.csv") for n in ("train", "valid", "test"))
    out = Path(args.out)
    models, reports = out / "models", out / "reports"
    models.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "data_checks.json").write_text(json.dumps(data_checks(train, valid, test), indent=2))

    mlflow.set_tracking_uri(args.mlflow_uri)
    mlflow.set_experiment("churn")
    fitted, rows = {}, []
    for name, pipe in candidates(args.quick).items():
        pipe.fit(train[FEATURES], train[TARGET])
        m = scores(valid, pipe.predict_proba(valid[FEATURES])[:, 1])
        with mlflow.start_run(run_name=name):
            mlflow.log_params({"candidate": name, "offer_cost": OFFER_COST, "save_rate": SAVE_RATE})
            mlflow.log_metrics({f"valid_{k}": float(v) for k, v in m.items()})
        fitted[name] = pipe
        rows.append({"model": name, **{k: round(float(v), 4) for k, v in m.items()}})
        print(f"{name:26s} valid PR-AUC {m['pr_auc']:.4f}  ROC-AUC {m['roc_auc']:.4f}")
    table = pd.DataFrame(rows)
    table.to_csv(reports / "validation_results.csv", index=False)

    pr = table.set_index("model")["pr_auc"].drop("baseline_prior")
    best = pr.idxmax()
    simple = pr[pr.index.str.startswith("logistic")].idxmax()
    rng = np.random.default_rng(SEED)
    y, p = valid[TARGET].to_numpy(), fitted[best].predict_proba(valid[FEATURES])[:, 1]
    noise = float(np.std([average_precision_score(y[i], p[i])
                          for i in (rng.integers(0, len(y), len(y)) for _ in range(100))]))
    chosen = simple if pr[simple] >= pr[best] - noise else best
    model = fitted[chosen]

    # ---- one look at the test months
    prob = model.predict_proba(test[FEATURES])[:, 1]
    result = {k: round(float(v), 4) for k, v in scores(test, prob).items()}
    t = test.assign(p=prob)

    t.assign(decile=pd.qcut(t.p.rank(method="first"), 10, labels=range(1, 11))) \
        .groupby("decile", observed=True).agg(customers=(TARGET, "size"), mean_predicted=("p", "mean"),
                                              actual_rate=(TARGET, "mean")) \
        .round(4).to_csv(reports / "calibration.csv")
    order = t.sort_values("p", ascending=False)
    pd.DataFrame([{"top_pct_contacted": k,
                   "share_of_churners": round(order.head(len(t) * k // 100)[TARGET].sum() / t[TARGET].sum(), 4)}
                  for k in (10, 20, 30, 40, 50)]).to_csv(reports / "lift.csv", index=False)
    t.assign(revenue_at_risk=t.p * t.price_per_month).groupby(["plan_months", "router_type"]) \
        .agg(customer_months=(TARGET, "size"), churn_rate=(TARGET, "mean"),
             revenue_at_risk=("revenue_at_risk", "sum")) \
        .sort_values("revenue_at_risk", ascending=False).round(4).to_csv(reports / "segments.csv")
    sample = test.sample(min(len(test), 20000), random_state=SEED)
    perm = permutation_importance(model, sample[FEATURES], sample[TARGET], scoring="average_precision",
                                  n_repeats=2 if args.quick else 5, random_state=SEED)
    pd.DataFrame({"feature": FEATURES, "pr_auc_drop": perm.importances_mean}) \
        .sort_values("pr_auc_drop", ascending=False).round(4) \
        .to_csv(reports / "permutation_importance.csv", index=False)

    joblib.dump(model, models / "churn_pipeline.joblib")
    test.sample(min(len(test), 500), random_state=SEED)[[ID_COL, DATE_COL] + FEATURES] \
        .to_csv(models / "sample_customers.csv", index=False)
    digest = hashlib.sha256((data / "train.csv").read_bytes()).hexdigest()
    card = {
        "model_version": __version__,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data": "SIMULATED broadband data", "train_sha256": digest,
        "chosen_model": chosen, "best_on_validation": best, "noise_std_pr_auc": round(noise, 4),
        "assumptions": {"offer_cost": OFFER_COST, "save_rate": SAVE_RATE, "months_saved": MONTHS_SAVED},
        "test_churn_rate": round(float(test[TARGET].mean()), 4), "test": result,
        "features": FEATURES,
        "reference_stats": {
            "churn_rate": round(float(train[TARGET].mean()), 4),
            "numeric": {c: {"mean": round(float(train[c].mean()), 4), "std": round(float(train[c].std()), 4)}
                        for c in NUMERIC_COLS},
            "categorical": {c: train[c].value_counts(normalize=True).round(4).to_dict()
                            for c in CATEGORICAL_COLS}},
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "lightgbm": lightgbm.__version__, "pandas": pd.__version__},
    }
    (models / "model_card.json").write_text(json.dumps(card, indent=2))
    (reports / "metrics.json").write_text(json.dumps(result, indent=2))
    with mlflow.start_run(run_name=f"final_{chosen}"):
        mlflow.log_params({"chosen_model": chosen, "train_sha256": digest[:12]})
        mlflow.log_metrics({f"test_{k}": v for k, v in result.items()})
        mlflow.log_artifact(str(models / "model_card.json"))
        for f in reports.glob("*"):
            mlflow.log_artifact(str(f), artifact_path="reports")

    print(f"\nChosen: {chosen} (best on validation: {best}, noise {noise:.4f})")
    print("Test:", json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
