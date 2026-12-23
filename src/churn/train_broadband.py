"""Train and compare churn models on the broadband features (simulated data).
Run from the repo root:  python src/churn/train_broadband.py"""
import json
from pathlib import Path
import joblib, lightgbm as lgb, mlflow, numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Business ASSUMPTIONS - change them and re-run
OFFER_COST = 200        # rupees per customer contacted
SAVE_RATE = 0.30        # share of would-be churners the offer keeps
MONTHS_SAVED = 6        # months of revenue kept for each saved customer

CAT = ["city", "connection_type", "router_type", "acquisition_channel", "last_pay_method"]
DROP = ["snapshot_date", "customer_id", "churn"]
SEED = 42

def load(name):
    df = pd.read_csv(f"data/features/{name}.csv").dropna(subset=["churn"])
    df[CAT] = df[CAT].fillna("unknown")
    return df

def pipeline(model, num, scale):
    steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        steps.append(("scale", StandardScaler()))
    prep = ColumnTransformer([("num", Pipeline(steps), num),
                              ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT)])
    return Pipeline([("prep", prep), ("model", model)])

def profit(df, p):
    """Contact a customer only if the expected saving is more than the offer cost.
    Returns (number contacted, net rupees using what really happened)."""
    value = SAVE_RATE * MONTHS_SAVED * df["price_per_month"].to_numpy()
    pick = p * value > OFFER_COST
    return int(pick.sum()), float((value * df["churn"].to_numpy())[pick].sum() - OFFER_COST * pick.sum())

def scores(df, p):
    y = df["churn"].to_numpy()
    top = np.argsort(-p)[: len(p) // 10]
    contacted, net = profit(df, p)
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "brier": brier_score_loss(y, p), "churners_in_top10pct": y[top].sum() / y.sum(),
            "contacted": contacted, "net_rupees": net}

def main():
    train, valid, test = load("train"), load("valid"), load("test")
    features = [c for c in train.columns if c not in DROP]
    num = [c for c in features if c not in CAT]
    candidates = {
        "logistic_c0.1": pipeline(LogisticRegression(C=0.1, max_iter=2000), num, True),
        "logistic_c1": pipeline(LogisticRegression(C=1, max_iter=2000), num, True),
    }
    for leaves, trees in [(7, 200), (15, 200), (15, 400)]:
        candidates[f"lgbm_{leaves}leaves_{trees}trees"] = pipeline(lgb.LGBMClassifier(
            num_leaves=leaves, n_estimators=trees, learning_rate=0.03, min_child_samples=200,
            random_state=SEED, verbose=-1), num, False)

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("broadband-churn")
    fitted, valid_pr = {}, {}
    for name, pipe in candidates.items():
        pipe.fit(train[features], train["churn"])
        m = scores(valid, pipe.predict_proba(valid[features])[:, 1])
        with mlflow.start_run(run_name=name):
            mlflow.log_params({"candidate": name, "offer_cost": OFFER_COST, "save_rate": SAVE_RATE})
            mlflow.log_metrics({f"valid_{k}": float(v) for k, v in m.items()})
        fitted[name], valid_pr[name] = pipe, m["pr_auc"]
        print(f"{name:26s} valid PR-AUC {m['pr_auc']:.4f}  ROC-AUC {m['roc_auc']:.4f}")

    # Rule fixed in advance: keep logistic regression unless LightGBM wins by more than the noise
    best = max(valid_pr, key=valid_pr.get)
    simple = max((n for n in valid_pr if n.startswith("logistic")), key=valid_pr.get)
    rng = np.random.default_rng(SEED)
    y, p = valid["churn"].to_numpy(), fitted[best].predict_proba(valid[features])[:, 1]
    boot = [average_precision_score(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(100))]
    chosen = simple if valid_pr[simple] >= valid_pr[best] - np.std(boot) else best

    model = fitted[chosen]
    result = scores(test, model.predict_proba(test[features])[:, 1])     # test set used once
    result = {k: round(float(v), 4) for k, v in result.items()}
    Path("models/broadband").mkdir(parents=True, exist_ok=True)
    Path("reports/broadband").mkdir(parents=True, exist_ok=True)
    joblib.dump(model, "models/broadband/model.joblib")
    card = {"data": "SIMULATED broadband data", "chosen": chosen, "best_on_validation": best,
            "noise_std_pr_auc": round(float(np.std(boot)), 4), "features": features,
            "assumptions": {"offer_cost": OFFER_COST, "save_rate": SAVE_RATE, "months_saved": MONTHS_SAVED},
            "test_churn_rate": round(float(test.churn.mean()), 4), "test": result}
    Path("models/broadband/model_card.json").write_text(json.dumps(card, indent=2))
    Path("reports/broadband/metrics.json").write_text(json.dumps(result, indent=2))
    print(f"\nChosen: {chosen} (best on validation: {best}, noise {np.std(boot):.4f})")
    print("Test:", json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
