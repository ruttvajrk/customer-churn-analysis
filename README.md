# Customer Churn Prediction and Retention Targeting

Predicts which broadband customers are likely to leave at their next renewal, explains why, and
decides who is worth a retention offer.

> **The data is simulated.** No real company or customer data is used. Public broadband churn data
> is very limited, so `synthetic/generate.py` creates 24 months (2023-2024) of it. Scores and rupee
> figures show the method; they are not business results.

**Tools:** Python · SQL (DuckDB) · pandas · scikit-learn · LightGBM · MLflow · FastAPI · Streamlit · Docker · pytest · GitHub Actions

## Run it

Needs Python 3.12 or newer.

```bash
pip install -r requirements-dev.txt
pip install -e .
python synthetic/generate.py                 # raw tables in data/
python -m churn.build_features --data data   # SQL features, time split
python -m churn.train                        # models/ and reports/
pytest -q
uvicorn churn.api:app --port 8000            # docs at http://localhost:8000/docs
streamlit run app.py
```

## Data

About 50,000 customers in seven tables: customers, subscriptions, monthly usage, complaints,
payments, area outages and disconnections. Includes missing speed readings, duplicate tickets,
inconsistent city names and late-recorded payments.

**Churn label:** the plan expires next month and no new plan starts within 30 days.

## Design choices

| Choice | Why |
|---|---|
| Features built in SQL (`sql/features.sql`) as of a month-end cut-off | Only information known at that date; a test deletes all later data and checks nothing changes |
| Split by time: train Mar 2023 - Feb 2024, validate Apr - Jun 2024, test Aug - Oct 2024 | Matches how the model would be used; gaps give labels time to be confirmed |
| Logistic regression kept unless another model wins by more than the noise | Simpler to explain and maintain |
| Probabilities not re-weighted | Needed for the money calculation |
| Offer sent only if risk x saving is more than offer cost | Threshold follows the customer's price |

## Results (later test months, 4.1% churn among customers due for renewal)

| Measure | Value |
|---|---|
| ROC-AUC | 0.757 |
| PR-AUC | 0.210 |
| Churners found in the riskiest 10% | 42% |

LightGBM scored slightly higher on validation (PR-AUC 0.226 vs 0.218), within the noise (0.009).

**Offer assumptions** (top of `src/churn/train.py`): ₹200 per contact, 30% of churners saved,
6 months of revenue kept. See `reports/` for calibration, lift, segments and feature importance.

## API

| Endpoint | Purpose |
|---|---|
| `GET /health` | Model, version and cost assumptions |
| `POST /predict` | One customer's features -> risk, offer decision, top 3 reasons |
| `POST /predict/batch` | Up to 1,000 customers |
| `GET /stats` | Request count, latency and input drift |

## Limitations

- Simulated data: the model can only find patterns the simulator contains.
- Outage hours are by far the strongest driver; real data would likely be more mixed.
- The offer cost and success rate are assumptions. A real project would test offers on a control group.
- Not deployed to a cloud host.
