import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))  # lets the app import churn without installing

import pandas as pd
import streamlit as st

from churn.api import MODEL_DIR, ModelBundle


@st.cache_resource
def get_model() -> ModelBundle:
    return ModelBundle(MODEL_DIR)


model = get_model()
samples = pd.read_csv(MODEL_DIR / "sample_customers.csv")

st.title("Customer Churn Risk")
st.caption(f"Model: {model.card['chosen_model']} · test ROC-AUC {model.card['test']['roc_auc']:.3f} "
           "· simulated broadband data")

cid = st.selectbox("Customer", samples["customer_id"])
row = samples[samples.customer_id == cid].head(1).copy()

st.write("Change a few values to see how the risk moves:")
col1, col2 = st.columns(2)
for i, (name, label) in enumerate([
        ("outage_hrs_60d", "Outage hours (60 days)"), ("tickets_90d", "Complaints (90 days)"),
        ("speed_ratio_3m", "Actual speed / plan speed"), ("gb_trend", "Data use vs 3-month average"),
        ("avg_days_late", "Average days late"), ("tenure_months", "Tenure (months)")]):
    current = row[name].iloc[0]
    with (col1 if i % 2 == 0 else col2):
        row[name] = st.number_input(label, 0.0, value=0.0 if pd.isna(current) else float(current),
                                    key=f"{cid}_{name}")

prob = float(model.predict(row)[0])
threshold = float(model.thresholds(row)[0])
st.metric("Churn probability next renewal", f"{prob * 100:.1f}%")
st.write(f"Expected monthly revenue at risk: **₹{prob * row['price_per_month'].iloc[0]:,.0f}**")
if prob > threshold:
    st.error(f"Send a retention offer: risk is above {threshold * 100:.1f}%.")
else:
    st.success(f"No offer: risk is below {threshold * 100:.1f}%.")
reasons = model.reasons(row)[0]
if reasons:
    st.write("Main factors raising the risk: " + ", ".join(reasons))
