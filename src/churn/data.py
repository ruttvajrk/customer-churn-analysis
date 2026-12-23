"""Column lists, loading and validation for the broadband feature tables (simulated data)."""
from pathlib import Path
import pandas as pd

TARGET, ID_COL, DATE_COL = "churn", "customer_id", "snapshot_date"

CATEGORY_VALUES = {
    "city": ["bengaluru", "bhubaneswar", "chennai", "hyderabad", "kolkata", "pune"],
    "connection_type": ["cable", "fiber"],
    "router_type": ["dual_band", "single_band", "wifi6"],
    "acquisition_channel": ["field_sales", "online", "partner", "referral"],
    "last_pay_method": ["card", "cash", "netbanking", "unknown", "upi"],
}
CATEGORICAL_COLS = list(CATEGORY_VALUES)
NUMERIC_COLS = [
    "tenure_months", "plan_speed_mbps", "plan_months", "price", "discount", "price_per_month",
    "gb_1m", "gb_3m", "gb_trend", "active_days_1m", "active_days_trend", "speed_ratio_3m",
    "speed_missing_3m", "restarts_3m", "devices_max_3m", "tickets_30d", "tickets_90d",
    "reopened_90d", "open_tickets", "service_tickets_90d", "avg_fix_hours_90d",
    "outage_hrs_30d", "outage_hrs_60d", "outage_count_60d", "avg_days_late", "max_days_late",
]
# Blank is meaningful for these (no tickets, no past payment, speed never measured)
OPTIONAL_COLS = ["gb_trend", "active_days_trend", "speed_ratio_3m", "avg_fix_hours_90d",
                 "avg_days_late", "max_days_late"]
FEATURES = NUMERIC_COLS + CATEGORICAL_COLS


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["last_pay_method"] = df["last_pay_method"].fillna("unknown")
    df[NUMERIC_COLS] = df[NUMERIC_COLS].apply(pd.to_numeric).astype(float)
    return df


def validate(df: pd.DataFrame, require_target: bool = True) -> None:
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    for col, allowed in CATEGORY_VALUES.items():
        unknown = set(df[col].unique()) - set(allowed)
        if unknown:
            raise ValueError(f"Unexpected values in {col}: {sorted(map(str, unknown))}")
    required = [c for c in NUMERIC_COLS if c not in OPTIONAL_COLS]
    if df[required].isna().any().any():
        raise ValueError("Missing values in required numeric columns")
    if (df[NUMERIC_COLS] < 0).any().any():
        raise ValueError("Negative values in numeric columns")
    if require_target and (TARGET not in df.columns or not df[TARGET].isin([0, 1]).all()):
        raise ValueError("Target 'churn' must be present and 0/1")


def load(path: str | Path) -> pd.DataFrame:
    df = clean(pd.read_csv(path).dropna(subset=[TARGET]))
    validate(df)
    return df
