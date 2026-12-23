"""Build train / validation / test tables from the raw broadband files.
Run from the repo root:  python src/churn/build_features.py --data data"""
import argparse
from pathlib import Path
import duckdb
import pandas as pd

SQL = (Path(__file__).resolve().parents[2] / "sql" / "features.sql").read_text()
TABLES = ["customers", "subscriptions", "usage_monthly", "complaints", "payments", "outages", "disconnections"]
SPLITS = {"train": ("2023-03", "2024-02"), "valid": ("2024-04", "2024-06"), "test": ("2024-08", "2024-10")}
DATA_END = "2024-12-31"

def connect(data_dir):
    con = duckdb.connect()
    for t in TABLES:
        path = (Path(data_dir) / f"{t}.csv").as_posix().replace("'", "''")
        con.execute(f"CREATE TABLE {t} AS SELECT * FROM read_csv_auto('{path}', header=true, sample_size=-1)")
    return con

def snapshot(con, month):
    cutoff = (pd.Period(month, "M").end_time).date()
    return con.execute(SQL, {"cutoff": str(cutoff), "data_end": DATA_END}).df()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="data/features")
    a = ap.parse_args()
    con, out = connect(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, (first, last) in SPLITS.items():
        df = pd.concat([snapshot(con, str(m)) for m in pd.period_range(first, last, freq="M")], ignore_index=True)
        df.to_csv(out / f"{name}.csv", index=False)
        print(f"{name:6s} rows {len(df):>8,}  churn {df.churn.mean():.3f}")

if __name__ == "__main__":
    main()
