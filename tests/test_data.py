from pathlib import Path

import pandas as pd
import pytest

from churn.data import FEATURES, load, validate

FEATURE_DIR = Path("data/features")
pytestmark = pytest.mark.skipif(not (FEATURE_DIR / "train.csv").exists(), reason="build the features first")


@pytest.fixture(scope="module")
def splits():
    return {n: load(FEATURE_DIR / f"{n}.csv") for n in ("train", "valid", "test")}


def test_time_split_does_not_overlap(splits):
    assert splits["train"].snapshot_date.max() < splits["valid"].snapshot_date.min()
    assert splits["valid"].snapshot_date.max() < splits["test"].snapshot_date.min()


def test_one_row_per_customer_per_month(splits):
    for df in splits.values():
        assert not df.duplicated(["customer_id", "snapshot_date"]).any()


def test_features_exclude_id_date_and_target():
    assert not {"customer_id", "snapshot_date", "churn"} & set(FEATURES)


def test_validate_rejects_bad_input(splits):
    bad = splits["test"].head(5).copy()
    bad.loc[bad.index[0], "router_type"] = "modem"
    with pytest.raises(ValueError, match="router_type"):
        validate(bad)
    with pytest.raises(ValueError, match="tenure_months"):
        validate(splits["test"].head(5).drop(columns=["tenure_months"]))


def test_features_do_not_use_future_data():
    """Delete everything after the cut-off; the features must not change."""
    from churn import build_features as b
    month, cut = "2024-05", "2024-05-31"
    full = b.snapshot(b.connect("data"), month)
    con = b.connect("data")
    for sql in (
            f"DELETE FROM subscriptions WHERE start_date > DATE '{cut}'",
            f"DELETE FROM usage_monthly WHERE month > DATE '{cut}'",
            f"DELETE FROM complaints WHERE opened_at >= DATE '{cut}' + INTERVAL 1 DAY",
            f"UPDATE complaints SET closed_at=NULL, reopened=0 WHERE closed_at >= DATE '{cut}' + INTERVAL 1 DAY",
            f"DELETE FROM payments WHERE recorded_date > DATE '{cut}'",
            f"DELETE FROM outages WHERE start_time >= DATE '{cut}' + INTERVAL 1 DAY",
            f"DELETE FROM disconnections WHERE request_date > DATE '{cut}'"):
        con.execute(sql)
    pd.testing.assert_frame_equal(full.drop(columns="churn"),
                                  b.snapshot(con, month).drop(columns="churn"), check_dtype=False)
