"""Synthetic broadband churn data, Jan 2023 - Dec 2024. NOT real customer data.
Run: python generate.py   (writes CSV files to ./data). Needs numpy and pandas."""
from pathlib import Path
import numpy as np, pandas as pd

rng = np.random.default_rng(42)
OUT = Path("data"); OUT.mkdir(exist_ok=True)
MONTHS = pd.date_range("2023-01-01", "2024-12-01", freq="MS")
T = len(MONTHS)
N0, N_NEW = 36000, 14000
N = N0 + N_NEW
A = 200  # service areas
CITIES = ["Bengaluru", "Hyderabad", "Pune", "Chennai", "Bhubaneswar", "Kolkata"]
VARIANTS = {"Bengaluru": ["Bangalore", "bengaluru "], "Bhubaneswar": ["Bhubaneshwar"],
            "Kolkata": ["Calcutta"], "Hyderabad": ["hyderabad"], "Pune": ["PUNE"], "Chennai": ["Chennai "]}
sig = lambda x: 1 / (1 + np.exp(-x))

# ---------------- areas (hidden: quality, competitor launch month)
area_city = rng.integers(0, len(CITIES), A)
area_bad = rng.gamma(1.5, 1.0, A)                       # outage proneness
area_cong = rng.beta(2, 8, A)                           # congestion
competitor = np.where(rng.random(A) < 0.25, rng.integers(3, T, A), 999)

# outages
out_rows, out_hours = [], np.zeros((A, T))
for m, start in enumerate(MONTHS):
    spike = np.where(rng.random(A) < 0.04, 4.0, 1.0)
    n = rng.poisson(0.8 * area_bad * spike)
    for a in np.repeat(np.arange(A), n):
        dur = round(float(rng.lognormal(0.7, 0.8)), 1)
        out_hours[a, m] += dur
        ts = start + pd.Timedelta(minutes=int(rng.integers(0, start.days_in_month * 1440)))
        out_rows.append((f"AR{a:03d}", ts, dur,
                         rng.choice(["fiber_cut", "power", "equipment", "maintenance"], p=[.3, .3, .25, .15])))
outages = pd.DataFrame(out_rows, columns=["area_id", "start_time", "duration_hours", "cause"])

# ---------------- customers
area = rng.integers(0, A, N)
join_m = np.concatenate([-rng.integers(1, 49, N0), rng.integers(0, T, N_NEW)])  # month index of joining
fiber = rng.random(N) < 0.72
router = rng.choice(["single_band", "dual_band", "wifi6"], N, p=[.3, .55, .15])
channel = rng.choice(["online", "field_sales", "referral", "partner"], N, p=[.35, .35, .2, .1])
speed = rng.choice([40, 100, 200, 300], N, p=[.3, .4, .2, .1])
plan = rng.choice([1, 3, 12], N, p=[.6, .3, .1])
base_price = pd.Series(speed).map({40: 499, 100: 799, 200: 999, 300: 1499}).to_numpy().astype(float)
join_date = pd.to_datetime([(MONTHS[0] + pd.DateOffset(months=int(j))) for j in join_m]) \
    + pd.to_timedelta(rng.integers(0, 28, N), unit="D")
day = join_date.day.to_numpy()
# first expiry month index that falls inside the window
next_exp = np.where(join_m >= 0, join_m + plan, rng.integers(0, plan))
base_gb = rng.lognormal(np.log(180), 0.55, N)
devices = 1 + rng.poisson(3, N)
price_sens = rng.normal(0, 1, N)                        # hidden
late_habit = rng.beta(1.3, 9, N)                        # partly visible through payments
unhappy = np.zeros(N)                                   # hidden state, builds up over time
alive = np.ones(N, bool)

subs, usage, comps, pays, disc_rows = [], [], [], [], []
complaint_hist = np.zeros((N, T))
usage_hist = np.full((N, T), np.nan)
start_of = lambda idx, m: MONTHS[m] + pd.to_timedelta(day[idx] - 1, unit="D")

def add_sub(idx, start, price, discount):
    subs.append(pd.DataFrame({"customer_id": idx, "plan_speed_mbps": speed[idx], "plan_months": plan[idx],
        "price": price, "discount": discount, "start_date": start,
        "expiry_date": [s + pd.DateOffset(months=int(p)) for s, p in zip(start, plan[idx])]}))

# opening subscriptions for the existing base (period running on 1 Jan 2023)
ex = np.arange(N0)
op = np.array([MONTHS[0] + pd.DateOffset(months=int(next_exp[i] - plan[i])) + pd.Timedelta(days=int(day[i] - 1)) for i in ex])
add_sub(ex, pd.DatetimeIndex(op), base_price[ex] * plan[ex], np.zeros(N0))

true_churn = []
for m, month in enumerate(MONTHS):
    # ---- 1. renewal decisions, based on what happened up to LAST month
    due = np.where(alive & (next_exp == m) & (join_m < m))[0]
    if len(due):
        h1 = out_hours[area[due], m - 1] if m >= 1 else 0
        h2 = out_hours[area[due], m - 2] if m >= 2 else 0
        tickets = complaint_hist[due, max(0, m - 3):m].sum(1) if m else np.zeros(len(due))
        drop = np.zeros(len(due))
        if m >= 4:
            prev = np.nanmean(np.where(np.isnan(usage_hist[due, m-4:m-1]), 0, usage_hist[due, m-4:m-1]), axis=1)
            drop = np.clip(1 - np.nan_to_num(usage_hist[due, m-1]) / np.maximum(prev, 1), 0, 1)
        tenure = m - join_m[due]
        disc_end = ((tenure >= 6) & (tenure < 6 + plan[due])).astype(float)
        score = (-5.2 + 0.075 * np.minimum(h1 + h2, 40) + 2.2 * area_cong[area[due]]
                 + 0.55 * np.minimum(tickets, 4) + 1.3 * unhappy[due] + 2.0 * drop
                 + 1.6 * late_habit[due] + disc_end * (0.5 + 0.3 * price_sens[due])
                 + 0.9 * (competitor[area[due]] <= m) - 0.35 * (plan[due] == 12)
                 + 0.25 * (router[due] == "single_band") - 0.012 * np.minimum(tenure, 36)
                 + rng.normal(0, 0.6, len(due)))
        gone = rng.random(len(due)) < sig(score)
        for i in due[gone]:
            true_churn.append((i, str(month.date())[:7], "non_renewal"))
        alive[due[gone]] = False
        keep = due[~gone]
        if len(keep):
            late = np.minimum(rng.poisson(late_habit[keep] * 20), 29)
            t = m - join_m[keep]
            price = base_price[keep] * plan[keep] * np.where(m >= 15, 1.08, 1.0)  # price rise April 2024
            discount = np.where(rng.random(len(keep)) < 0.08, np.round(price * 0.1), 0)
            st = pd.DatetimeIndex(start_of(keep, m))
            add_sub(keep, st, price.round(), discount)
            pays.append(pd.DataFrame({"customer_id": keep, "paid_date": st + pd.to_timedelta(late, unit="D"),
                "amount": (price - discount).round(), "days_late": late}))
            next_exp[keep] = m + plan[keep]
    # ---- 2. new joiners
    new = np.where(join_m == m)[0]
    if len(new):
        st = pd.DatetimeIndex(join_date[new])
        price = base_price[new] * plan[new]
        discount = np.round(price * 0.2)
        add_sub(new, st, price, discount)
        pays.append(pd.DataFrame({"customer_id": new, "paid_date": st, "amount": price - discount, "days_late": 0}))
    # ---- 3. mid-plan disconnection (moving house etc., not predictable)
    act = np.where(alive & (join_m <= m))[0]
    moved = act[(rng.random(len(act)) < 0.0025) & (next_exp[act] > m)]
    for i in moved:
        true_churn.append((i, str(month.date())[:7], "disconnect"))
    disc_rows.append(pd.DataFrame({"customer_id": moved,
        "request_date": month + pd.to_timedelta(rng.integers(0, 28, len(moved)), unit="D")}))
    alive[moved] = False
    act = np.where(alive & (join_m <= m))[0]
    # ---- 4. this month's experience
    hrs = out_hours[area[act], m]
    ratio = np.clip(0.9 - 0.55 * area_cong[area[act]] - 0.08 * (router[act] == "single_band")
                    + rng.normal(0, 0.08, len(act)), 0.15, 1.05)
    rate = 0.015 + 0.006 * np.minimum(hrs, 30) + 0.12 * np.clip(0.7 - ratio, 0, 1) + 0.05 * unhappy[act]
    n_t = rng.poisson(rate)
    complaint_hist[act, m] = n_t
    who = np.repeat(act, n_t)
    if len(who):
        opened = month + pd.to_timedelta(rng.integers(0, month.days_in_month * 1440, len(who)), unit="min")
        fix = rng.lognormal(3.0, 1.0, len(who))          # hours to close
        reopened = (rng.random(len(who)) < 0.12).astype(int)
        comps.append(pd.DataFrame({"customer_id": who, "opened_at": opened,
            "closed_at": opened + pd.to_timedelta(fix.round(1), unit="h"),
            "type": rng.choice(["no_internet", "slow_speed", "billing", "router", "other"], len(who), p=[.35, .3, .15, .12, .08]),
            "reopened": reopened}))
        np.add.at(unhappy, who, 0.05 * (fix > 48) + 0.12 * reopened)
    unhappy[act] = np.clip(0.75 * unhappy[act] + 0.012 * np.minimum(hrs, 30)
                           + 0.25 * np.clip(0.65 - ratio, 0, 1) + rng.normal(0, 0.09, len(act))
                           + 0.25 * (competitor[area[act]] == m), 0, 2)
    gb = base_gb[act] * np.exp(rng.normal(0, 0.18, len(act))) * np.clip(1 - 0.45 * unhappy[act], 0.1, 1)
    days = np.clip(rng.binomial(month.days_in_month, np.clip(0.94 - 0.3 * unhappy[act], 0.2, 1)), 0, 31)
    usage_hist[act, m] = gb
    usage.append(pd.DataFrame({"customer_id": act, "month": month, "data_gb": gb.round(1),
        "avg_speed_mbps": (speed[act] * ratio).round(1), "active_days": days,
        "connected_devices": np.maximum(1, devices[act] + rng.integers(-1, 2, len(act))),
        "router_restarts": rng.poisson(0.5 + 0.08 * np.minimum(hrs, 30) + unhappy[act])}))

# ---------------- assemble and add real-world mess
cid = lambda s: "C" + s.astype(str).str.zfill(6)
city = np.array(CITIES, dtype=object)[area_city[area]]
for i in np.where(rng.random(N) < 0.06)[0]:
    city[i] = rng.choice(VARIANTS[city[i]])
customers = pd.DataFrame({"customer_id": np.arange(N), "city": city, "area_id": [f"AR{a:03d}" for a in area],
    "join_date": join_date, "connection_type": np.where(fiber, "fiber", "cable"),
    "router_type": router, "acquisition_channel": channel})
subs = pd.concat(subs, ignore_index=True)
usage = pd.concat(usage, ignore_index=True)
usage.loc[rng.random(len(usage)) < 0.05, "avg_speed_mbps"] = np.nan
comps = pd.concat(comps, ignore_index=True)
comps = pd.concat([comps, comps.sample(frac=0.01, random_state=1)], ignore_index=True).sort_values("opened_at")
comps.loc[comps.closed_at > "2025-01-01", "closed_at"] = pd.NaT
pays = pd.concat(pays, ignore_index=True)
pays["method"] = rng.choice(["upi", "card", "netbanking", "cash"], len(pays), p=[.6, .18, .12, .1])
lag = np.where(rng.random(len(pays)) < 0.03, rng.integers(5, 41, len(pays)), rng.integers(0, 2, len(pays)))
pays["recorded_date"] = pays.paid_date + pd.to_timedelta(lag, unit="D")
pays = pays[pays.paid_date <= "2024-12-31"].sort_values("paid_date")
disc = pd.concat(disc_rows, ignore_index=True)

for name, df in [("customers", customers), ("subscriptions", subs), ("usage_monthly", usage),
                 ("complaints", comps), ("payments", pays), ("disconnections", disc)]:
    df = df.copy(); df["customer_id"] = cid(df["customer_id"])
    df.to_csv(OUT / f"{name}.csv", index=False, date_format="%Y-%m-%d %H:%M" if name == "complaints" else "%Y-%m-%d")
    print(f"{name:15s} {len(df):>9,}")
outages.sort_values("start_time").to_csv(OUT / "outages.csv", index=False, date_format="%Y-%m-%d %H:%M")
print(f"{'outages':15s} {len(outages):>9,}")

tc = pd.DataFrame(true_churn, columns=["i", "month", "kind"])
active = usage.groupby("month").size()
rate = tc.groupby("month").size().reindex([str(m.date())[:7] for m in MONTHS], fill_value=0).to_numpy() / active.to_numpy()
print("monthly churn % (mean, min, max):", round(rate.mean()*100, 2), round(rate.min()*100, 2), round(rate.max()*100, 2))
print("churned customers:", len(tc), "| active at end:", int((alive).sum()))
