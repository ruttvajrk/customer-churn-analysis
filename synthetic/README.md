# Synthetic broadband churn data (Jan 2023 - Dec 2024)

**This is simulated data. It is not from any real company or customer.** Keep this note if you publish it.

Run `python generate.py` to recreate the files (needs numpy and pandas; fixed random seed).

| File | One row per | Columns |
|---|---|---|
| customers.csv | customer | customer_id, city, area_id, join_date, connection_type, router_type, acquisition_channel |
| subscriptions.csv | plan period | customer_id, plan_speed_mbps, plan_months, price, discount, start_date, expiry_date |
| usage_monthly.csv | customer per month | customer_id, month, data_gb, avg_speed_mbps, active_days, connected_devices, router_restarts |
| complaints.csv | ticket | customer_id, opened_at, closed_at, type, reopened |
| payments.csv | payment | customer_id, paid_date, amount, days_late, method, recorded_date |
| outages.csv | outage | area_id, start_time, duration_hours, cause |
| disconnections.csv | disconnect request | customer_id, request_date |

## Churn label (you build it)
At the end of month t, take customers whose plan expires in month t+1.
Churn = 1 if no new plan starts within 30 days of that expiry.
Mid-plan disconnections are separate and mostly not predictable.

## Suggested time split (month t)
Train Mar 2023 - Feb 2024, validation Apr - Jun 2024, test Aug - Oct 2024.

## Traps to handle
- About 5% of speed readings are missing.
- Some complaint tickets are duplicated.
- City names are spelled in different ways.
- Some payments are recorded late: use only rows with recorded_date on or before your cut-off date.
- Never use anything dated after the end of month t.
