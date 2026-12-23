-- One row per customer due for renewal next month, using only data known on $cutoff
-- ($cutoff = last day of month t). Label columns are the only ones that look ahead.
WITH p AS (SELECT CAST($cutoff AS DATE) AS cutoff),
due AS (          -- plan known on the cut-off date and expiring in month t+1
    SELECT s.customer_id, s.plan_speed_mbps, s.plan_months, s.price, s.discount, s.expiry_date
    FROM subscriptions s, p
    WHERE s.start_date <= p.cutoff
      AND s.expiry_date > p.cutoff AND s.expiry_date <= last_day(p.cutoff + INTERVAL 1 MONTH)
      AND s.customer_id NOT IN (SELECT customer_id FROM disconnections, p WHERE request_date <= p.cutoff)
),
use3 AS (         -- last 3 months of usage
    SELECT u.customer_id,
        sum(data_gb)        FILTER (WHERE u.month = date_trunc('month', p.cutoff)) AS gb_1m,
        avg(data_gb)                                                              AS gb_3m,
        sum(active_days)    FILTER (WHERE u.month = date_trunc('month', p.cutoff)) AS active_days_1m,
        avg(active_days)                                                          AS active_days_3m,
        avg(avg_speed_mbps)                                                       AS speed_3m,
        count(*) - count(avg_speed_mbps)                                          AS speed_missing_3m,
        sum(router_restarts)                                                      AS restarts_3m,
        max(connected_devices)                                                    AS devices_max_3m
    FROM usage_monthly u, p
    WHERE u.month <= p.cutoff AND u.month >= date_trunc('month', p.cutoff) - INTERVAL 2 MONTH
    GROUP BY u.customer_id
),
tickets AS (      -- duplicates removed; a ticket closed after the cut-off counts as still open
    SELECT customer_id,
        count(*) FILTER (WHERE opened_at >= cutoff - INTERVAL 29 DAY)             AS tickets_30d,
        count(*)                                                                  AS tickets_90d,
        sum(reopened_known)                                                       AS reopened_90d,
        count(*) FILTER (WHERE closed_known IS NULL)                              AS open_tickets,
        avg(date_diff('hour', opened_at, closed_known))                           AS avg_fix_hours_90d,
        count(*) FILTER (WHERE type IN ('no_internet', 'slow_speed'))             AS service_tickets_90d
    FROM (SELECT DISTINCT c.customer_id, c.opened_at, c.type, p.cutoff,
              CASE WHEN c.closed_at < p.cutoff + INTERVAL 1 DAY THEN c.closed_at END AS closed_known,
              CASE WHEN c.closed_at < p.cutoff + INTERVAL 1 DAY THEN c.reopened ELSE 0 END AS reopened_known
          FROM complaints c, p
          WHERE c.opened_at < p.cutoff + INTERVAL 1 DAY AND c.opened_at >= p.cutoff - INTERVAL 89 DAY)
    GROUP BY customer_id
),
outage AS (
    SELECT area_id,
        sum(duration_hours) FILTER (WHERE start_time >= p.cutoff - INTERVAL 29 DAY) AS outage_hrs_30d,
        sum(duration_hours)                                                         AS outage_hrs_60d,
        count(*)                                                                    AS outage_count_60d
    FROM outages, p
    WHERE start_time < p.cutoff + INTERVAL 1 DAY AND start_time >= p.cutoff - INTERVAL 59 DAY
    GROUP BY area_id
),
pay AS (          -- only payments already recorded by the cut-off
    SELECT customer_id,
        avg(days_late) AS avg_days_late, max(days_late) AS max_days_late,
        arg_max(method, paid_date) AS last_pay_method
    FROM payments, p
    WHERE recorded_date <= p.cutoff AND paid_date >= p.cutoff - INTERVAL 365 DAY
    GROUP BY customer_id
),
renewed AS (      -- LABEL ONLY: new plan within 30 days of expiry
    SELECT DISTINCT d.customer_id
    FROM due d JOIN subscriptions s
      ON s.customer_id = d.customer_id
     AND s.start_date >= d.expiry_date AND s.start_date <= d.expiry_date + INTERVAL 30 DAY
)
SELECT p.cutoff AS snapshot_date, d.customer_id,
    CASE lower(trim(c.city)) WHEN 'bangalore' THEN 'bengaluru' WHEN 'bhubaneshwar' THEN 'bhubaneswar'
         WHEN 'calcutta' THEN 'kolkata' ELSE lower(trim(c.city)) END              AS city,
    c.connection_type, c.router_type, c.acquisition_channel,
    date_diff('month', c.join_date, p.cutoff)                                     AS tenure_months,
    d.plan_speed_mbps, d.plan_months, d.price, d.discount,
    d.price / d.plan_months                                                       AS price_per_month,
    u.gb_1m, u.gb_3m, u.gb_1m / nullif(u.gb_3m, 0)                               AS gb_trend,
    u.active_days_1m, u.active_days_1m / nullif(u.active_days_3m, 0)             AS active_days_trend,
    u.speed_3m / d.plan_speed_mbps                                                AS speed_ratio_3m,
    u.speed_missing_3m, u.restarts_3m, u.devices_max_3m,
    coalesce(t.tickets_30d, 0) AS tickets_30d, coalesce(t.tickets_90d, 0) AS tickets_90d,
    coalesce(t.reopened_90d, 0) AS reopened_90d, coalesce(t.open_tickets, 0) AS open_tickets,
    coalesce(t.service_tickets_90d, 0) AS service_tickets_90d, t.avg_fix_hours_90d,
    coalesce(o.outage_hrs_30d, 0) AS outage_hrs_30d, coalesce(o.outage_hrs_60d, 0) AS outage_hrs_60d,
    coalesce(o.outage_count_60d, 0) AS outage_count_60d,
    pay.avg_days_late, pay.max_days_late, pay.last_pay_method,
    CASE WHEN d.expiry_date + INTERVAL 30 DAY <= CAST($data_end AS DATE)
         THEN CAST(r.customer_id IS NULL AS INTEGER) END                          AS churn
FROM due d CROSS JOIN p
JOIN customers c USING (customer_id)
JOIN use3 u USING (customer_id)
LEFT JOIN tickets t USING (customer_id)
LEFT JOIN outage o ON o.area_id = c.area_id
LEFT JOIN pay USING (customer_id)
LEFT JOIN renewed r USING (customer_id)
ORDER BY d.customer_id
