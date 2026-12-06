-- Source table: state_fraud (built by src/analyse_rbi_fraud.py from the RBI state-wise file)
-- One row per state and fiscal year: frauds, amount_crore, avg_value_inr, is_overseas.
-- Dialect: SQLite. Window functions need SQLite 3.25 or later.

-- Q1: National totals by year, with year-on-year change
WITH totals AS (
    SELECT fiscal_year,
           SUM(frauds)       AS frauds,
           SUM(amount_crore) AS amount_crore
    FROM state_fraud
    GROUP BY fiscal_year
)
SELECT fiscal_year,
       frauds,
       ROUND(amount_crore, 2) AS amount_crore,
       ROUND(100.0 * (frauds - LAG(frauds) OVER w) / LAG(frauds) OVER w, 1)                 AS frauds_yoy_pct,
       ROUND(100.0 * (amount_crore - LAG(amount_crore) OVER w) / LAG(amount_crore) OVER w, 1) AS amount_yoy_pct
FROM totals
WINDOW w AS (ORDER BY fiscal_year);

-- Q2: Top 10 domestic states by fraud count in 2020-21, with share and cumulative share
SELECT state,
       frauds,
       ROUND(100.0 * frauds / SUM(frauds) OVER (), 1) AS share_pct,
       ROUND(100.0 * SUM(frauds) OVER (ORDER BY frauds DESC ROWS UNBOUNDED PRECEDING)
             / SUM(frauds) OVER (), 1)                AS cumulative_pct
FROM state_fraud
WHERE fiscal_year = '2020-21'
  AND is_overseas = 0
  AND frauds IS NOT NULL
ORDER BY frauds DESC
LIMIT 10;

-- Q3: Fastest-growing states in fraud count, 2018-19 to 2020-21 (bases under 50 excluded)
WITH a AS (
    SELECT state, frauds FROM state_fraud
    WHERE fiscal_year = '2018-19' AND is_overseas = 0
),
b AS (
    SELECT state, frauds FROM state_fraud
    WHERE fiscal_year = '2020-21' AND is_overseas = 0
)
SELECT b.state,
       a.frauds AS frauds_2018_19,
       b.frauds AS frauds_2020_21,
       ROUND(100.0 * (b.frauds - a.frauds) / a.frauds, 1) AS growth_pct
FROM b
JOIN a ON a.state = b.state
WHERE a.frauds >= 50
ORDER BY growth_pct DESC
LIMIT 10;

-- Q4: Average value per fraud in rupees, national, by year
SELECT fiscal_year,
       ROUND(SUM(amount_crore) * 1e7 / SUM(frauds), 0) AS avg_value_per_fraud_inr
FROM state_fraud
WHERE frauds IS NOT NULL
GROUP BY fiscal_year
ORDER BY fiscal_year;

-- Q5: Share of domestic frauds held by the top 3 states, by year
WITH ranked AS (
    SELECT fiscal_year,
           frauds,
           ROW_NUMBER() OVER (PARTITION BY fiscal_year ORDER BY frauds DESC) AS rn,
           SUM(frauds)  OVER (PARTITION BY fiscal_year)                      AS year_total
    FROM state_fraud
    WHERE is_overseas = 0 AND frauds IS NOT NULL
)
SELECT fiscal_year,
       ROUND(100.0 * SUM(CASE WHEN rn <= 3 THEN frauds END) / MAX(year_total), 1) AS top3_share_pct
FROM ranked
GROUP BY fiscal_year
ORDER BY fiscal_year;
