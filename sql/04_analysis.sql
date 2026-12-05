-- =====================================================================
-- 04_analysis.sql  ·  Analytical queries (results shown in notebook 04).
-- Each block starts with "-- name: <query name>".
-- =====================================================================

-- name: fomc_day_volatility
-- Are yields more volatile on (scheduled) FOMC statement days?
WITH fomc_days AS (
    SELECT DISTINCT event_date FROM v_event_daily WHERE event_date IS NOT NULL
),
flagged AS (
    SELECT c.maturity, c.change_bp,
           EXISTS (SELECT 1 FROM fomc_days f WHERE f.event_date = c.trade_date) AS is_fomc_day
    FROM v_daily_changes c
    WHERE c.change_bp IS NOT NULL
      AND c.trade_date BETWEEN DATE '2000-02-01' AND DATE '2022-12-23'
)
SELECT maturity,
       ROUND(STDDEV(change_bp) FILTER (WHERE is_fomc_day), 2)     AS sd_fomc_days,
       ROUND(STDDEV(change_bp) FILTER (WHERE NOT is_fomc_day), 2) AS sd_other_days,
       ROUND(VARIANCE(change_bp) FILTER (WHERE is_fomc_day)
             / VARIANCE(change_bp) FILTER (WHERE NOT is_fomc_day), 2) AS variance_ratio,
       COUNT(*) FILTER (WHERE is_fomc_day)                         AS n_fomc_days
FROM flagged
WHERE maturity IN ('3M', '6M', '1Y', '2Y', '5Y', '10Y')
GROUP BY maturity
ORDER BY CASE maturity WHEN '3M' THEN 1 WHEN '6M' THEN 2 WHEN '1Y' THEN 3
                       WHEN '2Y' THEN 4 WHEN '5Y' THEN 5 ELSE 6 END;

-- name: tone_terciles
-- Average 30-minute 2-year move by tercile of the tone surprise and regime.
WITH t AS (
    SELECT *,
           NTILE(3) OVER (ORDER BY d_ensemble) AS tercile,
           CASE WHEN release_date < DATE '2008-12-16' THEN '1 Pre-ZLB 2000-08'
                WHEN release_date < DATE '2015-12-16' THEN '2 ZLB & QE 2008-15'
                ELSE '3 Post-2015' END        AS regime
    FROM v_event_intraday
    WHERE d_ensemble IS NOT NULL
)
SELECT regime,
       CASE tercile WHEN 1 THEN 'dovish third' WHEN 2 THEN 'middle' ELSE 'hawkish third' END AS tone_group,
       COUNT(*)                      AS n_events,
       ROUND(AVG(tfut02), 2)         AS avg_2y_move_bp,
       ROUND(STDDEV(tfut02), 2)      AS sd_2y_move_bp,
       ROUND(AVG(mp1), 2)            AS avg_mp1_bp
FROM t
GROUP BY regime, tercile
ORDER BY regime, tercile;

-- name: by_chair
-- Market reaction and tone by Fed Chair (scheduled statements, intraday data).
SELECT chair,
       COUNT(*)                                  AS statements,
       MIN(release_date)                         AS first_statement,
       MAX(release_date)                         AS last_statement,
       ROUND(AVG(h_ensemble), 3)                 AS avg_hawkishness,
       ROUND(AVG(ABS(tfut02)), 2)                AS avg_abs_2y_move_bp,
       ROUND(CORR(d_ensemble, tfut02), 3)        AS corr_tone_surprise_2y
FROM v_event_intraday
GROUP BY chair
ORDER BY first_statement;

-- name: biggest_tone_surprises
-- The ten largest tone changes (either direction) and what the 2Y did.
SELECT release_date, chair,
       ROUND(h_ensemble, 3)  AS hawkishness,
       ROUND(d_ensemble, 3)  AS tone_surprise,
       rate_change_bp,
       ROUND(mp1, 1)         AS mp1_bp,
       ROUND(tfut02, 1)      AS move_2y_30min_bp
FROM v_event_intraday
WHERE d_ensemble IS NOT NULL
ORDER BY ABS(d_ensemble) DESC
LIMIT 10;

-- name: rolling_tone
-- Moving average of hawkishness over the last 8 scheduled meetings (~1 year).
SELECT release_date,
       ROUND(h_ensemble, 3) AS hawkishness,
       ROUND(AVG(h_ensemble) OVER (ORDER BY release_date
                                   ROWS BETWEEN 7 PRECEDING AND CURRENT ROW), 3) AS hawkishness_8m_avg
FROM v_tone_surprise
ORDER BY release_date;
