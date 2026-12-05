-- =====================================================================
-- 03_event_views.sql  ·  The event-study data set, built in SQL.
-- Mirrors notebook 03 (pandas); notebook 04 checks that both agree.
-- =====================================================================

-- 1) Hawkishness index per statement: (hawkish - dovish) / sentences,
--    excluding administrative sentences and the rate-decision sentence.
CREATE OR REPLACE VIEW v_statement_tone AS
SELECT
    s.statement_id,
    s.release_date,
    s.scheduled,
    s.chair,
    s.rate_change_bp,
    COUNT(*)                                                             AS n_sentences,
    (SUM(CASE WHEN t.label_ensemble = 1 THEN 1 ELSE 0 END)
     - SUM(CASE WHEN t.label_ensemble = 0 THEN 1 ELSE 0 END)) / COUNT(*) AS h_ensemble,
    (SUM(CASE WHEN t.label_tfidf_lr = 1 THEN 1 ELSE 0 END)
     - SUM(CASE WHEN t.label_tfidf_lr = 0 THEN 1 ELSE 0 END)) / COUNT(*) AS h_tfidf_lr,
    AVG(t.p_hawkish - t.p_dovish)                                        AS h_ensemble_prob
FROM statements s
JOIN statement_sentences t USING (statement_id)
WHERE NOT t.is_admin AND NOT t.is_decision
GROUP BY ALL;

-- 2) Tone surprise = change versus the PREVIOUS SCHEDULED statement
--    (window function LAG over scheduled statements only).
CREATE OR REPLACE VIEW v_tone_surprise AS
SELECT
    *,
    h_ensemble - LAG(h_ensemble) OVER (ORDER BY release_date) AS d_ensemble,
    h_tfidf_lr - LAG(h_tfidf_lr) OVER (ORDER BY release_date) AS d_tfidf_lr,
    LAG(release_date) OVER (ORDER BY release_date)            AS previous_statement
FROM v_statement_tone
WHERE scheduled;

-- 3) Daily 2-year yield change in basis points for every trading day.
CREATE OR REPLACE VIEW v_daily_changes AS
SELECT
    trade_date,
    maturity,
    100 * (yield_pct - LAG(yield_pct) OVER (PARTITION BY maturity ORDER BY trade_date)) AS change_bp
FROM treasury_yields;

-- 4) Event day = first trading day on or after the release (a Sunday
--    release maps to Monday). ASOF JOIN finds the next trading day.
CREATE OR REPLACE VIEW v_event_daily AS
WITH trading_days AS (
    SELECT DISTINCT trade_date FROM treasury_yields WHERE maturity = '2Y'
),
event_day AS (
    SELECT ts.*, d.trade_date AS event_date
    FROM v_tone_surprise ts
    ASOF LEFT JOIN trading_days d ON d.trade_date >= ts.release_date
)
SELECT e.*, c.change_bp AS d2y_daily
FROM event_day e
LEFT JOIN v_daily_changes c ON c.trade_date = e.event_date AND c.maturity = '2Y';

-- 5) Intraday event data set: 30-minute Treasury futures moves.
CREATE OR REPLACE VIEW v_event_intraday AS
SELECT ts.*, f.mp1, f.pc1, f.tfut02, f.tfut05, f.tfut10, f.sp500
FROM v_tone_surprise ts
JOIN fomc_surprises f
  ON f.announcement_date = ts.release_date AND f.kind = 'Scheduled'
QUALIFY ROW_NUMBER() OVER (PARTITION BY ts.statement_id ORDER BY f.announcement_time) = 1;
