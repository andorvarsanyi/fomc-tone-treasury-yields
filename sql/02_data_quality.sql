-- =====================================================================
-- 02_data_quality.sql  ·  Checks run after every database build.
-- Each query returns ONE row: check name, number of offending rows.
-- A healthy database returns 0 for the "must be 0" checks.
-- =====================================================================

-- name: dq_checks
WITH
statements_without_sentences AS (
    SELECT COUNT(*) AS n
    FROM statements s
    LEFT JOIN statement_sentences t USING (statement_id)
    WHERE t.statement_id IS NULL
),
sentences_without_statement AS (
    SELECT COUNT(*) AS n
    FROM statement_sentences t
    LEFT JOIN statements s USING (statement_id)
    WHERE s.statement_id IS NULL
),
duplicate_release_dates AS (            -- two scheduled statements on one day?
    SELECT COUNT(*) AS n FROM (
        SELECT release_date FROM statements WHERE scheduled
        GROUP BY release_date HAVING COUNT(*) > 1)
),
missing_2y_yields AS (                  -- trading days with no 2-year yield
    SELECT COUNT(*) AS n FROM treasury_yields
    WHERE maturity = '2Y' AND yield_pct IS NULL
),
scheduled_without_surprise AS (         -- scheduled statements not matched to JK data
    SELECT COUNT(*) AS n
    FROM statements s
    LEFT JOIN fomc_surprises f
           ON f.announcement_date = s.release_date AND f.kind = 'Scheduled'
    WHERE s.scheduled AND f.announcement_date IS NULL
),
repeated_sentences AS (                 -- boilerplate: same sentence in >1 statement
    SELECT COUNT(*) AS n FROM (
        SELECT sentence FROM statement_sentences
        GROUP BY sentence HAVING COUNT(DISTINCT statement_id) > 1)
)
SELECT 'statements without sentences (must be 0)'   AS check_name, n FROM statements_without_sentences
UNION ALL SELECT 'sentences without statement (must be 0)', n FROM sentences_without_statement
UNION ALL SELECT 'duplicate scheduled release dates (must be 0)', n FROM duplicate_release_dates
UNION ALL SELECT 'trading days missing the 2Y yield', n FROM missing_2y_yields
UNION ALL SELECT 'scheduled statements without intraday surprise', n FROM scheduled_without_surprise
UNION ALL SELECT 'distinct sentences re-used across statements', n FROM repeated_sentences;
