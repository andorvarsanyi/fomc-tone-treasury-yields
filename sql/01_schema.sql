-- =====================================================================
-- 01_schema.sql  ·  Tables of the FOMC tone database (DuckDB)
-- Loaded by scripts/build_database.py; every table is rebuilt from the
-- files in data/raw and data/processed, so the database is disposable.
-- =====================================================================

-- One row per FOMC post-meeting statement (Feb 2000 - Sep 2026).
CREATE OR REPLACE TABLE statements (
    statement_id          VARCHAR PRIMARY KEY,   -- e.g. '2016-12-14_statement'
    release_date          DATE     NOT NULL,
    chair                 VARCHAR,
    scheduled             BOOLEAN  NOT NULL,     -- FALSE = unscheduled (emergency) meeting
    fed_funds_target_low  DOUBLE,
    fed_funds_target_high DOUBLE,
    rate_change_bp        DOUBLE,                -- change in the target, basis points
    rate_decision         VARCHAR,               -- hike / cut / hold
    dissent_count         INTEGER,
    press_conference      BOOLEAN,
    word_count_excl_votes INTEGER
);

-- One row per sentence of a statement, with the label of every model.
-- Labels: 0 = dovish, 1 = hawkish, 2 = neutral.
CREATE OR REPLACE TABLE statement_sentences (
    sentence_id           VARCHAR PRIMARY KEY,
    statement_id          VARCHAR NOT NULL REFERENCES statements (statement_id),
    position              INTEGER,
    sentence              VARCHAR,
    is_decision           BOOLEAN,               -- announces the rate decision
    is_admin              BOOLEAN,               -- administrative, excluded from tone
    label_rule            TINYINT,
    label_lm_lr           TINYINT,
    label_tfidf_lr        TINYINT,
    label_tfidf_svm       TINYINT,
    label_tfidf_xgb       TINYINT,
    label_textcnn         TINYINT,
    label_bilstm          TINYINT,
    label_ensemble        TINYINT,
    p_dovish              DOUBLE,                -- ensemble probabilities
    p_hawkish             DOUBLE,
    p_neutral             DOUBLE
);

-- Daily US Treasury par yields in LONG format (one row per date x maturity).
CREATE OR REPLACE TABLE treasury_yields (
    trade_date  DATE    NOT NULL,
    maturity    VARCHAR NOT NULL,                -- '3M', '2Y', '10Y', ...
    yield_pct   DOUBLE,
    PRIMARY KEY (trade_date, maturity)
);

-- 30-minute high-frequency surprises around FOMC announcements
-- (Jarocinski & Karadi 2020, updated). All rates in basis points.
CREATE OR REPLACE TABLE fomc_surprises (
    announcement_time TIMESTAMP NOT NULL,
    announcement_date DATE      NOT NULL,
    kind              VARCHAR,                   -- Scheduled / Unscheduled
    mp1               DOUBLE,                    -- fed funds futures, current meeting
    ff4               DOUBLE,
    ed4               DOUBLE,
    tfut02            DOUBLE,                    -- 2-year Treasury futures yield
    tfut05            DOUBLE,
    tfut10            DOUBLE,
    sp500             DOUBLE,                    -- S&P 500, percent
    pc1               DOUBLE,
    mp_shock          DOUBLE,
    cbi_shock         DOUBLE
);
