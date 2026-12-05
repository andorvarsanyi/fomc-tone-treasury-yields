"""DuckDB data layer: build the database and run the SQL files in sql/.

    from fomc_tone import database
    con = database.build()                 # creates data/fomc.duckdb
    database.run_named(con, "tone_terciles")   # a query from sql/04_analysis.sql
"""
from __future__ import annotations

import re
from pathlib import Path

import duckdb
import pandas as pd

from . import config, data

SQL_DIR = config.ROOT / "sql"
DB_FILE = config.ROOT / "data" / "fomc.duckdb"

LABEL_COLUMNS = {   # model column in the predictions file -> column in the database
    config.RULE_NAME: "label_rule", "LM dictionary + LR": "label_lm_lr",
    "TF-IDF + Logistic regression": "label_tfidf_lr", "TF-IDF + Linear SVM": "label_tfidf_svm",
    "TF-IDF + XGBoost": "label_tfidf_xgb", "TextCNN": "label_textcnn", "BiLSTM": "label_bilstm",
    "Ensemble (soft vote)": "label_ensemble", "ens_p_dovish": "p_dovish",
    "ens_p_hawkish": "p_hawkish", "ens_p_neutral": "p_neutral",
}


def run_file(con: duckdb.DuckDBPyConnection, name: str) -> None:
    """Execute every statement of a .sql file (DDL, views)."""
    con.execute((SQL_DIR / name).read_text())


def named_queries(name: str = "04_analysis.sql") -> dict[str, str]:
    """Split a .sql file into the blocks that start with '-- name: <id>'."""
    text = (SQL_DIR / name).read_text()
    parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
    return {parts[i]: parts[i + 1].strip().rstrip(";") for i in range(1, len(parts), 2)}


def run_named(con, query: str, file: str = "04_analysis.sql") -> pd.DataFrame:
    return con.execute(named_queries(file)[query]).df()


def load_tables(con, meta: pd.DataFrame, sentences: pd.DataFrame, yields: pd.DataFrame,
                surprises: pd.DataFrame) -> None:
    """Insert DataFrames into the tables created by 01_schema.sql."""
    run_file(con, "01_schema.sql")
    m = meta.copy()
    m["release_date"] = pd.to_datetime(m["release_date"]).dt.date
    m["press_conference"] = m["press_conference"].fillna(False).astype(bool)
    cols = ["statement_id", "release_date", "chair", "scheduled", "fed_funds_target_low",
            "fed_funds_target_high", "rate_change_bp", "rate_decision", "dissent_count",
            "press_conference", "word_count_excl_votes"]
    con.register("m_df", m[cols])
    con.execute("INSERT INTO statements SELECT * FROM m_df")
    con.unregister("m_df")

    s = sentences.rename(columns=LABEL_COLUMNS)
    s_cols = ["sentence_id", "statement_id", "position", "sentence", "is_decision", "is_admin",
              *LABEL_COLUMNS.values()]
    con.register("s_df", s[s_cols])
    con.execute("INSERT INTO statement_sentences SELECT * FROM s_df")
    con.unregister("s_df")

    y = yields.rename_axis("trade_date").reset_index().melt(
        id_vars="trade_date", var_name="maturity", value_name="yield_pct")
    y["trade_date"] = y["trade_date"].dt.date
    con.register("y_df", y)
    con.execute("INSERT INTO treasury_yields SELECT * FROM y_df")
    con.unregister("y_df")

    f = surprises.rename(columns={"date": "announcement_date"}).copy()
    f["announcement_date"] = f["announcement_date"].dt.date
    f_cols = ["announcement_time", "announcement_date", "kind", "mp1", "ff4", "ed4", "tfut02",
              "tfut05", "tfut10", "sp500", "pc1", "mp_shock", "cbi_shock"]
    con.register("f_df", f[f_cols])
    con.execute("INSERT INTO fomc_surprises SELECT * FROM f_df")
    con.unregister("f_df")
    run_file(con, "03_event_views.sql")


def build(path: Path | str = DB_FILE) -> duckdb.DuckDBPyConnection:
    """Build the database from data/raw and data/processed (run notebook 02 first)."""
    Path(path).unlink(missing_ok=True)
    con = duckdb.connect(str(path))
    meta, _ = data.load_statements()
    pred = pd.read_csv(config.DATA_PROCESSED / "statement_sentence_predictions.csv")
    load_tables(con, meta, pred, data.load_yields(), data.load_jk_surprises())
    return con
