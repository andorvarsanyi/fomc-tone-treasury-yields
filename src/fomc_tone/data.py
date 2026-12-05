"""Loaders that turn the raw downloads into tidy pandas DataFrames.

Every function reads only from data/raw (created by scripts/download_data.py)
and returns a clean DataFrame. No function writes to data/raw.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from . import config

HD = config.DATA_RAW / "fomc_hawkish_dovish"   # Shah, Paturi & Chava (2023) repo
JK = config.DATA_RAW / "jk_surprises"          # Jarocinski & Karadi (2020) update
ST = config.DATA_RAW / "fed_statements"        # FOMC statements corpus

# RoBERTa-large output labels in the Shah et al. files -> our label codes.
_ROBERTA_LABEL = {"LABEL_0": 0, "LABEL_1": 1, "LABEL_2": 2}


def _check(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run `python scripts/download_data.py` first.")
    return path


def clean_text(s: str) -> str:
    """Light normalisation that does not change meaning.

    * repairs UTF-8 text that was decoded as Windows-1252 ("sameâ€\"5-year"
      -> "same—5-year"; 41 labelled sentences are affected),
    * re-joins words broken by PDF hyphenation ("invest- ment" -> "investment"),
    * unifies curly quotes and dashes and collapses whitespace.
    """
    s = str(s)
    if "\u00e2\u20ac" in s or "\u00c3" in s:
        try:
            s = s.encode("cp1252").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            for bad, good in (("\u00e2\u20ac\"", " - "), ("\u00e2\u20ac\u201c", " - "),
                              ("\u00e2\u20ac\u2122", "'"), ("\u00e2\u20ac\u02dc", "'"),
                              ("\u00e2\u20ac\u0153", '"'), ("\u00e2\u20ac\x9d", '"'),
                              ("\u00e2\u20ac", '"')):
                s = s.replace(bad, good)
    s = s.replace("\u2014", " - ").replace("\u2013", " - ")
    s = re.sub(r"(\w)- (\w)", r"\1\2", s)
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", s).strip()


# --------------------------------------------------------------------------
# 1. Hand-labelled sentences (supervised training data)
# --------------------------------------------------------------------------
def load_labelled(seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train and test split for one of the three published seeds.

    Columns: sentence, year, label (0 = dovish, 1 = hawkish, 2 = neutral).
    The 'combine' files pool sentences from minutes, speeches and press
    conferences, exactly as in Shah et al. (2023, Table 3).
    """
    base = HD / "training_data" / "test-and-training"
    out = []
    for split in ("train", "test"):
        f = _check(base / ("training_data" if split == "train" else "test_data") / f"lab-manual-combine-{split}-{seed}.xlsx")
        df = pd.read_excel(f)[["sentence", "year", "label"]]
        df["sentence"] = df["sentence"].map(clean_text)
        out.append(df.reset_index(drop=True))
    return out[0], out[1]


def load_labelled_all() -> pd.DataFrame:
    """All labelled sentences once (train + test of one seed = full data set)."""
    tr, te = load_labelled(config.SEEDS[0])
    df = pd.concat([tr, te], ignore_index=True).drop_duplicates("sentence")
    # Source of each sentence (minutes / press conference / speech), taken
    # from the source-specific files of the same seed.
    src = {}
    base = HD / "training_data" / "test-and-training"
    for tag, name in (("mm", "Minutes"), ("pc", "Press conference"), ("sp", "Speech")):
        for split in ("train", "test"):
            f = (base / ("training_data" if split == "train" else "test_data")
                 / f"lab-manual-{tag}-{split}-{config.SEEDS[0]}.xlsx")
            for s in pd.read_excel(f)["sentence"].map(clean_text):
                src[s] = name
    df["source"] = df["sentence"].map(src).fillna("Unknown")
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------
# 2. FOMC post-meeting statements (the documents we score)
# --------------------------------------------------------------------------
def load_statements() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Statement metadata (one row per statement) and sentences (one row each).

    We keep 'main' statements only (drops two supplementary 2019 balance-sheet
    statements) and mark scheduled vs unscheduled meetings.
    """
    meta = pd.read_csv(_check(ST / "fomc_statements_metadata.csv"),
                       parse_dates=["release_date", "meeting_start_date", "meeting_end_date"])
    meta = meta[meta["statement_kind"] == "main"].copy()
    meta["scheduled"] = meta["meeting_type"].eq("scheduled")
    keep = ["statement_id", "release_date", "chair", "scheduled", "fed_funds_target_low",
            "fed_funds_target_high", "rate_change_bp", "rate_decision", "dissent_count",
            "press_conference", "word_count_excl_votes"]
    meta = meta[keep].sort_values("release_date").reset_index(drop=True)
    meta["chair"] = meta["chair"].str.split().str[-1]        # "Ben Bernanke" -> "Bernanke"

    sent = pd.read_csv(_check(ST / "fomc_sentences.csv"), parse_dates=["release_date"])
    sent = sent[sent["statement_id"].isin(meta["statement_id"])].copy()
    sent["text"] = sent["text"].map(clean_text)
    # 'sentence' in the source file is the position; we call the text 'sentence'.
    sent = sent.rename(columns={"sentence": "position", "text": "sentence"})
    return meta, sent[["sentence_id", "statement_id", "release_date", "position",
                       "sentence", "word_count", "is_decision", "is_admin"]]


# --------------------------------------------------------------------------
# 3. Minutes and press conferences (extension; comes with RoBERTa labels)
# --------------------------------------------------------------------------
def _load_doc_family(measure_file: str, date_col: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    meta = pd.read_excel(_check(HD / "data" / "market_analysis_data" / measure_file))
    meta["event_date"] = pd.to_datetime(meta[date_col].astype(str).str.replace(",", "/"),
                                        format="mixed")
    meta["doc_id"] = meta["labeled_data_path"].str.extract(r"labeled_(.*)_filtered")[0]
    meta = meta.rename(columns={"our_measure": "roberta_index"})
    rows = []
    for _, r in meta.iterrows():
        f = HD / "data" / r["labeled_data_path"].replace("../data/", "")
        d = pd.read_csv(_check(f))
        d["doc_id"], d["event_date"] = r["doc_id"], r["event_date"]
        rows.append(d)
    sent = pd.concat(rows, ignore_index=True)
    sent["sentence"] = sent["sentence"].map(clean_text)
    sent["roberta_label"] = sent["label"].map(_ROBERTA_LABEL)
    sent = sent[["doc_id", "event_date", "sentence", "roberta_label"]]
    return meta[["doc_id", "event_date", "roberta_index"]], sent


def load_minutes() -> tuple[pd.DataFrame, pd.DataFrame]:
    """FOMC minutes 1996-2022, dated by RELEASE day (about 3 weeks after the meeting)."""
    return _load_doc_family("aggregate_measure_mm.xlsx", "ReleaseDate")


def load_press_conferences() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chair press conferences 2011-2022 (held on the statement day)."""
    return _load_doc_family("aggregate_measure_pc.xlsx", "EndDate")


# --------------------------------------------------------------------------
# 4. Treasury yields
# --------------------------------------------------------------------------
_RENAME = {"1 Mo": "1M", "2 Mo": "2M", "3 Mo": "3M", "6 Mo": "6M", "1 Yr": "1Y",
           "2 Yr": "2Y", "3 Yr": "3Y", "5 Yr": "5Y", "7 Yr": "7Y", "10 Yr": "10Y",
           "20 Yr": "20Y", "30 Yr": "30Y"}


def load_yields() -> pd.DataFrame:
    """Daily US Treasury par yield curve (percent), indexed by trading date.

    Source: US Treasury, snapshot through 23 Dec 2022 stored in the Shah et
    al. repository. If `download_data.py --extend-yields` was run, later
    years from treasury.gov are appended.
    """
    y = pd.read_csv(_check(HD / "data" / "market_analysis_data" / "daily-treasury-rates.csv"))
    extra_dir = config.DATA_RAW / "treasury_extra"
    if extra_dir.exists():
        y = pd.concat([y] + [pd.read_csv(f) for f in sorted(extra_dir.glob("*.csv"))],
                      ignore_index=True)
    # The snapshot mixes "12/23/2022" and "12-09-2022" (both month first).
    y["Date"] = pd.to_datetime(y["Date"].str.replace("-", "/"), format="%m/%d/%Y")
    y = (y.rename(columns=_RENAME).set_index("Date").sort_index())
    y = y[[c for c in _RENAME.values() if c in y.columns]]
    y = y[~y.index.duplicated(keep="last")]
    # Rows where every yield is missing are bond-market holidays (e.g. Columbus
    # Day 2010) that slipped into the file: they are not trading days.
    return y.dropna(how="all")


# --------------------------------------------------------------------------
# 5. Published transformer results (benchmark)
# --------------------------------------------------------------------------
def load_transformer_benchmarks() -> pd.DataFrame:
    """Test scores of the fine-tuned transformers in Shah et al. (2023).

    Their grid-search files hold one row per (seed, learning rate, batch
    size). As in their paper, we pick the row with the best *validation*
    F1 for each seed and report its *test* F1, on the same test sets we use.
    """
    names = {"finbert": "FinBERT", "roberta-large": "RoBERTa-large", "bert": "BERT-base",
             "roberta": "RoBERTa-base", "flangroberta": "FLANG-RoBERTa"}
    rows = []
    for key, label in names.items():
        f = _check(HD / "grid_search_results" / f"final_lab-manual-combine_{key}.xlsx")
        d = pd.read_excel(f)
        best = d.loc[d.groupby("Seed")["Val F1 Score"].idxmax()]
        for _, r in best.iterrows():
            rows.append({"model": label, "seed": int(r["Seed"]),
                         "f1_weighted": r["Test F1 Score"], "accuracy": r["Test Accuracy"]})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# 6. High-frequency FOMC surprises (Jarocinski & Karadi, 2020, updated)
# --------------------------------------------------------------------------
def load_jk_surprises() -> pd.DataFrame:
    """30-minute surprises around FOMC announcements, one row per announcement.

    Columns (converted to basis points, S&P 500 in %):
      mp1      current-meeting fed funds futures surprise (Kuttner/GSS "target")
      ff4      3-month-ahead fed funds futures surprise
      ed4      1-year-ahead Eurodollar (SOFR from 2023) futures surprise
      tfut02/05/10  2-, 5-, 10-year Treasury futures, yield-equivalent changes
      sp500    S&P 500 change (100 x log change)
      pc1      JK policy-indicator factor (bp), MP/CBI shock decomposition
    The window runs from 10 minutes before to 20 minutes after the release,
    i.e. it ends before the press conference (which starts 30 min later).
    """
    raw = pd.read_csv(_check(JK / "source_data" / "fomc_surprises_jk.csv"), parse_dates=["start"])
    shocks = pd.read_csv(_check(JK / "shocks_fed_jk_t.csv"), parse_dates=["start"])
    d = raw.merge(shocks[["start", "pc1", "MP_median", "CBI_median"]], on="start", how="left")
    d["kind"] = d["Event"].str.extract(r"\((\w+)\)")[0]
    out = pd.DataFrame({
        "announcement_time": d["start"], "date": d["start"].dt.normalize(), "kind": d["kind"],
        "mp1": 100 * d["MP1"], "ff4": 100 * d["FF4"], "ed4": 100 * d["ED4"],
        "tfut02": 100 * d["TFUT02"], "tfut05": 100 * d["TFUT05"], "tfut10": 100 * d["TFUT10"],
        "sp500": d["SP500"], "pc1": 100 * d["pc1"],
        "mp_shock": 100 * d["MP_median"], "cbi_shock": 100 * d["CBI_median"],
    })
    return out.sort_values("announcement_time").reset_index(drop=True)
