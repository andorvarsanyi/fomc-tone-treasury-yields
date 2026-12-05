"""Project-wide paths, data sources and constants.

Everything that a reader might want to change (sample period, seeds, sources)
lives here, so the notebooks and modules never hard-code paths.
"""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------
# Paths (all relative to the repository root, so the repo can live anywhere)
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"            # downloaded, never edited (git-ignored)
DATA_PROCESSED = ROOT / "data" / "processed"  # small derived files (committed)
FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"                    # fitted models (git-ignored)

for _p in (DATA_RAW, DATA_PROCESSED, FIGURES, RESULTS, MODELS):
    _p.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# Data sources. Git repositories are pinned to a commit so that anyone who
# runs scripts/download_data.py gets byte-identical inputs.
# --------------------------------------------------------------------------
SOURCES = {
    # Shah, Paturi & Chava (2023): hand-labelled hawkish/dovish/neutral
    # sentences, FOMC minutes and press-conference text, their RoBERTa-large
    # tone index, and a snapshot of the official Treasury par yield curve.
    # Licence: CC BY-NC 4.0.
    "fomc_hawkish_dovish": {
        "url": "https://github.com/gtfintechlab/fomc-hawkish-dovish.git",
        "commit": "98646987452b326507479cf641571b33814bb73f",
    },
    # Jarocinski & Karadi (2020, AEJ: Macro) high-frequency FOMC surprises,
    # updated by the authors to Sep 2026: 30-minute changes (10 min before
    # to 20 min after the release) in fed funds, Eurodollar/SOFR and Treasury
    # futures and the S&P 500 around every FOMC announcement.
    "jk_surprises": {
        "url": "https://github.com/marekjarocinski/jkshocks_update_fed.git",
        "commit": "f788aef7d573f87f28b70ffc3763e73c4886a53f",
    },
    # Every FOMC post-meeting statement 2000-2026, scraped from
    # federalreserve.gov, split into sentences, with rate decisions.
    "fed_statements": {
        "url": "https://github.com/jpeterwang7/FED-Statement-Analysis.git",
        "commit": "89ba7d60794ab88d7cd21605db42c37dc6304a7a",
    },
}

# Pre-trained GloVe word vectors (Pennington, Socher & Manning, 2014),
# 400k-word vocabulary trained on Wikipedia + Gigaword, 300 dimensions.
GLOVE_URL = (
    "https://github.com/RaRe-Technologies/gensim-data/releases/download/"
    "glove-wiki-gigaword-300/glove-wiki-gigaword-300.gz"
)
GLOVE_FILE = DATA_RAW / "glove-wiki-gigaword-300.gz"

# Official US Treasury daily par yield curve (one CSV per year). Only used
# when scripts/download_data.py is run with --extend-yields.
TREASURY_CSV_URL = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
    "daily-treasury-rates.csv/{year}/all?type=daily_treasury_yield_curve"
    "&field_tdr_date_value={year}&page&_format=csv"
)

# --------------------------------------------------------------------------
# Experimental design
# --------------------------------------------------------------------------
# The three train/test splits published by Shah et al. (2023). Using their
# splits makes our test scores directly comparable to their FinBERT and
# RoBERTa-large results.
SEEDS = [5768, 78516, 944601]

# Label coding used in the labelled data set.
LABELS = {0: "dovish", 1: "hawkish", 2: "neutral"}
LABEL_ORDER = ["dovish", "hawkish", "neutral"]

# Display name of the rule-based lexicon of Gorodnichenko, Pham & Talavera (2023).
RULE_NAME = "Hawk/dove rule lexicon"

# Event-study samples.
# Main (intraday): first statement in the corpus to last JK surprise.
SAMPLE_START = "2000-02-01"
SAMPLE_END_INTRADAY = "2026-09-30"
# Secondary (daily Treasury par yields): last observation of the pinned snapshot.
SAMPLE_END = "2022-12-23"

# Pre-defined policy regimes for the structural-break test (chosen from the
# policy calendar, not from the data): before the zero lower bound, ZLB/QE
# era, and the post-ZLB period (normalisation, Covid, 2022+ tightening).
REGIMES = [("Pre-ZLB 2000-08", "2000-01-01", "2008-12-15"),
           ("ZLB & QE 2008-15", "2008-12-16", "2015-12-15"),
           ("Post-2015", "2015-12-16", "2026-12-31")]

# Treasury maturities used in the event study (column names after cleaning).
MATURITIES = ["3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y"]

# Zero-lower-bound periods (target range 0-0.25%), used for regime splits.
ZLB_PERIODS = [("2008-12-16", "2015-12-15"), ("2020-03-15", "2022-03-15")]

# NBER recession dates, used only for shading in charts.
RECESSIONS = [("2001-03-01", "2001-11-30"), ("2007-12-01", "2009-06-30"),
              ("2020-02-01", "2020-04-30")]
