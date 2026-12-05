# Data

`data/raw/` is **not** in the repository. Re-create it with

```bash
python scripts/download_data.py
```

which fetches exactly the inputs used in the paper (git repositories pinned to a commit, see `src/fomc_tone/config.py`).

| Input | Source | Licence | Used for |
|---|---|---|---|
| `raw/fomc_hawkish_dovish/training_data/` – 2,325 unique sentences labeled dovish / hawkish / neutral, three published 80/20 splits | Shah, A., Paturi, S. & Chava, S. (2023), *Trillion Dollar Words*, ACL 2023 – github.com/gtfintechlab/fomc-hawkish-dovish | CC BY-NC 4.0 | training and testing the classifiers |
| `raw/fomc_hawkish_dovish/data/filtered_data/` – FOMC minutes (1996–2022) and press conferences (2011–2022), split into sentences, with RoBERTa-large labels | same | CC BY-NC 4.0 | extension and transformer benchmark |
| `raw/fomc_hawkish_dovish/grid_search_results/` – test scores of fine-tuned FinBERT, RoBERTa etc. | same | CC BY-NC 4.0 | benchmark table |
| `raw/fomc_hawkish_dovish/data/market_analysis_data/daily-treasury-rates.csv` – daily Treasury par yield curve, 2 Jan 1990 – 23 Dec 2022 | U.S. Department of the Treasury | public domain | market reaction |
| `raw/fed_statements/` – 225 FOMC post-meeting statements (Feb 2000 – Sep 2026), sentence-split, with rate decisions | federalreserve.gov, compiled at github.com/jpeterwang7/FED-Statement-Analysis | Fed text: public domain | documents whose tone we measure |
| `raw/jk_surprises/` – 30-minute changes (10 min before to 20 min after each FOMC announcement) in fed funds, Eurodollar/SOFR and 2-, 5-, 10-year Treasury futures and the S&P 500, 1988 – Sep 2026, plus the JK policy/information shock decomposition | Jarociński & Karadi (2020), *AEJ: Macroeconomics*, updated by the authors – github.com/marekjarocinski/jkshocks_update_fed | research data, cite the paper; no licence file, so not redistributed here | **main market outcome and policy-surprise control** |
| `raw/glove-wiki-gigaword-300.gz` – 300-d GloVe vectors | Pennington, Socher & Manning (2014), via gensim-data | PDDL | neural network input layer |

## Processing steps (all in the notebooks)

1. **Text cleaning** (`data.clean_text`): re-join PDF hyphenation (`invest- ment` → `investment`), unify quotes, collapse whitespace. No stemming or stop-word removal.
2. **Duplicates:** pooling one split's train and test files gives 2,379 rows / 2,325 unique sentences; duplicates are dropped for the final refit. The published splits are kept as they are (12–15 sentences appear in both train and test of a split).
3. **Statements:** only `main` statements (two supplementary 2019 balance-sheet statements dropped). Sentences flagged `is_admin` (discount rate, procedural) are excluded from tone; the rate-decision sentence (`is_decision`) is excluded in the baseline tone index and included in a robustness check.
4. **Yields:** the snapshot mixes two date formats (`12/23/2022`, `12-09-2022`; both month-first, verified by the strictly descending order of the file). A Columbus Day 2010 row with no data is dropped. The 3-month yield is missing on three days in December 2008 and left missing.
5. **Tone surprise:** change versus the previous **scheduled** statement (unscheduled statements are 2–4 sentences long and would distort the change).
6. **Intraday matching:** each scheduled statement is matched to the JK "Scheduled" announcement on the same date (212 of 212 statements with a tone surprise match).
7. **Event day (daily design):** the trading day of the release (statements: 2:00/2:15 p.m.; Treasury par yields are based on ~3:30 p.m. quotes). Releases on non-trading days map to the next trading day.

## `processed/` (committed, small)

| File | Content |
|---|---|
| `statements_meta.csv` | one row per statement: date, chair, scheduled flag, target, rate change |
| `statement_sentences.csv` | statement sentences with admin / decision flags |
| `statement_sentence_predictions.csv` | every statement sentence labeled by all models + ensemble probabilities (Fed text: public domain) |
| `event_dataset_intraday.csv` | main event-study data set: tone surprises, 30-min Treasury futures moves, MP1/pc1, S&P 500 per scheduled statement 2000–2026 |
| `event_dataset_daily.csv` | secondary data set: tone surprises and daily par-yield changes, 2000–2022 |
| *(not committed)* `minutes_…`, `presconf_sentence_predictions.csv.gz` | same for minutes and press conferences; they contain CC BY-NC text from Shah et al., so they are re-created by notebook 02 instead of being redistributed |
| *(not committed)* `../fomc.duckdb` | DuckDB database, rebuilt by notebook 04 |
