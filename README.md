# Does the tone of FOMC statements move Treasury yields?

**Dictionary vs. machine-learning vs. deep-learning measures of central bank tone, with a high-frequency event study (2000–2026)**

Andor Varsanyi · Banking and Finance MSc · ZHAW School of Management and Law

Python · scikit-learn · XGBoost · PyTorch (TextCNN, BiLSTM) · statsmodels · **SQL (DuckDB)** · NLP · econometrics · pytest/CI · research paper

### Quick Access
* 📄 **Research Paper:** [**Read the full PDF (`paper/paper.pdf`)**](paper/paper.pdf) *(IMRAD, ZHAW thesis layout, ~40 pages with appendix, 35 references)* · [LaTeX sources (`paper/`)](paper/)
* 🐍 **Python Notebooks:** [01 EDA](notebooks/01_data_and_eda.ipynb) · [02 Tone Classification (ML/DL)](notebooks/02_tone_classification.ipynb) · [03 Treasury Yields Event Study](notebooks/03_tone_and_treasury_yields.ipynb) · [04 SQL Analysis](notebooks/04_sql_analysis.ipynb)
* 📦 **Python Source Code:** [`src/fomc_tone/`](src/fomc_tone/) *(reusable package)* · [`tests/`](tests/) *(pytest unit tests)*
* 🗄️ **SQL:** [**SQL showcase with queries and results**](SQL_SHOWCASE.md) · [`sql/`](sql/) *(schema, data-quality checks, event-study views, analytical queries)* · [notebook 04](notebooks/04_sql_analysis.ipynb)

---

### The question
When the Federal Reserve's statement sounds more **hawkish** than the previous one, do Treasury yields rise in the **30 minutes** after its release, beyond the surprise in the rate decision itself? And do better text classifiers give better market signals?

### The answer in four lines
1. **Learned models classify FOMC stance better than the published dictionaries.** Weighted F1 is 0.58–0.64 vs. 0.45–0.50, also on duplicate-free and chronological test sets. A corrected hawk/dove lexicon narrows the gap to about 0.04. A small ensemble trained on a CPU is **on par with a fine-tuned FinBERT** (published score); RoBERTa-large is still best.
2. **The learned tone index tracks the policy cycle** (correlation with the fed funds target ≈ 0.5–0.7).
3. **The pre-registered hypothesis is not supported at 5%.** A 1-s.d. hawkish surprise goes with **+0.52 bp** in the 2-year yield (95% CI −0.11 to +1.16, p = 0.11). The estimate is positive in most checks and largest after 2015, but it halves without the short statements of 2000–02, no measure survives a multiple-testing adjustment, and tone turns out to be part of the forward-looking (path) surprise.
4. **Identification mattered more than the model.** Three results of the earlier daily-data version did not survive a clean 30-minute window: a day-before placebo effect, significant rolling windows, and "rewording predicts bigger moves".

![Model comparison](figures/02_model_comparison.png)
![Tone surprises and the 30-minute 2-year yield move](figures/03_horse_race_intraday.png)

---

### Design in one picture
| | |
|---|---|
| **Stage 1: classification** | 2,325 hand-labeled FOMC sentences (Shah, Paturi & Chava, 2023). 9 models (incl. a corrected rule lexicon) are evaluated on (a) the 3 published random splits, (b) the same splits with exact and near duplicates removed, and (c) a chronological split (train 1996–2014, test 2015–2022). Paired bootstrap and McNemar tests between models; calibration; F1 by source. Published FinBERT/RoBERTa scores on the same test sets serve as external benchmarks. |
| **Stage 2: market test** | All 225 FOMC statements (2000–2026) are scored. Hawkishness index H = (hawkish − dovish)/sentences. Surprise ΔH is measured against the **previous scheduled** statement. Outcome: **30-minute** change in 2/5/10-year Treasury futures yields (Jarociński & Karadi 2020 data, to Sep 2026). Control: **fed funds futures surprise (MP1)**. HC3 and HAC errors, within-regime permutation test, one pre-specified primary hypothesis, Holm/BH adjustments, a fully interacted regime test, and a policy-vs-information analysis with the S&P 500. Secondary: daily Treasury par yields 2000–2022. |

### The SQL part
The event-study data set is also rebuilt **entirely in SQL** (DuckDB, a Postgres-like engine) and checked against the pandas pipeline used in the paper. [**SQL_SHOWCASE.md**](SQL_SHOWCASE.md) shows each query with its question, code, real output and the techniques used.

| Skill | Where |
|---|---|
| Schema design (primary and foreign keys, constraints) | [`sql/01_schema.sql`](sql/01_schema.sql) |
| Data-quality checks (anti-joins, duplicate and gap detection) | [`sql/02_data_quality.sql`](sql/02_data_quality.sql) |
| Window functions: `LAG` over scheduled statements only, `NTILE`, rolling frames | [`sql/03_event_views.sql`](sql/03_event_views.sql), [`sql/04_analysis.sql`](sql/04_analysis.sql) |
| `ASOF JOIN` (release date to the next trading day), `FILTER`, `QUALIFY`, CTEs | same files |
| Verification: SQL results asserted equal to pandas | [notebook 04](notebooks/04_sql_analysis.ipynb) |

Example finding from the SQL layer: on scheduled FOMC days the variance of the 2-year yield change is 1.6 times that of other days (5-year: 1.8), while 3-month and 6-month yields show no excess volatility.

### Repository
```
├── notebooks/
│   ├── 01_data_and_eda.ipynb              sourcing, cleaning, descriptive statistics, EDA
│   ├── 02_tone_classification.ipynb       9 models, 3 random + chronological splits, de-duplication, paired tests, calibration
│   ├── 03_tone_and_treasury_yields.ipynb  intraday event study 2000-2026, robustness, regimes, information effect, daily design
│   └── 04_sql_analysis.ipynb              DuckDB database, data-quality checks, SQL vs pandas verification, analytical queries
├── SQL_SHOWCASE.md          every query with question, code and real result (generated)
├── sql/                     01_schema · 02_data_quality · 03_event_views · 04_analysis
├── src/fomc_tone/           installable package (pip install -e .)
│   ├── data.py              loaders and cleaning (incl. Jarocinski-Karadi surprises)
│   ├── dictionaries.py      Loughran-McDonald, published hawk/dove rule lexicon, corrected lexicon
│   ├── classic_models.py    TF-IDF + logistic regression / SVM / XGBoost, grid search
│   ├── deep_models.py       TextCNN and BiLSTM (padding-aware) in PyTorch on GloVe
│   ├── tone_index.py        sentence labels -> statement hawkishness
│   ├── event_study.py       yield changes, HC3/HAC regressions, block permutation, Holm/BH, redline tone
│   ├── database.py          builds the DuckDB database and runs the sql/ files
│   └── plotting.py          one consistent chart style
├── tests/                   16 pytest unit tests (no data download needed), run by GitHub Actions
├── scripts/                 download_data.py (raw data at pinned commits), make_sql_showcase.py
├── data/                    README with every source + small processed files
├── figures/  results/       36 charts (PNG) and every table as CSV
├── paper/                   main.tex (ZHAW template), Chapters/, Tables/ (generated by make_tables.py), paper.pdf
├── AI_USE.md                how AI tools were used (optional; edit or delete)
├── INTERVIEW_PREP.md        design choices explained, Q&A
└── CHANGELOG.md             what changed after the external review, and why
```

### Reproduce
```bash
git clone <this repo> && cd fomc-tone-yields
pip install -r requirements.txt && pip install -e .
python scripts/download_data.py      # ~400 MB, mostly GloVe vectors
pytest -q                            # unit tests
jupyter notebook notebooks/          # run 01 -> 02 -> 03 -> 04
cd paper && python make_tables.py    # rebuild the LaTeX tables from results/
pdflatex main && bibtex main && pdflatex main && pdflatex main
```
Notebook 02 trains every model in about 45 minutes on a 2-core CPU and caches the results in `results/`. Set `FORCE_RERUN = True` to retrain. Re-runs are deterministic (identical predictions).

### Main numbers
| Sentence classification (weighted F1) | random splits | near-duplicates removed | chronological |
|---|---|---|---|
| Ensemble (LR + XGBoost + TextCNN + BiLSTM) | **0.637** | 0.623 | 0.592 |
| TextCNN | 0.620 | 0.607 | **0.605** |
| TF-IDF + logistic regression | 0.601 | 0.587 | 0.591 |
| Corrected rule lexicon (this study) | 0.562 | 0.557 | 0.553 |
| Hawk/dove rule lexicon (published) | 0.497 | 0.494 | 0.487 |
| Loughran–McDonald + LR | 0.450 | 0.445 | 0.453 |
| *FinBERT (published, not re-run)* | *0.606* | – | – |
| *RoBERTa-large (published, not re-run)* | *0.711* | – | – |

| Market test (30-min 2-year yield, bp per 1-s.d. tone surprise, control MP1) | β | 95% CI | p |
|---|---|---|---|
| Ensemble (pre-specified primary) | +0.52 | −0.11 to +1.16 | 0.11 |
| Post-2015 regime only | +2.04 | +0.32 to +3.76 | 0.02 (equal-slopes test p = 0.15) |
| + forward-looking surprise (pc1) | −0.09 | −0.43 to +0.25 | 0.61 |
| Excluding 2000–2002 | +0.26 | −0.57 to +1.10 | 0.54 |

### Data and credits
- The labeled sentences, minutes/press-conference text and transformer results come from Shah, Paturi & Chava (2023), *Trillion Dollar Words*, ACL. They are licensed **CC BY-NC 4.0**; derived files containing their text are re-created locally rather than committed.
- The high-frequency FOMC surprises are from Jarociński & Karadi (2020), *AEJ: Macroeconomics*, updated by the authors. FOMC statements are from federalreserve.gov (compiled by github.com/jpeterwang7/FED-Statement-Analysis). Daily yields are from the U.S. Treasury; GloVe vectors from Pennington et al. (2014).
- Data-quality note: the published sentence-level RoBERTa labels agree with the human labels on only 47.5% of the 1,343 overlapping unique sentences (notebook 02, section 4.1).

Code: MIT license. See `data/README.md` for every source and cleaning step.
