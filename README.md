# Does the tone of FOMC statements move Treasury yields?

**Dictionary vs. machine-learning vs. deep-learning measures of central bank tone, with a high-frequency event study (2000–2026)**

Andor Varsanyi · Banking and Finance MSc · ZHAW School of Management and Law

Python · scikit-learn · XGBoost · PyTorch (TextCNN, BiLSTM) · statsmodels · **SQL (DuckDB)** · NLP · econometrics · pytest/CI · research paper

### Quick Access
* 📄 **Research Paper:** [**Read the full PDF (`paper/paper.pdf`)**](paper/paper.pdf) *(IMRAD, ZHAW thesis layout, ~40 pages with appendix, 35 references)* · [LaTeX sources (`paper/`)](paper/)
* 🐍 **Python Notebooks:** [01 EDA](notebooks/01_data_and_eda.ipynb) · [02 Tone Classification (ML/DL)](notebooks/02_tone_classification.ipynb) · [03 Treasury Yields Event Study](notebooks/03_tone_and_treasury_yields.ipynb) · [04 SQL Analysis](notebooks/04_sql_analysis.ipynb)
* 📦 **Python Source Code:** [`src/fomc_tone/`](src/fomc_tone/) *(reusable package)* · [`tests/`](tests/) *(pytest unit tests)*
* 🗄️ **SQL Scripts (DuckDB):** [`sql/`](sql/) *(schema, data quality, event views, analytical queries)*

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
| **SQL layer** | A DuckDB database with schema, data-quality checks, and views that rebuild the event data set (`LAG`, `ASOF JOIN`, `NTILE`, `QUALIFY`, rolling windows). Results are asserted equal to pandas. |

### Repository
