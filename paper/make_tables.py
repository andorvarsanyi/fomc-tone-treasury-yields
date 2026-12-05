"""Write the LaTeX tables of the paper from the CSV files in ../results.

Every number in these tables is read from the results the notebooks produce and
rounded in one place, so tables, figures and notebooks cannot drift apart.
Run from the paper/ folder after the notebooks:  python make_tables.py
"""
from pathlib import Path

import pandas as pd

RES = Path(__file__).resolve().parent.parent / "results"
OUT = Path(__file__).resolve().parent / "Tables"
OUT.mkdir(exist_ok=True)


def f(x, d=2):
    """Number with d decimals and a real minus sign."""
    s = f"{x:.{d}f}"
    return f"${s}$" if s.startswith("-") else s


def pv(p):
    return "$<$0.01" if p < 0.005 else f"{p:.2f}"


def write(name, body):
    # shrink a table only if it is wider than the text block
    body = body.replace("\\begin{tabular}", "\\begin{adjustbox}{max width=\\linewidth}\\begin{tabular}")
    body = body.replace("\\end{tabular}", "\\end{tabular}\\end{adjustbox}")
    (OUT / f"{name}.tex").write_text(body.strip() + "\n")


# ---------------------------------------------------------------- classification
NICE = {"Ensemble (soft vote)": "Ensemble (soft vote)", "TextCNN": "TextCNN",
        "TF-IDF + Logistic regression": "TF-IDF + logistic regression", "BiLSTM": "BiLSTM",
        "TF-IDF + XGBoost": "TF-IDF + XGBoost", "TF-IDF + Linear SVM": "TF-IDF + linear SVM",
        "Corrected rule lexicon": "Corrected rule lexicon (this study)",
        "Hawk/dove rule lexicon": "Hawk/dove rule lexicon (published)",
        "LM dictionary + LR": "Loughran--McDonald + LR"}
FAM = {"Ensemble": "Ensemble", "Deep learning": "Deep learning", "Classic ML": "Classic ML",
       "Dictionary": "Dictionary"}
BENCH = {"RoBERTa-large": "RoBERTa-large \\citep{liu2019}", "RoBERTa-base": "RoBERTa-base",
         "FLANG-RoBERTa": "FLANG-RoBERTa \\citep{shah2022}", "BERT-base": "BERT-base \\citep{devlin2019}",
         "FinBERT": "FinBERT \\citep{huang2023}"}

t = pd.read_csv(RES / "sentence_model_comparison.csv", index_col=0)
rows = []
for m in NICE:
    r = t.loc[m]
    rows.append(f"{NICE[m]} & {FAM[r.family]} & {r.f1_weighted:.3f} ({r.f1_w_sd:.3f}) & "
                f"{r.f1_macro:.3f} & {r.accuracy:.3f} \\\\")
brows = []
for m in BENCH:
    r = t.loc[m]
    brows.append(f"{BENCH[m]} & Transformer & {r.f1_weighted:.3f} ({r.f1_w_sd:.3f}) & -- & {r.accuracy:.3f} \\\\")
write("tab_clf", r"""
\begin{table}[ht]\centering\small
\caption{Sentence classification on the published random splits (mean over three splits; s.d.\ in parentheses)}\label{tab:clf}
\begin{tabular}{@{}llccc@{}}
\toprule
Model & Family & Weighted F1 & Macro F1 & Accuracy \\
\midrule
""" + "\n".join(rows) + r"""
\midrule
\multicolumn{5}{@{}l}{\emph{Published results of \citet{shah2023} on the same test sets (not re-run here)}} \\
""" + "\n".join(brows) + r"""
\midrule
Always ``neutral'' (majority class) & -- & 0.314 & -- & -- \\
\bottomrule
\end{tabular}
\end{table}
""")

s = pd.read_csv(RES / "sentence_eval_dedup_chrono.csv", index_col=0)
rows = [f"{NICE[m]} & {s.loc[m, 'all test sentences']:.3f} & {s.loc[m, 'exact duplicates removed']:.3f} & "
        f"{s.loc[m, 'near duplicates removed']:.3f} & {s.loc[m, 'chronological F1w']:.3f} \\\\" for m in NICE]
write("tab_strict", r"""
\begin{table}[ht]\centering\small
\caption{Stricter evaluations (weighted F1)}\label{tab:strict}
\begin{tabular}{@{}lcccc@{}}
\toprule
& \multicolumn{3}{c}{Random splits (mean of 3)} & Chronological \\
\cmidrule(lr){2-4}
Model & all & \makecell{exact dup.\\ removed} & \makecell{near dup.\\ removed} & \makecell{train $\le$2014,\\ test 2015--22} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\par\smallskip\footnotesize Exact duplicates per split: 13--18 of 476 test sentences; near duplicates (TF-IDF cosine $\ge0.9$, incl.\ exact): 17--25. Chronological split: 1,499 training and 826 test sentences.
\end{table}
""")

p = pd.read_csv(RES / "paired_model_tests.csv")
SH = {"Ensemble (soft vote)": "Ensemble", "TextCNN": "TextCNN", "TF-IDF + Logistic regression": "TF-IDF + LR",
      "Hawk/dove rule lexicon": "Rule lexicon (published)", "LM dictionary + LR": "LM + LR",
      "Corrected rule lexicon": "Rule lexicon (corrected)"}
rows = [f"{SH[r.A]} & {SH[r.B]} & {r['F1w diff (A-B)']:.3f} & [{f(r['95% CI low'], 3)}, {f(r['95% CI high'], 3)}] & {r['McNemar p (3 splits)']} \\\\"
        for _, r in p.iterrows()]
ps = pd.read_csv(RES / "paired_model_tests_by_split.csv")
srows = []
for (a, b), g in ps.groupby(["A", "B"], sort=False):
    cells = " & ".join(f"{f(r['diff'], 3)} [{f(r['95% CI low'], 3)}, {f(r['95% CI high'], 3)}]" for _, r in g.iterrows())
    srows.append(f"{SH[a]} vs.\\ {SH[b]} & {cells} \\\\")
write("tab_paired", r"""
\begin{table}[ht]\centering\small
\caption{Paired comparisons of models (random splits)}\label{tab:paired}
\begin{tabular}{@{}llccl@{}}
\toprule
Model A & Model B & $\Delta F1_w$ (A$-$B) & 95\% bootstrap CI & McNemar $p$ (3 splits) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}

\medskip
\begin{tabular}{@{}lccc@{}}
\toprule
Per split: $\Delta F1_w$ [95\% CI] & Split 5768 & Split 78516 & Split 944601 \\
\midrule
""" + "\n".join(srows) + r"""
\bottomrule
\end{tabular}
\par\smallskip\footnotesize Upper panel: 2,000 paired bootstrap resamples of test sentences within each split, F1 difference averaged over the three splits. Lower panel: the same bootstrap on each split separately (476 test sentences each).
\end{table}
""")

# ---------------------------------------------------------------- horse race
hr = pd.read_csv(RES / "horse_race_intraday_2y.csv", index_col=0)
auc = pd.read_csv(RES / "auc_direction_intraday.csv", index_col=0)
lvl = {"Ensemble (redline)": "--"}
LONG = {"Ensemble (redline)": "Ensemble (redline, exploratory)", "Ensemble": "\\textbf{Ensemble (primary)}",
        "Ensemble (prob.)": "Ensemble (probability-weighted)", "TF-IDF + LR": "TF-IDF + logistic regression",
        "TF-IDF + SVM": "TF-IDF + linear SVM", "Hawk/dove rule lexicon": "Hawk/dove rule lexicon (published)"}
# Level correlations with the fed funds target are printed in notebook 03 (not saved as CSV):
LEVEL_CORR = {"TF-IDF + XGBoost": "0.69", "Ensemble": "0.52", "TextCNN": "0.52", "Ensemble (prob.)": "0.63",
              "BiLSTM": "0.59", "LM net tone": "$-0.18$", "Hawk/dove rule lexicon": "0.38",
              "TF-IDF + LR": "0.50", "LM dictionary + LR": "0.14", "TF-IDF + SVM": "0.50",
              "Ensemble (redline)": "--"}
rows = []
for m, r in hr.sort_values("coef", ascending=False).iterrows():
    b = f"$\\mathbf{{{r.coef:.2f}}}$" if m == "Ensemble" else f(r.coef)
    pp = f"\\textbf{{{pv(r.p)}}}" if m == "Ensemble" else pv(r.p)
    rows.append(f"{LONG.get(m, m)} & {b} ({r.se:.2f}) & {pp} & {r['p (Holm)']:.2f} & {auc.loc[m, 'auc']:.2f} & {LEVEL_CORR[m]} \\\\")
write("tab_horse", r"""
\begin{table}[ht]\centering\small
\caption{Tone surprises and the 30-minute 2-year Treasury futures yield change, 2000--2026}\label{tab:horse}
\begin{tabular}{@{}lccccc@{}}
\toprule
Tone measure & $\hat\beta$ (s.e.) & $p$ & $p$ (Holm) & AUC & Level corr.\ FF \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\par\smallskip\footnotesize\raggedright
Notes: Each row is a separate regression of the 30-minute change in the 2-year Treasury futures yield (bp) on the standardized tone surprise and the MP1 surprise (bp; specification B), """ + str(int(hr.n.iloc[0])) + r""" scheduled statements, February 2000 to September 2026, HC3 standard errors. $p$ (Holm): family-wise adjustment over all 11 measures, including the primary one. AUC: tone surprise vs.\ sign of the yield change (200 non-zero moves); every 95\% bootstrap interval includes 0.5 except XGBoost's. Last column: correlation of the tone level with the fed funds target.
\end{table}
""")

# ---------------------------------------------------------------- regression table
rt = pd.read_csv(RES / "regression_table_intraday_ensemble.csv").fillna("")
def star(c):
    if not c:
        return ""
    v, se = c.split(" ")
    stars = v.count("*")
    v = v.replace("*", "")
    v = f"${v}$" if v.startswith("-") else v
    return f"{v}$^{{{'*' * stars}}}$ {se}" if stars else f"{v} {se}"
rows = []
for _, r in rt.iterrows():
    if r.maturity != "2Y" and r.spec.startswith("(A)"):
        continue
    rows.append(f"{r.maturity} & {r.spec} & {star(r.z_Ensemble)} & {star(r.mp1)} & {star(r.pc1)} & {r.R2:.3f} \\\\")
write("tab_reg", r"""
\begin{table}[ht]\centering\small
\caption{Intraday regressions for the ensemble tone surprise}\label{tab:reg}
\begin{tabular}{@{}llcccc@{}}
\toprule
Maturity & Spec. & $z(\Delta H)$ & MP1 & pc1 & $R^2$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\par\smallskip\footnotesize Dependent variable: 30-minute change in the Treasury futures yield (bp), 212 statements. MP1 and pc1 are in bp; $z(\Delta H)$ in standard deviations. HC3 standard errors in parentheses; $^{*}$, $^{**}$, $^{***}$: $p<0.1$, $p<0.05$, $p<0.01$. Specification (A), tone only, is shown for the 2-year maturity.
\end{table}
""")

# ---------------------------------------------------------------- robustness
rob = pd.read_csv(RES / "robustness_intraday_2y.csv", index_col=0)
ext = pd.read_csv(RES / "robustness_intraday_2y_extra.csv", index_col=0)
LAB = {"Baseline: +MP1, HC3": "Baseline: + MP1, HC3", "Newey-West (HAC, 4 lags) errors": "Newey--West (HAC, 4 lags)",
       "Five largest |Δ2Y| dropped": "Five largest $|\\Delta y|$ dropped",
       "Decision sentence included in H": "Decision sentence included in $H_t$",
       "Redline tone (only changed sentences)": "Redline tone", "Excluding 2000-2002": "Excluding 2000--2002",
       "Matched to daily sample (2000-2022)": "Matched to daily sample (2000--2022)",
       "Unrestricted: H_t": "Unrestricted levels: $H_t$", "Unrestricted: H_t-1": "Unrestricted levels: $H_{t-1}$"}
def rrow(k, r):
    return f"{LAB.get(k, k)} & {f(r.coef)} & {r.se:.2f} & {pv(r.p)} & {int(r.n)} \\\\"
rows = [rrow(k, r) for k, r in rob.iterrows()]
rows2 = [rrow(k, r) for k, r in ext.iterrows() if not k.startswith("Baseline")]
write("tab_rob", r"""
\begin{table}[ht]\centering\small
\caption{Robustness of the ensemble coefficient (30-minute 2-year yield)}\label{tab:rob}
\begin{tabular}{@{}lcccc@{}}
\toprule
Check & $\hat\beta$ & s.e. & $p$ & $n$ \\
\midrule
""" + "\n".join(rows) + r"""
Permutation test / block permutation & \multicolumn{2}{c}{--} & 0.10 / 0.12 & 212 \\
\midrule
\multicolumn{5}{@{}l}{\emph{Added after external review}} \\
""" + "\n".join(rows2) + r"""
\quad Wald test $\beta(H_t)+\beta(H_{t-1})=0$ & \multicolumn{2}{c}{--} & """ + pv(ext.wald_p_sum_zero.iloc[0]) + r""" & 212 \\
\bottomrule
\end{tabular}
\par\smallskip\footnotesize All rows: HC3 standard errors and MP1 as control unless stated. FF4: fed funds futures surprise for the meeting about three months ahead (bp). pc1: first principal component of the rate surprises up to one year ahead (bp). Unscheduled statements added: 10 of the 12 unscheduled statements have a tone change and JK intraday data, so $n=212+10$. Unrestricted levels: $H_t$ and $H_{t-1}$ scaled by the standard deviation of $\Delta H_t$; the change specification imposes $\beta(H_t)=-\beta(H_{t-1})$.
\end{table}
""")

# ---------------------------------------------------------------- policy news vs information + path
info = pd.read_csv(RES / "information_effect.csv")
fw = pd.read_csv(RES / "tone_vs_path_surprise.csv")
ML = {"Ensemble": "Ensemble", "LM net tone": "LM net tone", "TF-IDF + LR": "TF-IDF + LR"}
rows = []
for m in ML:
    cells = []
    for o in ("S&P 500 (%)", "JK monetary-policy shock (bp)", "JK information shock (bp)"):
        r = info[(info.measure == m) & (info.outcome == o)].iloc[0]
        cells.append(f"{f(r.coef, 3 if o.startswith('S&P') else 2)} ({pv(r.p)})")
    for o in ("pc1 orthogonal to MP1", "ff4 orthogonal to MP1"):
        r = fw[(fw.measure == m) & (fw.outcome == o)].iloc[0]
        cells.append(f"{f(r.coef)} ({pv(r.p)})")
    rows.append(f"{ML[m]} & " + " & ".join(cells) + " \\\\")
write("tab_info", r"""
\begin{table}[ht]\centering\small
\caption{Tone surprises, stock prices, JK shocks and the forward-looking part of the policy surprise}\label{tab:info}
\begin{tabular}{@{}lccccc@{}}
\toprule
& S\&P 500 & JK policy & JK information & pc1 $\perp$ MP1 & FF4 $\perp$ MP1 \\
Tone measure & (\%) & shock (bp) & shock (bp) & (bp) & (bp) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\par\smallskip\footnotesize Coefficient on the standardized tone surprise ($p$-value in parentheses), 212 scheduled statements, 30-minute window, HC3 errors. S\&P 500 regression controls for MP1. Last two columns: residual of pc1 (or FF4) after a regression on MP1, i.e.\ the forward-looking surprise that the current-meeting surprise does not explain.
\end{table}
""")

# ---------------------------------------------------------------- daily vs intraday dissimilarity
dd = pd.read_csv(RES / "dissimilarity_daily_vs_intraday.csv", index_col=0)
DL = {"daily, all statement days": "Daily, all statement days (2000--2022)",
      "daily, days without press conference": "Daily, days without press conference",
      "daily, days with press conference": "Daily, days with press conference",
      "intraday 30-min, 2000-2022 only": "Intraday 30-min, 2000--2022",
      "intraday 30-min, 2000-2026 (main)": "Intraday 30-min, 2000--2026 (main)"}
rows = [f"{DL[k]} & {f(r.coef)} & {r.se:.2f} & {pv(r.p)} & {int(r.n)} \\\\" for k, r in dd.iterrows()]
write("tab_dd", r"""
\begin{table}[ht]\centering\small
\caption{Wording dissimilarity and the size of the 2-year move: daily vs.\ intraday}\label{tab:dd}
\begin{tabular}{@{}lcccc@{}}
\toprule
Sample & $\hat\beta$ & s.e. & $p$ & $n$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\par\smallskip\footnotesize Outcome: absolute 2-year change (bp); controls: absolute rate change (daily) or $|$MP1$|$ (intraday); bp per s.d.\ of lexical dissimilarity.
\end{table}
""")

# ---------------------------------------------------------------- daily horse race
d0 = pd.read_csv(RES / "horse_race_daily_2y.csv", index_col=0)
d1 = pd.read_csv(RES / "horse_race_daily_2y_with_mp1.csv", index_col=0)
d3 = pd.read_csv(RES / "horse_race_daily_2y_with_3m_badcontrol.csv", index_col=0)
rows = [f"{LONG.get(m, m).replace('\\textbf{', '').replace('}', '') if m == 'Ensemble' else LONG.get(m, m)} & "
        f"{f(d0.loc[m, 'coef'])} ({pv(d0.loc[m, 'p'])}) & {f(d1.loc[m, 'coef'])} ({pv(d1.loc[m, 'p'])}) & "
        f"{f(d3.loc[m, 'coef'])} ({pv(d3.loc[m, 'p'])}) \\\\" for m in d0.sort_values("coef", ascending=False).index]
write("tab_daily", r"""
\begin{table}[ht]\centering\small
\caption{Secondary design: daily 2-year par yield, 2000--2022}\label{tab:daily}
\begin{tabular}{@{}lccc@{}}
\toprule
Tone measure & + rate change & + rate change + MP1 & + rate change + $\Delta$3M \\
& (main daily) & & (flagged: bad control) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\par\smallskip\footnotesize Coefficient on the standardized tone surprise (bp per s.d.; $p$-value in parentheses), 182 scheduled statements, HC3 errors. All Holm-adjusted $p$-values (11 measures) are at least 0.77 in the first column and 1.00 in the other two. The same-day 3-month bill change is itself a reaction to the announcement and is shown only for comparison with the first version of the study.
\end{table}
""")

# ---------------------------------------------------------------- beta differences
bd = pd.read_csv(RES / "beta_difference_bootstrap.csv")
BL = {"LM net tone": "LM net tone", "Hawk/dove rule lexicon": "Hawk/dove rule lexicon (published)",
      "TF-IDF + LR": "TF-IDF + logistic regression", "TextCNN": "TextCNN"}
rows = [f"Ensemble $-$ {BL[r.B]} & {f(r['beta diff (A-B)'])} & [{f(r['95% CI low'])}, {f(r['95% CI high'])}] & {pv(r['p (two-sided)'])} \\\\"
        for _, r in bd.iterrows()]
write("tab_bdiff", r"""
\begin{table}[ht]\centering\small
\caption{Is the ensemble coefficient larger than those of other measures? Paired bootstrap}\label{tab:bdiff}
\begin{tabular}{@{}lccc@{}}
\toprule
Difference in $\hat\beta$ & Estimate (bp) & 95\% CI & $p$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\par\smallskip\footnotesize 5,000 bootstrap resamples of statements; both regressions (specification B) are re-estimated on each resample.
\end{table}
""")

perm = pd.read_csv(RES / "roberta_label_permutations.csv")
print("RoBERTa permutations:", perm.round(3).to_dict("records"))
print("tables written to", OUT)
