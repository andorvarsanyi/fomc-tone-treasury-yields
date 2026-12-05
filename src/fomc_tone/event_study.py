"""Event-study tools: yield changes around FOMC releases and regressions.

Timing. Statements are released at 2:00 p.m. (2:15 p.m. before 2013), and
the Treasury par yield curve is based on quotes at about 3:30 p.m. So the
close-to-close change from day t-1 to day t contains the market reaction to
a statement released on day t. When a release falls on a non-trading day
(e.g. Sunday 15 March 2020) day t is the next trading day.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score


def event_positions(dates, index: pd.DatetimeIndex) -> np.ndarray:
    """Position of each event's reaction day in the trading-day index."""
    return index.searchsorted(pd.DatetimeIndex(dates))


def yield_changes(dates, yields: pd.DataFrame, maturities, offset: int = 0) -> pd.DataFrame:
    """One-day yield change in basis points on trading day t+offset.

    offset = 0 is the announcement day; offset = -1 the day before (placebo).
    Rows whose window falls outside the data are NaN.
    """
    pos = event_positions(dates, yields.index) + offset
    out = np.full((len(pos), len(maturities)), np.nan)
    ok = (pos >= 1) & (pos < len(yields))
    vals = yields[maturities].to_numpy()
    out[ok] = 100 * (vals[pos[ok]] - vals[pos[ok] - 1])
    return pd.DataFrame(out, columns=[f"d{m}" for m in maturities], index=pd.Index(dates))


def cumulative_path(dates, yields: pd.DataFrame, maturity: str, pre: int = 5, post: int = 5) -> pd.DataFrame:
    """Cumulative yield change (bp) from the close of day t-pre-1 to day t+k,
    for k = -pre..post. Rows = events, columns = k."""
    pos = event_positions(dates, yields.index)
    v = yields[maturity].to_numpy()
    rows = []
    for p in pos:
        if p - pre - 1 < 0 or p + post >= len(v):
            rows.append([np.nan] * (pre + post + 1))
            continue
        base = v[p - pre - 1]
        rows.append([100 * (v[p + k] - base) for k in range(-pre, post + 1)])
    return pd.DataFrame(rows, columns=range(-pre, post + 1), index=pd.Index(dates))


def ols(df: pd.DataFrame, y: str, xs: list[str], cov: str = "HC3",
        hac_lags: int = 4) -> sm.regression.linear_model.RegressionResultsWrapper:
    """OLS with robust standard errors.

    cov="HC3" (default): heteroskedasticity-robust, the safer choice in small
    samples with a few very large events (MacKinnon & White, 1985; Long &
    Ervin, 2000). cov="HAC": Newey-West errors with `hac_lags` lags, a
    sensitivity check for serial correlation between consecutive meetings.
    Rows with missing values in y or xs are dropped, so always compare R^2
    only between models estimated on the same rows.
    """
    d = df[[y] + xs].dropna()
    X = sm.add_constant(d[xs])
    if cov == "HAC":
        return sm.OLS(d[y], X).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})
    return sm.OLS(d[y], X).fit(cov_type=cov)


def summarise(res, x: str) -> dict:
    return {"coef": res.params[x], "se": res.bse[x], "t": res.tvalues[x],
            "p": res.pvalues[x], "r2": res.rsquared, "n": int(res.nobs)}


def permutation_pvalue(df: pd.DataFrame, y: str, x: str, controls: list[str],
                       n_perm: int = 5000, seed: int = 0,
                       groups: str | None = None) -> tuple[float, np.ndarray]:
    """Two-sided permutation test for the coefficient on x.

    We shuffle the tone variable across events, which destroys any true link
    between tone and yields while keeping both distributions. The p-value is
    the share of shuffled coefficients at least as large (in absolute value)
    as the real one. It does not rely on normal approximations.

    groups: name of a column (e.g. policy regime). If given, tone is shuffled
    only WITHIN each group (block permutation), so the null keeps regime-level
    differences in tone and volatility instead of assuming all events are
    exchangeable.
    """
    cols = [y, x] + controls + ([groups] if groups else [])
    d = df[cols].dropna().reset_index(drop=True)
    blocks = [np.flatnonzero(d[groups].to_numpy() == g) for g in d[groups].unique()] if groups else None
    X = sm.add_constant(d[[x] + controls]).to_numpy()
    yv = d[y].to_numpy()
    beta = np.linalg.lstsq(X, yv, rcond=None)[0][1]
    rng = np.random.default_rng(seed)
    perm = np.empty(n_perm)
    for i in range(n_perm):
        Xp = X.copy()
        if blocks is None:
            Xp[:, 1] = rng.permutation(Xp[:, 1])
        else:
            for b in blocks:
                Xp[b, 1] = rng.permutation(X[b, 1])
        perm[i] = np.linalg.lstsq(Xp, yv, rcond=None)[0][1]
    return float((np.abs(perm) >= abs(beta)).mean()), perm


def auc_with_ci(score: pd.Series, outcome_up: pd.Series, n_boot: int = 2000, seed: int = 0):
    """ROC AUC of a tone score for 'yield went up' vs 'went down', with a
    bootstrap 95% interval. AUC = 0.5 means no information."""
    d = pd.concat([score, outcome_up], axis=1).dropna()
    s, u = d.iloc[:, 0].to_numpy(), d.iloc[:, 1].to_numpy().astype(int)
    auc = roc_auc_score(u, s)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(s), len(s))
        if len(np.unique(u[i])) == 2:
            boots.append(roc_auc_score(u[i], s[i]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return auc, lo, hi


def adjust_pvalues(p, method: str = "holm") -> np.ndarray:
    """Multiple-testing adjustment: 'holm' controls the family-wise error rate
    (Holm, 1979); 'fdr_bh' controls the false discovery rate (Benjamini &
    Hochberg, 1995)."""
    from statsmodels.stats.multitest import multipletests
    return multipletests(np.asarray(p, dtype=float), method=method)[1]


def redline_tone(prev: pd.DataFrame, curr: pd.DataFrame, label_col: str) -> float:
    """Tone of what the FOMC CHANGED between two statements.

    Sentences present in the new statement but not in the old one are
    'added', the reverse 'removed' (exact text match). Each sentence scores
    +1 if hawkish, -1 if dovish, 0 if neutral. The redline tone is
        (sum over added - sum over removed) / number of sentences in curr,
    so unchanged boilerplate contributes exactly zero.
    """
    score = {0: -1, 1: 1, 2: 0}
    old, new = set(prev["sentence"]), set(curr["sentence"])
    added = curr[~curr["sentence"].isin(old)][label_col].map(score).sum()
    removed = prev[~prev["sentence"].isin(new)][label_col].map(score).sum()
    return float(added - removed) / max(len(curr), 1)
