"""From sentence labels to one tone number per document.

Hawkishness index of Shah, Paturi & Chava (2023):

    H_d = (N_hawkish,d - N_dovish,d) / N_d

where N_d counts the scored sentences of document d. H_d lies in [-1, 1];
positive values mean more hawkish than dovish sentences.

Because FOMC statements reuse most of their wording from one meeting to the
next, markets should react to the CHANGE in tone, not its level. We therefore
also compute the tone surprise  dH_t = H_t - H_(t-1)  relative to the
previous statement.
"""
from __future__ import annotations

import pandas as pd

from .dictionaries import lm_features


def hawkishness(sent: pd.DataFrame, doc_col: str, label_col: str) -> pd.Series:
    """H_d for every document. Labels: 0 = dovish, 1 = hawkish, 2 = neutral."""
    g = sent.groupby(doc_col)[label_col]
    return (g.apply(lambda s: (s == 1).sum()) - g.apply(lambda s: (s == 0).sum())) / g.size()


def prob_hawkishness(sent: pd.DataFrame, doc_col: str, p_hawk: str, p_dove: str) -> pd.Series:
    """Smoother variant: mean of P(hawkish) - P(dovish) over the sentences."""
    return (sent[p_hawk] - sent[p_dove]).groupby(sent[doc_col]).mean()


def lm_document_tone(sent: pd.DataFrame, doc_col: str, text_col: str = "sentence") -> pd.Series:
    """Classic Loughran-McDonald net tone of the whole document:
    (positive words - negative words) / all words * 100."""
    docs = sent.groupby(doc_col)[text_col].apply(" ".join)
    return pd.Series(lm_features(docs.tolist())["net_tone"].to_numpy(), index=docs.index)
