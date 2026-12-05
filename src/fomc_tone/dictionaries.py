"""Dictionary (lexicon) approaches to measuring tone.

Two families from the literature:

1. Loughran & McDonald (2011, Journal of Finance) finance word lists.
   They count *positive / negative / uncertainty* words, so they measure
   general sentiment, not monetary-policy stance. Schmeling & Wagner (2025,
   JFQA) use this kind of tone for ECB press conferences.

2. A hawkish/dovish rule lexicon (Gorodnichenko, Pham & Talavera, 2023, AER,
   as implemented by Shah, Paturi & Chava, 2023). A sentence is hawkish if it
   pairs a "level" noun such as *inflation* with an *up* word, or a "slack"
   noun such as *unemployment* with a *down* word; dovish for the reverse.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

_WORD = re.compile(r"[A-Za-z]+")


# --------------------------------------------------------------------------
# Loughran-McDonald
# --------------------------------------------------------------------------
@lru_cache(maxsize=1)
def lm_word_lists() -> dict[str, frozenset[str]]:
    """LM Master Dictionary categories, as shipped with the `pysentiment2` package."""
    import pysentiment2
    f = Path(pysentiment2.__file__).parent / "static" / "LM.csv"
    lm = pd.read_csv(f, usecols=["Word", "Negative", "Positive", "Uncertainty", "Constraining"])
    lm["Word"] = lm["Word"].astype(str).str.upper()
    return {c.lower(): frozenset(lm.loc[lm[c] > 0, "Word"])
            for c in ("Negative", "Positive", "Uncertainty", "Constraining")}


def lm_counts(text: str) -> dict[str, float]:
    """Number of words in each LM category plus the total word count."""
    words = [w.upper() for w in _WORD.findall(text)]
    lists = lm_word_lists()
    out = {k: float(sum(w in v for w in words)) for k, v in lists.items()}
    out["n_words"] = float(len(words))
    return out


def lm_features(texts) -> pd.DataFrame:
    """Per-text LM features, scaled by text length (share of words, in %).

    net_tone = (positive - negative) / words * 100 is the classic
    document-level LM tone measure.
    """
    df = pd.DataFrame([lm_counts(t) for t in texts])
    n = df["n_words"].clip(lower=1)
    feats = pd.DataFrame({
        "positive": 100 * df["positive"] / n,
        "negative": 100 * df["negative"] / n,
        "uncertainty": 100 * df["uncertainty"] / n,
        "constraining": 100 * df["constraining"] / n,
    })
    feats["net_tone"] = feats["positive"] - feats["negative"]
    return feats


# --------------------------------------------------------------------------
# Hawkish / dovish rule lexicon
# --------------------------------------------------------------------------
# Word lists copied from Shah et al. (2023) code_model/rule_based.py, which
# reproduces the dictionary of Gorodnichenko, Pham & Talavera (2023).
A1 = ["inflation expectation", "interest rate", "bank rate", "fund rate", "price",
      "economic activity", "inflation", "employment"]           # "level" terms
A2 = ["anchor", "cut", "subdue", "decline", "decrease", "reduce", "low", "drop", "fall",
      "fell", "decelarate", "slow", "pause", "pausing", "stable", "non-accelerating",
      "downward", "tighten"]                                      # "down" terms
B1 = ["unemployment", "growth", "exchange rate", "productivity", "deficit", "demand",
      "job market", "monetary policy"]                            # "slack" terms
B2 = ["ease", "easing", "rise", "rising", "increase", "expand", "improve", "strong",
      "upward", "raise", "high", "rapid"]                         # "up" terms
NEGATORS = ["weren't", "were not", "wasn't", "was not", "did not", "didn't", "do not",
            "don't", "will not", "won't"]


def _has(s: str, words) -> bool:
    return any(w in s for w in words)


def rule_label(sentence: str) -> int:
    """Classify one sentence: 0 = dovish, 1 = hawkish, 2 = neutral.

    Faithful port of the published rule, kept as is so that it replicates the
    published benchmark. It has three known weaknesses, which explain its poor
    accuracy:
    * plain substring matching ("low" also matches "slower", "follow");
    * the word lists are economically inconsistent for policy terms:
      "tighten" is in the DOWN list A2 and "ease"/"easing" in the UP list B2,
      so "interest rate" + "tighten" is labelled dovish and
      "interest rate" + "easing" hawkish; and "growth" + "rise" is dovish;
    * the dovish pattern is checked first, so a sentence matching both
      patterns is labelled dovish. A negation flips the label.
    """
    s = sentence.lower()
    if (_has(s, A1) and _has(s, A2)) or (_has(s, B1) and _has(s, B2)):
        label = 0
    elif (_has(s, A1) and _has(s, B2)) or (_has(s, B1) and _has(s, A2)):
        label = 1
    else:
        label = 2
    if label != 2 and _has(s, NEGATORS):
        label = 1 - label
    return label


def rule_predict(sentences) -> np.ndarray:
    return np.array([rule_label(s) for s in sentences])


# --------------------------------------------------------------------------
# Corrected hawk/dove lexicon (this study)
# --------------------------------------------------------------------------
# Same idea as the published rule (topic noun + direction word), with the three
# documented problems fixed:
#   1. whole-word matching (regular expressions with word boundaries);
#   2. economically consistent groups: for "level" topics an increase is
#      hawkish (inflation, prices, growth, demand, activity, employment,
#      wages, interest rates); for "slack" topics an increase is dovish
#      (unemployment, slack, downside risks);
#   3. explicit policy phrases (tighten/raise vs ease/cut/accommodative),
#      and a majority vote instead of "dovish wins ties".
import re as _re

_LEVEL = r"inflation|prices?|price pressures|growth|demand|economic activity|activity|employment|" \
         r"job gains|payrolls|wages?|labor market|labour market|spending|interest rates?|federal funds rate|yields?"
_SLACK = r"unemployment|unemployment rate|slack|downside risks?"
_UP = r"rise[sn]?|rising|rose|increase[sd]?|increasing|higher|high|elevated|strong(?:er)?|solid|robust|" \
      r"accelerat\w*|expand\w*|firm(?:er|ed|ing)?|pick(?:ed)? up|upward|tight(?:er)?|improv\w*"
_DOWN = r"decline[sd]?|declining|decreas\w*|fell|fall(?:s|ing)?|lower|low|weak(?:er|ened|ening)?|soft(?:er|ened|ening)?|" \
        r"slow\w*|subdued|moderat\w*|downward|eas(?:ed|ing) (?:in|of)|contract\w*|deteriorat\w*"
_HAWK_POLICY = r"tighten\w*|raise the target|increase the target range|raise the target range|firming|" \
               r"remov\w* (?:policy )?accommodation|reduc\w* (?:policy )?accommodation|rate increases?|rate hikes?"
_DOVE_POLICY = r"\beas(?:e|ing)\b(?! in)(?! of)|accommodative|lower the target|cut|reduce the target range|" \
               r"rate cuts?|asset purchases|purchase|patient|considerable period"
_NEG = r"\b(?:not|no|weren't|wasn't|didn't|don't|won't|never)\b"


def _near(topic: str, direction: str, s: str, window: int = 6) -> int:
    """Number of times a topic word and a direction word occur within `window` words."""
    pat = rf"\b(?:{topic})\b(?:\W+\w+){{0,{window}}}?\W+\b(?:{direction})\b|" \
          rf"\b(?:{direction})\b(?:\W+\w+){{0,{window}}}?\W+\b(?:{topic})\b"
    return len(_re.findall(pat, s))


def rule_label_corrected(sentence: str) -> int:
    """Corrected lexicon: 0 = dovish, 1 = hawkish, 2 = neutral (majority vote)."""
    s = sentence.lower()
    hawk = _near(_LEVEL, _UP, s) + _near(_SLACK, _DOWN, s) + len(_re.findall(rf"\b(?:{_HAWK_POLICY})\b", s))
    dove = _near(_LEVEL, _DOWN, s) + _near(_SLACK, _UP, s) + len(_re.findall(_DOVE_POLICY, s))
    if hawk == dove:
        return 2
    label = 1 if hawk > dove else 0
    if _re.search(_NEG, s):
        label = 1 - label
    return label


def rule_predict_corrected(sentences) -> np.ndarray:
    return np.array([rule_label_corrected(s) for s in sentences])
