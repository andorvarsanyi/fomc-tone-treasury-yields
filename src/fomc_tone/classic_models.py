"""Sentence classifiers built with scikit-learn and XGBoost.

All models share the same workflow:
    1. hyper-parameters are tuned with stratified 5-fold cross-validation on
       the TRAINING sentences only, optimising weighted F1 (the metric used by
       Shah et al., 2023, so our numbers are comparable);
    2. the best setting is refitted on the full training set;
    3. it is scored once on the untouched TEST set.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

from .dictionaries import lm_features


class LMFeaturizer(BaseEstimator, TransformerMixin):
    """Turns raw sentences into the five Loughran-McDonald features.

    Wrapping the dictionary as a scikit-learn transformer lets us feed it into
    a logistic regression ("calibrated dictionary"): the dictionary decides
    WHICH words count, the regression learns HOW those counts map to
    hawkish / dovish / neutral.
    """
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return lm_features(list(X)).to_numpy()


def _tfidf(**kw) -> TfidfVectorizer:
    # sublinear_tf: use 1 + log(tf) so a word repeated 5 times does not count 5x.
    # The token pattern keeps words, numbers and percentages.
    return TfidfVectorizer(lowercase=True, sublinear_tf=True, strip_accents="unicode",
                           token_pattern=r"(?u)\b\w[\w\-]*\b", **kw)


def model_specs(seed: int) -> dict[str, tuple[Pipeline, dict]]:
    """Pipelines and their hyper-parameter grids."""
    return {
        "LM dictionary + LR": (
            Pipeline([("lm", LMFeaturizer()), ("scale", StandardScaler()),
                      ("clf", LogisticRegression(max_iter=2000))]),
            {"clf__C": [0.01, 0.1, 1, 10], "clf__class_weight": [None, "balanced"]},
        ),
        "TF-IDF + Logistic regression": (
            Pipeline([("tfidf", _tfidf()), ("clf", LogisticRegression(max_iter=4000))]),
            {"tfidf__ngram_range": [(1, 1), (1, 2), (1, 3)], "tfidf__min_df": [1, 2],
             "clf__C": [3, 10, 30, 100, 300], "clf__class_weight": [None, "balanced"]},
        ),
        "TF-IDF + Linear SVM": (
            Pipeline([("tfidf", _tfidf()), ("clf", LinearSVC())]),
            {"tfidf__ngram_range": [(1, 1), (1, 2), (1, 3)], "tfidf__min_df": [1, 2],
             "clf__C": [0.1, 0.3, 1, 3, 10], "clf__class_weight": [None, "balanced"]},
        ),
        "TF-IDF + XGBoost": (
            Pipeline([("tfidf", _tfidf(ngram_range=(1, 2), min_df=2)),
                      ("clf", XGBClassifier(objective="multi:softprob", tree_method="hist",
                                            eval_metric="mlogloss", random_state=seed,
                                            n_jobs=2, subsample=0.8, colsample_bytree=0.5))]),
            {"clf__n_estimators": [300, 600], "clf__max_depth": [3, 6],
             "clf__learning_rate": [0.05, 0.1]},
        ),
    }


def scores(y_true, y_pred) -> dict[str, float]:
    """Weighted F1 (main metric, as in Shah et al.), macro F1 and accuracy."""
    return {"f1_weighted": f1_score(y_true, y_pred, average="weighted"),
            "f1_macro": f1_score(y_true, y_pred, average="macro"),
            "accuracy": accuracy_score(y_true, y_pred)}


def tune_and_test(name: str, train: pd.DataFrame, test: pd.DataFrame, seed: int):
    """Grid-search one model on train (5-fold CV), evaluate on test.

    Returns (result row, fitted GridSearchCV, test predictions, test probabilities or None).
    """
    pipe, grid = model_specs(seed)[name]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    gs = GridSearchCV(pipe, grid, scoring="f1_weighted", cv=cv, n_jobs=2, refit=True)
    t0 = time.time()
    gs.fit(train["sentence"], train["label"])
    pred = gs.predict(test["sentence"])
    proba = gs.predict_proba(test["sentence"]) if hasattr(gs.best_estimator_, "predict_proba") else None
    row = {"model": name, "seed": seed, "cv_f1_weighted": gs.best_score_,
           "best_params": str(gs.best_params_), "fit_seconds": time.time() - t0,
           **scores(test["label"], pred)}
    return row, gs, pred, proba
