"""fomc_tone: does the tone of FOMC statements move Treasury yields?

Modules
-------
config          paths, data sources, sample period, seeds
data            loaders for labelled sentences, statements, minutes, yields
dictionaries    Loughran-McDonald and hawkish/dovish rule lexicons
classic_models  TF-IDF + logistic regression / SVM / XGBoost (scikit-learn)
deep_models     TextCNN and BiLSTM on GloVe embeddings (PyTorch)
tone_index      sentence labels -> document hawkishness index
event_study     yield changes around releases, regressions, permutation tests
plotting        shared chart style
"""
__version__ = "1.0.0"
