"""Unit tests that need no downloaded data (they run in CI).

    pytest -q
"""
import numpy as np
import pandas as pd
import pytest
import torch

from fomc_tone import data, dictionaries as dic, event_study as es, tone_index as ti
from fomc_tone import deep_models as dm


# ---------------------------------------------------------------- text cleaning
def test_clean_text_rejoins_hyphenation_and_spaces():
    assert data.clean_text("invest- ment  is   rising") == "investment is rising"


def test_clean_text_repairs_mojibake():
    broken = "the sameâ€”5-year horizon"       # UTF-8 em dash read as cp1252
    assert "â" not in data.clean_text(broken)


# ---------------------------------------------------------------- dictionaries
def test_rule_lexicon_basic_patterns():
    assert dic.rule_label("Inflation pressures are rising rapidly.") == 1     # A1 + B2 -> hawkish
    assert dic.rule_label("Unemployment continued to rise.") == 0             # B1 + B2 -> dovish
    assert dic.rule_label("The meeting was held in Washington.") == 2


def test_rule_lexicon_documented_quirk():
    # Faithful port: 'tighten' is in the DOWN list, so this is labelled dovish.
    assert dic.rule_label("The Committee decided to tighten the interest rate.") == 0


def test_lm_features_shape_and_net_tone():
    f = dic.lm_features(["Losses and declines were severe.", "Strong gains."])
    assert list(f.columns) == ["positive", "negative", "uncertainty", "constraining", "net_tone"]
    assert f.loc[0, "net_tone"] < 0 < f.loc[1, "net_tone"]


# ---------------------------------------------------------------- tone index
def test_hawkishness_index():
    s = pd.DataFrame({"doc": ["a"] * 4 + ["b"] * 2, "lab": [1, 1, 0, 2, 0, 2]})
    h = ti.hawkishness(s, "doc", "lab")
    assert h["a"] == pytest.approx(0.25) and h["b"] == pytest.approx(-0.5)


def test_redline_tone_ignores_unchanged_boilerplate():
    prev = pd.DataFrame({"sentence": ["boiler", "old dovish"], "lab": [2, 0]})
    curr = pd.DataFrame({"sentence": ["boiler", "new hawkish", "new neutral"], "lab": [2, 1, 2]})
    # added: +1 (hawkish) + 0; removed: -1 (dovish) -> (1 - (-1)) / 3 sentences
    assert es.redline_tone(prev, curr, "lab") == pytest.approx(2 / 3)
    assert es.redline_tone(curr, curr, "lab") == 0


# ---------------------------------------------------------------- event study
def test_event_day_maps_weekend_release_to_next_trading_day():
    idx = pd.DatetimeIndex(["2020-03-12", "2020-03-13", "2020-03-16", "2020-03-17"])
    y = pd.DataFrame({"2Y": [0.50, 0.49, 0.36, 0.47]}, index=idx)
    ch = es.yield_changes(pd.DatetimeIndex(["2020-03-15"]), y, ["2Y"])   # Sunday release
    assert ch.iloc[0, 0] == pytest.approx(-13.0)                         # Monday change, bp


def test_ols_recovers_known_slope():
    rng = np.random.default_rng(0)
    x = rng.normal(size=500)
    df = pd.DataFrame({"x": x, "y": 2.0 * x + rng.normal(scale=0.1, size=500)})
    for cov in ("HC3", "HAC"):
        assert es.ols(df, "y", ["x"], cov=cov).params["x"] == pytest.approx(2.0, abs=0.02)


def test_block_permutation_keeps_null_when_no_effect():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"x": rng.normal(size=200), "y": rng.normal(size=200), "g": np.repeat([0, 1], 100)})
    p, perm = es.permutation_pvalue(df, "y", "x", [], n_perm=300, groups="g")
    assert 0.05 < p <= 1 and len(perm) == 300


def test_multiple_testing_adjustment_is_monotone():
    p = [0.001, 0.02, 0.04, 0.3]
    holm, bh = es.adjust_pvalues(p, "holm"), es.adjust_pvalues(p, "fdr_bh")
    assert np.all(holm >= np.array(p)) and np.all(bh >= np.array(p)) and np.all(holm >= bh)


# ---------------------------------------------------------------- neural nets
@pytest.mark.parametrize("arch", [dm.TextCNN, dm.BiLSTM])
def test_networks_ignore_padding(arch):
    """Adding extra padding must not change the prediction (padding bug fixed)."""
    emb = np.random.default_rng(0).normal(size=(10, 300)).astype("float32")
    x = torch.tensor([[2, 3, 4, 0, 0], [5, 6, 0, 0, 0], [7, 0, 0, 0, 0]])
    x_more_pad = torch.cat([x, torch.zeros(3, 6, dtype=torch.long)], dim=1)
    torch.manual_seed(0)
    model = arch(emb).eval()
    with torch.no_grad():
        assert torch.allclose(model(x), model(x_more_pad), atol=1e-5)


def test_encode_pads_and_truncates():
    vocab = {"<pad>": 0, "<unk>": 1, "inflation": 2, "rose": 3}
    X = dm.encode(["Inflation rose sharply", "inflation " * 100], vocab, max_len=5)
    assert X.shape == (2, 5)
    assert X[0].tolist() == [2, 3, 1, 0, 0]          # unknown word -> 1, then padding
    assert X[1].tolist() == [2] * 5                  # truncated to max_len


def test_corrected_lexicon_fixes_known_bugs():
    from fomc_tone import dictionaries as d
    # "tighten" is hawkish, "accommodative" dovish, rising unemployment dovish
    assert d.rule_label_corrected("The Committee decided to tighten policy.") == 1
    assert d.rule_label_corrected("Policy remains accommodative.") == 0
    assert d.rule_label_corrected("Unemployment continued to rise.") == 0
    assert d.rule_label_corrected("Growth slowed markedly.") == 0
    assert d.rule_label_corrected("The meeting was held in Washington.") == 2
