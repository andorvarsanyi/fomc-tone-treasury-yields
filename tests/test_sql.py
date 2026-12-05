"""The SQL views compute the tone surprise and the event day correctly
(tiny synthetic database; no downloaded data needed)."""
import duckdb
import numpy as np
import pandas as pd
import pytest

from fomc_tone import config, database as db


def _toy():
    meta = pd.DataFrame({
        "statement_id": ["s1", "u1", "s2"], "release_date": pd.to_datetime(["2020-01-29", "2020-03-15", "2020-04-29"]),
        "chair": "Powell", "scheduled": [True, False, True], "fed_funds_target_low": 0.0,
        "fed_funds_target_high": 0.25, "rate_change_bp": [0, -100, 0], "rate_decision": "hold",
        "dissent_count": 0, "press_conference": True, "word_count_excl_votes": 100})
    rows = []
    for sid, labels in (("s1", [1, 1, 2, 2]), ("u1", [0, 0]), ("s2", [0, 2, 2, 2])):
        for i, lab in enumerate(labels):
            r = {"sentence_id": f"{sid}_{i}", "statement_id": sid, "position": i, "sentence": f"{sid} {i}",
                 "is_decision": False, "is_admin": False, "ens_p_dovish": 0.2, "ens_p_hawkish": 0.3, "ens_p_neutral": 0.5}
            for col in db.LABEL_COLUMNS:
                if not col.startswith("ens_p"):
                    r[col] = lab
            rows.append(r)
    sent = pd.DataFrame(rows)
    days = pd.DatetimeIndex(["2020-04-28", "2020-04-29", "2020-03-13", "2020-03-16", "2020-01-28", "2020-01-29"]).sort_values()
    yields = pd.DataFrame({"2Y": np.linspace(1.0, 1.5, len(days))}, index=days)
    surpr = pd.DataFrame({"announcement_time": pd.to_datetime(["2020-01-29 14:00", "2020-04-29 14:00"]),
                          "date": pd.to_datetime(["2020-01-29", "2020-04-29"]), "kind": "Scheduled",
                          **{c: [1.0, -2.0] for c in ("mp1", "ff4", "ed4", "tfut02", "tfut05", "tfut10",
                                                       "sp500", "pc1", "mp_shock", "cbi_shock")}})
    return meta, sent, yields, surpr


def test_tone_surprise_skips_unscheduled_and_event_views():
    con = duckdb.connect()
    db.load_tables(con, *_toy())
    ts = con.execute("SELECT statement_id, h_ensemble, d_ensemble FROM v_tone_surprise ORDER BY release_date").df()
    assert ts.statement_id.tolist() == ["s1", "s2"]                 # unscheduled u1 excluded
    assert ts.h_ensemble.tolist() == pytest.approx([0.5, -0.25])
    assert ts.d_ensemble.iloc[1] == pytest.approx(-0.75)             # vs previous SCHEDULED, not u1
    intr = con.execute("SELECT statement_id, tfut02 FROM v_event_intraday ORDER BY release_date").df()
    assert intr.tfut02.tolist() == [1.0, -2.0]
    dq = con.execute(db.named_queries("02_data_quality.sql")["dq_checks"]).df()
    assert (dq[dq.check_name.str.contains("must be 0")].n == 0).all()
