import json

import numpy as np
import pandas as pd
import pandera.errors
import pytest
import yaml

from bankmkt import quality_gate
from bankmkt.drift import drift_report, log_prediction, psi_categorical, psi_numeric, read_log
from bankmkt.validate import validate_raw
from tests.test_bankmkt import raw_rows


def test_validation_accepts_clean_rows():
    validate_raw(raw_rows(), full_dataset=False)


def test_validation_rejects_bad_rows():
    bad = raw_rows()
    bad.loc[0, "job"] = "astronaut"
    bad.loc[1, "age"] = 300
    with pytest.raises(pandera.errors.SchemaErrors) as e:
        validate_raw(bad, full_dataset=False)
    assert "astronaut" in str(e.value) and "300" in str(e.value)


def test_validation_requires_full_dataset():
    with pytest.raises(pandera.errors.SchemaErrors):
        validate_raw(raw_rows(), full_dataset=True)      # only 800 rows


def test_psi():
    rng = np.random.default_rng(0)
    a = rng.normal(size=5000)
    assert psi_numeric(a, rng.normal(size=5000)) < 0.05
    assert psi_numeric(a, rng.normal(1.0, 1, 5000)) > 0.25
    assert psi_categorical(["a"] * 50 + ["b"] * 50, ["a"] * 52 + ["b"] * 48) < 0.01
    assert psi_categorical(["a"] * 90 + ["b"] * 10, ["a"] * 10 + ["b"] * 90) > 0.25


def test_drift_report_flags_shifted_feature():
    rng = np.random.default_rng(1)
    ref = pd.DataFrame({"x": rng.normal(size=2000), "c": rng.choice(["u", "v"], 2000)})
    cur = pd.DataFrame({"x": rng.normal(2, 1, 500), "c": rng.choice(["u", "v"], 500)})
    rep = drift_report(ref, cur, ["x"], ["c"]).set_index("feature")
    assert rep.loc["x", "status"] == "drift" and rep.loc["c", "status"] == "stable"


def test_prediction_log_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("PREDICTION_LOG", str(tmp_path / "p.jsonl"))
    log_prediction({"age": 30, "score": 0.2})
    log_prediction({"age": 50, "score": 0.7})
    df = read_log()
    assert len(df) == 2 and df.score.round(6).tolist() == [0.2, 0.7]


def test_quality_gate(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "m.json").write_text(json.dumps({"auc": 0.8, "nested": {"MRR@10": 0.5}}))
    cfg = tmp_path / "g.yaml"
    cfg.write_text(yaml.safe_dump({"gates": [
        {"description": "auc", "file": "m.json", "metric": "auc", "op": ">=", "threshold": 0.7},
        {"description": "mrr", "file": "m.json", "metric": "nested.MRR@10", "op": ">=",
         "threshold": 0.6}]}))
    res = quality_gate.check(cfg)
    assert [r["passed"] for r in res] == [True, False]
