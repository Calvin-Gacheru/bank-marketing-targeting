import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from bankmkt import api
from bankmkt.data import CATEGORICAL, NUMERIC, TARGET, add_calendar, clean
from bankmkt.targeting import curve, plan, realised
from bankmkt.train import candidates, lift_at


def raw_rows(n=800, seed=0) -> pd.DataFrame:
    """Hand-built rows in the UCI schema, used only to exercise the code paths."""
    rng = np.random.default_rng(seed)
    pout = rng.choice(["nonexistent", "failure", "success"], n, p=[0.85, 0.1, 0.05])
    p = 0.05 + 0.5 * (pout == "success")
    months = np.repeat(["may", "jun", "nov", "mar", "apr"], n // 5)
    return pd.DataFrame({
        "age": rng.integers(18, 90, n), "job": rng.choice(["admin.", "retired", "student"], n),
        "marital": "married", "education": "university.degree", "default": "no",
        "housing": "yes", "loan": "no", "contact": rng.choice(["cellular", "telephone"], n),
        "month": months, "day_of_week": "mon", "duration": rng.integers(10, 900, n),
        "campaign": rng.integers(1, 6, n), "pdays": np.where(pout == "nonexistent", 999, 5),
        "previous": (pout != "nonexistent").astype(int), "poutcome": pout,
        "emp.var.rate": 1.1, "cons.price.idx": 93.9, "cons.conf.idx": -36.4,
        "euribor3m": 4.8, "nr.employed": 5191.0,
        "y": np.where(rng.random(n) < p, "yes", "no"),
    })


def test_clean_and_calendar():
    df = add_calendar(clean(raw_rows()))
    assert set(df[TARGET].unique()) <= {0, 1}
    assert (df.loc[df.never_contacted == 1, "days_since_last_contact"] == -1).all()
    # may, jun, nov (2008) then mar, apr wrap into 2009
    assert df.year.iloc[0] == 2008 and df.year.iloc[-1] == 2009
    assert df.period.iloc[-1] == "2009-04"


def test_duration_is_not_a_feature():
    assert "duration" not in NUMERIC + CATEGORICAL


def test_model_learns_previous_success():
    df = add_calendar(clean(raw_rows(1500)))
    pipe = candidates()["logistic_regression"].fit(df[NUMERIC + CATEGORICAL], df[TARGET])
    p = pipe.predict_proba(df[NUMERIC + CATEGORICAL])[:, 1]
    assert p[df.poutcome == "success"].mean() > 3 * p[df.poutcome == "nonexistent"].mean()


def test_lift_and_targeting_math():
    y = np.array([1, 0, 0, 0, 1, 0, 0, 0, 0, 0])
    p = np.array([.9, .1, .1, .1, .8, .1, .1, .1, .1, .1])
    assert lift_at(y, p, 0.2) == pytest.approx(5.0)
    r = realised(y, value=100, cost=8)
    assert curve(np.argsort(-p), r)[2] == pytest.approx(184)
    res = plan(pd.DataFrame({"subscribed": y, "p": p}), value=100, cost=8)
    assert res["calls"] == 10 and res["subscribers_reached"] == 2   # every p > 0.08
    assert plan(pd.DataFrame({"subscribed": y, "p": p}), value=100, cost=15)["calls"] == 2


@pytest.fixture()
def client(tmp_path, monkeypatch):
    df = add_calendar(clean(raw_rows(1500)))
    pipe = candidates()["lightgbm"].fit(df[NUMERIC + CATEGORICAL], df[TARGET])
    joblib.dump({"pipeline": pipe, "metrics": {"best_model": "lightgbm", "test_roc_auc": 0.8}},
                tmp_path / "m.joblib")
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "m.joblib"))
    api.bundle.cache_clear()
    yield TestClient(api.app)
    api.bundle.cache_clear()


def test_api(client):
    base = {"age": 40, "job": "retired", "month": "may", "emp.var.rate": 1.1,
            "cons.price.idx": 93.9, "cons.conf.idx": -36.4, "euribor3m": 4.8,
            "nr.employed": 5191.0}
    hot = client.post("/score", json={**base, "poutcome": "success", "previous": 1,
                                      "days_since_last_contact": 5}).json()
    cold = client.post("/score", json=base).json()
    assert hot["probability"] > cold["probability"]
    assert client.post("/score", json={**base, "job": "astronaut"}).status_code == 422
    assert client.get("/health").json()["status"] == "ok"
    assert "http_requests_total" in client.get("/metrics").text
