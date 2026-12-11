"""Call-list scoring API: `uvicorn bankmkt.api:app --reload` then open /docs."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, ConfigDict, Field

from .data import CATEGORICAL, NUMERIC
from .drift import log_prediction

app = FastAPI(title="Bank Marketing Propensity API", version="1.0.0")
# Prometheus metrics (request counts, latency histograms) at GET /metrics.
Instrumentator().instrument(app).expose(app, include_in_schema=False)


class Client(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    age: int = Field(..., ge=17, le=100, examples=[35])
    job: Literal["admin.", "blue-collar", "entrepreneur", "housemaid", "management", "retired",
                 "self-employed", "services", "student", "technician", "unemployed",
                 "unknown"]
    marital: Literal["married", "single", "divorced", "unknown"] = "married"
    education: Literal["basic.4y", "basic.6y", "basic.9y", "high.school", "illiterate",
                       "professional.course", "university.degree", "unknown"] = "high.school"
    default: Literal["no", "yes", "unknown"] = "no"
    housing: Literal["no", "yes", "unknown"] = "no"
    loan: Literal["no", "yes", "unknown"] = "no"
    contact: Literal["cellular", "telephone"] = "cellular"
    month: Literal["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov",
                   "dec"]
    day_of_week: Literal["mon", "tue", "wed", "thu", "fri"] = "wed"
    campaign: int = Field(1, ge=1, le=60, description="calls so far in this campaign")
    previous: int = Field(0, ge=0, le=10, description="contacts before this campaign")
    days_since_last_contact: int = Field(-1, ge=-1, le=60, description="-1 = never contacted")
    poutcome: Literal["nonexistent", "failure", "success"] = "nonexistent"
    emp_var_rate: float = Field(..., alias="emp.var.rate", examples=[-1.8])
    cons_price_idx: float = Field(..., alias="cons.price.idx", examples=[92.9])
    cons_conf_idx: float = Field(..., alias="cons.conf.idx", examples=[-46.2])
    euribor3m: float = Field(..., examples=[1.3])
    nr_employed: float = Field(..., alias="nr.employed", examples=[5099.1])


class Score(BaseModel):
    probability: float
    expected_profit_eur: float
    call: bool


@lru_cache(maxsize=1)
def bundle() -> dict:
    path = Path(os.getenv("MODEL_PATH", "models/propensity_model.joblib"))
    if not path.exists():
        raise FileNotFoundError(f"No model at {path}. Run `make all` first.")
    return joblib.load(path)


def score_many(clients: list[Client], value: float, cost: float) -> list[Score]:
    rows = []
    for c in clients:
        d = c.model_dump(by_alias=True)
        d["never_contacted"] = int(d["days_since_last_contact"] == -1)
        rows.append(d)
    X = pd.DataFrame(rows)[NUMERIC + CATEGORICAL]
    p = bundle()["pipeline"].predict_proba(X)[:, 1]
    for row, pi in zip(X.to_dict(orient="records"), p):
        log_prediction({"endpoint": "score", **row, "score": float(pi)})
    return [Score(probability=round(float(pi), 4), expected_profit_eur=round(pi * value - cost, 2),
                  call=bool(pi * value > cost)) for pi in p]


@app.get("/health")
def health() -> dict:
    try:
        m = bundle()["metrics"]
    except FileNotFoundError as e:
        raise HTTPException(503, str(e)) from e
    return {"status": "ok", "model": m["best_model"], "test_roc_auc": m["test_roc_auc"]}


@app.post("/score", response_model=Score)
def score(client: Client, value: float = 100.0, cost: float = 8.0) -> Score:
    return score_many([client], value, cost)[0]


@app.post("/score/batch", response_model=list[Score])
def score_batch(clients: list[Client], value: float = 100.0, cost: float = 8.0) -> list[Score]:
    if not 1 <= len(clients) <= 5000:
        raise HTTPException(422, "Send between 1 and 5000 clients.")
    return score_many(clients, value, cost)
