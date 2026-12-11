# Who Should a Bank Call? Propensity Modelling, Drift & Campaign Economics

![CI](https://github.com/Calvin-Gacheru/bank-marketing-targeting/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Data](https://img.shields.io/badge/data-41%2C188%20real%20calls-orange)

An end-to-end machine-learning project on **real telemarketing data from a retail bank**. It covers leakage-free features, model comparison, calibrated probabilities, **profit-optimal call lists**, an **out-of-time stress test across the 2008 financial crisis**, and a production-style scoring API.

> **Full analysis with outputs and interpretation:** [`notebooks/bank_marketing_analysis.ipynb`](notebooks/bank_marketing_analysis.ipynb)

---

## Table of contents
1. [Problem](#1-problem)
2. [Key results](#2-key-results)
3. [Data science lifecycle](#3-data-science-lifecycle)
4. [Data](#4-data)
5. [Methodology](#5-methodology)
6. [Results and interpretation](#6-results-and-interpretation)
7. [Deployment: REST API](#7-deployment-rest-api)
8. [MLOps](#8-mlops)
9. [Reproducing the project](#9-reproducing-the-project)
10. [Project structure](#10-project-structure)
11. [Testing and CI](#11-testing-and-ci)
12. [Limitations and future work](#12-limitations-and-future-work)
13. [References](#13-references)

---

## 1. Problem
Banks, insurers and telcos run outbound sales campaigns where **every call costs money** and most clients say no (here 89%). The business needs:
1. A ranking of clients by likelihood to buy.
2. A **decision rule in money terms**: who is worth calling given the cost of a call and the value of a sale.
3. Confidence the model will still work **when the market changes**.

## 2. Key results
| | Result |
|---|---|
| 🚫 | **The `duration` leakage trap is avoided.** Call length is only known after the call, so it's excluded. |
| 📈 | **Test ROC-AUC 0.814 · PR-AUC 0.493** (base rate 0.113). Top-decile lift is **4.8×**. |
| 🎯 | Calling the top 20% reaches **66% of all buyers**. |
| 💶 | Profit rule (€100 per sale, €8 per call): **72% fewer calls, +81% profit** vs calling everyone (€48.6k vs €26.9k on the test set). |
| 🌪️ | **Out-of-time test across the crisis:** AUC falls 0.81 → **0.61**, and predicted rates are 3× too low. A simpler client-only model transfers better (**0.67**). |

## 3. Data science lifecycle
Every stage of the lifecycle is implemented, tested and documented:

| # | Stage | What was done | Where |
|---|---|---|---|
| 1 | **Problem framing** | Who to call under a budget, expressed in € per call vs € per sale | README §1 |
| 2 | **Data acquisition** | UCI file fetched from verified mirrors (SHA-256) | `data.py` |
| 3 | **Validation & cleaning** | pandera schema; `pdays = 999` split into flag + value; timeline recovered; **leaky `duration` removed** | `validate.py`, `data.py` |
| 4 | **Exploratory analysis** | Segments, call fatigue, crisis timeline | `eda.py`, notebook §2 |
| 5 | **Feature engineering** | Never-contacted flag, clean recency, one-hot categoricals, macro indicators | `data.py`, `train.py` |
| 6 | **Modelling** | Prior baseline vs logistic regression vs LightGBM, 5-fold CV | `train.py` |
| 7 | **Evaluation** | ROC/PR-AUC, Brier, lift, calibration; **out-of-time stress test** | `train.py`, `temporal.py` |
| 8 | **Interpretation** | Permutation importance; profit curves; sensitivity grid | `targeting.py`, notebook §5–7 |
| 9 | **Deployment** | FastAPI scoring with € decision, Docker image published to GHCR | `api.py`, `release.yml` |
| 10 | **Monitoring** | Prediction logs, PSI drift report, Prometheus metrics | `monitoring.py` |

## 4. Data
| | |
|---|---|
| **Source** | UCI Machine Learning Repository: [Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) (`bank-additional-full.csv`) |
| **Origin** | Direct-marketing campaigns of a Portuguese retail bank, **May 2008 – Nov 2010** |
| **Rows** | 41,188 client contacts, 20 inputs + target (`y`: subscribed to a term deposit) |
| **Inputs** | client (age, job, marital status, education, credit default, housing/personal loans), contact (channel, month, weekday, calls this campaign, previous contacts and outcome) and 5 macro indicators (employment variation, CPI, consumer confidence, Euribor 3m, number employed) |
| **Target** | 11.3% yes |
| **Integrity** | `data.py` verifies the SHA-256 fingerprint `74adfc57…0afb4d8` (identical across 3 independent public copies). The year, which the file doesn't store, is recovered from the chronological row order. |

## 5. Methodology
```
data.py      download + checksum → target, never-contacted flag, recover year/month timeline
   │         ⚠ drop `duration` (known only after the call)
eda.py       segment rates, call fatigue, crisis timeline
train.py     stratified 80/20 split → 5-fold CV: prior · logistic regression · LightGBM
   │         test: ROC/PR-AUC, Brier, lift, calibration, permutation importance
targeting.py expected profit = p × value − cost  → call if positive; profit curves + sensitivity grid
temporal.py  train ≤ May 2009 → test Aug 2009 – Nov 2010
   │         fixes compared: Platt recalibration · up-weighted retraining · client-only model
api.py       FastAPI scoring service (probability, expected profit, call / don't call)
```

## 6. Results and interpretation

### 6.1 What the data says
![Timeline](reports/eda_timeline.png)

The crisis split the data into **two regimes**. In 2008 the bank made 27,690 calls at **4.8%** success. By 2010, with Euribor near zero, it made only 2,058 calls at **52%**: much better targeting, and savers looking for safe products.

![Segments](reports/eda_segments.png)

- **Previous campaign success → 65%** conversion, vs 9% for never-contacted clients.
- **Students (31%) and retirees (25%)** convert best, **blue-collar (7%)** worst. Mobile beats landline (14.7% vs 5.2%).
- **Call fatigue:** 13% success on the first call, under 5% after 8 calls.

### 6.2 Model performance
| Model | CV ROC-AUC | CV PR-AUC | CV Brier |
|---|---|---|---|
| Prior baseline | 0.500 | 0.113 | 0.100 |
| Logistic regression | 0.789 | 0.449 | 0.079 |
| **LightGBM** | **0.796** | **0.469** | **0.077** |

**Test set (8,238 clients):** ROC-AUC **0.814**, PR-AUC **0.493**, Brier 0.074. Lift is 4.8× in the top 10% and 3.3× in the top 20%.

![Model evaluation](reports/model_evaluation.png)

**Drivers:** `nr.employed` (a macro indicator) dominates permutation importance, followed by contact channel, Euribor, number of calls and previous outcome. The model mostly learned *when* to call, and that's exactly what breaks in 5.4.

### 6.3 Campaign economics
![Profit curve](reports/profit_curve.png)

| Policy (sale €100, call €8) | Calls | Conversion | Buyers reached | Profit |
|---|---|---|---|---|
| Call everyone | 8,238 | 11.3% | 928 | €26,896 |
| **Model: call if p > 8%** | **2,300** | **29.1%** | **670** | **€48,600** |
| Perfect foresight (ceiling) | n/a | n/a | n/a | €85,376 |

**Sensitivity:** the higher the call cost relative to the sale value, the more the model is worth. At €15 per call and €50 per sale, calling everyone **loses €77k** while the model still **earns €10k**. When calls are almost free relative to the sale (€4 vs €200), the best policy is to call nearly everyone. The model reports that honestly instead of forcing targeting. Run `python -m bankmkt.targeting --value 150 --cost 10` with your own numbers.

### 6.4 Out-of-time stress test
![Temporal drift](reports/temporal_drift.png)

| Evaluation | ROC-AUC | PR-AUC (base rate) |
|---|---|---|
| Random split (standard benchmark) | 0.814 | 0.493 (0.11) |
| **Train ≤ May 2009 → test Aug 2009 – Nov 2010** | **0.615** | 0.567 (0.46) |
| ↳ retrained with 2 new months weighted 20× | 0.591 | 0.546 |
| ↳ **client-only model** (no macro or month features) | **0.674** | **0.640** |

- **The random-split score overstates real-world performance.** Across a regime change, ranking quality falls sharply.
- Predicted probabilities averaged **14% vs an actual 46%**. Recalibrating on 2 new months fixes the level (Brier 0.343 → 0.254) but only matches predicting the recent average (0.257).
- **Robustness beats accuracy here:** the simpler client-only model is worse in-period but transfers best, because macro features encode "2008 = no".
- **Production implications:** validate on time-ordered splits, monitor calibration monthly, keep a robust fallback model, and retrain once enough new data exists.

## 7. Deployment: REST API
```bash
make serve     # http://localhost:8000/docs
curl -X POST "localhost:8000/score?value=100&cost=8" -H "Content-Type: application/json" -d '{
  "age": 67, "job": "retired", "contact": "cellular", "month": "oct", "poutcome": "success",
  "previous": 1, "days_since_last_contact": 6, "emp.var.rate": -3.4, "cons.price.idx": 92.4,
  "cons.conf.idx": -29.8, "euribor3m": 0.72, "nr.employed": 5017.5}'
```
The response contains the probability, the **expected profit in €**, and a `call: true/false` decision. `POST /score/batch` scores up to 5,000 clients, which is a whole call list. Docker: `make all && make docker`.

## 8. MLOps
The project runs like a production ML system, not just a notebook.

```
 git push ─► CI: lint ─► unit tests ─► full pipeline on real data ─► quality gates ─┐
                                        (validation → training → evaluation)        │ pass
                                        MLflow logs every run + registers model     ▼
                                                                 Release: build Docker image ─► push ghcr.io/<owner>/bank-marketing-targeting
```

| Capability | Implementation | Try it |
|---|---|---|
| **Experiment tracking & model registry** | MLflow logs parameters, metrics, plots and the model on every run, and registers `bank-marketing-propensity` with a new version each time | `make all && make mlflow-ui` |
| **Reproducible pipeline** | DVC pipeline (`dvc.yaml`) with data, models and metrics as tracked outputs. Only changed stages re-run | `dvc repro` · `dvc metrics diff` |
| **Data validation** | pandera schemas run on every load: 21 columns, allowed categories, numeric ranges, `pdays` coding, ≥ 40,000 rows, plausible target rate | runs automatically in `make data` |
| **Quality gates** | Versioned thresholds in `mlops/quality_gates.yaml`. CI fails, and nothing is published, if any metric regresses | `make gate` |
| **CI/CD** | `ci.yml` (lint, tests, real-data pipeline, gates) · `release.yml` retrains, re-checks the gates, then builds and pushes the serving image to GitHub Container Registry | GitHub Actions tab |
| **Serving observability** | Prometheus `/metrics`; every scored client logged to `logs/predictions.jsonl` | `curl localhost:8000/metrics` |
| **Drift monitoring** | `make monitor`: PSI on 14 inputs plus the score vs a 5,000-row training reference. Exit code 2 on drift | `python scripts/replay_traffic.py --fresh --period-from 2009-08 && make monitor` |
| **Model card** | Intended use, data, metrics, limitations and risks | [`MODEL_CARD.md`](MODEL_CARD.md) |

**Drift monitoring, demonstrated on real data** (`scripts/replay_traffic.py`):

| Traffic replayed | Mean score | Verdict |
|---|---|---|
| 1,500 random real clients (same mix as training) | 0.114 → 0.115 | ✅ stable on all 14 signals |
| 1,500 real **post-crisis** clients (Aug 2009 →) | 0.114 → **0.456** | 🚨 drift on 11 signals (Euribor, employment, month, previous outcome…) |

That's the regime change from section 6.4, caught automatically before it could quietly damage a campaign.

![Drift report](reports/drift_report.png)
*Drift report from the drift scenario above (green = stable, amber = watch, red = drift).*

## 9. Reproducing the project
```bash
git clone https://github.com/Calvin-Gacheru/bank-marketing-targeting.git
cd bank-marketing-targeting
python -m venv .venv && source .venv/bin/activate
make install
make all          # data → eda → train → temporal → targeting (≈1 min)
make test
jupyter lab notebooks/bank_marketing_analysis.ipynb
```

## 10. Project structure
```
├── src/bankmkt/
│   ├── data.py         download, checksum, cleaning, timeline recovery, leakage exclusion
│   ├── eda.py          segment, fatigue and timeline figures
│   ├── train.py        CV comparison, evaluation, calibration, importance
│   ├── targeting.py    profit rule, profit curves, sensitivity grid
│   ├── temporal.py     out-of-time stress test and remedies
│   ├── api.py          FastAPI scoring service (+ /metrics, prediction logging)
│   ├── validate.py     pandera data-validation schema
│   ├── tracking.py     MLflow experiment tracking + model registry
│   ├── drift.py        PSI drift statistics + prediction logging
│   ├── monitoring.py   production drift report (`make monitor`)
│   └── quality_gate.py CI quality gates (`make gate`)
├── scripts/replay_traffic.py   replays real held-out data through the API (monitoring demo)
├── notebooks/          executed analysis notebook
├── reports/            metrics, figures, drift report
├── mlops/quality_gates.yaml    versioned metric thresholds
├── dvc.yaml            reproducible pipeline (`dvc repro`)
├── tests/              unit, API, validation and MLOps tests
├── .github/workflows/  ci.yml (lint → tests → real-data pipeline → gates) · release.yml (image → GHCR)
├── MODEL_CARD.md · Dockerfile · Makefile · pyproject.toml
```

## 11. Testing and CI
`pytest` covers the timeline recovery, the leakage guard (`duration` is never a feature), model learning, the lift and profit arithmetic (hand-checked examples) and API validation. GitHub Actions runs lint, then the tests, then the full pipeline on the real data, and uploads the reports.

**MLOps tests** cover data validation (clean data passes, and bad categories, ranges and sizes are rejected with readable errors), PSI drift maths, prediction logging, the Prometheus `/metrics` endpoint and the quality-gate logic.

## 12. Limitations and future work
- One bank, one country, 2008–2010. Patterns may not transfer.
- Sale value and call cost are assumptions. Plug in real unit economics.
- **Propensity is not uplift.** The model finds who buys when called, not who buys *because* of the call. A randomised hold-out group plus an uplift model (T-learner, causal forest) is the natural next step.
- Add per-month calibration monitoring and automatic fallback to the client-only model when drift is detected.

## 13. References
- Moro, S., Cortez, P., & Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. *Decision Support Systems*, 62, 22–31.
- UCI Machine Learning Repository: Bank Marketing dataset (CC BY 4.0).

---
**Author:** Calvin Gacheru · Licence: MIT (code). Dataset: CC BY 4.0, Moro et al. (2014).
