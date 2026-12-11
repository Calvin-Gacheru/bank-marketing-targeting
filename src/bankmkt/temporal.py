"""Out-of-time stress test: what happens when the world changes after training?

Train on May 2008 – May 2009, then score June 2009 – Nov 2010. The subscription rate jumps
from ~6% to ~45% after the financial crisis. We check:

1. Does the model still *rank* clients well? (ROC-AUC / PR-AUC)
2. Are its *probabilities* still right? (calibration)
3. Do two cheap fixes help, using only the first 2 months of new data?
   A. Platt recalibration: re-fit only an intercept and slope on the model's scores.
   B. Retraining on all data up to that point, with the 2 new months weighted 20×.
4. Does a "client-only" model, without macro-economic or calendar features, transfer better?
   Those features describe the 2008 regime itself, so they may not carry over to a new one.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CATEGORICAL, NUMERIC, TARGET, load
from .train import FEATURES, candidates

REPORT_DIR = Path("reports")
CUTOFF = "2009-06"          # first month of the "future"
RECAL_MONTHS = 2
MACRO = ["emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def main() -> None:
    REPORT_DIR.mkdir(exist_ok=True)
    df = load()
    past, future = df[df.period < CUTOFF], df[df.period >= CUTOFF]
    best = json.loads((REPORT_DIR / "metrics.json").read_text())["best_model"]
    model = clone(candidates()[best]).fit(past[FEATURES], past[TARGET])

    months = sorted(future.period.unique())
    recal_set = future[future.period.isin(months[:RECAL_MONTHS])]
    holdout = future[~future.period.isin(months[:RECAL_MONTHS])]
    p_recal = model.predict_proba(recal_set[FEATURES])[:, 1]
    p_hold = model.predict_proba(holdout[FEATURES])[:, 1]
    platt = LogisticRegression().fit(logit(p_recal)[:, None], recal_set[TARGET])
    p_fixed = platt.predict_proba(logit(p_hold)[:, None])[:, 1]
    y = holdout[TARGET].to_numpy()

    # Option B: retrain including the 2 new months, up-weighting recent data 20×.
    upd = df[df.period < months[RECAL_MONTHS]]
    w = np.where(upd.period >= CUTOFF, 20.0, 1.0)
    retrained = clone(candidates()[best])
    retrained.fit(upd[FEATURES], upd[TARGET], clf__sample_weight=w)
    p_retrained = retrained.predict_proba(holdout[FEATURES])[:, 1]

    # Option C: client-only logistic regression (no macro indicators, no month).
    num = [c for c in NUMERIC if c not in MACRO]
    cat = [c for c in CATEGORICAL if c != "month"]
    client_only = Pipeline([
        ("prep", ColumnTransformer([("n", StandardScaler(), num),
                                    ("c", OneHotEncoder(handle_unknown="ignore"), cat)])),
        ("clf", LogisticRegression(max_iter=3000))]).fit(past[num + cat], past[TARGET])
    p_client = client_only.predict_proba(holdout[num + cat])[:, 1]

    res = {
        "train_period": f"{df.period.iloc[0]} → {past.period.iloc[-1]}",
        "train_rows": len(past), "train_rate": round(float(past[TARGET].mean()), 4),
        "recalibration_months": months[:RECAL_MONTHS], "recalibration_rows": len(recal_set),
        "holdout_period": f"{holdout.period.iloc[0]} → {holdout.period.iloc[-1]}",
        "holdout_rows": len(holdout), "holdout_rate": round(float(y.mean()), 4),
        "holdout_roc_auc": round(float(roc_auc_score(y, p_hold)), 4),
        "holdout_pr_auc": round(float(average_precision_score(y, p_hold)), 4),
        "mean_predicted_before_recalibration": round(float(p_hold.mean()), 4),
        "mean_predicted_after_recalibration": round(float(p_fixed.mean()), 4),
        "brier_before": round(float(brier_score_loss(y, p_hold)), 4),
        "brier_after": round(float(brier_score_loss(y, p_fixed)), 4),
        "retrained_weighted_roc_auc": round(float(roc_auc_score(y, p_retrained)), 4),
        "retrained_weighted_pr_auc": round(float(average_precision_score(y, p_retrained)), 4),
        "retrained_weighted_brier": round(float(brier_score_loss(y, p_retrained)), 4),
        "client_only_roc_auc": round(float(roc_auc_score(y, p_client)), 4),
        "client_only_pr_auc": round(float(average_precision_score(y, p_client)), 4),
        "brier_constant_rate_baseline": round(float(brier_score_loss(
            y, np.full_like(y, recal_set[TARGET].mean(), dtype=float))), 4),
    }
    (REPORT_DIR / "temporal.json").write_text(json.dumps(res, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for p, lab, c in [(p_hold, "trained on 2008–09 (as is)", "#e63946"),
                      (p_fixed, f"after recalibrating on {RECAL_MONTHS} new months", "#1d3557")]:
        fy, fx = calibration_curve(y, p, n_bins=10, strategy="quantile")
        axes[0].plot(fx, fy, marker="o", color=c, label=lab)
    axes[0].plot([0, 1], [0, 1], ls=":", color="grey")
    axes[0].set(xlabel="predicted probability", ylabel="observed rate",
                title=f"Calibration on {res['holdout_period']}")
    axes[0].legend(fontsize=8)
    by_m = holdout.assign(p=p_hold, pf=p_fixed).groupby("period").agg(
        actual=(TARGET, "mean"), raw=("p", "mean"), fixed=("pf", "mean"))
    axes[1].plot(by_m.index, by_m.actual * 100, "k-o", label="actual")
    axes[1].plot(by_m.index, by_m.raw * 100, color="#e63946", ls="--", label="model as is")
    axes[1].plot(by_m.index, by_m.fixed * 100, color="#1d3557", ls="--", label="recalibrated")
    axes[1].set(ylabel="% subscribed", title="Monthly rate: actual vs predicted")
    axes[1].tick_params(axis="x", rotation=60, labelsize=8)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "temporal_drift.png", dpi=150)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
