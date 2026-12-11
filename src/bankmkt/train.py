"""Propensity model: CV comparison, held-out evaluation, calibration and drivers.

Split: stratified random 80/20 (the standard benchmark protocol for this dataset).
`temporal.py` adds the harder out-of-time evaluation.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.calibration import CalibrationDisplay
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CATEGORICAL, NUMERIC, TARGET, load
from .tracking import log_run

warnings.filterwarnings("ignore", message="X does not have valid feature names")
MODEL_DIR, REPORT_DIR = Path("models"), Path("reports")
SEED = 42
FEATURES = NUMERIC + CATEGORICAL


def prep(scale: bool) -> ColumnTransformer:
    return ColumnTransformer([
        ("num", StandardScaler() if scale else "passthrough", NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])


def candidates() -> dict[str, Pipeline]:
    return {
        "baseline_prior": Pipeline([("prep", prep(False)),
                                    ("clf", DummyClassifier(strategy="prior"))]),
        "logistic_regression": Pipeline([("prep", prep(True)),
                                         ("clf", LogisticRegression(C=0.5, max_iter=3000))]),
        "lightgbm": Pipeline([("prep", prep(False)), ("clf", LGBMClassifier(
            n_estimators=500, learning_rate=0.02, num_leaves=31, min_child_samples=50,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=2.0,
            n_jobs=1, random_state=SEED, verbose=-1))]),
    }


def lift_at(y: np.ndarray, p: np.ndarray, share: float) -> float:
    k = max(1, int(len(p) * share))
    return float(y[np.argsort(-p)[:k]].mean() / y.mean())


def main() -> None:
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    df = load()
    X, y = df[FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te, t_tr, t_te = train_test_split(
        X, y, df["period"], test_size=0.2, stratify=y, random_state=SEED)

    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    board = []
    for name, pipe in candidates().items():
        s = cross_validate(pipe, X_tr, y_tr, cv=cv, n_jobs=-1,
                           scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision",
                                    "brier": "neg_brier_score"})
        board.append({"model": name, "cv_roc_auc": s["test_roc_auc"].mean(),
                      "cv_roc_auc_std": s["test_roc_auc"].std(),
                      "cv_pr_auc": s["test_pr_auc"].mean(), "cv_brier": -s["test_brier"].mean()})
        b = board[-1]
        print(f"{name:20s} ROC-AUC {b['cv_roc_auc']:.3f} PR-AUC {b['cv_pr_auc']:.3f}")
    board = pd.DataFrame(board).sort_values("cv_pr_auc", ascending=False)
    best = board.iloc[0]["model"]

    model = clone(candidates()[best]).fit(X_tr, y_tr)
    p = model.predict_proba(X_te)[:, 1]
    yt = y_te.to_numpy()
    imp = permutation_importance(model, X_te, y_te, scoring="average_precision", n_repeats=5,
                                 random_state=SEED, n_jobs=-1)
    importance = pd.Series(imp.importances_mean, index=FEATURES).sort_values(ascending=False)
    metrics = {
        "best_model": best,
        "excluded_features": {"duration": "only known after the call (target leakage)"},
        "n_train": len(X_tr), "n_test": len(X_te),
        "test_rate": round(float(yt.mean()), 4),
        "test_roc_auc": round(float(roc_auc_score(yt, p)), 4),
        "test_pr_auc": round(float(average_precision_score(yt, p)), 4),
        "test_brier": round(float(brier_score_loss(yt, p)), 4),
        "lift_top_10pct": round(lift_at(yt, p, 0.10), 2),
        "lift_top_20pct": round(lift_at(yt, p, 0.20), 2),
        "share_of_subscribers_in_top_20pct": round(float(
            yt[np.argsort(-p)[: int(len(p) * 0.2)]].sum() / yt.sum()), 4),
        "permutation_importance_pr_auc": importance.head(10).round(4).to_dict(),
        "leaderboard": board.round(4).to_dict(orient="records"),
    }
    joblib.dump({"pipeline": model, "metrics": metrics}, MODEL_DIR / "propensity_model.joblib")
    X_te.assign(subscribed=yt, p=p, period=t_te.values).to_csv(
        MODEL_DIR / "test_predictions.csv", index=False)
    (REPORT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for name in ["logistic_regression", "lightgbm"]:
        pp = p if name == best else clone(candidates()[name]).fit(X_tr, y_tr).predict_proba(
            X_te)[:, 1]
        pr, rc, _ = precision_recall_curve(yt, pp)
        axes[0].plot(rc, pr, label=f"{name} (AP {average_precision_score(yt, pp):.3f})")
    axes[0].axhline(yt.mean(), ls="--", color="grey", lw=0.8, label="random")
    axes[0].set(xlabel="Recall", ylabel="Precision", title="Precision-recall (test)")
    axes[0].legend(fontsize=8)
    CalibrationDisplay.from_predictions(yt, p, n_bins=10, strategy="quantile", ax=axes[1],
                                        name=best)
    axes[1].set_title("Calibration (test, quantile bins)")
    top = importance.head(12)[::-1]
    axes[2].barh(top.index, top.values, color="#1d3557")
    axes[2].set_title("Permutation importance (drop in PR-AUC)")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "model_evaluation.png", dpi=150)
    # Reference sample of training inputs + scores: the baseline for production drift checks.
    ref = X_tr.sample(min(5000, len(X_tr)), random_state=SEED)
    ref.assign(score=model.predict_proba(ref)[:, 1]).to_csv(
        MODEL_DIR / "reference_features.csv", index=False)

    log_run(
        experiment="bank-marketing-propensity", run_name=best,
        params={"model": best, "features": FEATURES, "excluded": ["duration"],
                "split": "stratified 80/20", "cv_folds": 5, "seed": SEED,
                **{f"clf.{k}": v for k, v in model.named_steps["clf"].get_params().items()
                   if isinstance(v, int | float | str) and v is not None}},
        metrics={k: v for k, v in metrics.items() if k not in ("leaderboard",)},
        artifacts=[REPORT_DIR / "metrics.json", REPORT_DIR / "model_evaluation.png"],
        sk_model=model, registered_name="bank-marketing-propensity",
    )
    print(json.dumps({k: v for k, v in metrics.items() if k != "leaderboard"}, indent=2))


if __name__ == "__main__":
    main()
