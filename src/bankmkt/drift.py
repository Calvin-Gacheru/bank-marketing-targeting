"""Drift detection and prediction logging shared by the serving layer and the monitoring job.

Population Stability Index (PSI) compares a feature's distribution in production with the
distribution the model was trained on:

    PSI < 0.10        stable
    0.10 – 0.25       moderate shift: watch
    > 0.25            major shift: investigate / retrain
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

LOG_PATH = Path(os.getenv("PREDICTION_LOG", "logs/predictions.jsonl"))
_lock = threading.Lock()


def log_prediction(record: dict) -> None:
    """Append one prediction (inputs + output) as a JSON line. Disable with PREDICTION_LOG=off."""
    if os.getenv("PREDICTION_LOG", "") == "off":
        return
    path = Path(os.getenv("PREDICTION_LOG", str(LOG_PATH)))
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps({"ts": time.time(), **record}, default=float, ensure_ascii=False)
    with _lock, path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def read_log(path: Path | None = None) -> pd.DataFrame:
    path = path or Path(os.getenv("PREDICTION_LOG", str(LOG_PATH)))
    if not path.exists():
        return pd.DataFrame()
    return pd.read_json(path, lines=True, precise_float=True)


def psi_numeric(ref, cur, bins: int = 10) -> float:
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:                       # (near-)constant feature: compare as categories
        return psi_categorical(ref.round(6), cur.round(6))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(ref, edges)[0] / len(ref)
    a = np.histogram(cur, edges)[0] / len(cur)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_categorical(ref, cur) -> float:
    ref, cur = pd.Series(ref).astype(str), pd.Series(cur).astype(str)
    cats = sorted(set(ref) | set(cur))
    e = ref.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    a = cur.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def status(psi: float) -> str:
    return "stable" if psi < 0.10 else "watch" if psi < 0.25 else "drift"


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, numeric: list[str],
                 categorical: list[str]) -> pd.DataFrame:
    rows = []
    for c in numeric:
        rows.append({"feature": c, "type": "numeric", "psi": psi_numeric(reference[c], current[c]),
                     "ref_mean": float(reference[c].mean()), "cur_mean": float(current[c].mean())})
    for c in categorical:
        top_ref = reference[c].astype(str).value_counts(normalize=True).idxmax()
        rows.append({"feature": c, "type": "categorical",
                     "psi": psi_categorical(reference[c], current[c]),
                     "ref_mean": float((reference[c].astype(str) == top_ref).mean()),
                     "cur_mean": float((current[c].astype(str) == top_ref).mean())})
    out = pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)
    out["status"] = out.psi.map(status)
    return out


def save_report(report: pd.DataFrame, n_reference: int, n_current: int, title: str,
                out_dir: Path = Path("reports"), extra: dict | None = None) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(exist_ok=True)
    summary = {
        "n_reference": n_reference, "n_current": n_current,
        "features_drifting": report.loc[report.status == "drift", "feature"].tolist(),
        "features_to_watch": report.loc[report.status == "watch", "feature"].tolist(),
        "overall_status": ("drift" if (report.status == "drift").any()
                           else "watch" if (report.status == "watch").any() else "stable"),
        **(extra or {}),
        "features": report.round(4).to_dict(orient="records"),
    }
    (out_dir / "drift_report.json").write_text(json.dumps(summary, indent=2, default=str))
    fig, ax = plt.subplots(figsize=(8, max(3, 0.35 * len(report) + 1)))
    r = report[::-1]
    colors = r.status.map({"stable": "#6a994e", "watch": "#f2a541", "drift": "#bc4749"})
    ax.barh(r.feature, r.psi, color=colors)
    ax.axvline(0.10, ls="--", color="grey", lw=0.8)
    ax.axvline(0.25, ls="--", color="grey", lw=0.8)
    ax.set(xlabel="PSI (training reference vs logged traffic)", title=title)
    fig.tight_layout()
    fig.savefig(out_dir / "drift_report.png", dpi=150)
    plt.close(fig)
    return summary
