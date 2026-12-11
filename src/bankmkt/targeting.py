"""Turn propensity scores into a calling plan.

For every client:  expected profit of calling = p(subscribe) × value − cost

* value: margin earned from one term-deposit sale (default €100)
* cost : agent time + phone cost for one client in a campaign (default €8)

The policy calls a client when expected profit > 0, i.e. p > cost / value. It's evaluated on
the held-out test set against calling everyone, calling at random, and perfect foresight.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODEL_DIR, REPORT_DIR = Path("models"), Path("reports")


def realised(y: np.ndarray, value: float, cost: float) -> np.ndarray:
    return y * value - cost


def curve(order: np.ndarray, r: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(r[order])])


def plan(df: pd.DataFrame, value: float, cost: float) -> dict:
    y, p = df.subscribed.to_numpy(), df.p.to_numpy()
    r = realised(y, value, cost)
    call = p * value - cost > 0
    return {
        "calls": int(call.sum()), "share_called": round(float(call.mean()), 4),
        "profit": round(float(r[call].sum()), 0),
        "profit_call_everyone": round(float(r.sum()), 0),
        "subscribers_reached": int(y[call].sum()), "subscribers_total": int(y.sum()),
        "conversion_rate_called": round(float(y[call].mean()), 4) if call.any() else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--value", type=float, default=100.0)
    ap.add_argument("--cost", type=float, default=8.0)
    a = ap.parse_args()
    df = pd.read_csv(MODEL_DIR / "test_predictions.csv")
    y, p = df.subscribed.to_numpy(), df.p.to_numpy()
    r = realised(y, a.value, a.cost)
    n = len(df)
    curves = {"model ranking": curve(np.argsort(-p), r),
              "random": curve(np.random.default_rng(0).permutation(n), r),
              "perfect foresight": curve(np.argsort(-r), r)}
    res = {"value_per_sale_eur": a.value, "cost_per_client_eur": a.cost,
           "break_even_probability": round(a.cost / a.value, 4),
           "test_clients": n, "policy": plan(df, a.value, a.cost),
           "perfect_foresight_profit": round(float(curves["perfect foresight"].max()), 0)}
    grid = []
    for value in [50, 100, 200]:
        for cost in [4, 8, 15]:
            grid.append({"value": value, "cost": cost, **plan(df, value, cost)})
    res["sensitivity"] = grid
    REPORT_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / "targeting.json").write_text(json.dumps(res, indent=2))

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    x = np.arange(n + 1) / n * 100
    for k, c in curves.items():
        ax.plot(x, c / 1000, ls={"random": "--", "perfect foresight": ":"}.get(k, "-"), label=k,
                lw=2.2 if k == "model ranking" else 1.2)
    ax.axvline(res["policy"]["share_called"] * 100, color="grey", lw=0.8)
    ax.text(res["policy"]["share_called"] * 100 + 1, 0.05,
            f"policy: call if p > {a.cost / a.value:.0%}", transform=ax.get_xaxis_transform(),
            fontsize=8, color="grey")
    ax.axhline(0, color="black", lw=0.6)
    ax.set(xlabel="% of clients called (ranked)", ylabel="campaign profit (€ thousands)",
           title=f"Who to call? (sale worth €{a.value:.0f}, call costs €{a.cost:.0f})")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "profit_curve.png", dpi=150)
    print(json.dumps({k: v for k, v in res.items() if k != "sensitivity"}, indent=2))


if __name__ == "__main__":
    main()
