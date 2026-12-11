"""Exploratory figures: who subscribes, call fatigue, and how the 2008 crisis changed everything."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .data import TARGET, load

REPORT_DIR = Path("reports")


def main() -> None:
    REPORT_DIR.mkdir(exist_ok=True)
    df = load()
    overall = df[TARGET].mean()

    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    for ax, col in zip(axes.ravel()[:4], ["job", "education", "poutcome", "contact"]):
        r = df.groupby(col)[TARGET].agg(["mean", "size"]).sort_values("mean")
        ax.barh(r.index, r["mean"] * 100, color="#1d3557")
        for i, (v, n) in enumerate(zip(r["mean"], r["size"])):
            ax.text(v * 100 + 0.5, i, f"{v:.0%} (n={n:,})", va="center", fontsize=8)
        ax.axvline(overall * 100, ls="--", color="#e63946", lw=1)
        ax.set_title(f"Subscription rate by {col}")
        ax.set_xlabel("% subscribed")
    calls = df.assign(calls=df.campaign.clip(upper=10)).groupby("calls")[TARGET].agg(
        ["mean", "size"])
    ax = axes.ravel()[4]
    ax.bar(calls.index.astype(str).str.replace("10", "10+"), calls["mean"] * 100, color="#457b9d")
    ax.set(title="Call fatigue: rate by number of calls this campaign",
           xlabel="calls to this client", ylabel="% subscribed")
    bands = pd.cut(df.age, [16, 25, 30, 40, 50, 60, 70, 100])
    age = df.groupby(bands, observed=True)[TARGET].mean()
    ax = axes.ravel()[5]
    ax.bar([str(i) for i in age.index], age.values * 100, color="#a8dadc", edgecolor="#1d3557")
    ax.set(title="Rate by age", xlabel="age band", ylabel="% subscribed")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "eda_segments.png", dpi=150)

    per = df.groupby("period").agg(contacts=(TARGET, "size"), rate=(TARGET, "mean"),
                                   euribor=("euribor3m", "mean"))
    fig, ax1 = plt.subplots(figsize=(13, 4.2))
    ax1.bar(per.index, per.contacts, color="#d9d9d9", label="contacts per month")
    ax1.set_ylabel("contacts")
    ax1.tick_params(axis="x", rotation=60, labelsize=8)
    ax2 = ax1.twinx()
    ax2.plot(per.index, per.rate * 100, color="#e63946", marker="o", label="subscription %")
    ax2.plot(per.index, per.euribor * 10, color="#1d3557", ls="--", label="Euribor 3m (×10)")
    ax2.set_ylabel("% subscribed  /  Euribor×10")
    fig.legend(loc="upper center", ncol=3, frameon=False)
    ax1.set_title("May 2008 – Nov 2010: as rates collapsed, the bank called fewer, better-chosen "
                  "clients", pad=28)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "eda_timeline.png", dpi=150)

    summary = {
        "contacts": len(df), "subscription_rate": round(overall, 4),
        "rate_by_year": df.groupby("year")[TARGET].mean().round(4).to_dict(),
        "contacts_by_year": df.groupby("year").size().to_dict(),
        "rate_by_poutcome": df.groupby("poutcome")[TARGET].mean().round(4).to_dict(),
        "rate_by_contact": df.groupby("contact")[TARGET].mean().round(4).to_dict(),
        "rate_by_calls": calls["mean"].round(4).to_dict(),
        "median_call_seconds_by_outcome": df.groupby(TARGET).duration.median().to_dict(),
    }
    (REPORT_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
