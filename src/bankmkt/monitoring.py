"""Production monitoring job: compare logged API traffic with the training reference.

    make monitor          # reads logs/predictions.jsonl → reports/drift_report.{json,png}

Exit code 2 when major drift is found, so a scheduler (cron, Airflow, GitHub Actions) can raise
an alert or trigger retraining.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from .drift import drift_report, read_log, save_report

NUMERIC = ["age", "campaign", "previous", "emp.var.rate", "cons.price.idx", "cons.conf.idx",
           "euribor3m", "nr.employed", "score"]
CATEGORICAL = ["job", "education", "contact", "month", "poutcome"]


def main() -> None:
    ref = pd.read_csv(Path("models/reference_features.csv"))
    cur = read_log()
    if cur.empty:
        print("No logged predictions yet (logs/predictions.jsonl). Send traffic to the API first.")
        sys.exit(0)
    rep = drift_report(ref, cur, NUMERIC, CATEGORICAL)
    summary = save_report(rep, len(ref), len(cur), "Bank propensity API: input & score drift",
                          extra={"mean_score_reference": round(float(ref.score.mean()), 4),
                                 "mean_score_current": round(float(cur.score.mean()), 4)})
    print(rep.round(3).to_string(index=False))
    print(json.dumps({k: v for k, v in summary.items() if k != "features"}, indent=2))
    sys.exit(2 if summary["overall_status"] == "drift" else 0)


if __name__ == "__main__":
    main()
