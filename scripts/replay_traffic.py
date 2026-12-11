"""Replay REAL held-out client records through the API to exercise logging and monitoring.

    python scripts/replay_traffic.py --period-from 2009-08    # post-crisis months → drift
    python scripts/replay_traffic.py --n 1000                 # random recent test clients

Uses FastAPI's in-process TestClient, so no server is needed.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from fastapi.testclient import TestClient

from bankmkt.data import CATEGORICAL, NUMERIC, load

FIELDS = [c for c in NUMERIC + CATEGORICAL if c != "never_contacted"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--period-from", default=None, help="only replay contacts from this YYYY-MM")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--fresh", action="store_true", help="delete the existing log first")
    a = ap.parse_args()
    log = Path(os.getenv("PREDICTION_LOG", "logs/predictions.jsonl"))
    if a.fresh:
        log.unlink(missing_ok=True)
    from bankmkt.api import app
    df = load()
    if a.period_from:
        df = df[df.period >= a.period_from]
    df = df.sample(min(a.n, len(df)), random_state=0)
    client = TestClient(app)
    payload = df[FIELDS].to_dict(orient="records")
    for i in range(0, len(payload), 500):
        r = client.post("/score/batch", json=payload[i:i + 500])
        r.raise_for_status()
    print(f"replayed {len(payload)} real contacts → {log}")


if __name__ == "__main__":
    main()
