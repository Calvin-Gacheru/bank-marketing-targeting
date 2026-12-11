"""Download, verify and prepare the UCI Bank Marketing dataset (bank-additional-full).

41,188 phone contacts made by a Portuguese retail bank between May 2008 and November 2010
to sell term deposits (Moro, Cortez & Rita, 2014, Decision Support Systems).

UCI distributes the file inside a zip. For a plain-CSV download, the pipeline uses public
GitHub copies and verifies the SHA-256 fingerprint shared by all of them. You can also take
`bank-additional-full.csv` from https://archive.ics.uci.edu/dataset/222/bank+marketing and
save it as `data/raw/bank-additional-full.csv`.
"""
from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

SHA256 = "74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8"
MIRRORS = [
    "https://raw.githubusercontent.com/TrabelsiAmin/bank-marketing-ML/main/bank-additional-full.csv",
    "https://raw.githubusercontent.com/HarshitaKhare28/Bank_Client_Subscription/main/bank-additional-full.csv",
    "https://raw.githubusercontent.com/gabrielcomputerscience/end-to-end-predictive-model-using-python-framework-project/main/bank-additional-full.csv",
]
RAW = Path("data/raw/bank-additional-full.csv")
TARGET = "subscribed"
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]

# `duration` (call length) is only known AFTER the call, so it can't be used to decide whom
# to call. The dataset authors flag this too. It is kept for EDA only and never used as a feature.
LEAKY = ["duration"]
CATEGORICAL = ["job", "marital", "education", "default", "housing", "loan", "contact",
               "month", "day_of_week", "poutcome"]
NUMERIC = ["age", "campaign", "previous", "never_contacted", "days_since_last_contact",
           "emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(force: bool = False) -> Path:
    RAW.parent.mkdir(parents=True, exist_ok=True)
    if RAW.exists() and not force and sha256(RAW) == SHA256:
        return RAW
    errors = []
    for url in MIRRORS:
        try:
            print(f"downloading {url}")
            urllib.request.urlretrieve(url, RAW)
            if sha256(RAW) == SHA256:
                print("checksum OK")
                return RAW
            errors.append(f"{url}: checksum mismatch")
        except OSError as e:
            errors.append(f"{url}: {e}")
    RAW.unlink(missing_ok=True)
    raise RuntimeError("Could not obtain a verified copy:\n" + "\n".join(errors))


def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    """Rows are in chronological order (May 2008 → Nov 2010) but the year isn't stored.
    It's recovered by counting wrap-arounds of the month number."""
    df = df.copy()
    m = df["month"].map({k: i for i, k in enumerate(MONTHS, 1)}).to_numpy()
    year = 2008 + np.concatenate([[0], np.cumsum(np.diff(m) < 0)])
    df["year"] = year
    df["period"] = pd.PeriodIndex.from_fields(year=year, month=m, freq="M").astype(str)
    df["t"] = np.arange(len(df))
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "y" in df:
        df[TARGET] = (df["y"] == "yes").astype(int)
        df = df.drop(columns="y")
    # pdays = 999 means "never contacted before": split into a flag plus a clean number.
    df["never_contacted"] = (df["pdays"] == 999).astype(int)
    df["days_since_last_contact"] = df["pdays"].where(df["pdays"] != 999, -1)
    return df


def load() -> pd.DataFrame:
    from .validate import validate_raw
    raw = validate_raw(pd.read_csv(download(), sep=";"))
    return add_calendar(clean(raw))


def main() -> None:
    df = load()
    print(f"{len(df):,} contacts | {df.period.iloc[0]} → {df.period.iloc[-1]} | "
          f"subscription rate {df[TARGET].mean():.1%}")
    print(df.groupby("year")[TARGET].agg(["mean", "size"]).round(3))


if __name__ == "__main__":
    main()
