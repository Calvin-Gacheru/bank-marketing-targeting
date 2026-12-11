"""Data validation: the raw file must match the documented UCI schema before anything trains.

Checks column presence and types, allowed category values, numeric ranges, the target coding
and the expected size. A malformed or truncated file stops the pipeline with a clear report,
instead of silently producing a worse model.
"""
from __future__ import annotations

import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Check, Column

YES_NO_UNK = ["no", "yes", "unknown"]

COLUMNS = {
    "age": Column(int, Check.in_range(17, 100)),
    "job": Column(str, Check.isin(["admin.", "blue-collar", "entrepreneur", "housemaid",
                                   "management", "retired", "self-employed", "services",
                                   "student", "technician", "unemployed", "unknown"])),
    "marital": Column(str, Check.isin(["married", "single", "divorced", "unknown"])),
    "education": Column(str, Check.isin(["basic.4y", "basic.6y", "basic.9y", "high.school",
                                         "illiterate", "professional.course",
                                         "university.degree", "unknown"])),
    "default": Column(str, Check.isin(YES_NO_UNK)),
    "housing": Column(str, Check.isin(YES_NO_UNK)),
    "loan": Column(str, Check.isin(YES_NO_UNK)),
    "contact": Column(str, Check.isin(["cellular", "telephone"])),
    "month": Column(str, Check.isin(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug",
                                     "sep", "oct", "nov", "dec"])),
    "day_of_week": Column(str, Check.isin(["mon", "tue", "wed", "thu", "fri"])),
    "duration": Column(int, Check.ge(0)),
    "campaign": Column(int, Check.in_range(1, 100)),
    "pdays": Column(int, Check(lambda s: (s == 999) | s.between(0, 60), element_wise=False)),
    "previous": Column(int, Check.in_range(0, 10)),
    "poutcome": Column(str, Check.isin(["nonexistent", "failure", "success"])),
    "emp.var.rate": Column(float, Check.in_range(-5, 5)),
    "cons.price.idx": Column(float, Check.in_range(90, 100)),
    "cons.conf.idx": Column(float, Check.in_range(-60, 0)),
    "euribor3m": Column(float, Check.in_range(0, 6)),
    "nr.employed": Column(float, Check.in_range(4800, 5400)),
    "y": Column(str, Check.isin(["no", "yes"])),
}

DATASET_CHECKS = [
    Check(lambda df: len(df) >= 40_000, error="expected >= 40,000 rows (full dataset)"),
    Check(lambda df: df["y"].eq("yes").mean() < 0.5, error="target prevalence implausible"),
]


def raw_schema(full_dataset: bool = True) -> pa.DataFrameSchema:
    return pa.DataFrameSchema(COLUMNS, checks=DATASET_CHECKS if full_dataset else [],
                              strict=True, coerce=False)


def validate_raw(df: pd.DataFrame, full_dataset: bool = True) -> pd.DataFrame:
    """Validate the raw UCI table; raises `pandera.errors.SchemaErrors` listing every problem."""
    return raw_schema(full_dataset).validate(df, lazy=True)
