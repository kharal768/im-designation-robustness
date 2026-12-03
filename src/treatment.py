"""Designation (treatment) coding.

Input: a designation table with one row per listed firm and designation event,
    stock_code, first_year, list_type
list_type examples: pilot_2015..pilot_2018 (MIIT pilot demonstration projects),
demo_factory_2021.. (MIIT demonstration factories). Only the first designation
year is used for staggered timing; list_type is kept for heterogeneity splits.
Imported by run_national.py and run_full_statements.py."""
import numpy as np
import pandas as pd

def load_recognition(path):
    r = pd.read_csv(path, dtype={"stock_code": str})
    r["stock_code"] = r.stock_code.str.zfill(6)
    keep = ["stock_code", "first_year", "list_type"] + \
        [c for c in ["entity_type", "matched_unit_name"] if c in r.columns]
    return r.sort_values("first_year").drop_duplicates("stock_code")[keep]


def add_treatment(df, recog):
    """Adds Recog (ever), cohort g (first year, 0 = never), Post (year >= g),
    event time e = year - g (NaN for never-recognized)."""
    keep = [c for c in recog.columns if c in
            ("stock_code", "first_year", "list_type", "entity_type", "program", "early_cohort")]
    df = df.merge(recog[keep].rename(columns={"stock_code": "Stkcd", "first_year": "cohort"}),
                  on="Stkcd", how="left")
    df["Recog"] = df.cohort.notna().astype(int)
    df["cohort"] = df.cohort.fillna(0).astype(int)
    df["Post"] = ((df.Recog == 1) & (df.year >= df.cohort)).astype(int)
    df["event_time"] = np.where(df.Recog == 1, df.year - df.cohort, np.nan)
    return df
