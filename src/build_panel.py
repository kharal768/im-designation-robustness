"""Firm-year panel from CSMAR-coded financial statements.

Input: the flat CSMAR-coded firm-year file written by cnrds_to_csmar.py and a
firm-year industry file (ControlVarsDetail.dta). Output: an analysis panel with
the full-statement operating outcomes (log labor productivity, log inventory
turnover, log asset turnover, operating margin, OCF/assets), lagged controls
and the listed-peer shock S_peer (add_loo_peer_adversity).
Imported by run_full_statements.py:
    from build_panel import build_panel
    panel = build_panel(fin_path, ind_path, years=(2005, 2023))"""
from pathlib import Path
import numpy as np
import pandas as pd

# CSMAR field codes -> analysis names
FIELDS = {
    "B001101000": "revenue",
    "B001201000": "op_cost",
    "B001300000": "op_profit",
    "B001209000": "selling_exp",
    "B001210000": "admin_exp",
    "A001000000": "assets",
    "A001123000": "inventory",
    "A001212000": "fixed_assets",
    "A001100000": "cur_assets",
    "A002100000": "cur_liab",
    "A002000000": "liabilities",
    "C001000000": "ocf",
    "C002006000": "capex",
    "RDSpendSum": "rd",
    "Y0601b": "employees",
    "dep": "depreciation",          # CNRDS cash-flow supplement (DFAOGA)
}


def zpad(x):
    return str(x).replace(".0", "").strip().zfill(6)


def _read_financials(path: Path) -> pd.DataFrame:
    """Read CSMAR export. Supports the 3-header-row xlsx layout or a flat csv."""
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xls"):
        raw = pd.read_excel(path, header=None)
        cols, seen = [], {}
        for i, x in enumerate(raw.iloc[0]):
            c = str(x) if pd.notna(x) else f"col_{i}"
            seen[c] = seen.get(c, -1) + 1
            cols.append(c if seen[c] == 0 else f"{c}_{seen[c]}")
        df = raw.iloc[3:].copy()
        df.columns = cols
    else:
        df = pd.read_csv(path, dtype={"Stkcd": str})
    df["Stkcd"] = df["Stkcd"].map(zpad)
    df["year"] = pd.to_numeric(df["Accper"].astype(str).str[:4], errors="coerce")
    keep = ["Stkcd", "year"] + [c for c in FIELDS if c in df.columns]
    if "REGION" in df.columns:
        keep.append("REGION")
    df = df[keep].rename(columns=FIELDS)
    for c in FIELDS.values():
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def _read_industry(path: Path) -> pd.DataFrame:
    path = Path(path)
    ind = pd.read_stata(path, convert_categoricals=False) if path.suffix == ".dta" \
        else pd.read_csv(path, dtype=str)
    ind.columns = [str(c).upper() for c in ind.columns]
    ind["Stkcd"] = ind["STKCD"].map(zpad)
    ind["year"] = pd.to_numeric(ind["YEAR"], errors="coerce")
    ind["INDCD"] = ind["INDCD"].astype(str).str.upper().str.strip()
    return ind[["Stkcd", "year", "INDCD"]].drop_duplicates(["Stkcd", "year"])


def _winsor_z(s, years, lo=.01, hi=.99):
    w = s.copy()
    for y in years.dropna().unique():
        m = years == y
        if s[m].notna().sum() > 5:
            q1, q2 = s[m].quantile([lo, hi])
            w[m] = s[m].clip(q1, q2)
    z = w.groupby(years).transform(
        lambda x: (x - x.mean()) / x.std(ddof=0) if x.std(ddof=0) > 0 else np.nan)
    return w, z


def build_panel(fin_path, ind_path, years=(2005, 2023), drop_years=(), strict_gaps=True):
    """strict_gaps=True (default) requires consecutive years for lags and
    averages; strict_gaps=False lags by row position within firm."""
    df = _read_financials(fin_path)
    df = df[df.year.between(*years) & ~df.year.isin(drop_years)]
    df = df.drop_duplicates(["Stkcd", "year"]).sort_values(["Stkcd", "year"])
    g = df.groupby("Stkcd")
    lag = lambda c: g[c].shift(1)
    # require consecutive years for any lag-based quantity
    gap_ok = ((df.year - g.year.shift(1)) == 1) if strict_gaps else g.year.shift(1).notna()
    nz = lambda s: s.replace(0, np.nan)
    for c in ["employees", "rd", "capex"]:            # optional fields
        if c not in df.columns:
            df[c] = np.nan

    df["avg_assets"] = ((df.assets + lag("assets")) / 2).where(gap_ok)
    df["avg_inv"] = ((df.inventory + lag("inventory")) / 2).where(gap_ok)

    # five primary operating outcomes
    df["lp"] = df.revenue / nz(df.employees)
    df["it"] = df.op_cost / nz(df.avg_inv)
    df["at"] = df.revenue / nz(df.avg_assets)
    df["om"] = df.op_profit / nz(df.revenue)
    df["ocfa"] = df.ocf / nz(df.avg_assets)
    for c in ["lp", "it", "at"]:
        df["l" + c] = np.log(df[c].where(df[c] > 0))
    prim = ["llp", "lit", "lat", "om", "ocfa"]
    for c in prim:
        df[c + "_w"], df[c + "_z"] = _winsor_z(df[c], df.year)
    df["state_overall"] = df[[c + "_z" for c in prim]].mean(axis=1, skipna=False)

    # controls (lagged in estimation)
    df["lev"] = df.liabilities / nz(df.assets)
    df["current_ratio"] = df.cur_assets / nz(df.cur_liab)
    df["capex_int"] = df.capex / nz(df.revenue)
    df["fixed_int"] = df.fixed_assets / nz(df.assets)
    df["size"] = np.log(df.assets.where(df.assets > 0))
    df["rd_int"] = df.rd / nz(df.revenue)
    df["rev_growth"] = (df.revenue / nz(lag("revenue")) - 1).where(gap_ok)
    # mechanism variables for the two-sided theory
    #   operating leverage proxy: fixed-cost share = (selling + admin + depreciation-proxy) / costs
    df["fixed_cost_share"] = (df.selling_exp.fillna(0) + df.admin_exp.fillna(0)) / nz(
        df.op_cost + df.selling_exp.fillna(0) + df.admin_exp.fillna(0))
    df["inv_to_rev"] = df.inventory / nz(df.revenue)
    fc_cols = ["fixed_cost_share", "inv_to_rev"]
    if "depreciation" in df.columns:                  # adds depreciation to fixed costs
        fixed = df.selling_exp.fillna(0) + df.admin_exp.fillna(0) + df.depreciation
        df["fixed_cost_share_dep"] = fixed / nz(df.op_cost + df.selling_exp.fillna(0)
                                                + df.admin_exp.fillna(0))
        fc_cols.append("fixed_cost_share_dep")
    for c in fc_cols:      # ratio outliers (near-zero revenue)
        lo, hi = df[c].quantile([.01, .99])          # pooled, then within-year
        df[c] = df[c].clip(lo, hi)
        df[c], _ = _winsor_z(df[c], df.year)
    # cost-stickiness inputs (Anderson, Banker & Janakiraman 2003)
    tot_cost = df.op_cost + df.selling_exp.fillna(0) + df.admin_exp.fillna(0)
    df["tot_cost"] = tot_cost
    pos = lambda s: s.where(s > 0)
    df["dlog_cost"] = (np.log(pos(tot_cost)) - np.log(pos(df.groupby("Stkcd")["tot_cost"].shift(1)))).where(gap_ok)
    df["dlog_rev"] = (np.log(pos(df.revenue)) - np.log(pos(lag("revenue")))).where(gap_ok)
    df["rev_dec"] = (df.dlog_rev < 0).astype(float).where(df.dlog_rev.notna())

    for c in ["lev", "current_ratio", "capex_int", "fixed_int", "size", "rd_int",
              "fixed_cost_share", "state_overall"]:
        df[c + "_lag"] = lag(c).where(gap_ok)

    ind = _read_industry(ind_path)
    df = df.merge(ind, on=["Stkcd", "year"], how="left", validate="1:1")
    # carry industry forward/backward within firm if a year is missing
    if strict_gaps:
        df["INDCD"] = df.groupby("Stkcd")["INDCD"].transform(lambda s: s.ffill().bfill())
    df = df[df.INDCD.str.match(r"^C\d{2}$", na=False)].copy()
    df["industry_year"] = df.INDCD + "_" + df.year.astype(int).astype(str)
    return df.reset_index(drop=True)


def add_loo_peer_adversity(df, min_peers=5):
    """Listed-peer shock S_peer: leave-one-out median revenue growth of listed
    peers in the same industry and year (endogenous benchmark shock)."""
    out = np.full(len(df), np.nan)
    for _, idx in df.groupby("industry_year").indices.items():
        v = df.rev_growth.to_numpy(float)[idx]
        for k, i in enumerate(idx):
            x = np.delete(v, k)
            x = x[np.isfinite(x)]
            if len(x) >= min_peers:
                out[i] = np.median(x)
    df = df.copy()
    df["peer_growth_loo"] = out
    df["adv10"] = -df.peer_growth_loo / 0.10
    df["adv10_common"] = df.groupby("industry_year").adv10.transform("mean")
    df["adv10_dev"] = df.adv10 - df.adv10_common
    return df
