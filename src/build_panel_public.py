"""National panel from the public research file ControlVarsDetail.dta
(all A-share firms, CSMAR-derived ratios). Outcomes: asset turnover, OCF/assets,
ROA and net margin (ROA / asset turnover); size and leverage controls.
Imported by run_national.py."""
import numpy as np
import pandas as pd

def _wz(s, years, lo=.01, hi=.99):
    w = s.copy()
    for y in years.dropna().unique():
        m = years == y
        if s[m].notna().sum() > 20:
            a, b = s[m].quantile([lo, hi]); w[m] = s[m].clip(a, b)
    z = w.groupby(years).transform(lambda x: (x - x.mean()) / x.std(ddof=0))
    return w, z

def build_public_panel(path, years=(2012, 2023)):
    d = pd.read_stata(path, convert_categoricals=False)
    d = d.rename(columns={"STKCD": "Stkcd", "YEAR": "year"})
    d["Stkcd"] = d.Stkcd.astype(str).str.zfill(6)
    d["year"] = d.year.astype(int)
    d = d[d.year.between(*years)].drop_duplicates(["Stkcd", "year"])
    d["INDCD"] = d.INDCD.astype(str).str.upper().str.strip()
    d = d[d.INDCD.str.match(r"^C(1[3-9]|[23]\d|4[0-3])$")].copy()
    d = d.sort_values(["Stkcd", "year"])
    d["lat"] = np.log(d.TAT.where(d.TAT > 0))
    d["ocfa"] = d.CFO1
    d["roa"] = d.ROA
    d["nm"] = (d.ROA / d.TAT.where(d.TAT > 0.05))
    d["rev_growth"] = d.GROWTH
    outs = ["lat", "ocfa", "roa", "nm"]
    for c in outs + ["rev_growth"]:
        d[c + "_w"], d[c + "_z"] = _wz(d[c], d.year)
    for c in outs:          # winsorized versions are the analysis outcomes
        d[c] = d[c + "_w"]
    d["state_overall"] = d[[c + "_z" for c in ["lat", "ocfa", "roa"]]].mean(axis=1, skipna=False)
    g = d.groupby("Stkcd")
    gap = (d.year - g.year.shift(1)) == 1
    for c in ["SIZE", "LEV", "state_overall"]:
        d[c.lower() + "_lag"] = g[c].shift(1).where(gap)
    d["lev_lag"] = d.lev_lag.clip(upper=d.lev_lag.quantile(.99))
    d["soe"] = d.SOE
    d["REGION"] = d.PROVNM
    d["industry_year"] = d.INDCD + "_" + d.year.astype(str)
    d["rev_growth"] = d.rev_growth_w
    return d.reset_index(drop=True)
