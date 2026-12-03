"""Product-level trade-war exposure and a foreign-demand shift-share shock,
by CSRC/CIC 2-digit manufacturing industry (C13-C43).

Inputs (public; see data_build/README.md for provenance):
  rf.dta, z_usch_w.dta, z_chus_w.dta  -- Fajgelbaum, Goldberg, Kennedy,
      Khandelwal & Taglioni (2024, AER: Insights) replication files. HS6 x
      exporter data built from UN Comtrade and US Census; periods are 2-year
      sums: lag = 2016-17, post = 2018-19 (USD million).
      z_usch_w: import-weighted US tariff on Chinese goods by HS6 (t=0: 2016-17,
      t=1: 2018-19); z_chus_w: Chinese retaliatory tariff on US goods.
  hs5_isic3.RData -- HS2017 6-digit -> ISIC Rev.3 concordance (one-to-one;
      R package `concordance`, Liao, Kim, Miyano & Zhang), mapped to CIC
      divisions by isic_to_cic(); two high-value lines overridden (HS_OVERRIDE).
  NBS 2017 principal-business revenue by industry (100m CNY), transcribed
      from the NBS 2017 industrial-profit release (cs.com.cn reprint,
      t20180126_5685725).

Measures (industry j; HS6 h):
  tariff_hs_j  = sum_h X^US_h * dtau^US_h / Rev_j       (% of revenue)
      the mechanical US tariff bill on the industry's 2016-17 exports to the
      US, relative to its 2017 revenue (all above-scale firms).
  tariff_avg_j = sum_h X^US_h dtau^US_h / sum_h X^W_h   (export-weighted pp)
  retal_hs_j   = sum_h M^US_h * dtau^CN_h / Rev_j       (% of revenue)
      Chinese retaliatory tariffs on competing US imports (protection).
  fd_j         = sum_h (X^RW_h / Rev_j) * g_h ;  g_h = dlog(non-Chinese,
      non-US exporters' sales to third markets in h, 2016-17 -> 2018-19),
      i.e. third-market demand growth in the industry's export products,
      weighted by its third-market export intensity (shift-share).
Timing: tariffs 0.5 in 2018, 1 from 2019 (lists 1-3 Jul-Sep 2018, list 3 to
25% May 2019). Foreign-demand shock applies to 2018-2019 (the window it is
measured over). Shocks are signed so that higher = worse (fd enters as -fd)
and standardised over nonzero industry-years.
"""
import sys, pathlib
import numpy as np
import pandas as pd
import pyreadr

RF, ZUS, ZCN, CONC = sys.argv[1:5]
OUT = pathlib.Path(sys.argv[5] if len(sys.argv) > 5 else ".")
USDCNY = 6.75   # 2016-17 average

# ISIC Rev.3 (4-digit) -> CIC/CSRC 2-digit manufacturing division
def isic_to_cic(c):
    c = str(c)
    if not c.isdigit(): return None
    d2, d3, d4 = int(c[:2]), int(c[:3]), int(c)
    if d2 == 15:
        if d3 == 155: return "C15"
        if d3 == 152 or d4 in (1541, 1543, 1544, 1549): return "C14"
        return "C13"
    simple = {16: "C16", 17: "C17", 18: "C18", 19: "C19", 20: "C20", 21: "C22",
              22: "C23", 23: "C25", 25: "C29", 26: "C30", 28: "C33", 30: "C39",
              31: "C38", 32: "C39", 34: "C36", 35: "C37", 37: "C42"}
    if d2 in simple: return simple[d2]
    if d2 == 24:
        if d3 == 243: return "C28"
        return "C27" if d4 == 2423 else "C26"
    if d2 == 27: return {271: "C31", 272: "C32"}.get(d3, "C33")
    if d2 == 29:
        if d3 == 291: return "C34"
        if d3 == 293: return "C38"
        return "C35"                       # 292 special-purpose machinery
    if d2 == 33: return "C35" if d4 == 3311 else "C40"
    if d2 == 36:
        if d3 == 361: return "C21"
        return "C41" if d4 == 3699 else "C24"
    return None

# HS2017 lines whose concordance link is wrong or differs from CIC practice
HS_OVERRIDE = {851770: "C39",   # telephone-set parts (concordance: 2914 ovens)
               901380: "C39"}   # LCD devices: CIC 3974 (electronic components)

REV17 = [64449.4, 23118.1, 17637.0, 8898.2, 37976.7, 21903.9, 14693.4, 13962.4,
         9056.0, 15203.0, 8090.0, 16568.4, 40763.0, 87109.3, 28185.5, 7905.8,
         31656.9, 61525.5, 67429.6, 55142.4, 37097.7, 46980.7, 36634.8, 85333.3,
         14606.8, 73290.7, 105525.0, 9558.4, 2347.6, 4061.3, 1055.3]
rev = pd.Series(REV17, index=[f"C{c}" for c in range(13, 44)])   # 100m CNY

conc = list(pyreadr.read_r(CONC).values())[0]          # HS2017 -> ISIC Rev.3, 1:1
conc["hs6"] = conc.HS5_6d.astype(int)
conc["INDCD"] = conc.ISIC3_4d.map(isic_to_cic)
conc.loc[conc.hs6.isin(HS_OVERRIDE), "INDCD"] = conc.hs6.map(HS_OVERRIDE)
# semiconductors (HS 8541-8542) and solid-state storage (852351-52): CIC 397/39
conc.loc[conc.HS5_4d.isin(["8541", "8542"]) | conc.hs6.isin([852351, 852352]), "INDCD"] = "C39"
# knitted and woven apparel (HS 61, 62): ISIC Rev.3 puts knitted articles in 1730 (textiles); CIC 18
conc.loc[conc.HS5_2d.isin(["61", "62"]), "INDCD"] = "C18"
conc = conc.dropna(subset=["INDCD"]).drop_duplicates("hs6")
conc["w"] = 1.0

rf = pd.read_stata(RF, columns=["cty_iso3", "hs6", "v_us_lag", "v_rw_lag", "v_wd_lag",
                                "v_ch_lag", "v_rw"])
rf["hs6"] = rf.hs6.astype(int)
chn = rf[rf.cty_iso3 == "CHN"].set_index("hs6")
usa = rf[rf.cty_iso3 == "USA"].set_index("hs6")
oth = rf[~rf.cty_iso3.isin(["CHN", "USA", "HKG"])].groupby("hs6")[["v_rw_lag", "v_rw"]].sum()
g = np.log(oth.v_rw) - np.log(oth.v_rw_lag)
g = g.replace([np.inf, -np.inf], np.nan)
g = g.clip(g.quantile(.01), g.quantile(.99))

zus = pd.read_stata(ZUS).query("t == 1").set_index("hs6").dz_usch_w
zcn = pd.read_stata(ZCN).query("t == 1").set_index("hs6").dz_chus_w
zus.index = zus.index.astype(int); zcn.index = zcn.index.astype(int)

h = pd.DataFrame({"xus": chn.v_us_lag / 2, "xw": chn.v_wd_lag / 2, "xrw": chn.v_rw_lag / 2,
                  "mus": usa.v_ch_lag / 2}).fillna(0)
h["dtus"] = zus.reindex(h.index).fillna(0)
h["dtcn"] = zcn.reindex(h.index).fillna(0)
h["g"] = g.reindex(h.index)
h = h.reset_index().rename(columns={"index": "hs6"})
h.to_csv(OUT / "trade_hs6_inputs.csv", index=False)   # compact intermediate (archived)
m = h.merge(conc[["hs6", "INDCD", "w"]], on="hs6", how="inner")
cover = m.drop_duplicates("hs6").xus.sum() / h.xus.sum()
print(f"HS6 lines {h.hs6.nunique()}, matched {m.hs6.nunique()}, "
      f"share of China->US exports matched {cover:.3f}")

for c in ["xus", "xw", "xrw", "mus"]:
    m[c] = m[c] * m.w
m["tbill"] = m.xus * m.dtus
m["rbill"] = m.mus * m.dtcn
m["fdw"] = m.xrw * m.g
agg = m.groupby("INDCD").agg(xus=("xus", "sum"), xw=("xw", "sum"), xrw=("xrw", "sum"),
                             tbill=("tbill", "sum"), rbill=("rbill", "sum"),
                             fdw=("fdw", "sum"),
                             xrw_g=("xrw", lambda s: s[m.loc[s.index, "g"].notna()].sum()))
conv = 1e6 * USDCNY / 1e8            # USD million -> 100m CNY
r = rev.reindex(agg.index)
ind = pd.DataFrame({
    "export_int": agg.xw * conv / r * 100,
    "us_export_share": agg.xus / agg.xw,
    "tariff_hs": agg.tbill * conv / r * 100,
    "tariff_avg": agg.tbill / agg.xw * 100,
    "retal_hs": agg.rbill * conv / r * 100,
    "fd": agg.fdw * conv / r * 100,
    "fd_avg": agg.fdw / agg.xrw_g,
}).reindex(rev.index)
ind.index.name = "INDCD"
ind.round(5).to_csv(OUT / "trade_exposure_industry.csv")
print(ind.round(3).sort_values("tariff_hs", ascending=False).to_string())
top = m.sort_values("xw", ascending=False).head(25)[["hs6", "INDCD", "xw", "xus", "dtus"]]
print(top.to_string())

rows = []
for y in range(2012, 2024):
    tt = 0.5 if y == 2018 else (1.0 if y >= 2019 else 0.0)
    ft = 1.0 if y in (2018, 2019) else 0.0
    for j, v in ind.iterrows():
        rows.append({"INDCD": j, "year": y, "tariff_hs": tt * v.tariff_hs,
                     "tariff_avg": tt * v.tariff_avg, "retal_hs": tt * v.retal_hs,
                     "fd_shock": -ft * v.fd})
p = pd.DataFrame(rows).fillna(0)
p.to_csv(OUT / "trade_shocks.csv", index=False)
print(p[p.year == 2019].drop(columns=["year", "INDCD"]).corr().round(2))
tot = (agg.xw * conv).sum() / rev.sum() * 100
print(f"mapped China exports / manufacturing revenue (2017): {tot:.1f}%")
