"""Tariff, COVID-19 industry and lockdown shocks.

S_tariff (industry): CSRC industries containing the ten U.S. NAICS industries
with the largest pre-tariff imports from China subsequently hit by Section 301
tariffs (USITC 2023, Pub. 5405, Table 6.3; 2016-17 avg. affected imports):
  3152 apparel ($21.9B)             -> C18
  3344/3341/3343 electronics ($46.2B)-> C39
  3371 furniture ($15.7B)           -> C21
  3363 motor-vehicle parts ($13.0B) -> C36
  3359 other electrical eq. ($11.2B)-> C38
  3399 misc. manufactured ($10.9B)  -> C24 (stationery, sports goods, toys)
  3339 general-purpose mach. ($8.8B)-> C34
  3261 plastics products ($8.3B)    -> C29
Timing: lists 1-3 took effect Jul-Sep 2018 and list 3 rose to 25% in May 2019:
exposure 0.5 in 2018, 1 from 2019 (tariffs stayed in force through 2023).
This is the coarse indicator; the HS-level tariff measures are built by
build_trade_shocks.py.

S_covid_ind (industry): NBS revenue-growth shortfall vs 2019,
  g_2019 - g_t for t in {2020, 2022}; 0 otherwise.
S_lock (province): 1 for Hubei 2020 (Wuhan lockdown, Jan-Apr 2020) and for
  Shanghai and Jilin 2022 (spring 2022 lockdowns); 0 otherwise.
"""
import pandas as pd
EXPOSED = ["C18", "C39", "C21", "C36", "C38", "C24", "C34", "C29"]
inds = [f"C{c}" for c in range(13, 44)]
rows = []
for y in range(2012, 2024):
    for j in inds:
        rows.append({"INDCD": j, "year": y,
                     "tariff_exp": (0.5 if y == 2018 else 1.0 if y >= 2019 else 0.0) * (j in EXPOSED)})
pd.DataFrame(rows).to_csv("tariff_exposure.csv", index=False)

nbs = pd.read_csv("nbs_industry_shock.csv")
g19 = nbs[nbs.year == 2019].set_index("INDCD").nbs_rev_growth
c = []
for y in range(2012, 2024):
    for j in inds:
        v = 0.0
        if y in (2020, 2022) and j in g19.index:
            gy = nbs[(nbs.year == y) & (nbs.INDCD == j)].nbs_rev_growth
            v = float(g19[j] - gy.iloc[0]) if len(gy) else float("nan")
        c.append({"INDCD": j, "year": y, "covid_short": v})
pd.DataFrame(c).to_csv("covid_industry.csv", index=False)

lk = []
for y in range(2012, 2024):
    for p in ["湖北省", "上海市", "吉林省"]:
        lk.append({"PROVNM": p, "year": y,
                   "lockdown": int((p == "湖北省" and y == 2020) or (p in ("上海市", "吉林省") and y == 2022))})
pd.DataFrame(lk).to_csv("lockdown_province.csv", index=False)
print(pd.read_csv("covid_industry.csv").query("year in (2020,2022)").describe().round(2))
