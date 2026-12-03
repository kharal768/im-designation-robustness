"""Industry, timing and mechanism checks (Section 6.7; Tables A2, A5, A6, A11).

  python -I src/robustness_industry_timing.py <national_panel.parquet> <cnrds_coded.csv> <ControlVarsDetail.dta> <data_build> <csmar_4prov.xlsx> <employees_derived.csv> <out_dir>

  - designees by industry; leave-one-industry-out estimates; randomization
    inference permuting the industry shock series across industries within year
  - designation dated one year earlier and one year later
  - listed firms' share of industry revenue (2017) and re-estimation without
    the high-share industries
  - operating-leverage elasticity (d(OP/A) on d(Rev/A) x Post) and depreciation share
  - recovered versus CSMAR-reported employee counts (four-province extract)
Outputs (out_dir, normally outputs/supplementary): designees_by_industry.csv,
leave_one_industry_out.csv, randomization_inference.csv, timing_shift.csv,
listed_revenue_share_2017.csv, drop_high_listed_share.csv,
operating_leverage.csv and employee_validation.json."""
import sys, pathlib, warnings, json
warnings.filterwarnings("ignore")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from estimators import stacked_triple_diff, build_stack, fe_ols, _tidy, CONTROLS
from run_full_statements import prepare

panel, coded, dta, db, xlsx, emp, out = sys.argv[1:8]
out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True)
C2 = ["size_lag", "lev_lag"]
nat = pd.read_parquet(panel)
res = {}

# ---------- designees by industry
first = nat[nat.Recog == 1].groupby("Stkcd").agg(INDCD=("INDCD", "last"), cohort=("cohort", "first"))
tab = first.groupby("INDCD").size().rename("designated").to_frame()
tab["firms"] = nat.groupby("INDCD").Stkcd.nunique()
tab.to_csv(out / "designees_by_industry.csv")
print(tab.sort_values("designated", ascending=False).head(8).to_string())

def theta(d, y, S, controls=C2):
    _, t, _ = stacked_triple_diff(d, y, S, controls=controls)
    t = t.set_index("term"); return t.loc["PxS", "est"], t.loc["PxS", "se"], t.loc["Post", "est"]

rows = []
for S in ["S_nbs", "S_peer"]:
    for y in ["lat", "nm"]:
        base = theta(nat, y, S)[0]
        loo = [theta(nat[nat.INDCD != j], y, S)[0] for j in tab.index[tab.designated > 0]]
        rows.append({"shock": S, "outcome": y, "theta": base, "loo_min": min(loo), "loo_max": max(loo)})
loo = pd.DataFrame(rows); loo.to_csv(out / "leave_one_industry_out.csv", index=False); print(loo.round(4))

# randomization inference: permute the industry series of the shock across industries within each year
rng = np.random.default_rng(7)
ri = []
for S in ["S_peer", "S_nbs"]:
    y = "lat"; obs = theta(nat, y, S)[0]
    sh = nat[["INDCD", "year", S]].drop_duplicates(["INDCD", "year"]).dropna()
    draws = []
    for r in range(499):
        p = sh.copy()
        p[S] = p.groupby("year")[S].transform(lambda s: rng.permutation(s.values))
        d = nat.drop(columns=[S]).merge(p, on=["INDCD", "year"], how="left")
        draws.append(theta(d, y, S)[0])
    draws = np.array(draws)
    ri.append({"shock": S, "outcome": y, "theta": obs, "ri_p": (np.sum(np.abs(draws) >= abs(obs)) + 1) / (len(draws) + 1)})
    print(ri[-1], flush=True)
pd.DataFrame(ri).to_csv(out / "randomization_inference.csv", index=False)

# ---------- designation timing shifted by one year
tm = []
for shift in (-1, 0, 1):
    d = nat.copy()
    d.loc[d.cohort > 0, "cohort"] = d.loc[d.cohort > 0, "cohort"] + shift
    for S in ["S_nbs", "S_peer"]:
        for y in ["lat", "nm"]:
            th, se, b = theta(d, y, S)
            tm.append({"shift": shift, "shock": S, "outcome": y, "theta": th, "se": se, "beta": b})
tm = pd.DataFrame(tm); tm.to_csv(out / "timing_shift.csv", index=False); print(tm.round(4).to_string())

# ---------- listed revenue share (2017) using full statements
cn, _ = prepare(coded, dta, pathlib.Path(db), out / "_ind.csv")
(out / "_ind.csv").unlink(missing_ok=True)
src = open(pathlib.Path(db) / "build_trade_shocks.py").read()
ns = {}; exec(src[src.index("REV17 ="):src.index("rev = pd.Series")], ns)
rev17 = pd.Series(ns["REV17"], index=[f"C{c}" for c in range(13, 44)]) * 1e8
lst = cn[cn.year == 2017].groupby("INDCD").revenue.sum()
share = (lst / rev17).rename("listed_share").dropna()
share.to_csv(out / "listed_revenue_share_2017.csv")
print(share.sort_values(ascending=False).head(8).round(3))
high = share[share > 0.25].index.tolist()
m3 = []
for S in ["S_nbs", "S_peer"]:
    for y in ["lat", "ocfa", "roa", "nm"]:
        th, se, b = theta(nat[~nat.INDCD.isin(high)], y, S)
        m3.append({"shock": S, "outcome": y, "theta": th, "se": se, "dropped": ",".join(high)})
m3 = pd.DataFrame(m3); m3.to_csv(out / "drop_high_listed_share.csv", index=False); print(m3.round(4))

# ---------- operating leverage elasticity and depreciation share
cn = cn.sort_values(["Stkcd", "year"])
g = cn.groupby("Stkcd")
cn["A_lag"] = g["assets"].shift(1)
cn["d_op"] = g["op_profit"].diff() / cn.A_lag
cn["d_rev"] = g["revenue"].diff() / cn.A_lag
for c in ["d_op", "d_rev"]:
    lo, hi = cn[c].quantile([.01, .99]); cn[c] = cn[c].clip(lo, hi)
if "depreciation" in cn:
    cn["dep_share"] = cn.depreciation / (cn.op_cost + cn.selling_exp.fillna(0) + cn.admin_exp.fillna(0))
    cn["dep_share"] = cn.dep_share.clip(*cn.dep_share.quantile([.01, .99]))
st = build_stack(cn)
st["dRev_Post"] = st.d_rev * st.Post; st["dRev_R"] = st.d_rev * st.Recog
fit, _ = fe_ols(st, "d_op", ["d_rev", "dRev_R", "Post", "dRev_Post"], fe="firm_stack + iy_stack",
                extra_cols=["firm_stack", "iy_stack"], controls=[])
dol = _tidy(fit, ["d_rev", "dRev_R", "Post", "dRev_Post"], "d_op")
fit2, _ = fe_ols(st, "dep_share", ["Post"], fe="firm_stack + iy_stack", extra_cols=["firm_stack", "iy_stack"])
dol = pd.concat([dol, _tidy(fit2, ["Post"], "dep_share")]); dol.to_csv(out / "operating_leverage.csv", index=False)
print(dol[["outcome", "term", "est", "se", "p"]].round(4))

# ---------- employees: recovered vs CSMAR-reported
x = pd.read_excel(xlsx, dtype={"Stkcd": str})
x.columns = [str(c) for c in x.columns]
ecol = "Y0601b" if "Y0601b" in x.columns else [c for c in x.columns if "Y0601" in c][0]
x = x[["Stkcd", "Accper", ecol]].dropna()
x["year"] = pd.to_numeric(x.Accper.astype(str).str[:4], errors="coerce")   # workbook stores the fiscal year; first two rows are labels
x["Stkcd"] = x.Stkcd.astype(str).str.zfill(6)
x[ecol] = pd.to_numeric(x[ecol], errors="coerce")
e = pd.read_csv(emp, dtype={"Scode": str}).rename(columns={"Scode": "Stkcd"})
m = x.merge(e, on=["Stkcd", "year"]).dropna()
m = m[m[ecol] > 0]
m["log_ratio"] = np.log(m.employees / m[ecol])
v = {"n_firm_years": int(len(m)), "n_firms": int(m.Stkcd.nunique()),
     "median_abs_pct_error": float(np.median(np.abs(m.employees / m[ecol] - 1))),
     "share_within_10pct": float(np.mean(np.abs(m.employees / m[ecol] - 1) <= .10)),
     "share_within_25pct": float(np.mean(np.abs(m.employees / m[ecol] - 1) <= .25)),
     "corr_logs": float(np.corrcoef(np.log(m.employees), np.log(m[ecol]))[0, 1]),
     "mean_log_ratio": float(m.log_ratio.mean())}
json.dump(v, open(out / "employee_validation.json", "w"), indent=2); print(v)
