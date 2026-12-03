"""Equivalence, bounds, asymmetry and selection analyses (Sections 6.1-6.4, 6.6-6.7).

  python -I src/bounds_asymmetry_selection.py <national_panel.parquet> <cnrds_coded.csv> <ControlVarsDetail.dta> <data_build> <out_dir>

Outputs (out_dir, normally outputs/supplementary):
  baseline_b.csv          average sensitivity b for every national outcome under S_nbs, S_peer, S_dem (Figure 3)
  delta_pretest.csv       equivalence bounds and power for delta and pre-period theta_e (Table A8)
  power_by_outcome.csv    approximate power against |b| for every outcome and shock (Table 6, Section 8)
  breakdown_mbar.csv      breakdown Mbar of Rambachan and Roth (2023) (Table A9)
  cross_shock_holm.csv    one multiplicity family across shocks (Table A14)
  entropy_stacked.csv     entropy balancing inside the stacked design (Table A13)
  group_year_fe.csv       designated x year x stack fixed effects (Table A13)
  asymmetric.csv          separate slopes for adverse and favourable shocks (Table A10)
  exposed_industries.csv  exposed industries per dated shock and randomization inference (Supplement S6)
  cohort_coverage.csv     pre-window shock coverage by cohort; pre-trend tests on full-window cohorts
  public_vs_cnrds.csv     public file vs CNRDS statements for ROA and asset turnover (Section 8)"""
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, pandas as pd, pyfixest as pf
from scipy import stats
from estimators import (build_stack, fe_ols, _tidy, wild_cluster_p, stacked_triple_diff,
                        stacked_sensitivity_event_study, entropy_balance, bh_holm,
                        designation_status_shock)
from run_foreign_demand import add_shock
from run_full_statements import prepare

panel, coded, dta, db, out = sys.argv[1:6]
db = pathlib.Path(db); out = pathlib.Path(out); O = out.parent
C2 = ["size_lag", "lev_lag"]; Z = 1.959964; Z1 = 1.644854
nat = pd.read_parquet(panel)
fd = pd.read_csv(db / "foreign_demand_baci.csv")
nat = add_shock(nat, fd)
OUT4 = ["lat", "ocfa", "roa", "nm"]
SH = ["S_nbs", "S_peer", "S_demand"]
td = pd.read_csv(O / "national/national_triple_diff.csv").query("spec == 'stacked'")
tb = pd.read_csv(O / "baci/baci_demand_triple_diff.csv").query("sample == 'public_national'")
tb = tb.assign(shock="S_demand")
TT = pd.concat([td, tb], ignore_index=True)


def power(eff, se):
    return stats.norm.cdf(abs(eff) / se - Z) + stats.norm.cdf(-abs(eff) / se - Z)


# ---------------------------------------------------------------- b for all shocks
rows = []
for S in SH:
    for y in OUT4 + ["state_overall"]:
        x = nat[nat[S].notna()]
        f = pf.feols(f"{y} ~ {S} + size_lag + lev_lag | Stkcd + year", data=x, vcov={"CRV1": "INDCD"})
        r = TT[(TT.shock == S) & (TT.outcome == y) & (TT.term == "PxS")]
        th = r.est.iloc[0] if len(r) else np.nan
        tost = r.tost_min_bound.iloc[0] if len(r) else np.nan
        wp = r.wcb_p.iloc[0] if len(r) else np.nan
        rows.append({"shock": S, "outcome": y, "b": f.coef()[S], "b_se": f.se()[S], "theta": th,
                     "wcb_p": wp, "tost": tost, "theta_rel": th / abs(f.coef()[S]),
                     "tost_rel": tost / abs(f.coef()[S])})
B = pd.DataFrame(rows); B.to_csv(out / "baseline_b.csv", index=False); print(B.round(4).to_string())
bmap = B.set_index(["shock", "outcome"]).b

# ---------------------------------------------------------------- delta and pre-trend equivalence/power
rows = []
ev = pd.read_csv(O / "national/national_event_study.csv")
for S in ["S_nbs", "S_peer"]:
    for y in OUT4:
        b = abs(bmap[(S, y)])
        r = TT[(TT.shock == S) & (TT.outcome == y) & (TT.term == "RxS")].iloc[0]
        rows.append({"shock": S, "outcome": y, "param": "delta", "est": r.est, "se": r.se,
                     "tost_bound": abs(r.est) + Z1 * r.se, "tost_rel_b": (abs(r.est) + Z1 * r.se) / b,
                     "power_vs_b": power(b, r.se)})
        for e in ("RxS_em3", "RxS_em2"):
            q = ev[(ev.shock == S) & (ev.outcome == y) & (ev.term == e)]
            if len(q):
                q = q.iloc[0]
                rows.append({"shock": S, "outcome": y, "param": e, "est": q.est, "se": q.se,
                             "tost_bound": abs(q.est) + Z1 * q.se, "tost_rel_b": (abs(q.est) + Z1 * q.se) / b,
                             "power_vs_b": power(b, q.se)})
D = pd.DataFrame(rows); D.to_csv(out / "delta_pretest.csv", index=False); print(D.round(3).to_string())

# ---------------------------------------------------------------- approximate power for every outcome
# analytic approximation with the design's own s.e.; the national simulation (monte_carlo_validation.py) calibrates
# it for asset turnover under S_nbs.
rows = []
for S in SH:
    for y in OUT4 + ["state_overall"]:
        r = TT[(TT.shock == S) & (TT.outcome == y) & (TT.term == "PxS")]
        if not len(r):
            continue
        b = abs(bmap[(S, y)]); se = r.se.iloc[0]
        rows.append({"sample": "national", "shock": S, "outcome": y, "b": b, "se_theta": se,
                     "power_at_b": power(b, se), "power_at_2b": power(2 * b, se), "mde80_rel_b": (Z + 0.8416) * se / b})
P = pd.DataFrame(rows); P.to_csv(out / "power_by_outcome.csv", index=False); print(P.round(3).to_string())

# ---------------------------------------------------------------- breakdown Mbar
le = pd.read_csv(O / "level_event_study.csv")
rows = []
for (smp, y), g in le.groupby(["sample", "outcome"], sort=False):
    g = g.set_index("term")
    b3, b2 = g.loc["D_em3", "est"], g.loc["D_em2", "est"]; se3 = g.loc["D_em3", "se"]
    post, se_raw = g.loc["post_avg_raw", "est"], g.loc["post_avg_raw_se", "est"]
    maxpre = max(abs(b2 - b3), abs(b2))
    lo = post - Z * se_raw if post > 0 else post + Z * se_raw
    mstar = max(lo, 0) / (2.5 * maxpre) if post > 0 else np.nan
    rows.append({"sample": smp, "outcome": y, "post_avg_raw": post, "se_raw": se_raw, "maxpre": maxpre,
                 "breakdown_Mbar": mstar, "pretrend_slope": -b3 / 2, "pretrend_slope_se": se3 / 2,
                 "extrapolated_trend_avg": -1.25 * b3, "extrapolated_trend_se": 1.25 * se3,
                 "trend_adj": g.loc["post_avg_trend_adj", "est"], "trend_adj_se": g.loc["post_avg_trend_adj", "se"]})
M = pd.DataFrame(rows); M.to_csv(out / "breakdown_mbar.csv", index=False); print(M.round(4).to_string())

# ---------------------------------------------------------------- one family across shocks
ts = pd.read_csv(O / "national/national_trade_shocks.csv")
dsh = pd.read_csv(O / "national/national_dated_shocks.csv")
fam = []
for S, lab in [("S_nbs", "economy-wide (stacked)"), ("S_peer", "listed peer (stacked)"), ("S_demand", "foreign demand (stacked)")]:
    for y in OUT4:
        r = TT[(TT.shock == S) & (TT.outcome == y) & (TT.term == "PxS")].iloc[0]
        fam.append({"shock": lab, "outcome": y, "est": r.est, "wcb_p": r.wcb_p})
for y in OUT4:
    r = ts[(ts.spec == "stacked") & (ts.outcome == y) & (ts.term == "PxS")].iloc[0]
    fam.append({"shock": "HS tariff (stacked)", "outcome": y, "est": r.est, "wcb_p": r.wcb_p})
    r = dsh[(dsh.shock == "S_covid") & (dsh.outcome == y) & (dsh.term == "EarlyxS")].iloc[0]
    fam.append({"shock": "COVID-19 (early vs late)", "outcome": y, "est": r.est, "wcb_p": r.wcb_p})
F = pd.DataFrame(fam)
F["holm_all20"] = bh_holm(F.wcb_p)[1]; F["bh_all20"] = bh_holm(F.wcb_p)[0]
lat = F.outcome == "lat"
F.loc[lat, "holm_lat5"] = bh_holm(F.loc[lat, "wcb_p"])[1]
F.to_csv(out / "cross_shock_holm.csv", index=False); print(F.round(3).to_string())

# ---------------------------------------------------------------- entropy balancing in the stacked design
base = nat[nat.year.between(2012, 2014)].groupby("Stkcd")[["size_lag", "lev_lag", "state_overall"]].mean().dropna()
base["treat"] = (nat.groupby("Stkcd").cohort.max().reindex(base.index) > 0).astype(int)
w, ok = entropy_balance(base, "treat", ["size_lag", "lev_lag", "state_overall"])
base["w"] = w; print("entropy balancing converged:", ok, "firms", len(base), "designated", base.treat.sum())
restr = nat[nat.Stkcd.isin(base.index)].copy(); restr["w_eb"] = restr.Stkcd.map(base.w)
rows = []
for S in ["S_nbs", "S_peer"]:
    for y in OUT4:
        for lab, wcol, d in [("stacked, full sample", None, nat), ("stacked, 2012-14 sample", None, restr),
                             ("stacked, 2012-14 sample, entropy weights", "w_eb", restr)]:
            st = build_stack(d); st["RxS"] = st.Recog * st[S]; st["PxS"] = st.Post * st[S]
            fit, used = fe_ols(st, y, ["RxS", "Post", "PxS"], fe="firm_stack + iy_stack",
                               extra_cols=["firm_stack", "iy_stack"], controls=C2, weights=wcol)
            t = _tidy(fit, ["PxS"], y).set_index("term").loc["PxS"]
            p_w = wild_cluster_p(used, y, "PxS", ["RxS", "Post"], fe="firm_stack + iy_stack",
                                 controls=C2, reps=4999)[0] if wcol is None else np.nan
            rows.append({"shock": S, "outcome": y, "spec": lab, "theta": t.est, "se": t.se, "p": t.p,
                         "wcb_p": p_w, "treated": int(used.loc[used.Recog == 1, "Stkcd"].nunique()) if "Recog" in used else np.nan})
E = pd.DataFrame(rows); E.to_csv(out / "entropy_stacked.csv", index=False); print(E.round(4).to_string())

# ---------------------------------------------------------------- designated x year x stack effects
rows = []
for S in ["S_nbs", "S_peer"]:
    for y in OUT4:
        st = build_stack(nat); st["RxS"] = st.Recog * st[S]; st["PxS"] = st.Post * st[S]
        st["ry_stack"] = st.Recog.astype(str) + "_" + st.year.astype(str) + "_" + st["stack"].astype(str)
        fit, used = fe_ols(st, y, ["RxS", "PxS"], fe="firm_stack + iy_stack + ry_stack",
                           extra_cols=["firm_stack", "iy_stack", "ry_stack"], controls=C2)
        t = _tidy(fit, ["PxS"], y).set_index("term").loc["PxS"]
        p_w, _ = wild_cluster_p(used, y, "PxS", ["RxS"], fe="firm_stack + iy_stack + ry_stack",
                                controls=C2, reps=4999)
        base_r = TT[(TT.shock == S) & (TT.outcome == y) & (TT.term == "PxS")].iloc[0]
        rows.append({"shock": S, "outcome": y, "theta_baseline": base_r.est, "theta_ryfe": t.est,
                     "se": t.se, "wcb_p": p_w})
G = pd.DataFrame(rows); G.to_csv(out / "group_year_fe.csv", index=False); print(G.round(4).to_string())

# ---------------------------------------------------------------- adverse vs favourable shocks
rows = []
for S in ["S_nbs", "S_peer"]:
    for y in OUT4:
        st = build_stack(nat)
        st["Sp"] = st[S].clip(lower=0); st["Sm"] = st[S].clip(upper=0)
        for k in ("Sp", "Sm"):
            st["Rx" + k] = st.Recog * st[k]; st["Px" + k] = st.Post * st[k]
        terms = ["RxSp", "RxSm", "Post", "PxSp", "PxSm"]
        fit, used = fe_ols(st, y, terms, fe="firm_stack + iy_stack", extra_cols=["firm_stack", "iy_stack"], controls=C2)
        t = _tidy(fit, ["PxSp", "PxSm"], y).set_index("term")
        r = {"shock": S, "outcome": y, "share_adverse": float((st[S] > 0).mean())}
        for k in ("PxSp", "PxSm"):
            p_w, _ = wild_cluster_p(used, y, k, [x for x in terms if x != k], fe="firm_stack + iy_stack",
                                    controls=C2, reps=4999)
            r.update({f"{k}_est": t.loc[k, "est"], f"{k}_se": t.loc[k, "se"], f"{k}_wcb_p": p_w})
        rows.append(r); print(r, flush=True)
A = pd.DataFrame(rows); A.to_csv(out / "asymmetric.csv", index=False)

# ---------------------------------------------------------------- exposed industries and RI for dated shocks
tsh = pd.read_csv(db / "trade_shocks.csv")
rows = []
for c, lab in [("tariff_hs", "HS tariff bill"), ("tariff_avg", "HS average tariff"), ("retal_hs", "Chinese retaliation"), ("fd_shock", "Third-market demand")]:
    x = tsh[tsh.year == 2019].set_index("INDCD")[c].abs()
    rows.append({"shock": lab, "exposed_industries": int((x > 1e-9).sum()),
                 "top3_share_of_exposure": float(x.sort_values(ascending=False).head(3).sum() / x.sum())})
x = nat[nat.year == 2019].groupby("INDCD").S_tariff.max()
rows.append({"shock": "Coarse indicator", "exposed_industries": int((x > 0).sum()), "top3_share_of_exposure": 3 / max((x > 0).sum(), 1)})
x = nat[nat.year == 2020].groupby("INDCD").S_covid.max().abs()
rows.append({"shock": "COVID-19 shortfall", "exposed_industries": int((x > 1e-9).sum()),
             "top3_share_of_exposure": float(x.sort_values(ascending=False).head(3).sum() / x.sum())})
X = pd.DataFrame(rows)
# randomization inference for the coarse indicator: re-assign the indicator to 8 random industries
rng = np.random.default_rng(11)
inds = sorted(nat.INDCD.unique()); hit = sorted(nat.loc[nat.S_tariff > 0, "INDCD"].unique())
obs = {y: designation_status_shock(nat, y, "S_tariff", 2021, controls=C2).set_index("term").loc["EarlyxS", "est"]
       for y in ["state_overall", "ocfa"]}
lam = nat.groupby("year").S_tariff.max()
dr = {y: [] for y in obs}
for r_ in range(499):
    pick = set(rng.choice(inds, size=len(hit), replace=False))
    d = nat.copy(); d["S_ri"] = np.where(d.INDCD.isin(pick), d.year.map(lam), 0.0)
    dd = d[d.year <= 2021].copy()
    dd["AnyxS"] = (dd.early_desig + dd.late_desig).clip(upper=1) * dd.S_ri; dd["EarlyxS"] = dd.early_desig * dd.S_ri
    for y in obs:
        fit, _ = fe_ols(dd, y, ["AnyxS", "EarlyxS"], controls=C2)
        dr[y].append(fit.coef()["EarlyxS"])
X["ri_p_coarse_overall"] = (np.sum(np.abs(dr["state_overall"]) >= abs(obs["state_overall"])) + 1) / 500
X["ri_p_coarse_ocfa"] = (np.sum(np.abs(dr["ocfa"]) >= abs(obs["ocfa"])) + 1) / 500
X.to_csv(out / "exposed_industries.csv", index=False); print(X.round(3).to_string())

# ---------------------------------------------------------------- shock coverage of the pre-window
rows = []
for g in sorted(c for c in nat.cohort.unique() if c > 0):
    yrs = [g - 3, g - 2, g - 1]
    have = nat[nat.year.isin(yrs)].groupby("year").S_nbs.apply(lambda s: s.notna().any())
    rows.append({"cohort": g, "designated_firms": int(nat.loc[nat.cohort == g, "Stkcd"].nunique()),
                 "pre_years_with_S_nbs": int(have.reindex(yrs).fillna(False).sum()),
                 "pre_years_with_S_peer": int(nat[nat.year.isin(yrs)].groupby("year").S_peer.apply(lambda s: s.notna().any()).reindex(yrs).fillna(False).sum())})
C = pd.DataFrame(rows)
full = [g for g in C.cohort if C.set_index("cohort").loc[g, "pre_years_with_S_nbs"] == 3]
sub = nat[~((nat.cohort > 0) & (~nat.cohort.isin(full)))].copy()
er = []
for y in OUT4:
    e = stacked_sensitivity_event_study(sub, y, "S_nbs", controls=C2).set_index("term")
    _, t, _ = stacked_triple_diff(sub, y, "S_nbs", controls=C2); t = t.set_index("term")
    er.append({"outcome": y, "full_window_cohorts": ",".join(map(str, full)),
               "designated": int(sub.loc[sub.cohort > 0, "Stkcd"].nunique()),
               "em3": e.loc["RxS_em3", "est"], "em3_p": e.loc["RxS_em3", "p"],
               "em2": e.loc["RxS_em2", "est"], "em2_p": e.loc["RxS_em2", "p"],
               "delta": t.loc["RxS", "est"], "delta_se": t.loc["RxS", "se"],
               "theta": t.loc["PxS", "est"], "theta_se": t.loc["PxS", "se"]})
C.to_csv(out / "cohort_coverage.csv", index=False)
pd.DataFrame(er).to_csv(out / "fullwindow_pretrends.csv", index=False)
print(C.to_string()); print(pd.DataFrame(er).round(4).to_string())

# ---------------------------------------------------------------- public file vs CNRDS statements
cn, _ = prepare(coded, dta, db, out / "_ind6.csv"); (out / "_ind6.csv").unlink(missing_ok=True)
rows = []
m = nat[["Stkcd", "year", "lat"]].merge(cn, on=["Stkcd", "year"], how="inner", suffixes=("_pub", "_cn"))
for v in ["lat"]:  # the CNRDS export holds no net profit, so ROA cannot be compared
    a, c = f"{v}_pub", f"{v}_cn"
    if c not in m:
        print("CNRDS lacks", v); continue
    q = m[[a, c]].replace([np.inf, -np.inf], np.nan).dropna()
    diff = (q[a] - q[c]).abs()
    rows.append({"variable": v, "firm_years": len(q), "corr": q[a].corr(q[c]),
                 "share_within_0.01": float((diff < 0.01).mean()), "median_abs_diff": float(diff.median())})
V = pd.DataFrame(rows); V.to_csv(out / "public_vs_cnrds.csv", index=False); print(V.round(4).to_string())
