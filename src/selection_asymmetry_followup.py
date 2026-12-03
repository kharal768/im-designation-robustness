"""Additional selection, asymmetry and exposure checks (Tables A10, A13; Supplement S6).

  python -I src/selection_asymmetry_followup.py <national_panel.parquet> <cnrds_coded.csv> <ControlVarsDetail.dta> <data_build> <out_dir>

  (a) wild-cluster bootstrap p for the entropy-weighted stacked estimates (weighted FWL)
  (b) asymmetric slopes with the peer shock split at its year mean
  (c) effective number of exposed industries (inverse Herfindahl of absolute exposure) per dated shock
  (d) public vs CNRDS asset turnover: definition check (average vs end-of-year assets)
Outputs (out_dir, normally outputs/supplementary): entropy_stacked_wcb.csv,
asymmetric_peer_demeaned.csv and effective_industries.csv."""
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from estimators import build_stack, fe_ols, _tidy, wild_cluster_p, entropy_balance
from run_full_statements import prepare
panel, coded, dta, db, out = sys.argv[1:6]; db = pathlib.Path(db); out = pathlib.Path(out)
C2 = ["size_lag", "lev_lag"]; nat = pd.read_parquet(panel)
# (a)
base = nat[nat.year.between(2012, 2014)].groupby("Stkcd")[["size_lag", "lev_lag", "state_overall"]].mean().dropna()
base["treat"] = (nat.groupby("Stkcd").cohort.max().reindex(base.index) > 0).astype(int)
base["w"], _ = entropy_balance(base, "treat", ["size_lag", "lev_lag", "state_overall"])
r = nat[nat.Stkcd.isin(base.index)].copy(); r["w_eb"] = r.Stkcd.map(base.w)
rows = []
for S in ["S_nbs", "S_peer"]:
    for y in ["lat", "ocfa", "roa", "nm"]:
        st = build_stack(r); st["RxS"] = st.Recog * st[S]; st["PxS"] = st.Post * st[S]
        fit, used = fe_ols(st, y, ["RxS", "Post", "PxS"], fe="firm_stack + iy_stack",
                           extra_cols=["firm_stack", "iy_stack"], controls=C2, weights="w_eb")
        p, _ = wild_cluster_p(used, y, "PxS", ["RxS", "Post"], fe="firm_stack + iy_stack", controls=C2,
                              reps=4999, weights="w_eb")
        rows.append({"shock": S, "outcome": y, "theta_eb": fit.coef()["PxS"], "se": fit.se()["PxS"], "wcb_p": p})
pd.DataFrame(rows).to_csv(out / "entropy_stacked_wcb.csv", index=False); print(pd.DataFrame(rows).round(4))
# (b)
nat["S_peer_dm"] = nat.S_peer - nat.groupby("year").S_peer.transform("mean")
rows = []
for y in ["lat", "roa", "nm"]:
    st = build_stack(nat); st["Sp"] = st.S_peer_dm.clip(lower=0); st["Sm"] = st.S_peer_dm.clip(upper=0)
    for k in ("Sp", "Sm"):
        st["Rx" + k] = st.Recog * st[k]; st["Px" + k] = st.Post * st[k]
    terms = ["RxSp", "RxSm", "Post", "PxSp", "PxSm"]
    fit, used = fe_ols(st, y, terms, fe="firm_stack + iy_stack", extra_cols=["firm_stack", "iy_stack"], controls=C2)
    row = {"shock": "S_peer (year-demeaned split)", "outcome": y, "share_adverse": float((st.S_peer_dm > 0).mean())}
    for k in ("PxSp", "PxSm"):
        p, _ = wild_cluster_p(used, y, k, [x for x in terms if x != k], fe="firm_stack + iy_stack", controls=C2, reps=4999)
        row.update({f"{k}_est": fit.coef()[k], f"{k}_se": fit.se()[k], f"{k}_wcb_p": p})
    rows.append(row); print(row, flush=True)
pd.DataFrame(rows).to_csv(out / "asymmetric_peer_demeaned.csv", index=False)
# (c)
ts = pd.read_csv(db / "trade_shocks.csv"); rows = []
for c in ["tariff_hs", "tariff_avg", "retal_hs", "fd_shock"]:
    x = ts[ts.year == 2019].set_index("INDCD")[c].abs(); s = x / x.sum()
    rows.append({"shock": c, "eff_industries": 1 / (s ** 2).sum(), "top3_share": s.sort_values(ascending=False).head(3).sum()})
pd.DataFrame(rows).to_csv(out / "effective_industries.csv", index=False); print(pd.DataFrame(rows).round(3))
# (d)
cn, _ = prepare(coded, dta, db, out / "_i7.csv"); (out / "_i7.csv").unlink(missing_ok=True)
m = nat[["Stkcd", "year", "lat", "TAT"]].merge(cn[["Stkcd", "year", "lat"]], on=["Stkcd", "year"], suffixes=("_pub", "_cn")).dropna()
m = m.replace([np.inf, -np.inf], np.nan).dropna()
print("mean diff pub-cn", (m.lat_pub - m.lat_cn).mean(), "median", (m.lat_pub - m.lat_cn).median(),
      "within 0.05", ((m.lat_pub - m.lat_cn).abs() < 0.05).mean(), "within 0.10", ((m.lat_pub - m.lat_cn).abs() < 0.10).mean())
print("corr log(TAT) vs lat_cn", np.log(m.TAT.where(m.TAT > 0)).corr(m.lat_cn))
