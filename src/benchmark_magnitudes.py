"""Slope changes relative to the average shock sensitivity (Section 6.6; Table 6).

Average sensitivity b: Y_it = a_i + d_t + b S_jt + controls (firm and year FE,
industry-clustered), the average response to a one-SD shock. Reports theta/|b|
and the TOST bound relative to |b|.

  python -I src/benchmark_magnitudes.py <national_panel.parquet> <cnrds_coded.csv> <ControlVarsDetail.dta> <data_build> <out.csv>

Output: outputs/benchmark_magnitudes.csv."""
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import pandas as pd, pyfixest as pf
from run_full_statements import prepare
from run_foreign_demand import add_shock

panel, coded, dta, db, out = sys.argv[1:6]
R = pathlib.Path(__file__).resolve().parents[1] / "outputs"
fd = pd.read_csv(pathlib.Path(db) / "foreign_demand_baci.csv")
nat = add_shock(pd.read_parquet(panel), fd)
held, _ = prepare(coded, dta, pathlib.Path(db), pathlib.Path(out).with_suffix(".ind.csv"))
held = add_shock(held[held.discovery == 0], fd)
pathlib.Path(out).with_suffix(".ind.csv").unlink(missing_ok=True)

t_nat = pd.read_csv(R / "national/national_triple_diff.csv").query("spec == 'stacked' and term == 'PxS'")
t_held = pd.read_csv(R / "csmar_national/csmar_national_triple_diff.csv").query("sample == 'confirmatory_outside4' and term == 'PxS'")
t_w = pd.read_csv(R / "csmar_national/csmar_national_winsorized.csv").query("term == 'PxS'")
t_b = pd.read_csv(R / "baci/baci_demand_triple_diff.csv").query("term == 'PxS'")
rows = []
def add(sample, d, S, y_base, tab, y_tab):
    x = d[d[S].notna()]
    f = pf.feols(f"{y_base} ~ {S} + size_lag + lev_lag | Stkcd + year", data=x, vcov={"CRV1": "INDCD"})
    b = f.coef()[S]
    r = tab[tab.outcome == y_tab].iloc[0]
    rows.append({"sample": sample, "shock": S, "outcome": y_tab, "baseline": b,
                 "theta": r.est, "wcb_p": r.wcb_p, "tost": r.tost_min_bound,
                 "theta_rel": r.est / abs(b), "tost_rel": r.tost_min_bound / abs(b)})
for y in ["lat", "ocfa", "roa", "nm"]:
    add("national", nat, "S_nbs", y, t_nat[t_nat.shock == "S_nbs"], y)
    add("national", nat, "S_demand", y, t_b[t_b["sample"] == "public_national"], y)
for y in ["llp", "lit", "lat", "ocfa"]:
    add("held-out", held, "S_nbs", y, t_held[t_held.shock == "S_nbs"], y)
    add("held-out", held, "S_demand", y, t_b[t_b["sample"] == "heldout_outside4"], y)
add("held-out", held, "S_nbs", "om_w", t_w[t_w.shock == "S_nbs"], "om_w")
o = pd.DataFrame(rows); o.to_csv(out, index=False); print(o.round(3).to_string())
