"""Summary statistics and pre-designation balance (Tables A3 and A4).

  python -I src/descriptives.py <national_panel.parquet> <cnrds_coded.csv> <ControlVarsDetail.dta> <data_build> <out_dir>

Outputs (out_dir, normally outputs/supplementary): summary_statistics.csv and
balance_2012_2014.csv."""
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from run_full_statements import prepare
from run_foreign_demand import add_shock
panel, coded, dta, db, out = sys.argv[1:6]; out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True)
nat = pd.read_parquet(panel)
fd = pd.read_csv(pathlib.Path(db) / "foreign_demand_baci.csv")
nat = add_shock(nat, fd)
cn, _ = prepare(coded, dta, pathlib.Path(db), out / "_i.csv"); (out / "_i.csv").unlink(missing_ok=True)
rows = []
def summ(d, cols, tag):
    for c in cols:
        s = d[c].dropna()
        rows.append({"sample": tag, "variable": c, "N": len(s), "mean": s.mean(), "sd": s.std(),
                     "p25": s.quantile(.25), "median": s.median(), "p75": s.quantile(.75)})
summ(nat, ["lat", "ocfa", "roa", "nm", "size_lag", "lev_lag", "S_nbs", "S_peer", "S_demand"], "national public")
summ(cn, ["llp_w", "lit_w", "lat_w", "om_w", "ocfa_w", "fixed_cost_share", "inv_to_rev"], "full statements")
pd.DataFrame(rows).to_csv(out / "summary_statistics.csv", index=False)
# balance: 2012-2014 firm means, eventually designated (cohort 2015-2023) vs never designated
pre = nat[nat.year.between(2012, 2014)].groupby("Stkcd").agg(size=("SIZE", "mean"), lev=("LEV", "mean"),
      lat=("lat", "mean"), ocfa=("ocfa", "mean"), roa=("roa", "mean"), nm=("nm", "mean"), soe=("soe", "mean"))
grp = nat.groupby("Stkcd").cohort.max()
pre["group"] = np.where(grp.reindex(pre.index) > 0, "designated", "never")
b = []
for c in ["size", "lev", "lat", "ocfa", "roa", "nm", "soe"]:
    a, n = pre.loc[pre.group == "designated", c].dropna(), pre.loc[pre.group == "never", c].dropna()
    b.append({"variable": c, "designated_mean": a.mean(), "never_mean": n.mean(),
              "std_diff": (a.mean() - n.mean()) / np.sqrt((a.var() + n.var()) / 2), "n_designated": len(a), "n_never": len(n)})
pd.DataFrame(b).to_csv(out / "balance_2012_2014.csv", index=False)
print(pd.DataFrame(rows).round(3).to_string()); print(pd.DataFrame(b).round(3).to_string())
