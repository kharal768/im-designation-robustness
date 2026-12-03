"""Sensitivity event studies with designated x event-time level effects for all
samples and shocks (Figure 2, Figure A1), and their reconciliation with the
pooled estimates (Table A6).

  python -I src/event_studies.py <national_panel.parquet> <cnrds_coded.csv> <ControlVarsDetail.dta> <data_build>

Outputs: outputs/national/national_event_study.csv,
outputs/csmar_national/csmar_national_event_study.csv,
outputs/baci/baci_demand_event_study.csv and
outputs/supplementary/event_study_reconciliation.csv."""
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from estimators import stacked_sensitivity_event_study, CONTROLS
from run_full_statements import prepare
from run_foreign_demand import add_shock
panel, coded, dta, db = sys.argv[1:5]; O = pathlib.Path(__file__).resolve().parents[1] / "outputs"
nat = pd.read_parquet(panel); fd = pd.read_csv(pathlib.Path(db) / "foreign_demand_baci.csv")
C2 = ["size_lag", "lev_lag"]
ev = []
for S in ["S_nbs", "S_peer"]:
    for y in ["state_overall", "lat", "ocfa", "roa", "nm"]:
        e = stacked_sensitivity_event_study(nat, y, S, controls=C2); e["shock"] = S; ev.append(e)
pd.concat(ev).to_csv(O / "national/national_event_study.csv", index=False)
cn, fam = prepare(coded, dta, pathlib.Path(db), O / "_i.csv"); (O / "_i.csv").unlink(missing_ok=True)
ev = []
for tag, d in [("confirmatory_outside4", cn[cn.discovery == 0]), ("discovery_4prov", cn[cn.discovery == 1]), ("national", cn)]:
    for y in ["state_overall"] + fam:
        e = stacked_sensitivity_event_study(d, y, "S_nbs"); e["shock"] = "S_nbs"; e["sample"] = tag; ev.append(e)
pd.concat(ev).to_csv(O / "csmar_national/csmar_national_event_study.csv", index=False)
ev = []
natd = add_shock(nat, fd); held = add_shock(cn[cn.discovery == 0], fd)
for y in ["state_overall", "lat", "ocfa", "roa", "nm"]:
    e = stacked_sensitivity_event_study(natd, y, "S_demand", controls=C2); e["sample"] = "public_national"; ev.append(e)
for y in ["state_overall"] + fam:
    e = stacked_sensitivity_event_study(held, y, "S_demand"); e["sample"] = "heldout_outside4"; ev.append(e)
pd.concat(ev).to_csv(O / "baci/baci_demand_event_study.csv", index=False)
# reconciliation: implied post-minus-pre average vs pooled
n = pd.concat([pd.read_csv(O / "national/national_event_study.csv")])
rows = []
pooled = pd.read_csv(O / "national/national_triple_diff.csv").query("spec == 'stacked' and term == 'PxS'")
for (S, y), g in n.groupby(["shock", "outcome"]):
    c = g.set_index("term").est
    post = c[["RxS_e0", "RxS_e1", "RxS_e2", "RxS_e3"]].mean(); pre = np.mean([c["RxS_em3"], c["RxS_em2"], 0.0])
    rows.append({"shock": S, "outcome": y, "implied_post_minus_pre": post - pre,
                 "pooled_theta": pooled[(pooled.shock == S) & (pooled.outcome == y)].est.iloc[0]})
r = pd.DataFrame(rows); r.to_csv(O / "supplementary/event_study_reconciliation.csv", index=False); print(r.round(4))
print(n[n.outcome.isin(["lat", "nm"])][["shock", "outcome", "term", "est", "se", "p"]].round(4).to_string())
