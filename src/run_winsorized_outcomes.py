"""Winsorized outcome versions (1/99 within year) in the split full-statement
sample. Raw operating margin has extreme values when revenue is near zero.
Used for the winsorized operating margin in Figure 1 and Table 6.

  python -I src/run_winsorized_outcomes.py <cnrds_coded.csv> <ControlVarsDetail.dta> <data_build_dir> <out.csv>

Output: outputs/csmar_national/csmar_national_winsorized.csv."""
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import pandas as pd
from run_full_statements import prepare
from estimators import stacked_triple_diff, wild_cluster_p, tost

coded, dta, db, out = sys.argv[1:5]
df, fam = prepare(coded, dta, pathlib.Path(db), pathlib.Path(out).with_suffix(".ind.csv"))
d = df[df.discovery == 0]
rows = []
for y in ["llp_w", "lit_w", "lat_w", "om_w", "ocfa_w"]:
    for S in ["S_nbs", "S_peer"]:
        fit, t, used = stacked_triple_diff(d, y, S)
        p, G = wild_cluster_p(used, y, "PxS", ["RxS", "Post"], fe="firm_stack + iy_stack", reps=4999)
        t.loc[t.term == "PxS", "wcb_p"] = p
        t.loc[t.term == "PxS", "tost_min_bound"] = tost(*t.loc[t.term == "PxS", ["est", "se"]].iloc[0], .1)[1]
        t["shock"] = S; rows.append(t)
pd.concat(rows).to_csv(out, index=False)
print(pd.concat(rows).query("term == 'PxS'")[["outcome", "shock", "est", "se", "wcb_p", "tost_min_bound"]].round(3))
