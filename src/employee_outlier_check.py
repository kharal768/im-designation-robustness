"""Labor-productivity slope after dropping firm-years with extreme changes in
recovered employees (|dlog employees| > 0.5), split sample (Section 4.1; Table A2).

  python -I src/employee_outlier_check.py <cnrds_coded.csv> <ControlVarsDetail.dta> <data_build> <out.csv>

Output: outputs/supplementary/employee_outlier_check.csv."""
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from run_full_statements import prepare
from estimators import stacked_triple_diff, wild_cluster_p
coded, dta, db, out = sys.argv[1:5]
df, _ = prepare(coded, dta, pathlib.Path(db), pathlib.Path(out).with_suffix(".i.csv"))
pathlib.Path(out).with_suffix(".i.csv").unlink(missing_ok=True)
df = df.sort_values(["Stkcd", "year"])
df["dlemp"] = df.groupby("Stkcd").employees.transform(lambda s: np.log(s).diff())
d = df[(df.discovery == 0)]
share = float((d.dlemp.abs() > 0.5).mean())
d = d[~(d.dlemp.abs() > 0.5)]
rows = []
for S in ["S_nbs", "S_peer"]:
    for y in ["llp", "llp_w"]:
        _, t, used = stacked_triple_diff(d, y, S)
        p, _ = wild_cluster_p(used, y, "PxS", ["RxS", "Post"], fe="firm_stack + iy_stack", reps=4999)
        r = t.set_index("term").loc["PxS"]
        rows.append({"shock": S, "outcome": y, "theta": r.est, "se": r.se, "wcb_p": p, "dropped_share": share})
o = pd.DataFrame(rows); o.to_csv(out, index=False); print(o.round(4))
