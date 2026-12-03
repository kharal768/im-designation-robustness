"""Holm and Benjamini-Hochberg adjustment of the national stacked results using
the wild-cluster bootstrap p-values (Table 3). Shocks without a bootstrap
(S_nbs_raw) keep the analytic p-value and are flagged in adjusted_p_source.

  python -I src/adjust_multiplicity_national.py outputs/national/national_triple_diff.csv

Rewrites the file in place."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import pandas as pd
from estimators import bh_holm
f = pathlib.Path(sys.argv[1]); r = pd.read_csv(f)
r["adjusted_p_source"] = None
for S in r.shock.unique():
    m = (r.spec == "stacked") & (r.shock == S) & (r.term == "PxS") & r.outcome.isin(["lat", "ocfa", "roa", "nm"])
    src = "wcb_p" if r.loc[m, "wcb_p"].notna().all() else "p"
    r.loc[m, "bh_q"], r.loc[m, "holm_p"] = bh_holm(r.loc[m, src])
    r.loc[m, "adjusted_p_source"] = src
r.to_csv(f, index=False)
print(r[(r.spec == "stacked") & (r.term == "PxS")][["shock", "outcome", "p", "wcb_p", "holm_p", "bh_q", "adjusted_p_source"]].round(3).to_string())
