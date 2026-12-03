"""Decomposition of the effect of dating designation one year later (Section 6.3).

Splits the change from the baseline asset-turnover estimate to the redated
estimate into (a) relabelling of the post period on the baseline stacks,
(b) the shifted window (years g-2..g+4 instead of g-3..g+3) and (c) cohort and
clean-control composition; also reports the redated event study and its
implied post-minus-pre average.

  python -I src/timing_decomposition.py <national_panel.parquet> <out_dir>

Outputs: timing_decomposition.csv and timing_redated_event_study.csv."""
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from estimators import build_stack, fe_ols, _tidy, stacked_sensitivity_event_study

panel, out = sys.argv[1:3]; out = pathlib.Path(out)
C2 = ["size_lag", "lev_lag"]
nat = pd.read_parquet(panel)
last = nat.year.max()


def pooled(st, y, S, post_from):
    """Pooled stacked triple difference on a given stack; Post starts at event time post_from."""
    st = st.copy()
    et = st.year - st["stack"]
    st["Post"] = ((st.Recog == 1) & (et >= post_from)).astype(int)
    st["RxS"] = st.Recog * st[S]; st["PxS"] = st.Post * st[S]
    fit, _ = fe_ols(st, y, ["RxS", "Post", "PxS"], fe="firm_stack + iy_stack",
                    extra_cols=["firm_stack", "iy_stack"], controls=C2)
    t = _tidy(fit, ["PxS"], y).set_index("term")
    return t.loc["PxS", "est"], t.loc["PxS", "se"], int(fit._N)


def restrict(st, lo, hi):
    et = st.year - st["stack"]
    return st[et.between(lo, hi)]


red = nat.copy(); red.loc[red.cohort > 0, "cohort"] += 1
base_st = build_stack(nat, (-3, 4))          # baseline stacks, window wide enough for e = +4
red_st = build_stack(red, (-3, 3))

rows = []
for S in ["S_peer", "S_nbs"]:
    y = "lat"
    steps = [
        ("A baseline: stacks g, window g-3..g+3, post from g", restrict(build_stack(nat, (-3, 3)), -3, 3), 0),
        ("B relabel only: same stacks/window, post from g+1", restrict(build_stack(nat, (-3, 3)), -3, 3), 1),
        ("B2 + clean controls defined as cohort > g+4", restrict(base_st, -3, 3), 1),
        ("C + shifted window g-2..g+4 (baseline cohorts and controls)", restrict(base_st, -2, 4), 1),
        ("D redated: cohort and clean-control sets rebuilt at g+1", red_st, 0),
    ]
    for lab, st, pf_ in steps:
        th, se, n = pooled(st, y, S, pf_)
        rows.append({"shock": S, "step": lab, "theta": th, "se": se, "N": n,
                     "treated_firms": st[st.Recog == 1].Stkcd.nunique(),
                     "cohorts": ",".join(str(c) for c in sorted(st[st.Recog == 1]["stack"].unique()))})
dec = pd.DataFrame(rows); dec.to_csv(out / "timing_decomposition.csv", index=False)
print(dec.round(4).to_string())

# event study on the redated panel, and implied post-minus-pre
ev = []
for S in ["S_peer", "S_nbs"]:
    e = stacked_sensitivity_event_study(red, "lat", S, controls=C2); e["shock"] = S; ev.append(e)
ev = pd.concat(ev); ev.to_csv(out / "timing_redated_event_study.csv", index=False)
print(ev[["shock", "term", "est", "se", "p"]].round(4).to_string())
for S, g in ev.groupby("shock"):
    c = g.set_index("term").est
    post = c[[f"RxS_e{k}" for k in range(4) if f"RxS_e{k}" in c]].mean()
    pre = np.mean([c["RxS_em3"], c["RxS_em2"], 0.0])
    print(S, "redated implied post-minus-pre", round(post - pre, 4))
