"""Stacked triple difference with the corrective sample weights of Wing,
Freedman and Hollingsworth (2024) (Section 6.7; Table A19).

In stack g, designated firms get weight 1 and clean controls get
(N_D_g / N_D) / (N_C_g / N_C), counting firms per stack. Compares unweighted
and weighted estimates of theta for the national outcomes under S_nbs and S_peer.

  python -I src/stack_weights.py outputs/national/national_panel.parquet outputs/supplementary/wing_weights.csv"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
from estimators import build_stack, fe_ols, _tidy, wild_cluster_p

CTRL = ["size_lag", "lev_lag"]
OUTS = ["lat", "ocfa", "roa", "nm"]


def wing_weights(st):
    firms = st.groupby(["stack", "Recog"]).Stkcd.nunique().unstack(fill_value=0)
    nd, nc = firms[1].sum(), firms[0].sum()
    q = (firms[1] / nd) / (firms[0] / nc)
    st = st.copy()
    st["w_wing"] = 1.0
    m = st.Recog == 0
    st.loc[m, "w_wing"] = st.loc[m, "stack"].map(q).to_numpy()
    return st


def main(panel, out):
    df = pd.read_parquet(panel)
    rows = []
    for S in ["S_nbs", "S_peer"]:
        st = wing_weights(build_stack(df))
        st["RxS"] = st.Recog * st[S]
        st["PxS"] = st.Post * st[S]
        for y in OUTS:
            for w in [None, "w_wing"]:
                fit, used = fe_ols(st, y, ["RxS", "Post", "PxS"], fe="firm_stack + iy_stack",
                                   extra_cols=["firm_stack", "iy_stack"], controls=CTRL, weights=w)
                t = _tidy(fit, ["PxS"], y)
                p, G = wild_cluster_p(used, y, "PxS", ["RxS", "Post"], fe="firm_stack + iy_stack",
                                      controls=CTRL, reps=4999, weights=w)
                t["shock"], t["weights"], t["wcb_p"] = S, w or "none", p
                rows.append(t)
                print(S, y, w, round(float(t.est.iloc[0]), 4), round(p, 3), flush=True)
    pd.concat(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main(*sys.argv[1:3])
