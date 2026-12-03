"""Event-window and match checks (Section 6.7; Table A6).

  python -I src/robustness_windows_matches.py <national_panel.parquet> <data_build_dir> <out_dir>

  - baseline sensitivity event study extended to e = +4
  - wild-cluster bootstrap p-values for the sensitivity event-study coefficients
  - re-estimation excluding firms whose first designation rests on a manually
    accepted match
Outputs (out_dir, normally outputs/supplementary): event_study_window_m3_p4.csv,
event_study_wcb.csv and excl_manual_matches.csv."""
import sys, pathlib, re, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from estimators import (build_stack, fe_ols, _tidy, wild_cluster_p,
                        stacked_sensitivity_event_study, stacked_triple_diff)

panel, db, out = sys.argv[1:4]; db = pathlib.Path(db); out = pathlib.Path(out)
C2 = ["size_lag", "lev_lag"]
nat = pd.read_parquet(panel)


def es_design(df, S, window=(-3, 3), ref=-1):
    st = build_stack(df, window)
    terms, lev = [], []
    for e in range(window[0], window[1] + 1):
        if e == ref:
            continue
        t = f"RxS_e{e}".replace("-", "m"); l = f"L_e{e}".replace("-", "m")
        ind = ((st.event_time == e) & (st.Recog == 1)).astype(int)
        st[t] = ind * st[S]; st[l] = ind; terms.append(t); lev.append(l)
    st["RxS"] = st.Recog * st[S]
    return st, terms, lev


# ---- baseline event study extended to e = +4
rows = []
for S in ["S_peer", "S_nbs"]:
    st, terms, lev = es_design(nat, S, (-3, 4))
    fit, _ = fe_ols(st, "lat", ["RxS"] + terms + lev, fe="firm_stack + iy_stack",
                    extra_cols=["firm_stack", "iy_stack"], controls=C2)
    t = _tidy(fit, terms, "lat"); t["shock"] = S; rows.append(t)
e4 = pd.concat(rows); e4.to_csv(out / "event_study_window_m3_p4.csv", index=False)
print(e4[["shock", "term", "est", "se", "p"]].round(4).to_string())

# ---- WCB p-values for each event-study coefficient (window -3..3)
rows = []
for S in ["S_peer", "S_nbs"]:
    st, terms, lev = es_design(nat, S)
    base = stacked_sensitivity_event_study(nat, "lat", S, controls=C2).set_index("term")
    for t in terms:
        others = ["RxS"] + [x for x in terms if x != t] + lev
        p, G = wild_cluster_p(st, "lat", t, others, fe="firm_stack + iy_stack",
                              controls=C2, reps=4999)
        rows.append({"shock": S, "term": t, "est": base.loc[t, "est"],
                     "analytic_p": base.loc[t, "p"], "wcb_p": p, "G": G})
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(out / "event_study_wcb.csv", index=False)

# ---- firms whose first designation rests on a manual match
src = (db / "curate_matches.py").read_text()
blk = src[src.index("MANUAL = {"):]; blk = blk[:blk.index("}")]
manual = dict(re.findall(r'"([a-z0-9]+#\d+)":\s*"(\d*)"', blk))
lists = pd.concat([pd.read_csv(db / f) for f in
                   ["pilot_2015_2018.csv", "df_2021.csv", "df_2022.csv", "df_2023.csv"]])
lists["k"] = lists.list + "#" + lists.serial.astype(str)
cand = pd.read_csv(db / "miit_match_candidates.csv")
cand["k"] = cand.list + "#" + cand.serial.astype(str)
ev = pd.read_csv(db / "recognition_all_events.csv", dtype={"stock_code": str})
first = pd.read_csv(db / "recognition.csv", dtype={"stock_code": str})
mk = lists[lists.k.isin([k for k, c in manual.items() if c])].copy()
mk["stock_code"] = mk.k.map(manual)
mk["yr"] = mk.list.str[-4:].astype(int) + np.where(mk.list.str.startswith("pilot"), 0, 1)
# a firm "rests on" a manual match if every event at its first designation year is manual
fm = first.merge(mk[["stock_code", "yr", "k"]], left_on=["stock_code", "first_year"],
                 right_on=["stock_code", "yr"], how="left")
ev_first = ev.merge(first[["stock_code", "first_year"]], on=["stock_code", "first_year"])
n_ev = ev_first.groupby("stock_code").size()
n_man = mk.merge(first, left_on=["stock_code", "yr"], right_on=["stock_code", "first_year"]) \
          .groupby("stock_code").size()
rest = n_man.index[n_man.reindex(n_man.index).values >= n_ev.reindex(n_man.index).values]
code = nat.Stkcd.astype(str).str.extract(r"(\d{6})")[0]
in_panel = set(code[nat.cohort > 0])
rest_panel = sorted(set(rest) & in_panel)
print("treated firms in panel:", len(in_panel), "resting on manual matches:", len(rest_panel))
rows = []
for S in ["S_peer", "S_nbs"]:
    for y in ["lat", "nm"]:
        for lab, d in [("all", nat), ("excl_manual", nat[~code.isin(rest_panel)])]:
            _, t, _ = stacked_triple_diff(d, y, S, controls=C2)
            t = t.set_index("term")
            rows.append({"shock": S, "outcome": y, "sample": lab, "theta": t.loc["PxS", "est"],
                         "se": t.loc["PxS", "se"],
                         "treated": int(d[d.cohort > 0].Stkcd.nunique())})
r = pd.DataFrame(rows); r.to_csv(out / "excl_manual_matches.csv", index=False); print(r.round(4))
