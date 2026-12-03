"""Full-statement analysis with CNRDS statements (Section 6.5; Table 5 and
Tables A1 and A12).

  python -I src/run_full_statements.py <cnrds_coded.csv> <ControlVarsDetail.dta> <data_build_dir> <out_dir>

Split sample: manufacturers outside Zhejiang, Jiangsu, Shanghai and Anhui (the
four discovery provinces); the same models are also run on the four provinces
and on all provinces. Outcome family: log inventory turnover, log asset
turnover, operating margin, OCF/assets and log labor productivity. Overall
state: mean of the within-year standardized outcomes. Shocks: S_nbs and S_peer.
Outputs (out_dir, normally outputs/csmar_national): csmar_national_triple_diff.csv,
csmar_national_event_study.csv, csmar_national_mechanisms.csv and sample.json."""
import sys, json, pathlib, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from build_panel import build_panel, add_loo_peer_adversity
from treatment import add_treatment
from estimators import (stacked_triple_diff, stacked_sensitivity_event_study, wild_cluster_p,
                        tost, bh_holm, fe_ols, _tidy, cost_stickiness_change, build_stack,
                        designation_status_shock, CONTROLS)

DISCOVERY = ["浙江省", "江苏省", "上海市", "安徽省"]
LAST = 2023


def industry_file(dta, out):
    c = pd.read_stata(dta, columns=["STKCD", "YEAR", "INDCD", "PROVNM", "SOE"])
    c["STKCD"] = c.STKCD.astype(str).str.zfill(6)
    c["YEAR"] = c.YEAR.astype(int)
    # CSRC 2012 codes are consistent from 2012; earlier years take the firm's first 2012+ code
    c["INDCD"] = c.INDCD.where(c.YEAR >= 2012)
    c = c.sort_values(["STKCD", "YEAR"])
    c["INDCD"] = c.groupby("STKCD").INDCD.transform(lambda s: s.bfill().ffill())
    c[["STKCD", "YEAR", "INDCD"]].dropna().to_csv(out, index=False)
    return c[["STKCD", "YEAR", "PROVNM", "SOE"]].rename(columns={"STKCD": "Stkcd", "YEAR": "year"})


def prepare(coded, dta, db, tmp):
    meta = industry_file(dta, tmp)
    df = build_panel(coded, tmp, years=(2008, LAST))
    df = df.merge(meta, on=["Stkcd", "year"], how="left")
    df["PROVNM"] = df.groupby("Stkcd").PROVNM.transform(lambda s: s.ffill().bfill())
    df = add_loo_peer_adversity(df)
    has_lp = df.llp.notna().mean() > 0.5
    zs = [c + "_z" for c in (["llp"] if has_lp else []) + ["lit", "lat", "om", "ocfa"]]
    df["state_overall"] = df[zs].mean(axis=1, skipna=False)
    rec = pd.read_csv(db / "recognition.csv", dtype={"stock_code": str})
    rec = rec.sort_values("first_year").drop_duplicates("stock_code")
    df = add_treatment(df, rec[["stock_code", "first_year", "list_type", "program", "entity_type"]])
    fy = df.cohort.copy()
    df["early_desig"] = fy.between(2015, 2018).astype(int)
    df["late_desig"] = (fy >= 2022).astype(int)
    late = df.cohort > LAST
    df.loc[late, ["Recog", "Post"]] = 0; df.loc[late, "cohort"] = 0; df.loc[late, "event_time"] = np.nan

    nbs = pd.read_csv(db / "nbs_industry_shock.csv")
    nbs["g_dm"] = nbs.nbs_rev_growth - nbs.groupby("year").nbs_rev_growth.transform("mean")
    df = df.merge(nbs[["INDCD", "year", "g_dm"]], on=["INDCD", "year"], how="left")
    df["S_nbs"] = -df.g_dm / df.g_dm.std()
    df["S_peer"] = df.adv10_common / df.adv10_common.std()
    ts = pd.read_csv(db / "trade_shocks.csv")
    df = df.merge(ts[["INDCD", "year", "tariff_hs", "fd_shock"]], on=["INDCD", "year"], how="left")
    for c in ["tariff_hs", "fd_shock"]:
        v = df[c].fillna(0); df["S_" + c] = v / v[v != 0].std()
    df["discovery"] = df.PROVNM.isin(DISCOVERY).astype(int)
    return df, [z[:-2] for z in zs]


def run_sample(df, fam, tag, out, reps=4999):
    outs = ["state_overall"] + fam
    rows, es = [], []
    for S in ["S_nbs", "S_peer"]:
        for y in outs:
            fit, t, used = stacked_triple_diff(df, y, S)
            p, G = wild_cluster_p(used, y, "PxS", ["RxS", "Post"], fe="firm_stack + iy_stack", reps=reps)
            t.loc[t.term == "PxS", "wcb_p"] = p; t.loc[t.term == "PxS", "G"] = G
            t["shock"] = S; rows.append(t)
            if S == "S_nbs":
                e = stacked_sensitivity_event_study(df, y, S); e["shock"] = S; es.append(e)
        print(tag, S, "done", flush=True)
    res = pd.concat(rows, ignore_index=True)
    for S in ["S_nbs", "S_peer"]:
        m = (res.shock == S) & (res.term == "PxS") & res.outcome.isin(fam)
        res.loc[m, "bh_q"], res.loc[m, "holm_p"] = bh_holm(res.loc[m, "wcb_p"])
    m = res.term == "PxS"
    res.loc[m, "tost_min_bound"] = [tost(b, s, .1)[1] for b, s in zip(res.loc[m, "est"], res.loc[m, "se"])]
    res["sample"] = tag
    ev = pd.concat(es); ev["sample"] = tag

    mech = []
    st = build_stack(df)
    for y in [c for c in ["fixed_cost_share", "fixed_cost_share_dep", "inv_to_rev"] if c in df.columns]:
        fit, _ = fe_ols(st, y, ["Post"], fe="firm_stack + iy_stack", extra_cols=["firm_stack", "iy_stack"])
        t = _tidy(fit, ["Post"], y); mech.append(t)
    cs = cost_stickiness_change(df); cs["model"] = "cost_stickiness"
    mech = pd.concat(mech + [cs]); mech["sample"] = tag

    dated = []
    for S in ["S_tariff_hs", "S_fd_shock"]:
        for y in outs:
            t = designation_status_shock(df, y, S, 2021); t["shock"] = S; dated.append(t)
    dated = pd.concat(dated); dated["sample"] = tag
    return res, ev, mech, dated


def main(coded, dta, db, out_dir):
    db = pathlib.Path(db); out = pathlib.Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    df, fam = prepare(coded, dta, db, out / "_industry_tmp.csv")
    samples = {"confirmatory_outside4": df[df.discovery == 0],
               "discovery_4prov": df[df.discovery == 1], "national": df}
    desc = {}
    for k, d in samples.items():
        desc[k] = {"firm_years": int(len(d)), "firms": int(d.Stkcd.nunique()),
                   "designated": int(d.loc[d.Recog == 1, "Stkcd"].nunique()),
                   "by_cohort": {int(a): int(b) for a, b in d[d.Recog == 1].groupby("cohort").Stkcd.nunique().items()},
                   "early": int(d.loc[d.early_desig == 1, "Stkcd"].nunique()),
                   "late": int(d.loc[d.late_desig == 1, "Stkcd"].nunique())}
    desc["outcome_family"] = fam
    (out / "sample.json").write_text(json.dumps(desc, indent=2, ensure_ascii=False))
    print(json.dumps(desc, indent=2, ensure_ascii=False))
    R = [run_sample(d, fam, k, out) for k, d in samples.items()]
    names = ["triple_diff", "event_study", "mechanisms", "dated_shocks"]
    for i, n in enumerate(names):
        pd.concat([r[i] for r in R]).to_csv(out / f"csmar_national_{n}.csv", index=False)
    print("finished")


if __name__ == "__main__":
    main(*sys.argv[1:5])
