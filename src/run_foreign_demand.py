"""Pre-specified primary shock S_dem (foreign demand, CEPII BACI) (Table 4).

  python -I src/run_foreign_demand.py <foreign_demand_baci.csv> <national_panel.parquet> <cnrds_coded.csv> <ControlVarsDetail.dta> <data_build_dir> <out_dir>

S_dem = -(foreign-demand growth demeaned by year), scaled to one SD. Runs the
stacked triple difference on the public national panel and in the split
full-statement sample, with wild-cluster p, Holm across outcomes, TOST bounds
and the sensitivity event study. Outputs (out_dir, normally outputs/baci):
baci_demand_triple_diff.csv and baci_demand_event_study.csv. add_shock() is
imported by other scripts."""
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import pandas as pd
from estimators import stacked_triple_diff, stacked_sensitivity_event_study, wild_cluster_p, tost, bh_holm
from run_full_statements import prepare


def add_shock(df, fd):
    fd = fd.copy()
    fd["dm"] = fd.fd_growth - fd.groupby("year").fd_growth.transform("mean")
    df = df.drop(columns=[c for c in ["dm", "S_demand"] if c in df.columns]).merge(
        fd[["INDCD", "year", "dm"]], on=["INDCD", "year"], how="left")
    df["S_demand"] = -df.dm / df.dm.std()
    return df


def run(df, outs, fam, tag, controls=None):
    rows, es = [], []
    kw = {} if controls is None else {"controls": controls}
    for y in outs:
        fit, t, used = stacked_triple_diff(df, y, "S_demand", **kw)
        p, G = wild_cluster_p(used, y, "PxS", ["RxS", "Post"], fe="firm_stack + iy_stack", reps=4999, **kw)
        t.loc[t.term == "PxS", "wcb_p"] = p
        rows.append(t)
        e = stacked_sensitivity_event_study(df, y, "S_demand", **kw); es.append(e)
    r = pd.concat(rows, ignore_index=True)
    m = (r.term == "PxS") & r.outcome.isin(fam)
    r.loc[m, "bh_q"], r.loc[m, "holm_p"] = bh_holm(r.loc[m, "wcb_p"])
    m = r.term == "PxS"
    r.loc[m, "tost_min_bound"] = [tost(b, s, .1)[1] for b, s in zip(r.loc[m, "est"], r.loc[m, "se"])]
    r["sample"] = tag; e = pd.concat(es); e["sample"] = tag
    return r, e


def main(fd_path, panel, coded, dta, db, out_dir):
    out = pathlib.Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    fd = pd.read_csv(fd_path)
    pub = add_shock(pd.read_parquet(panel), fd)
    r1, e1 = run(pub, ["state_overall", "lat", "ocfa", "roa", "nm"], ["lat", "ocfa", "roa", "nm"],
                 "public_national", controls=["size_lag", "lev_lag"])
    df, fam = prepare(coded, dta, pathlib.Path(db), out / "_ind.csv")
    df = add_shock(df[df.discovery == 0], fd)
    r2, e2 = run(df, ["state_overall"] + fam, fam, "heldout_outside4")
    pd.concat([r1, r2]).to_csv(out / "baci_demand_triple_diff.csv", index=False)
    pd.concat([e1, e2]).to_csv(out / "baci_demand_event_study.csv", index=False)
    (out / "_ind.csv").unlink(missing_ok=True)
    r = pd.concat([r1, r2]); print(r[r.term == "PxS"][["sample", "outcome", "est", "se", "wcb_p", "holm_p", "tost_min_bound"]].round(3))


if __name__ == "__main__":
    main(*sys.argv[1:7])
