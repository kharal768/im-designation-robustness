"""HS-level trade-war shocks (Section 6.7; Tables A17-A18).

  python -I src/run_trade_shocks.py <national_panel.parquet> <trade_shocks.csv> <out_dir>

Output national_trade_shocks.csv:
  (a) dated design (early vs late designees, sample <= 2021) for each shock;
  (b) joint estimation of the HS tariff bill and third-market demand shock,
      and of the coarse tariff indicator with the HS measure;
  (c) stacked triple difference with the HS tariff shock.
Shocks are standardised by their s.d. over exposed firm-years (higher = worse)."""
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import pandas as pd
from estimators import (fe_ols, _tidy, wild_cluster_p, designation_status_shock,
                        stacked_triple_diff)

CTRL = ["size_lag", "lev_lag"]
OUTS = ["state_overall", "lat", "ocfa", "roa", "nm"]


def main(panel, shocks, out_dir):
    out = pathlib.Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(panel)
    ts = pd.read_csv(shocks)
    df = df.drop(columns=[c for c in ts.columns if c in df.columns and c not in ("INDCD", "year")])
    df = df.merge(ts, on=["INDCD", "year"], how="left")
    for c in ["tariff_hs", "tariff_avg", "retal_hs", "fd_shock"]:
        v = df[c].fillna(0)
        df["S_" + c] = v / v[v != 0].std()
    print("corr (2019):\n", df[df.year == 2019][["S_tariff", "S_tariff_hs", "S_tariff_avg",
          "S_retal_hs", "S_fd_shock"]].corr().round(2))
    rows = []
    # (a) dated design, one shock at a time
    for S in ["S_tariff_hs", "S_tariff_avg", "S_retal_hs", "S_fd_shock"]:
        for y in OUTS:
            t = designation_status_shock(df, y, S, 2021, controls=CTRL)
            t["shock"], t["spec"] = S, "dated"; rows.append(t)
        print(S, "dated done", flush=True)
    # (b) horse races in the dated design
    d = df[df.year <= 2021].copy()
    anyd = (d.early_desig + d.late_desig).clip(upper=1)
    for pair, name in [(["S_tariff_hs", "S_fd_shock"], "tariff_hs+fd"),
                       (["S_tariff", "S_tariff_hs"], "coarse+tariff_hs")]:
        terms = []
        for S in pair:
            d["Any_" + S] = anyd * d[S]; d["Early_" + S] = d.early_desig * d[S]
            terms += ["Any_" + S, "Early_" + S]
        for y in OUTS:
            fit, used = fe_ols(d, y, terms, controls=CTRL)
            t = _tidy(fit, terms, y)
            for S in pair:
                p, _ = wild_cluster_p(used, y, "Early_" + S, [x for x in terms if x != "Early_" + S],
                                      controls=CTRL, reps=4999)
                t.loc[t.term == "Early_" + S, "wcb_p"] = p
            t["shock"], t["spec"] = name, "horse_race"; rows.append(t)
        print(name, "done", flush=True)
    # (c) stacked triple difference with the HS tariff shock (all cohorts)
    for y in OUTS:
        fit, t, used = stacked_triple_diff(df, y, "S_tariff_hs", controls=CTRL)
        p, G = wild_cluster_p(used, y, "PxS", ["RxS", "Post"], fe="firm_stack + iy_stack",
                              controls=CTRL, reps=4999)
        t.loc[t.term == "PxS", "wcb_p"] = p
        t["shock"], t["spec"] = "S_tariff_hs", "stacked"; rows.append(t)
    print("stacked done", flush=True)
    res = pd.concat(rows, ignore_index=True)
    res.to_csv(out / "national_trade_shocks.csv", index=False)
    show = res[res.term.str.startswith(("Early", "PxS"))]
    print(show[["spec", "shock", "outcome", "term", "est", "se", "p", "wcb_p"]].round(3).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:4])
