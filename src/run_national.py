"""Main analysis on the national public data (Section 6.2; Table 3).

  python -I src/run_national.py <ControlVarsDetail.dta> <recognition.csv> <nbs_shock.csv> <out_dir> [shock_dir]

Inputs: the public research file, data_build/recognition.csv,
data_build/nbs_industry_shock.csv and, in shock_dir (default: folder of the NBS
file), tariff_exposure.csv, covid_industry.csv and lockdown_province.csv.
Outputs (out_dir, normally outputs/national): national_panel.parquet,
sample.json, national_triple_diff.csv (Table 3), national_event_study.csv,
national_entropy_balanced.csv, national_heterogeneity.csv (Table A15),
national_recovery.csv (Table A16) and national_dated_shocks.csv (Tables A17-A18).
Run adjust_multiplicity_national.py afterwards."""
import sys, json, pathlib, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from build_panel_public import build_public_panel
from treatment import load_recognition, add_treatment
from estimators import (triple_diff, stacked_triple_diff, stacked_sensitivity_event_study,
                        wild_cluster_p, tost, bh_holm, fe_ols, _tidy, entropy_balance,
                        recovery_triple_diff, heterogeneity, build_stack,
                        designation_status_shock)

CTRL = ["size_lag", "lev_lag"]
PRIMARY = ["lat", "ocfa", "roa", "nm"]           # available pre-registered family
OUTS = ["state_overall"] + PRIMARY
LAST = 2023


def peer_shock(df, min_peers=5):
    out = np.full(len(df), np.nan)
    v = df.rev_growth.to_numpy(float)
    for _, idx in df.groupby("industry_year").indices.items():
        for k, i in enumerate(idx):
            x = np.delete(v[idx], k); x = x[np.isfinite(x)]
            if len(x) >= min_peers:
                out[i] = np.median(x)
    s = pd.Series(-out, index=df.index)
    return s.groupby(df.industry_year).transform("mean")


def build_national_panel(dta, recog_path, nbs_path, shock_dir=None):
    df = build_public_panel(dta)
    rec = load_recognition(recog_path)
    rec = pd.read_csv(recog_path, dtype={"stock_code": str})
    rec = rec.sort_values("first_year").drop_duplicates("stock_code")
    df = add_treatment(df, rec)
    # cohorts with no post-period inside the data are not-yet-treated controls
    late = df.cohort > LAST
    df.loc[late, ["Recog", "Post"]] = 0
    df.loc[late, "cohort"] = 0
    df.loc[late, "event_time"] = np.nan
    df["future_designee"] = late.astype(int)

    # shocks (higher = worse), standardized
    nbs = pd.read_csv(nbs_path)
    nbs["g_dm"] = nbs.nbs_rev_growth - nbs.groupby("year").nbs_rev_growth.transform("mean")
    df = df.merge(nbs[["INDCD", "year", "nbs_rev_growth", "g_dm"]], on=["INDCD", "year"], how="left")
    df["S_nbs"] = -df.g_dm / df.g_dm.std()
    df["S_nbs_raw"] = -df.nbs_rev_growth / df.nbs_rev_growth.std()
    df["S_peer"] = peer_shock(df)
    df["S_peer"] = df.S_peer / df.S_peer.std()
    # dated shocks: tariffs, COVID-19 industry shortfall, provincial lockdowns
    sd = pathlib.Path(shock_dir or pathlib.Path(nbs_path).parent)
    tar = pd.read_csv(sd / "tariff_exposure.csv")
    cov = pd.read_csv(sd / "covid_industry.csv")
    lk = pd.read_csv(sd / "lockdown_province.csv")
    df = df.merge(tar, on=["INDCD", "year"], how="left").merge(cov, on=["INDCD", "year"], how="left")
    df = df.merge(lk, on=["PROVNM", "year"], how="left")
    df["S_tariff"] = df.tariff_exp.fillna(0)
    df["S_covid"] = df.covid_short.fillna(0) / df.loc[df.covid_short.fillna(0) != 0, "covid_short"].std()
    df["S_lock"] = df.lockdown.fillna(0)
    rec_all = pd.read_csv(recog_path, dtype={"stock_code": str}).set_index("stock_code").first_year
    fy = df.Stkcd.map(rec_all)
    df["early_desig"] = fy.between(2015, 2018).astype(int)
    df["late_desig"] = (fy >= 2022).astype(int)
    return df


def main(dta, recog_path, nbs_path, out_dir, shock_dir=None):
    out = pathlib.Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    df = build_national_panel(dta, recog_path, nbs_path, shock_dir)
    df.to_parquet(out / "national_panel.parquet")

    rec_in = df[df.Recog == 1].groupby("cohort").Stkcd.nunique()
    desc = {"firm_years": int(len(df)), "firms": int(df.Stkcd.nunique()),
            "industries": int(df.INDCD.nunique()),
            "designated_firms_in_sample": int(df.loc[df.Recog == 1, "Stkcd"].nunique()),
            "future_designees_2024": int(df.loc[df.future_designee == 1, "Stkcd"].nunique()),
            "by_cohort": {int(k): int(v) for k, v in rec_in.items()},
            "industries_with_designees": int(df.loc[df.Recog == 1, "INDCD"].nunique()),
            "corr_Snbs_Speer": float(df[["S_nbs", "S_peer"]].corr().iloc[0, 1])}
    (out / "sample.json").write_text(json.dumps(desc, indent=2))
    print(json.dumps(desc, indent=2))

    rows, es = [], []
    for S in ["S_nbs", "S_peer", "S_nbs_raw"]:
        for y in OUTS:
            # (a) time-invariant class contrast (designated x shock, no post term)
            d = df.copy(); d["RxS"] = d.Recog * d[S]
            fit, _ = fe_ols(d, y, ["RxS"], controls=CTRL)
            t = _tidy(fit, ["RxS"], y); t["shock"], t["spec"] = S, "class_contrast"; rows.append(t)
            # (b) TWFE triple difference
            fit, t, _ = triple_diff(df, y, S, controls=CTRL)
            t["shock"], t["spec"] = S, "twfe"; rows.append(t)
            # (c) stacked triple difference (primary)
            fit, t, used = stacked_triple_diff(df, y, S, controls=CTRL)
            t["shock"], t["spec"] = S, "stacked"
            if S != "S_nbs_raw":
                p, G = wild_cluster_p(used, y, "PxS", ["RxS", "Post"],
                                      fe="firm_stack + iy_stack", controls=CTRL, reps=4999)
                t.loc[t.term == "PxS", "wcb_p"] = p; t.loc[t.term == "PxS", "G"] = G
            rows.append(t)
            if S in ("S_nbs", "S_peer"):
                e = stacked_sensitivity_event_study(df, y, S, controls=CTRL)
                e["shock"] = S; es.append(e)
            print(S, y, "done", flush=True)
    res = pd.concat(rows, ignore_index=True)
    for S in ["S_nbs", "S_peer", "S_nbs_raw"]:
        m = (res.shock == S) & (res.spec == "stacked") & (res.term == "PxS") & res.outcome.isin(PRIMARY)
        res.loc[m, "bh_q"], res.loc[m, "holm_p"] = bh_holm(res.loc[m, "wcb_p"].fillna(res.loc[m, "p"]))
    m = res.term.isin(["PxS", "RxS"])
    res.loc[m, "tost_min_bound"] = [tost(b, s, .1)[1] for b, s in zip(res.loc[m, "est"], res.loc[m, "se"])]
    res.to_csv(out / "national_triple_diff.csv", index=False)
    pd.concat(es).to_csv(out / "national_event_study.csv", index=False)

    # entropy balancing on 2012-2014 covariates
    pre = df[df.year <= 2014].groupby("Stkcd")[["SIZE", "LEV", "state_overall"]].mean()
    pre = pre.join(df.groupby("Stkcd").Recog.max()).dropna()
    w, ok = entropy_balance(pre, "Recog", ["SIZE", "LEV", "state_overall"])
    df["eb_w"] = df.Stkcd.map(w)
    eb = []
    for S in ["S_nbs", "S_peer"]:
        for y in OUTS:
            fit, t, _ = triple_diff(df.dropna(subset=["eb_w"]), y, S, controls=CTRL, weights="eb_w")
            t["shock"] = S; eb.append(t)
    pd.concat(eb).to_csv(out / "national_entropy_balanced.csv", index=False)

    # heterogeneity and recovery (exploratory)
    df["early"] = np.where(df.cohort.between(2015, 2016), "2015-16",
                   np.where(df.cohort.between(2017, 2018), "2017-18",
                   np.where(df.cohort > 0, "2022-23", None)))
    het = []
    for col in ["program", "entity_type", "early", "soe"]:
        for y in OUTS:
            t = heterogeneity(df, y, "S_nbs", col, controls=CTRL)
            if len(t): het.append(t)
    pd.concat(het).to_csv(out / "national_heterogeneity.csv", index=False)
    recr = []
    for S in ["S_nbs", "S_peer"]:
        for y in ["state_overall", "lat", "roa"]:
            t = recovery_triple_diff(df, y, S, controls=CTRL); t["shock"] = S; recr.append(t)
    pd.concat(recr).to_csv(out / "national_recovery.csv", index=False)
    # dated-shock tests: designated-before vs designated-after the shock
    ev = []
    for S, last, firm in [("S_tariff", 2021, False), ("S_covid", 2021, False), ("S_lock", 2021, True)]:
        for y in OUTS:
            t = designation_status_shock(df, y, S, last, controls=CTRL, firm_level=firm)
            t["shock"] = S; ev.append(t)
    pd.concat(ev).to_csv(out / "national_dated_shocks.csv", index=False)
    print("finished")


if __name__ == "__main__":
    main(*sys.argv[1:6])
