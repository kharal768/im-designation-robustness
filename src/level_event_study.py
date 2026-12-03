"""Level event study (Section 6.1; Figure 1, Table A9).

Stacked design, Y = firm x stack + industry-year x stack + sum_{e != -1} beta_e R 1{t-g=e}
+ controls; two-way clustered (firm, industry). Reports a joint Wald test of the
pre-period coefficients and a trend-adjusted post effect (linear pre-trend
through e = -3..-1 extrapolated).

  python -I src/level_event_study.py <national_panel.parquet> <cnrds_coded.csv> <ControlVarsDetail.dta> <data_build> <out.csv>

Output: outputs/level_event_study.csv."""
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from scipy import stats
from estimators import build_stack, fe_ols, CONTROLS
from run_full_statements import prepare

panel, coded, dta, db, out = sys.argv[1:6]
E = [-3, -2, 0, 1, 2, 3]

def run(df, y, controls, tag):
    st = build_stack(df)
    terms = []
    for e in E:
        nm = f"D_e{e}".replace("-", "m"); st[nm] = ((st.event_time == e) & (st.Recog == 1)).astype(int); terms.append(nm)
    fit, used = fe_ols(st, y, terms, fe="firm_stack + iy_stack", extra_cols=["firm_stack", "iy_stack"], controls=controls)
    b = fit.coef()[terms]; V = fit.vcov.loc[terms, terms] if hasattr(fit.vcov, "loc") else pd.DataFrame(fit._vcov, index=fit.coef().index, columns=fit.coef().index).loc[terms, terms]
    pre = ["D_em3", "D_em2"]
    w = float(b[pre].values @ np.linalg.inv(V.loc[pre, pre].values) @ b[pre].values)
    p_pre = 1 - stats.chi2.cdf(w, 2)
    # linear pre-trend through (e=-3, b), (-2, b), (-1, 0): slope by OLS
    xs, ys = np.array([-3, -2, -1]), np.array([b["D_em3"], b["D_em2"], 0.0])
    slope = np.polyfit(xs, ys, 1)[0]
    post = [f"D_e{e}" for e in (0, 1, 2, 3)]
    adj = np.mean([b[p] - slope * (e + 1) for p, e in zip(post, (0, 1, 2, 3))])
    rows = [{"sample": tag, "outcome": y, "term": t, "est": b[t], "se": np.sqrt(V.loc[t, t]),
             "p": 2 * (1 - stats.norm.cdf(abs(b[t] / np.sqrt(V.loc[t, t]))))} for t in terms]
    rows.append({"sample": tag, "outcome": y, "term": "joint_pre_p", "est": p_pre})
    rows.append({"sample": tag, "outcome": y, "term": "pretrend_slope", "est": slope})
    rows.append({"sample": tag, "outcome": y, "term": "post_avg_raw", "est": b[post].mean()})
    # delta-method SE: adj = mean(post) + 1.25 * b_{-3}  (OLS line through e=-3,-2,-1 with b_{-1}=0)
    c = pd.Series(0.0, index=terms); c[post] = 0.25; c["D_em3"] = 1.25
    se_adj = float(np.sqrt(c.values @ V.values @ c.values))
    cp = pd.Series(0.0, index=terms); cp[post] = 0.25
    se_raw = float(np.sqrt(cp.values @ V.values @ cp.values))
    rows.append({"sample": tag, "outcome": y, "term": "post_avg_trend_adj", "est": adj, "se": se_adj,
                 "p": 2 * (1 - stats.norm.cdf(abs(adj / se_adj)))})
    rows.append({"sample": tag, "outcome": y, "term": "post_avg_raw_se", "est": se_raw})
    # relative-magnitudes bounds (Rambachan & Roth 2023, Delta^RM(Mbar), plug-in for the pre-period):
    # each post-period change in the counterfactual trend is at most Mbar times the largest
    # pre-period change; for the average of e=0..3 relative to e=-1 the bias is at most
    # Mbar * maxpre * mean(1,2,3,4) = 2.5 * Mbar * maxpre.
    maxpre = max(abs(b["D_em2"] - b["D_em3"]), abs(0 - b["D_em2"]))
    mean_post = b[post].mean()
    for Mb in (0.5, 1.0):
        w = 2.5 * Mb * maxpre
        rows.append({"sample": tag, "outcome": y, "term": f"RM_{Mb}", "est": mean_post - w, "se": mean_post + w,
                     "ci_lo": mean_post - w - 1.96 * se_raw, "ci_hi": mean_post + w + 1.96 * se_raw})
    return rows

nat = pd.read_parquet(panel)
rows = []
for y in ["nm", "roa", "lat", "ocfa"]:
    rows += run(nat, y, ["size_lag", "lev_lag"], "national_public")
cn, _ = prepare(coded, dta, pathlib.Path(db), pathlib.Path(out).with_suffix(".ind.csv"))
pathlib.Path(out).with_suffix(".ind.csv").unlink(missing_ok=True)
for y in ["om_w", "llp_w", "lit_w", "lat_w"]:
    rows += run(cn, y, CONTROLS, "cnrds_national")
o = pd.DataFrame(rows); o.to_csv(out, index=False)
print(o.round(4).to_string())
