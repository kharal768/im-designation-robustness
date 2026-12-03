"""Build the Supplement (paper/online_appendix.tex, Tables A1-A19 and Figure A1)
from the saved outputs.

  python -I src/make_appendix.py

Reads outputs/ and the text templates in paper/templates/; writes
paper/online_appendix.tex and paper/figures/figA1_heldout_event_study.pdf."""
import re
import json, pathlib, pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = pathlib.Path(__file__).resolve().parents[1]; O = R / "outputs"; M = R / "paper"; TPL = M / "templates"; (M / "figures").mkdir(parents=True, exist_ok=True)
def f(x, d=3):
    if pd.isna(x): return ""
    s = f"{x:.{d}f}"; return s.replace("-", "$-$") if s.startswith("-") else s
def table(cap, lab, cols, rows, note, size=r"\footnotesize"):
    al = "l" + "r" * (len(cols) - 1)
    body = "\n".join(" & ".join(str(c) for c in r) + r" \\" for r in rows)
    return (f"\\begin{{table}}[!htbp]\\centering\\caption{{{cap}}}\\label{{{lab}}}{size}\n\\begin{{adjustbox}}{{max width=\\textwidth}}\\begin{{tabular}}{{{al}}}\\toprule\n"
            + " & ".join(cols) + r" \\ \midrule" + "\n" + body + "\n\\bottomrule\\end{tabular}\\end{adjustbox}\n"
            + f"\\par\\smallskip\\parbox{{0.95\\textwidth}}{{\\footnotesize \\textit{{Note:}} {note}}}\\end{{table}}\n")
T = []
lab = {"lat": "Log asset turnover", "ocfa": "OCF/assets", "roa": "ROA", "nm": "Net margin", "size_lag": "Size (log assets), lagged",
       "lev_lag": "Leverage, lagged", "S_nbs": "$S^{nbs}$", "S_peer": "$S^{peer}$", "S_demand": "$S^{dem}$", "llp_w": "Log labor productivity",
       "lit_w": "Log inventory turnover", "lat_w": "Log asset turnover", "om_w": "Operating margin", "ocfa_w": "OCF/assets",
       "fixed_cost_share": "Fixed-cost share", "inv_to_rev": "Inventory/revenue", "llp": "Log labor productivity",
       "lit": "Log inventory turnover", "om": "Operating margin", "state_overall": "Overall state"}
# A1
s = pd.read_csv(O / "supplementary/summary_statistics.csv")
T.append(table("Summary statistics", "tab:a_summary", ["Sample", "Variable", "N", "Mean", "SD", "P25", "Median", "P75"],
     [[r["sample"], lab.get(r.variable, r.variable), f"{int(r.N):,}", f(r["mean"]), f(r.sd), f(r.p25), f(r["median"]), f(r.p75)] for _, r in s.iterrows()],
     "National public: 3,885 manufacturers, 2012--2023. Full statements: CNRDS, 2008--2023, winsorized at 1/99 within year. Shocks are standardized; $S^{peer}$ is not demeaned (industry--year effects absorb its mean)."))
# A2
b = pd.read_csv(O / "supplementary/balance_2012_2014.csv")
T.append(table("Pre-designation balance: 2012--2014 firm means", "tab:a_balance", ["Variable", "Eventually designated", "Never designated", "Std. difference"],
     [[v, f(r.designated_mean), f(r.never_mean), f(r.std_diff, 2)] for v, (_, r) in zip(["Size (log assets)", "Leverage", "Log asset turnover", "OCF/assets", "ROA", "Net margin", "SOE share"], b.iterrows())],
     f"{int(b.n_designated.iloc[0])} eventually designated and {int(b.n_never.iloc[0])} never-designated manufacturers with 2012--2014 data. Designated firms are much larger and more profitable before designation, which is why the design compares changes in sensitivity within firms and estimates the pre-existing sensitivity gap."))
# A3
d = pd.read_csv(O / "supplementary/designees_by_industry.csv").set_index("INDCD")
sh = pd.read_csv(O / "supplementary/listed_revenue_share_2017.csv").set_index("INDCD").listed_share
d["share"] = sh
d = d.sort_index()
T.append(table("Designated firms and listed firms' revenue share by industry", "tab:a_industry", ["CSRC industry", "Designated", "Firms", "Listed share of industry revenue, 2017"],
     [[j, int(r.designated), int(r.firms), f(r.share, 2)] for j, r in d.iterrows()],
     f"{int(d.designated.sum())} designated manufacturers in {int((d.designated>0).sum())} industries. Listed share: consolidated revenue of listed firms (CNRDS) over revenue of all above-scale enterprises (NBS, 2017). Consolidated revenue includes overseas and non-industrial sales, so the share is an upper bound.", size=r"\scriptsize"))
# A4 level event study
le = pd.read_csv(O / "level_event_study.csv")
BM = pd.read_csv(O / "supplementary/breakdown_mbar.csv").set_index(["sample", "outcome"])
rows = []
names = {"nm": "Net margin", "roa": "ROA", "lat": "Log asset turnover", "ocfa": "OCF/assets", "om_w": "Operating margin", "llp_w": "Log labor productivity", "lit_w": "Log inventory turnover", "lat_w": "Log asset turnover"}
for (smp, y), g in le.groupby(["sample", "outcome"], sort=False):
    gg = g.set_index("term")
    rm = lambda k: f"[{f(gg.loc[k,'ci_lo'])}, {f(gg.loc[k,'ci_hi'])}]"
    rows.append(["Public" if smp == "national_public" else "Full stmts.", names[y]] +
                [f(gg.loc[t, "est"]) for t in ["D_em3", "D_em2", "D_e0", "D_e1", "D_e2", "D_e3"]] +
                [f(gg.loc["joint_pre_p", "est"], 3), f"{f(gg.loc['post_avg_raw','est'])} ({f(gg.loc['post_avg_raw_se','est'])})",
                 f"{f(gg.loc['post_avg_trend_adj','est'])} ({f(gg.loc['post_avg_trend_adj','se'])})", rm("RM_0.5"), rm("RM_1.0"),
                 (lambda v: "--" if pd.isna(v) else f(v, 2))(BM.loc[(smp, y), "breakdown_Mbar"])])
T.append(table("Level event study: performance of designated firms relative to clean controls", "tab:a_level",
     ["Data", "Outcome", "$e=-3$", "$e=-2$", "$e=0$", "$e=1$", "$e=2$", "$e=3$", "Pre $p$", "Post avg. (s.e.)", "Trend-adj. (s.e.)", "$\\bar M=0.5$", "$\\bar M=1$", "Breakdown $\\bar M$"], rows,
     "Stacked design with firm$\\times$stack and industry--year$\\times$stack effects, $e=-1$ omitted, two-way clustered (firm, industry). Pre $p$: joint Wald test of $e=-3,-2$. Post avg.: mean of $e=0,\\dots,3$. Trend-adj.: post average after subtracting a linear trend fitted through $e=-3,\\dots,-1$ (delta-method s.e.). $\\bar M$ columns: 95\\% confidence sets under the relative-magnitudes restriction of \\citet{Rambachan2023}, allowing post-designation trend deviations up to $\\bar M$ times the largest pre-designation change (plug-in for the pre-period). Breakdown $\\bar M$: largest $\\bar M$ at which the set still excludes zero (0 if the raw interval already includes zero; -- if the post-designation average is negative).", size=r"\tiny"))
# A5 robustness
loo = pd.read_csv(O / "supplementary/leave_one_industry_out.csv"); ri = pd.read_csv(O / "supplementary/randomization_inference.csv")
tm = pd.read_csv(O / "supplementary/timing_shift.csv"); dh = pd.read_csv(O / "supplementary/drop_high_listed_share.csv")
eb = pd.read_csv(O / "national/national_entropy_balanced.csv"); nt = pd.read_csv(O / "national/national_triple_diff.csv")
rows = []
for S in ["S_nbs", "S_peer"]:
    for y in ["lat", "nm"]:
        base = nt[(nt.spec == "stacked") & (nt.shock == S) & (nt.outcome == y) & (nt.term == "PxS")].iloc[0]
        tw = nt[(nt.spec == "twfe") & (nt.shock == S) & (nt.outcome == y) & (nt.term == "PxS")].iloc[0]
        l = loo[(loo.shock == S) & (loo.outcome == y)].iloc[0]
        e1 = eb[(eb.shock == S) & (eb.outcome == y) & (eb.term == "PxS")]
        r_ = ri[(ri.shock == S) & (ri.outcome == y)]
        t_m, t_p = [tm[(tm["shift"] == k) & (tm.shock == S) & (tm.outcome == y)].theta.iloc[0] for k in (-1, 1)]
        dd = dh[(dh.shock == S) & (dh.outcome == y)].theta.iloc[0]
        ws = pd.read_csv(O / "supplementary/window_sensitivity.csv").query("shock == @S and outcome == @y").set_index("window").theta
        xm = pd.read_csv(O / "supplementary/excl_manual_matches.csv").query("shock == @S and outcome == @y and sample == 'excl_manual'").theta.iloc[0]
        es_imp = pd.read_csv(O / "supplementary/event_study_reconciliation.csv").query("shock == @S and outcome == @y").implied_post_minus_pre.iloc[0]
        rows.append([lab[S], lab[y], f(base.est), f(es_imp), f"{f(l.loo_min)}--{f(l.loo_max)}", f(r_.ri_p.iloc[0], 3) if len(r_) else "", f(t_m), f(t_p), f(ws["[-3,2]"]), f(ws["[-3,4]"]), f(xm), f(dd),
                     f(e1.est.iloc[0]) + (f" ({f(e1.p.iloc[0],2)})" if len(e1) else "") if len(e1) else "", f(tw.est)])
hdr = ["Specification"] + [f"{r[0]}: {r[1]}" for r in rows]
specs = ["Baseline", "Event study (implied)", "Leave one industry out", "RI $p$", "$g-1$", "$g+1$", "Window $[-3,2]$", "Window $[-3,4]$",
         "Excl.\\ manual matches", "Drop high-share", "Entropy bal.\\ ($p$)", "TWFE"]
tr = [[sp] + [r[i + 2] for r in rows] for i, sp in enumerate(specs)]
T.append(table("Robustness of the post-designation slope change $\\hat\\theta$", "tab:a_robust",
     hdr, tr,
     "Event study: average post- minus pre-designation coefficient of the sensitivity event study with level event-time effects (same sample, window and controls). RI $p$: randomization inference permuting the industry shock series across industries within each year (499 draws). $g\\pm1$: designation dated one year earlier or later. Window: event window of the stacked design (baseline $[-3,3]$). Excl.\\ manual matches: drops the 61 designated firms whose first designation rests only on a match accepted manually from a lower-ranked candidate (130 designated firms remain). Drop high-share: excludes C28, C36, C37 and C41, where listed firms account for more than 25\\% of industry revenue. Entropy balancing: two-way fixed-effects triple difference with control firms reweighted to the designated firms' 2012--2014 means of size, leverage and overall state ($p$ in parentheses).", size=r"\footnotesize"))
# A6 full statements national
cn = pd.read_csv(O / "csmar_national/csmar_national_triple_diff.csv")
rows = []
for y in ["state_overall", "llp", "lit", "lat", "om", "ocfa"]:
    r_ = []
    for S in ["S_nbs", "S_peer"]:
        x = cn[(cn["sample"] == "national") & (cn.shock == S) & (cn.outcome == y)].set_index("term")
        r_ += [f(x.loc["Post", "est"]), f"{f(x.loc['PxS','est'])} ({f(x.loc['PxS','se'])})", f(x.loc["PxS", "wcb_p"], 2), f(x.loc["PxS", "holm_p"], 2)]
    rows.append([lab[y]] + r_)
T.append(table("Full financial statements, all provinces (3,885 manufacturers, 191 designated)", "tab:a_fullnat",
     ["Outcome", "$\\hat\\beta$", "$\\hat\\theta$ (s.e.)", "WCB $p$", "Holm", "$\\hat\\beta$", "$\\hat\\theta$ (s.e.)", "WCB $p$", "Holm"], rows,
     "Columns 2--5: $S^{nbs}$; columns 6--9: $S^{peer}$. CNRDS statements, full control set. Same design as Table~5 of the paper without the geographic split.", size=r"\scriptsize"))
# A7 other shocks
ds = pd.read_csv(O / "national/national_dated_shocks.csv"); ts = pd.read_csv(O / "national/national_trade_shocks.csv")
rows = []
for y in ["state_overall", "lat", "ocfa", "roa", "nm"]:
    c = ds[(ds.shock == "S_covid") & (ds.outcome == y) & (ds.term == "EarlyxS")].iloc[0]
    lk = ds[(ds.shock == "S_lock") & (ds.outcome == y) & (ds.term == "EarlyxS")] if "S_lock" in ds.shock.unique() else pd.DataFrame()
    h = ts[(ts.spec == "stacked") & (ts.outcome == y) & (ts.term == "PxS")].iloc[0]
    rows.append([lab[y], f"{f(c.est)} ({f(c.se)})", f(c.wcb_p, 2), f"{f(h.est)} ({f(h.se)})", f(h.wcb_p, 2)])
T.append(table("COVID-19 (early vs late designees) and stacked design with the HS-based tariff shock", "tab:a_other",
     ["Outcome", "COVID: Early$\\times S$", "WCB $p$", "Stacked HS tariff: $\\hat\\theta$", "WCB $p$"], rows,
     "COVID: industry revenue shortfall in 2020 and 2022 relative to 2019; 138 early and 111 late designees, 2012--2021. HS tariff: stacked triple difference with $S^{tar}$ standardized."))
# A8 heterogeneity
he = pd.read_csv(O / "national/national_heterogeneity.csv"); he = he[he.term == "PxS"]
rows = [[r.group.replace("_", " "), r.level.replace("_", " "), int(r.n_designated), lab.get(r.outcome, r.outcome), f"{f(r.est)} ({f(r.se)})", f(r.p, 3)] for _, r in he[he.outcome.isin(["lat", "roa", "nm"])].iterrows()]
T.append(table("Heterogeneity in $\\hat\\theta$ under $S^{nbs}$ (exploratory, unadjusted)", "tab:a_het", ["Split", "Group", "Designated", "Outcome", "$\\hat\\theta$ (s.e.)", "$p$"], rows,
     "Analytic cluster $p$-values; not adjusted for the multiple subgroup comparisons.", size=r"\scriptsize"))
# A9 recovery
rc = pd.read_csv(O / "national/national_recovery.csv"); rc = rc[rc.term == "POSTSEV"]
T.append(table("Two-year recovery after top-quartile shock years", "tab:a_recovery", ["Shock", "Outcome", "Post$\\times$severe (s.e.)", "$p$"],
     [[lab.get(r.shock, r.shock), lab.get(r.outcome.replace("_rec", ""), r.outcome.replace("_rec", "").replace("_", " ")), f"{f(r.est)} ({f(r.se)})", f(r.p, 3)] for _, r in rc.iterrows()],
     "$Y_{t+1}-Y_{t-1}$ after years in the top quartile of the shock, stacked design."))
# A10 mechanisms
me = pd.read_csv(O / "csmar_national/csmar_national_mechanisms.csv"); ol = pd.read_csv(O / "supplementary/operating_leverage.csv")
rows = []
for smp, nm_ in [("national", "All provinces"), ("confirmatory_outside4", "Outside the four provinces"), ("discovery_4prov", "Four provinces")]:
    x = me[me["sample"] == smp]
    def g(o, t): r = x[(x.outcome == o) & (x.term == t)].iloc[0]; return f"{f(r.est)} ({f(r.se)})"
    rows.append([nm_, g("fixed_cost_share", "Post"), g("fixed_cost_share_dep", "Post"), g("inv_to_rev", "Post"), g("dlog_cost", "R_dec"), g("dlog_cost", "R_dec_recog"), g("dlog_cost", "R_dec_post")])
T.append(table("Cost mechanisms (full statements)", "tab:a_mech", ["Sample", "Fixed-cost share", "incl. depreciation", "Inventory/revenue", "Stickiness $R^{dec}$", "$R^{dec}\\times$Recog", "$R^{dec}\\times$Post"], rows,
     "Fixed-cost and inventory columns: level effect $\\hat\\beta$ in the stacked design. Stickiness: \\citet{Anderson2003} model of $\\Delta\\log$ cost on $\\Delta\\log$ revenue with decline interactions; a positive $R^{dec}\\times$Post means costs become less sticky after designation.", size=r"\scriptsize"))
o2 = ol.set_index(["outcome", "term"])
T.append(table("Operating-leverage elasticity and depreciation share (all provinces)", "tab:a_dol", ["Term", "Estimate (s.e.)", "$p$"],
     [["$\\Delta Rev/A$ (average profit elasticity)", f"{f(o2.loc[('d_op','d_rev'),'est'])} ({f(o2.loc[('d_op','d_rev'),'se'])})", f(o2.loc[('d_op','d_rev'),'p'],3)],
      ["$\\Delta Rev/A\\times$Recog (pre-existing)", f"{f(o2.loc[('d_op','dRev_R'),'est'])} ({f(o2.loc[('d_op','dRev_R'),'se'])})", f(o2.loc[('d_op','dRev_R'),'p'],3)],
      ["$\\Delta Rev/A\\times$Post (change after designation)", f"{f(o2.loc[('d_op','dRev_Post'),'est'])} ({f(o2.loc[('d_op','dRev_Post'),'se'])})", f(o2.loc[('d_op','dRev_Post'),'p'],3)],
      ["Depreciation share of costs: Post", f"{f(o2.loc[('dep_share','Post'),'est'],4)} ({f(o2.loc[('dep_share','Post'),'se'],4)})", f(o2.loc[('dep_share','Post'),'p'],3)]],
     "Change in operating profit over lagged assets regressed on the change in revenue over lagged assets (both winsorized at 1/99) in the stacked design. Under H2a the $\\Delta Rev/A\\times$Post coefficient would be positive (higher operating leverage); it is positive but insignificant, and depreciation does not rise as a share of costs."))
# A11 employees
v = json.load(open(O / "supplementary/employee_validation.json"))
T.append(table("Recovered versus reported employee counts", "tab:a_emp", ["Statistic", "Value"],
     [["Firm-years (firms)", f"{v['n_firm_years']:,} ({v['n_firms']})"], ["Median absolute percentage error", f"{100*v['median_abs_pct_error']:.2f}\\%"],
      ["Share within 10\\%", f"{100*v['share_within_10pct']:.1f}\\%"], ["Share within 25\\%", f"{100*v['share_within_25pct']:.1f}\\%"],
      ["Correlation of logs", f(v['corr_logs'], 3)], ["Mean log ratio", f(v['mean_log_ratio'], 4)]]
     + [[f"Labor-productivity $\\hat\\theta$ without extreme employee changes, {lab.get(r.shock)}", f"{f(r.theta)} ({f(r.se)}), WCB $p$ {f(r.wcb_p,2)}"] for _, r in pd.read_csv(O / "supplementary/employee_outlier_check.csv").query("outcome == 'llp'").iterrows()],
     "Last two rows: split sample outside the four provinces, dropping the 3.7\\% of firm-years with $|\\Delta\\log$ employees$|>0.5$. Recovered counts (CNRDS cash paid to employees plus change in payroll payable, divided by CNRDS average pay) against CSMAR-reported employees for firms in Zhejiang, Jiangsu, Shanghai and Anhui, 2006--2021."))
# A12 Monte Carlo (national panel, 500 replications, analytic and wild-cluster bootstrap inference)
mc = pd.read_csv(O / "supplementary/mc_national_summary.csv")
T.append(table("Monte Carlo on the national panel: bias, size and power of the stacked estimator", "tab:a_mc",
     ["Planted $\\theta$", "Replications", "Mean $\\hat\\theta$ (MC s.e.)", "SD of $\\hat\\theta$", "Mean s.e.", "Mean $\\hat\\delta$ (true $-0.027$)", "Rejection, analytic", "Rejection, WCB (MC s.e.)"],
     [[f"{r.theta:.3f}", int(r.reps), f"{r.mean_est:.4f} ({r.mc_se_mean:.4f})", f"{r.sd_est:.4f}", f"{r.mean_se:.4f}", f"{r.delta_mean:.4f}",
       f"{100*r.rej_analytic:.1f}\\%", f"{100*r.rej_wcb:.1f}\\% ({100*r.mc_se_rej_wcb:.1f})"] for _, r in mc.iterrows()],
     f"Actual 3,885 firms, designation dates and economy-wide shock $S^{{nbs}}$. Outcome $y=\\alpha_i+\\lambda_{{jt}}-0.027R_iS_{{jt}}+\\theta P_{{it}}S_{{jt}}+\\varepsilon$, $\\alpha_i\\sim N(0,0.4^2)$, $\\lambda_{{jt}}\\sim N(0,0.1^2)$, $\\varepsilon\\sim N(0,{mc.sigma.iloc[0]:.3f}^2)$ (residual SD of log asset turnover after firm and industry--year effects). $|b|=0.027$ is the average asset-turnover sensitivity. Rejection rates at 5\\%: analytic two-way clustered $t$-test and restricted wild-cluster bootstrap-$t$ clustered by industry (Webb weights, 999 draws). Random numbers: NumPy PCG64, seed $5000+r$ for replication $r$ (same seeds for every $\\theta$), bootstrap seed $r$. Python 3.13, NumPy, pandas, pyfixest 0.70. Code: src/mc\\_national\\_wcb.py; the four-province check in tests/test\\_simulation.py is retained as a unit test.", size=r"\scriptsize"))
# figure A1: held-out sensitivity event study
e = pd.read_csv(O / "csmar_national/csmar_national_event_study.csv")
e = e[(e["sample"] == "confirmatory_outside4")]; e["et"] = e.term.str.replace("RxS_e", "").str.replace("m", "-").astype(int)
fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6), sharex=True)
for ax, (y, t) in zip(axes, [("llp", "Log labor productivity"), ("lit", "Log inventory turnover"), ("om", "Operating margin")]):
    d_ = e[e.outcome == y]; d_ = pd.concat([d_, pd.DataFrame({"et": [-1], "est": [0.0], "se": [0.0]})]).sort_values("et")
    ax.errorbar(d_.et, d_.est, yerr=1.96 * d_.se, fmt="o", color="#257de0", ms=4.5, elinewidth=1.1, markeredgecolor="white")
    ax.axhline(0, color="#666666", lw=.8); ax.axvline(-.5, color="#e6e6e6", ls="--"); ax.set_title(t, fontsize=9, loc="left")
    ax.set_xticks(range(-3, 4)); ax.set_xlabel("Years relative to designation", fontsize=8)
    if y == "llp": ax.set_ylabel("Change in shock sensitivity\n(relative to $e=-1$)", fontsize=8)
    for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
fig.tight_layout(); fig.savefig(M / "figures/figA1_heldout_event_study.pdf")
# pre-existing gap and pre-period coefficients: equivalence and power
dp = pd.read_csv(O / "supplementary/delta_pretest.csv"); fw = pd.read_csv(O / "supplementary/fullwindow_pretrends.csv")
pn = {"delta": "$\\hat\\delta$ (pre-existing gap)", "RxS_em3": "$\\theta_{-3}$", "RxS_em2": "$\\theta_{-2}$"}
rows = [[lab[r.shock], lab[r.outcome], pn[r.param], f"{f(r.est)} ({f(r.se)})", f(r.tost_bound), f(r.tost_rel_b, 2), f"{100*r.power_vs_b:.0f}\\%"] for _, r in dp.iterrows()]
rows += [["$S^{nbs}$, cohorts 2017--2023", lab[r.outcome], "$\\theta_{-3}$ / $\\hat\\delta$", f"{f(r.em3)} ($p$ {f(r.em3_p,2)}) / {f(r.delta)} ({f(r.delta_se)})", "", "", ""] for _, r in fw.iterrows()]
T.append(table("Pre-existing sensitivity gap and pre-designation sensitivity coefficients: equivalence bounds and power", "tab:a_pretest",
     ["Shock", "Outcome", "Parameter", "Estimate (s.e.)", "TOST bound", "Bound$/|b|$", "Power at $|b|$"], rows,
     "National public data, stacked design. TOST bound: smallest symmetric bound at which two one-sided 5\\% tests establish equivalence. Power: probability that a two-sided 5\\% test rejects zero when the true value equals the average sensitivity $|b|$ of that outcome to that shock. Last rows: only the cohorts whose three pre-designation years all have $S^{nbs}$ data (2017, 2018, 2022, 2023; 137 designated firms); $S^{nbs}$ starts in 2014, so the 2015 cohort has one and the 2016 cohort two pre-designation years with shock data.", size=r"\scriptsize"))
# asymmetric slopes
am = pd.concat([pd.read_csv(O / "supplementary/asymmetric.csv"), pd.read_csv(O / "supplementary/asymmetric_peer_demeaned.csv")], ignore_index=True)
sl = {"S_nbs": "$S^{nbs}$ (year-demeaned)", "S_peer": "$S^{peer}$ (split at 0)", "S_peer (year-demeaned split)": "$S^{peer}$ (split at year mean)"}
rows = [[sl[r.shock], lab[r.outcome], f"{100*r.share_adverse:.0f}\\%", f"{f(r.PxSp_est)} ({f(r.PxSp_se)})", f(r.PxSp_wcb_p, 3), f"{f(r.PxSm_est)} ({f(r.PxSm_se)})", f(r.PxSm_wcb_p, 3)] for _, r in am.iterrows()]
T.append(table("Post-designation change in the response to adverse and favourable shocks (exploratory)", "tab:a_asym",
     ["Shock", "Outcome", "Adverse share", "$\\hat\\theta^{+}$ adverse (s.e.)", "WCB $p$", "$\\hat\\theta^{-}$ favourable (s.e.)", "WCB $p$"], rows,
     "Stacked triple difference with $S^{+}=\\max(S,0)$ and $S^{-}=\\min(S,0)$ entered separately in every interaction ($R_iS^{\\pm}$, $P_{it}S^{\\pm}$). Shocks are signed so that higher is worse, so $S^{+}$ covers relatively adverse and $S^{-}$ relatively favourable industry-years. A positive $\\hat\\theta^{+}$ means smaller losses in adverse years; a positive $\\hat\\theta^{-}$ means smaller gains in favourable years. Not adjusted for multiplicity.", size=r"\scriptsize"))
# further selection and specification checks
eb = pd.read_csv(O / "supplementary/entropy_stacked.csv"); ebw = pd.read_csv(O / "supplementary/entropy_stacked_wcb.csv")
gy = pd.read_csv(O / "supplementary/group_year_fe.csv"); cs = pd.read_csv(O / "supplementary/cross_shock_holm.csv")
rows = []
for S in ["S_nbs", "S_peer"]:
    for y in ["lat", "ocfa", "roa", "nm"]:
        e1 = eb[(eb.shock == S) & (eb.outcome == y)].set_index("spec")
        w = ebw[(ebw.shock == S) & (ebw.outcome == y)].iloc[0]; g = gy[(gy.shock == S) & (gy.outcome == y)].iloc[0]
        rows.append([lab[S], lab[y], f(e1.loc["stacked, full sample", "theta"]),
                     f"{f(e1.loc['stacked, 2012-14 sample', 'theta'])} [{f(e1.loc['stacked, 2012-14 sample', 'wcb_p'],2)}]",
                     f"{f(w.theta_eb)} [{f(w.wcb_p,2)}]", f"{f(g.theta_ryfe)} [{f(g.wcb_p,2)}]"])
T.append(table("Entropy balancing inside the stacked design and designated$\\times$year$\\times$stack effects", "tab:a_select",
     ["Shock", "Outcome", "Baseline", "2012--14 sample", "Entropy-weighted", "$R_i\\times$year$\\times$stack FE"], rows,
     "$\\hat\\theta$ with wild-cluster bootstrap $p$ in brackets (Webb weights, 4,999 draws; weighted partialling for the entropy-weighted column). 2012--14 sample: firms with 2012--2014 data on size, leverage and the overall state (1,576 firms). Entropy weights reweight never-designated firms to the designated firms' 2012--2014 means of these variables. The last column adds designated-group$\\times$year$\\times$stack fixed effects, which absorb any designated-group shock common to all industries in a year (and the level effect $P_{it}$).", size=r"\scriptsize"))
cs_rows = [[r.shock, lab[r.outcome], f(r.est), f(r.wcb_p, 3), f(r.holm_lat5, 3) if r.outcome == "lat" else "", f(r.holm_all20, 3)] for _, r in cs.iterrows()]
T.append(table("One multiplicity family across shocks (national public data)", "tab:a_crossholm",
     ["Shock (design)", "Outcome", "$\\hat\\theta$", "WCB $p$", "Holm, asset turnover across 5 shocks", "Holm, all 20 tests"], cs_rows,
     "Stacked designs: $\\hat\\theta$ on $P_{it}\\times S_{jt}$. COVID-19: early-versus-late designee contrast (Early$\\times S$) up to 2021. Holm adjustment applied to the wild-cluster bootstrap $p$-values.", size=r"\scriptsize"))
import json
AO = json.load(open(TPL / "appendix_order.json"))["order"]          # labels in order of first citation in the paper
T.append((TPL / "supp_trade_table.tex").read_text())
bylab = {re.search(r"\\label\{tab:a_(\w+)\}", t).group(1): t for t in T}
assert sorted(bylab) == sorted(AO), (sorted(bylab), sorted(AO))
GROUPS = [  # topic headings; each group is contiguous in citation order
    ("S1. Data and designation", "Supports Section 4: full-statement results for all provinces, validation of recovered employee counts, summary statistics, balance and the industry distribution of designees.", ["fullnat", "emp", "summary", "balance", "industry"]),
    ("S2. Robustness of the slope change and simulation", "Supports Sections 4.4, 5.9, 6.3 and 6.7: robustness of $\\hat\\theta$ and the Monte Carlo on the national panel.", ["robust", "mc"]),
    ("S3. Pre-trends, level effects and event studies", "Supports Sections 6.1--6.3: equivalence bounds and power for the pre-existing gap and pre-designation coefficients, the level event study, and the split-sample sensitivity event study (Figure A1).", ["pretest", "level"]),
    ("S4. Asymmetric slopes and cost mechanisms", "Supports Sections 6.4--6.5.", ["asym", "dol", "mech"]),
    ("S5. Selection, multiplicity and heterogeneity", "Supports Section 6.7.", ["select", "crossholm", "het", "recovery"]),
    ("S6. Dated trade and COVID-19 shocks", "Supports Sections 5.6 and 6.7. Full results of the early-versus-late comparison summarized in the paper.\n\n" + (TPL / "supp_dated_text.tex").read_text(), ["trade", "other"]),
]
assert [l for g in GROUPS for l in g[2]] == AO, "groups must follow citation order"
FIG_A1 = r"""\begin{figure}[!htbp]\centering\includegraphics[width=\textwidth]{figures/figA1_heldout_event_study.pdf}
\caption{Sensitivity event study in the split sample (outside the four provinces), economy-wide shock $S^{nbs}$, for the three outcomes available only in full statements: log labor productivity (left), log inventory turnover (centre) and operating margin, not winsorized (right). Change in the response to a one-standard-deviation adverse shock by year relative to designation, designated firms relative to clean controls, $e=-1$ normalized to zero; the specification includes designated$\times$event-time level effects. 95\% intervals, two-way clustered by firm and industry. Section 6.5 of the paper discusses the operating-margin coefficient at $e=-3$.}\end{figure}"""
parts = []
for title, guide, labs in GROUPS:
    parts.append(r"\FloatBarrier" "\n" + r"\section*{" + title + "}\n" + guide + "\n")
    parts += [bylab[l] for l in labs]
    if labs[-1] == "level":
        parts.append(FIG_A1)
import pandas as _pd
_w = _pd.read_csv(O / "supplementary/wing_weights.csv") if (O / "supplementary/wing_weights.csv").exists() else None
if _w is not None:
    _lab = {"lat": "Log asset turnover", "ocfa": "OCF/assets", "roa": "ROA", "nm": "Net margin"}
    _sh = {"S_nbs": "Economy-wide ($S^{nbs}$)", "S_peer": "Listed-peer ($S^{peer}$)"}
    _rows = []
    for (sh, y), g in _w.groupby(["shock", "outcome"], sort=False):
        u, w = g[g.weights == "none"].iloc[0], g[g.weights == "w_wing"].iloc[0]
        _rows.append([_sh[sh], _lab[y], f"{u.est:.4f}", f"{u.wcb_p:.3f}", f"{w.est:.4f}", f"{w.wcb_p:.3f}"])
    parts.append(r"\FloatBarrier" "\n" + r"\section*{S7. Stack weights}" + "\nSupports Section 6.7: the stacked estimates with the corrective sample weights of Wing et al. (2024).\n")
    parts.append(table("Stacked slope changes with and without corrective stack weights (national public data)", "tab:a_wing",
        ["Shock", "Outcome", "$\\hat\\theta$ unweighted", "WCB $p$", "$\\hat\\theta$ weighted", "WCB $p$"], _rows,
        "Stacked triple difference, Eq. (1), window $[g-3,g+3]$. Weighted: in stack $g$, designated firms have weight 1 and clean controls weight $(N^D_g/N^D)/(N^C_g/N^C)$, with firms counted per stack \\citep{Wing2024}. Wild-cluster bootstrap $p$ by industry, Webb weights, 4,999 draws. Produced by \\texttt{src/review11\\_wing\\_weights.py}.", size=r"\small"))
T = parts
doc = r"""\documentclass[11pt]{article}
\usepackage[margin=2.2cm]{geometry}\usepackage{booktabs,graphicx,amsmath,natbib,adjustbox,placeins,threeparttable}
\renewcommand{\thetable}{A\arabic{table}}\renewcommand{\thefigure}{A\arabic{figure}}
\title{Online Appendix: Does Intelligent-Manufacturing Designation Change How Firms Absorb External Shocks?}\date{}
\begin{document}\maketitle
This online appendix (the Supplement cited in the paper) reports every estimate that the paper mentions but does not tabulate, together with descriptive statistics, balance, inference checks and the validation of the estimator. Tables are numbered in the order in which the paper first cites them and are grouped into sections S1--S7 by topic; each section heading names the sections of the paper it supports. Notation follows the paper: $S^{dem}$, $S^{nbs}$ and $S^{peer}$ are the foreign-demand, economy-wide and listed-peer shocks; $\hat\beta$ is the level effect and $\hat\theta$ the change in shock sensitivity after designation; WCB $p$ is the restricted wild-cluster bootstrap $p$-value clustered by industry. All numbers are produced by the archived code (\texttt{src/}).
""" + "\n".join(T) + r"""
\begin{thebibliography}{3}
\bibitem[Rambachan and Roth(2023)]{Rambachan2023} Rambachan, A., Roth, J., 2023. A more credible approach to parallel trends. \textit{Review of Economic Studies} 90(5), 2555--2591.
\bibitem[Anderson et~al.(2003)]{Anderson2003} Anderson, M.C., Banker, R.D., Janakiraman, S.N., 2003. Are selling, general, and administrative costs ``sticky''? \textit{Journal of Accounting Research} 41(1), 47--63.
\bibitem[Wing et~al.(2024)]{Wing2024} Wing, C., Freedman, S.M., Hollingsworth, A., 2024. Stacked difference-in-differences. NBER Working Paper 32054. https://doi.org/10.3386/w32054
\end{thebibliography}
\end{document}
"""

# --- final wording of selected headings and table notes ---
FIX = [
 ("\\section*{S1. Data and designation}", "\\section*{S1. Data, samples and designation}"),
 ("Supports Section 4: full-statement results for all provinces,", "Supports Section 4: the national full-statement sample,"),
 ("\\caption{Full financial statements, all provinces (3,885 manufacturers, 191 designated)}",
  "\\caption{National full-statement sample: level effects and slope changes after designation (all provinces; 3,885 manufacturers, 191 designated)}"),
 ("Columns 2--5: $S^{nbs}$; columns 6--9: $S^{peer}$. CNRDS statements, full control set. Same design as Table~5 of the paper without the geographic split.",
  "Stacked triple difference as in Table~5 of the paper, without the geographic split; CNRDS statements, full control set. Columns 2--5: $S^{nbs}$; columns 6--9: $S^{peer}$."),
 ("Last two rows: split sample outside the four provinces, dropping the 3.7\\% of firm-years with $|\\Delta\\log$ employees$|>0.5$. Recovered counts (CNRDS cash paid to employees plus change in payroll payable, divided by CNRDS average pay) against CSMAR-reported employees for firms in Zhejiang, Jiangsu, Shanghai and Anhui, 2006--2021.",
  "Recovered counts (CNRDS cash paid to employees plus change in payroll payable, divided by CNRDS average pay) against CSMAR-reported employees for firms in Zhejiang, Jiangsu, Shanghai and Anhui, 2006--2021. Last two rows: split sample outside the four provinces, dropping the 3.7\\% of firm-years with $|\\Delta\\log$ employees$|>0.5$."),
 ("145 eventually designated and 1544 never-designated", "145 eventually designated and 1,544 never-designated"),
 ("national public &", "National public &"), ("full statements &", "Full statements &"),
 ("$R^{dec}\\times$Recog", "$R^{dec}\\times R_i$"),
 ("program & demo factory &", "Program & Demonstration factory &"), ("program & pilot &", "Program & Pilot &"),
 ("entity type & subsidiary or branch &", "Entity & Subsidiary or branch &"), ("entity type & listed parent &", "Entity & Listed parent &"),
 ("early & 2022-23 &", "Cohort & 2022--23 &"), ("early & 2015-16 &", "Cohort & 2015--16 &"), ("early & 2017-18 &", "Cohort & 2017--18 &"),
 ("soe & 1.0 &", "Ownership & State-owned &"), ("soe & 0.0 &", "Ownership & Non-state &"),
 ("2012--2021. Coefficient on Early$\\times S$.}", "2012--2021; coefficient on Early$\\times S$}"),
]
for a, b_ in FIX:
    assert a in doc, a[:60]
    doc = doc.replace(a, b_)
(M / "online_appendix.tex").write_text(doc); print("appendix tables:", len(T))
