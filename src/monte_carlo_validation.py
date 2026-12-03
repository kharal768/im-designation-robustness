"""Monte Carlo validation of the estimator on the national panel (Section 5.9; Table A7).

Uses the actual 3,885 firms, designation dates and economy-wide shock S_nbs.
Outcome y = a_i + l_jt + delta * R_i * S_jt + theta * P_it * S_jt + e,
e ~ N(0, sigma), sigma = residual SD of log asset turnover after firm and
industry-year effects; a_i ~ N(0, 0.4), l_jt ~ N(0, 0.1).
delta = -0.027 (a planted pre-existing gap of the size of |b|).
theta in {0, |b|, 2|b|}, |b| = 0.027.
For each replication: stacked estimate of theta and delta, analytic two-way
clustered p, and restricted wild-cluster bootstrap p (Webb weights, 999 draws).
Random number generator: numpy PCG64 (default_rng), seed = 5000 + replication
(same seeds across theta values); bootstrap weights seed = replication.

  python -I src/monte_carlo_validation.py <national_panel.parquet> <out_prefix> [reps]

Outputs: <out_prefix>_draws.csv and <out_prefix>_summary.csv
(normally outputs/supplementary/mc_national_*)."""
import sys, pathlib, warnings, time
warnings.filterwarnings("ignore")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, pandas as pd, pyfixest as pf
from estimators import stacked_triple_diff, wild_cluster_p

panel, prefix = sys.argv[1:3]; reps = int(sys.argv[3]) if len(sys.argv) > 3 else 500
C2 = ["size_lag", "lev_lag"]
d = pd.read_parquet(panel)
d = d[d.S_nbs.notna() & d.lat.notna() & d.size_lag.notna() & d.lev_lag.notna()].copy()
sigma = float(np.std(pf.feols("lat ~ 1 | Stkcd + INDCD^year", data=d).resid()))
firms = d.Stkcd.unique(); cells = d[["INDCD", "year"]].drop_duplicates()
DELTA, B = -0.027, 0.027
draws = []
t0 = time.time()
for theta in (0.0, B, 2 * B):
    for k in range(reps):
        rng = np.random.default_rng(5000 + k)
        a = pd.Series(rng.normal(0, 0.4, len(firms)), index=firms)
        l = cells.assign(l=rng.normal(0, 0.1, len(cells)))
        x = d.merge(l, on=["INDCD", "year"])
        x["ysim"] = (x.Stkcd.map(a) + x.l + DELTA * x.Recog * x.S_nbs + theta * x.Post * x.S_nbs
                     + rng.normal(0, sigma, len(x)))
        _, t, used = stacked_triple_diff(x, "ysim", "S_nbs", controls=C2)
        t = t.set_index("term")
        p_w, _ = wild_cluster_p(used, "ysim", "PxS", ["RxS", "Post"], fe="firm_stack + iy_stack",
                                controls=C2, reps=999, seed=k)
        draws.append({"theta": theta, "rep": k, "est": t.loc["PxS", "est"], "se": t.loc["PxS", "se"],
                      "p_analytic": t.loc["PxS", "p"], "p_wcb": p_w, "delta_est": t.loc["RxS", "est"]})
        if k % 50 == 0:
            print(theta, k, round(time.time() - t0), flush=True)
dr = pd.DataFrame(draws); dr.to_csv(f"{prefix}_draws.csv", index=False)
s = dr.groupby("theta").agg(reps=("est", "size"), mean_est=("est", "mean"), sd_est=("est", "std"),
                            mean_se=("se", "mean"), delta_mean=("delta_est", "mean"),
                            rej_analytic=("p_analytic", lambda p: (p < 0.05).mean()),
                            rej_wcb=("p_wcb", lambda p: (p < 0.05).mean())).reset_index()
s["mc_se_mean"] = s.sd_est / np.sqrt(s.reps)
s["mc_se_rej_wcb"] = np.sqrt(s.rej_wcb * (1 - s.rej_wcb) / s.reps)
s["sigma"] = sigma
s.to_csv(f"{prefix}_summary.csv", index=False); print(s.round(4).to_string())
