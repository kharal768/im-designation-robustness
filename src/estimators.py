"""Estimators used throughout the analysis.

Main estimand (theta): the change in a firm's sensitivity to an external
adverse shock S after designation, net of any pre-existing difference in
sensitivity between eventually designated and other firms (delta):

  Y_it = a_i + l_jt + delta (R_i x S_jt) + beta P_it
         + theta (P_it x S_jt) + g'X_{i,t-1} + e_it      (Eq. 1 of the paper)

delta absorbs selection on sensitivity; theta is identified from the
within-firm change in sensitivity around designation. The module provides the
two-way fixed-effects and stacked triple differences, the sensitivity and level
event studies, the restricted wild-cluster bootstrap (Webb weights), TOST
equivalence bounds, entropy balancing, Benjamini-Hochberg and Holm adjustment,
recovery outcomes and the early-versus-late designee comparison.
Imported by the analysis scripts; produces no output on its own."""
import itertools
import numpy as np
import pandas as pd
import pyfixest as pf
from scipy import stats, optimize

CONTROLS = ["lev_lag", "current_ratio_lag", "capex_int_lag", "fixed_int_lag", "size_lag"]


def _clean(df, cols):
    return df[cols].replace([np.inf, -np.inf], np.nan).dropna().copy()


def _tidy(fit, terms, label=None):
    tt = fit.tidy()
    missing = [x for x in terms if x not in tt.index]
    if missing:
        print(f"[warn] {label}: terms dropped (collinear/no variation): {missing}")
    t = tt.reindex(terms).copy()
    t.columns = ["est", "se", "t", "p", "ci_lo", "ci_hi"]
    t["N"] = fit._N
    t["outcome"] = label
    t.index.name = "term"
    return t.reset_index()


# --------------------------------------------------------------------- basic
def fe_ols(df, y, terms, fe="Stkcd + industry_year", vcov=None, controls=CONTROLS,
           weights=None, extra_cols=()):
    """Generic high-dimensional FE OLS. Default vcov: two-way firm + industry."""
    vcov = vcov or {"CRV1": "Stkcd+INDCD"}
    cols = [y] + list(terms) + list(controls) + ["Stkcd", "INDCD", "industry_year"] \
        + list(extra_cols) + ([weights] if weights else [])
    fe_cols = [c.strip() for c in fe.split("+")]
    cols += [c for c in fe_cols if c not in cols]
    d = _clean(df, list(dict.fromkeys(cols)))
    fml = f"{y} ~ {' + '.join(list(terms) + list(controls))} | {fe}"
    fit = pf.feols(fml, data=d, vcov=vcov, weights=weights)
    return fit, d


# ------------------------------------------------------------ triple difference
def triple_diff(df, y, shock, **kw):
    d = df.copy()
    d["RxS"] = d.Recog * d[shock]
    d["PxS"] = d.Post * d[shock]
    terms = ["RxS", "Post", "PxS"]
    # firm-level shocks are not absorbed by industry-year FE
    if d.groupby("industry_year")[shock].nunique().max() > 1:
        terms = [shock] + terms
    fit, used = fe_ols(d, y, terms, **kw)
    return fit, _tidy(fit, ["RxS", "Post", "PxS"], y), used


# ------------------------------------------------------- stacked triple diff
def build_stack(df, window=(-3, 3), controls="never_notyet"):
    """Cengiz et al. (2019)-style stacking: one sub-experiment per cohort g
    with clean controls (never recognized, plus not-yet-recognized firms whose
    cohort lies beyond the window). Avoids already-treated comparisons that
    bias two-way FE with staggered timing."""
    stacks = []
    last = df.year.max()
    for g in sorted(c for c in df.cohort.unique() if 0 < c <= last):
        lo, hi = g + window[0], g + window[1]
        sub = df[df.year.between(lo, hi)]
        treated = sub.cohort == g
        clean = (sub.cohort == 0) if controls == "never" else \
            ((sub.cohort == 0) | (sub.cohort > hi))
        s = sub[treated | clean].copy()
        s["stack"] = g
        s["Recog"] = (s.cohort == g).astype(int)
        s["Post"] = ((s.Recog == 1) & (s.year >= g)).astype(int)
        s["event_time"] = np.where(s.Recog == 1, s.year - g, np.nan)
        stacks.append(s)
    st = pd.concat(stacks, ignore_index=True)
    st["firm_stack"] = st["Stkcd"] + "_" + st["stack"].astype(str)
    st["iy_stack"] = st["industry_year"] + "_" + st["stack"].astype(str)
    return st


def stacked_triple_diff(df, y, shock, window=(-3, 3), **kw):
    st = build_stack(df, window)
    st["RxS"] = st.Recog * st[shock]
    st["PxS"] = st.Post * st[shock]
    fit, used = fe_ols(st, y, ["RxS", "Post", "PxS"], fe="firm_stack + iy_stack",
                       extra_cols=["firm_stack", "iy_stack"], **kw)
    return fit, _tidy(fit, ["RxS", "Post", "PxS"], y), used


def stacked_sensitivity_event_study(df, y, shock, window=(-3, 3), ref=-1, controls=CONTROLS):
    """Recog x S x event-time dummies: does sensitivity change only after
    recognition (pre-period coefficients ~ 0 relative to ref)?"""
    st = build_stack(df, window)
    terms = []
    for e in range(window[0], window[1] + 1):
        if e == ref:
            continue
        nm = f"RxS_e{e}".replace("-", "m")
        st[nm] = ((st.event_time == e) & (st.Recog == 1)).astype(int) * st[shock]
        terms.append(nm)
    # level event-time dummies: without them, post-designation level changes load
    # onto the sensitivity terms. The specification is then the
    # event-time analogue of the pooled model (RxS, Post, PxS).
    lev = []
    for e in range(window[0], window[1] + 1):
        if e == ref:
            continue
        nm = f"L_e{e}".replace("-", "m")
        st[nm] = ((st.event_time == e) & (st.Recog == 1)).astype(int)
        lev.append(nm)
    st["RxS"] = st.Recog * st[shock]   # level of class sensitivity (ref period)
    fit, _ = fe_ols(st, y, ["RxS"] + terms + lev, fe="firm_stack + iy_stack",
                    extra_cols=["firm_stack", "iy_stack"], controls=controls)
    return _tidy(fit, terms, y)


# ------------------------------------------------------------- inference add-ons
def wild_cluster_p(df, y, target, others, fe="Stkcd + industry_year", cluster="INDCD",
                   controls=CONTROLS, reps=9999, seed=1, enumerate_max=16, weights=None):
    """Restricted wild-cluster bootstrap-t (WCR) for one coefficient after FWL
    partialling of FE, controls and the other regressors. Rademacher weights,
    full enumeration when G <= enumerate_max, else Webb 6-point weights.
    Returns (p_value, G)."""
    cols = list(dict.fromkeys([y, target] + list(others) + list(controls) +
                              [c.strip() for c in fe.split("+")] + [cluster] + ([weights] if weights else [])))
    d = _clean(df, cols)
    rhs = " + ".join(list(others) + list(controls)) or "1"
    ry = pf.feols(f"{y} ~ {rhs} | {fe}", data=d, vcov="iid", fixef_rm="none", weights=weights).resid()
    rx = pf.feols(f"{target} ~ {rhs} | {fe}", data=d, vcov="iid", fixef_rm="none", weights=weights).resid()
    if weights:  # weighted FWL: transform residuals so the unweighted formulas below give WLS
        sw = np.sqrt(d[weights].to_numpy(float)); ry = ry * sw; rx = rx * sw
    gid = pd.factorize(d[cluster])[0]
    G = gid.max() + 1
    xx = rx @ rx

    def tstat(yv):
        b = (rx @ yv) / xx
        e = yv - b * rx
        sg = np.bincount(gid, weights=rx * e, minlength=G)
        se = np.sqrt(G / (G - 1) * (sg ** 2).sum()) / xx
        return b / se

    t0 = tstat(ry)
    if G <= enumerate_max:
        W = np.array(list(itertools.product([-1.0, 1.0], repeat=G)))
    else:
        rng = np.random.default_rng(seed)
        webb = np.array([-np.sqrt(1.5), -1, -np.sqrt(.5), np.sqrt(.5), 1, np.sqrt(1.5)])
        W = rng.choice(webb, size=(reps, G))
    tb = np.array([tstat(ry * w[gid]) for w in W])
    return float(np.mean(np.abs(tb) >= abs(t0))), int(G)


def tost(est, se, bound, alpha=0.05):
    """Two one-sided tests for |theta| < bound. Returns p-value for
    equivalence and the smallest bound at which equivalence holds."""
    z = stats.norm.ppf(1 - alpha)
    p = max(stats.norm.sf((est + bound) / se), stats.norm.cdf((est - bound) / se))
    return p, abs(est) + z * se


def entropy_balance(df, treat_col, covs, max_iter=500):
    """Hainmueller (2012) entropy balancing: control weights matching treated
    first moments of covs. Returns weights (treated = 1)."""
    X = df[covs].to_numpy(float)
    t = df[treat_col].to_numpy(bool)
    mu = X[t].mean(0)
    Xc = X[~t] - mu
    Xc = Xc / (Xc.std(0) + 1e-12)

    def dual(lam):
        w = np.exp(-Xc @ lam)
        return np.log(w.sum()), -(Xc.T @ w) / w.sum()

    res = optimize.minimize(dual, np.zeros(len(covs)), jac=True, method="BFGS",
                            options={"maxiter": max_iter})
    w = np.exp(-Xc @ res.x)
    w = w / w.sum() * (~t).sum()
    out = np.ones(len(df))
    out[~t] = w
    return pd.Series(out, index=df.index), res.success


def bh_holm(pvals):
    p = np.asarray(pvals, float)
    m = len(p)
    o = np.argsort(p)
    bh = np.empty(m)
    bh[o] = np.minimum.accumulate((p[o] * m / np.arange(1, m + 1))[::-1])[::-1]
    holm = np.empty(m)
    holm[o] = np.maximum.accumulate(np.minimum(1, p[o] * (m - np.arange(m))))
    return np.minimum(bh, 1), holm


# ------------------------------------------------------------------- recovery
def add_recovery_outcomes(df, ycols, shock, q=0.75):
    """Severe year = top quartile of the shock within industry (higher = worse).
    Adds y_rec = Y_{t+1} - Y_{t-1} (consecutive years only) and Severe."""
    d = df.sort_values(["Stkcd", "year"]).copy()
    g = d.groupby("Stkcd")
    consec = (g.year.shift(-1) - g.year.shift(1)) == 2
    for y in ycols:
        d[y + "_rec"] = (g[y].shift(-1) - g[y].shift(1)).where(consec)
    cut = d.groupby("INDCD")[shock].transform(lambda s: s.quantile(q))
    d["Severe"] = (d[shock] >= cut).astype(float).where(d[shock].notna())
    return d


def recovery_triple_diff(df, y, shock, controls=CONTROLS):
    """Change in post-shock recovery after designation:
    Y_{t+1}-Y_{t-1} on Recog x Severe, Post, Post x Severe (stacked)."""
    d = add_recovery_outcomes(df, [y], shock)
    d["RECSEV"], d["POSTSEV"] = d.Recog * d.Severe, d.Post * d.Severe
    st = build_stack(d)
    st["RECSEV"], st["POSTSEV"] = st.Recog * st.Severe, st.Post * st.Severe
    fit, used = fe_ols(st, y + "_rec", ["RECSEV", "Post", "POSTSEV"],
                       fe="firm_stack + iy_stack", extra_cols=["firm_stack", "iy_stack"],
                       controls=controls)
    return _tidy(fit, ["RECSEV", "Post", "POSTSEV"], y + "_rec")


# -------------------------------------------------------------- heterogeneity
def heterogeneity(df, y, shock, group_col, controls=CONTROLS):
    """Stacked triple diff with designated firms restricted to each level of
    group_col (e.g. entity_type parent/subsidiary, list_type, soe). Controls
    are always the full clean-control set."""
    out = []
    for lev in df.loc[df.Recog == 1, group_col].dropna().unique():
        keep = (df.Recog == 0) | (df[group_col] == lev)
        sub = df[keep]
        if sub.loc[sub.Recog == 1, "Stkcd"].nunique() < 5:
            continue
        _, t, _ = stacked_triple_diff(sub, y, shock, controls=controls)
        t["group"], t["level"] = group_col, lev
        t["n_designated"] = sub.loc[sub.Recog == 1, "Stkcd"].nunique()
        out.append(t)
    return pd.concat(out) if out else pd.DataFrame()


# ------------------------------------------------------------ cost stickiness
def cost_stickiness_change(df):
    """ABJ (2003) model with designation interactions, stacked:
    dlog_cost = b1 dlog_rev + b2 dlog_rev*Dec + b3 dlog_rev*Post + b4 dlog_rev*Dec*Post + ...
    b2 < 0 = sticky costs; b4 > 0 = designation reduces stickiness (more cost
    flexibility in downturns, Jia et al. 2023), b3 > 0 = higher elasticity."""
    st = build_stack(df)
    st["R_dec"] = st.dlog_rev * st.rev_dec
    st["R_post"] = st.dlog_rev * st.Post
    st["R_dec_post"] = st.R_dec * st.Post
    st["R_recog"] = st.dlog_rev * st.Recog
    st["R_dec_recog"] = st.R_dec * st.Recog
    terms = ["dlog_rev", "R_dec", "R_recog", "R_dec_recog", "R_post", "R_dec_post", "Post"]
    fit, _ = fe_ols(st, "dlog_cost", terms, fe="firm_stack + iy_stack",
                    extra_cols=["firm_stack", "iy_stack"])
    return _tidy(fit, terms, "dlog_cost")


# ------------------------------------------- shock-event test by designation status
def designation_status_shock(df, y, shock, last_year, early_col="early_desig",
                             late_col="late_desig", controls=CONTROLS, firm_level=False):
    """For a dated shock (tariffs 2018-, COVID 2020): compare firms ALREADY
    designated when the shock hit (early) with firms designated only AFTER it
    (late = future designees). Both groups were selected by MIIT, so
    theta = (early - late) response isolates holding the designation from the
    type of firm that gets designated. Sample ends at last_year, before the
    late group is designated.
      Y = a_i + l_jt + b1 (AnyDesig x S) + theta (Early x S) [+ S if firm-level]
    theta > 0: designated firms respond less adversely than future designees."""
    d = df[df.year <= last_year].copy()
    d["AnyxS"] = (d[early_col] + d[late_col]).clip(upper=1) * d[shock]
    d["EarlyxS"] = d[early_col] * d[shock]
    terms = ["AnyxS", "EarlyxS"] + ([shock] if firm_level else [])
    fit, used = fe_ols(d, y, terms, controls=controls)
    t = _tidy(fit, ["AnyxS", "EarlyxS"], y)
    others = ["AnyxS"] + ([shock] if firm_level else [])
    p, G = wild_cluster_p(used, y, "EarlyxS", others, controls=controls, reps=4999)
    t.loc[t.term == "EarlyxS", "wcb_p"] = p
    t["n_early"] = int(d.loc[d[early_col] == 1, "Stkcd"].nunique())
    t["n_late"] = int(d.loc[d[late_col] == 1, "Stkcd"].nunique())
    return t
