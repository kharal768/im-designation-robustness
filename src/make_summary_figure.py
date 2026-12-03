"""Figure 3: slope change relative to the average sensitivity, theta/|b| with
95% intervals, by shock and outcome (national public data).

  python -I src/make_summary_figure.py

Reads outputs/supplementary/baseline_b.csv, outputs/national/national_triple_diff.csv
and outputs/baci/baci_demand_triple_diff.csv; writes
paper/figures/fig3_summary_theta_rel.pdf."""
import pathlib
import pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = pathlib.Path(__file__).resolve().parents[1]; O = R / "outputs"
b = pd.read_csv(O / "supplementary/baseline_b.csv")
td = pd.read_csv(O / "national/national_triple_diff.csv").query("spec == 'stacked' and term == 'PxS'")
tb = pd.read_csv(O / "baci/baci_demand_triple_diff.csv").query("sample == 'public_national' and term == 'PxS'").assign(shock="S_demand")
t = pd.concat([td, tb])[["shock", "outcome", "est", "se"]]
d = b.merge(t, on=["shock", "outcome"])
d["r"] = d.est / d.b.abs(); d["lo"] = (d.est - 1.96 * d.se) / d.b.abs(); d["hi"] = (d.est + 1.96 * d.se) / d.b.abs()
outs = [("state_overall", "Overall state"), ("lat", "Log asset turnover"), ("ocfa", "OCF/assets"), ("roa", "ROA"), ("nm", "Net margin")]
shocks = [("S_demand", "Foreign demand $S^{dem}$ (pre-specified)", "#1a9e77", "D"),
          ("S_nbs", "Economy-wide $S^{nbs}$", "#257de0", "o"),
          ("S_peer", "Listed peer $S^{peer}$ (endogenous)", "#f47230", "s")]
fig, ax = plt.subplots(figsize=(7.2, 3.6))
for k, (S, lab, col, mk) in enumerate(shocks):
    for i, (y, _) in enumerate(outs):
        r = d[(d.shock == S) & (d.outcome == y)]
        if not len(r): continue
        r = r.iloc[0]; yy = i + (k - 1) * 0.24
        ax.plot([r.lo, r.hi], [yy, yy], color=col, lw=1.6, solid_capstyle="round")
        ax.plot(r.r, yy, mk, color=col, ms=5.5, markeredgecolor="white", label=lab if i == 0 else None)
ax.axvline(0, color="#666666", lw=0.8); ax.axvline(1, color="#bbbbbb", lw=0.8, ls="--")

ax.set_ylim(len(outs) - 0.5, -0.5); ax.set_yticks(range(len(outs))); ax.set_yticklabels([o[1] for o in outs], fontsize=8.5)
ax.set_xlim(-6.5, 6.5)
ax.set_xlabel(r"Post-designation slope change relative to average sensitivity, $\hat\theta/|b|$ (95% interval)", fontsize=8.5)
for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
ax.grid(axis="x", color="#eeeeee", lw=0.6); ax.set_axisbelow(True)
ax.legend(fontsize=7.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handletextpad=0.3, columnspacing=1.2)
fig.tight_layout(); (R / "paper/figures").mkdir(parents=True, exist_ok=True); fig.savefig(R / "paper/figures/fig3_summary_theta_rel.pdf")
print(d[["shock", "outcome", "r", "lo", "hi"]].round(2).to_string())
