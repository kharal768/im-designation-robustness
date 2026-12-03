"""Figure 1: level event study (designated vs clean controls, e = -1 normalized
to zero) for net margin and ROA (public national data) and winsorized operating
margin (full statements). 95% CIs, two-way clustered.

  python -I src/make_level_figure.py outputs/level_event_study.csv paper/figures/fig1_level_event_study.png

Writes the .png and a .pdf with the same stem."""
import sys, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
e = pd.read_csv(sys.argv[1]); out = sys.argv[2]
e = e[e.term.str.startswith("D_e")].copy()
e["et"] = e.term.str.replace("D_e", "").str.replace("m", "-").astype(int)
TXT, TXT2, GRID, COL = "#191919", "#666666", "#e6e6e6", "#257de0"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": TXT2,
                     "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2})
panels = [("national_public", "nm", "Net margin"), ("national_public", "roa", "ROA"),
          ("cnrds_national", "om_w", "Operating margin\n(full statements)")]
fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.8), sharex=True)
for ax, (smp, y, title) in zip(axes, panels):
    d = e[(e["sample"] == smp) & (e.outcome == y)]
    d = pd.concat([d, pd.DataFrame({"et": [-1], "est": [0.0], "se": [0.0]})]).sort_values("et")
    ax.errorbar(d.et, d.est, yerr=1.96 * d.se, fmt="o", color=COL, ms=5, elinewidth=1.2, capsize=0,
                markeredgecolor="white", markeredgewidth=0.8)
    ax.axhline(0, color=TXT2, lw=0.8); ax.axvline(-0.5, color=GRID, lw=1, ls="--")
    ax.set_title(title, color=TXT, fontsize=8.5, loc="left")
    ax.set_xticks(range(-3, 4)); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
    ax.set_xlabel("Years relative to designation")
axes[0].set_ylabel("Difference from $e=-1$")
fig.tight_layout(); fig.savefig(out, dpi=300); fig.savefig(out.replace(".png", ".pdf")); print("saved", out)
