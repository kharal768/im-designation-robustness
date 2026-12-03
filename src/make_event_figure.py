"""Figure 2: sensitivity event study (R x S x event time) for log asset turnover
and net margin under the economy-wide (NBS) and listed-peer shocks. 95% CIs.

  python -I src/make_event_figure.py outputs/national/national_event_study.csv paper/figures/fig2_sensitivity_event_study.png

Writes the .png and a .pdf with the same stem."""
import sys, pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
e = pd.read_csv(sys.argv[1]); out = sys.argv[2]
e["et"] = e.term.str.replace("RxS_e", "").str.replace("m", "-").astype(int)
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
SER = {"S_nbs": ("#257de0", "o", "Economy-wide shock (NBS)", -0.08),
       "S_peer": ("#f47230", "s", "Listed-peer shock", 0.08)}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": TXT2,
                     "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2})
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharex=True)
for ax, (y, title) in zip(axes, [("lat", "Log asset turnover"), ("nm", "Net margin")]):
    for s, (col, mk, lab, dx) in SER.items():
        d = e[(e.outcome == y) & (e.shock == s)].copy()
        d = pd.concat([d, pd.DataFrame({"et": [-1], "est": [0.0], "se": [0.0]})]).sort_values("et")
        ax.errorbar(d.et + dx, d.est, yerr=1.96 * d.se, fmt=mk, color=col, ms=5,
                    elinewidth=1.2, capsize=0, markeredgecolor="white", markeredgewidth=0.8, label=lab)
    ax.axhline(0, color=TXT2, lw=0.8); ax.axvline(-0.5, color=GRID, lw=1, ls="--")
    ax.set_title(title, color=TXT, fontsize=10, loc="left")
    ax.set_xticks(range(-3, 4)); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
    ax.set_xlabel("Years relative to designation")
axes[0].set_ylabel("Change in shock sensitivity\n(relative to $e=-1$)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(out, dpi=300); fig.savefig(out.replace(".png", ".pdf"))
print("saved", out)
