"""Pooled stacked estimate by event window (Section 6.3; Table A6).

  python -I src/window_sensitivity.py <national_panel.parquet> <out_dir>

Output: window_sensitivity.csv (normally in outputs/supplementary)."""
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import pandas as pd
from estimators import stacked_triple_diff
nat = pd.read_parquet(sys.argv[1]); rows = []
for w in [(-3, 2), (-3, 3), (-3, 4), (-2, 3)]:
    for S, y in [(S, y) for S in ["S_peer", "S_nbs"] for y in ["lat", "nm"]]:
        _, t, _ = stacked_triple_diff(nat, y, S, window=w, controls=["size_lag", "lev_lag"])
        t = t.set_index("term")
        rows.append({"window": f"[{w[0]},{w[1]}]", "shock": S, "outcome": y, "theta": t.loc["PxS", "est"], "se": t.loc["PxS", "se"]})
r = pd.DataFrame(rows); r.to_csv(pathlib.Path(sys.argv[2]) / "window_sensitivity.csv", index=False); print(r.round(4))
