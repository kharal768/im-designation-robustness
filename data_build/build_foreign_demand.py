"""Annual foreign-demand shift-share shock S_dem from CEPII BACI (HS12) (Section 4.4).

  python -I data_build/build_foreign_demand.py path/to/BACI_HS12_V2025xx.zip

Requires the BACI HS 2012 file (all years; free registration at
https://www.cepii.fr/CEPII/en/bdd_modele/bdd_modele_item.asp?id=37; do not
unzip) and data_build/hs12_to_csrc.csv in the working directory. Takes 10-30
minutes and about 4 GB of memory. Writes foreign_demand_baci.csv (about 400 rows).

Definition:
  w_{dh,j} = China's 2012 exports of HS6 product h to destination d,
             as a share of industry j's 2012 exports (h mapped to j);
  g_{dh,t} = growth of d's imports of h from all origins except China,
             (M_t - M_{t-1}) / (0.5 (M_t + M_{t-1}))   (bounded in [-2, 2]);
  fd_jt    = sum_{d,h in j} w_{dh,j} g_{dh,t};   S_dem = -fd (standardized later).
Shares are fixed in 2012, before the first designations (2015).
China itself (BACI code 156) is excluded as exporter and as destination."""
import sys, zipfile, re, pathlib
import pandas as pd

CHN = 156


def year_files(z):
    out = {}
    for n in z.namelist():
        m = re.search(r"_Y(\d{4})_", n)
        if m and n.endswith(".csv"):
            out[int(m.group(1))] = n
    return dict(sorted(out.items()))


def read_year(z, name):
    d = pd.read_csv(z.open(name), usecols=["t", "i", "j", "k", "v"],
                    dtype={"t": "int16", "i": "int32", "j": "int32", "k": "string", "v": "float64"})
    d["k"] = d.k.str.zfill(6)
    return d


def main(path):
    here = pathlib.Path(__file__).resolve().parent
    hs = pd.read_csv(here / "hs12_to_csrc.csv", dtype=str)
    z = zipfile.ZipFile(path)
    files = year_files(z)
    print("years in archive:", list(files))
    base = read_year(z, files[2012])
    w = base[(base.i == CHN) & (base.j != CHN)].groupby(["j", "k"], as_index=False).v.sum()
    w = w.merge(hs, left_on="k", right_on="hs6")
    w["w"] = w.v / w.groupby("INDCD").v.transform("sum")
    keys = w[["j", "k"]]
    print("China 2012 exports mapped:", round(w.v.sum() / base[base.i == CHN].v.sum(), 3))

    prev, rows = None, []
    for t, name in files.items():
        d = read_year(z, name)
        m = d[(d.i != CHN) & (d.j != CHN)].groupby(["j", "k"], as_index=False).v.sum()
        m = keys.merge(m, on=["j", "k"], how="left").fillna({"v": 0.0}).rename(columns={"v": f"M{t}"})
        if prev is not None:
            g = prev.merge(m, on=["j", "k"])
            a, b = g[f"M{t-1}"], g[f"M{t}"]
            g["g"] = ((b - a) / (0.5 * (a + b))).where((a + b) > 0, 0.0)
            g = g.merge(w[["j", "k", "INDCD", "w"]], on=["j", "k"])
            agg = (g.w * g.g).groupby(g.INDCD).sum()
            rows += [{"INDCD": j, "year": t, "fd_growth": v} for j, v in agg.items()]
            print(t, "done", flush=True)
        prev = m
    out = pd.DataFrame(rows)
    out.to_csv("foreign_demand_baci.csv", index=False)
    print("wrote foreign_demand_baci.csv:", out.shape)


if __name__ == "__main__":
    main(sys.argv[1])
