"""Candidate matching of MIIT list legal names to A-share short names (Section 4.2).
Rule: the cleaned short name must be an in-order subsequence of the legal name;
contiguous substring matches score higher. Output miit_match_candidates.csv
for manual review (see curate_matches.py).

  cd data_build && python -I match_miit.py <ControlVarsDetail.dta> pilot_2015_2018.csv df_2021.csv df_2022.csv df_2023.csv"""
import re, sys, pandas as pd
ctrl = pd.read_stata(sys.argv[1], convert_categoricals=False)
ctrl["code"] = ctrl.STKCD.astype(str).str.zfill(6)
def clean(n):
    n = str(n).replace(" ", "")
    n = re.sub(r"^(\*?ST|S\*?ST|SST|S|G|PT|N|C|XD|XR|DR)(?=[一-鿿])", "", n)
    n = re.sub(r"^\*?ST", "", n)
    n = re.sub(r"[AB]$", "", n)
    return n
names = (ctrl.assign(short=ctrl.STKNM.map(clean))
             [["code", "short", "INDCD", "PROVNM", "YEAR"]].dropna(subset=["short"]))
names = names[names.short.str.len() >= 2]
info = names.groupby(["code", "short"]).agg(ind=("INDCD", "last"), prov=("PROVNM", "last"),
                                              y0=("YEAR", "min"), y1=("YEAR", "max")).reset_index()
def subseq(s, t):
    it = iter(t); return all(c in it for c in s)
lists = pd.concat([pd.read_csv(f) for f in sys.argv[2:]], ignore_index=True)
rows = []
for _, r in lists.iterrows():
    legal = re.sub(r"[（(].*?[)）]", "", str(r.company))
    cands = []
    for _, n in info.iterrows():
        s = n.short
        if s[0] not in legal[:8]:
            continue
        if subseq(s, legal):
            score = len(s) + (3 if s in legal else 0)
            cands.append((score, n.code, s, n.ind, n.prov))
    cands = sorted(cands, reverse=True)[:3]
    rows.append({"list": r.list, "serial": r.serial, "company": r.company,
                 **{f"c{i+1}": f"{c[1]} {c[2]} {c[3]} {c[4]} s{c[0]}" for i, c in enumerate(cands)}})
out = pd.DataFrame(rows)
out.to_csv("miit_match_candidates.csv", index=False)
print(len(out), "entries;", out.c1.notna().sum(), "with >=1 candidate")
