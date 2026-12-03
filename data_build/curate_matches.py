"""Curated MIIT -> listed-firm matches (Section 4.2).
Applies the manual review of the candidates in miit_match_candidates.csv; every
decision is listed in this file. Rules: keep a match only when the designated
unit is the listed firm, a branch of it, or a subsidiary it controls; drop
groups or parents above the listed firm, joint ventures, unlisted firms and
ambiguous cases. Outputs recognition_all_events.csv and recognition.csv.

  cd data_build && python -I curate_matches.py"""
import pandas as pd
d = pd.read_csv("miit_match_candidates.csv")
d["s1"] = d.c1.str.extract(r"s(\d+)$").astype(float)
d["code"] = d.c1.str.slice(0, 6)
key = lambda l, s: f"{l}#{s}"
auto = {key(r.list, r.serial): r.code for r in d[d.s1 >= 7].itertuples()}

# --- corrections / drops of auto matches
OVERRIDE = {
 # Sinopec branches wrongly matched to PetroChina
 "pilot2015#19": "600028", "df2021#6": "600028", "df2021#104": "600028",
 "pilot2017#88": "600028", "df2023#170": "600028",
 # generic short name "电器股份" hijacks
 "pilot2016#22": "002508", "df2021#42": "002508", "df2021#39": "601877",
 "pilot2018#83": "002025", "df2021#86": "002025", "pilot2018#44": "300102",
 "df2023#40": "605333",
 # renamed/merged entities
 "pilot2017#80": "601615",  # 明阳智慧能源 -> 明阳智能
 "df2021#16": "601600",     # 包头铝业 now subsidiary of 中国铝业
 "df2023#189": "000657",
 "pilot2018#18": "600688",  # 上海石化 is itself listed    # 金洲精工 -> 中钨高新 subsidiary
}
DROP = {
 "pilot2018#37",  # 中盐红四方 != 四方股份
 "df2022#97",     # 唯科模塑 != 模塑科技
 "pilot2017#93",  # 彩虹集团公司 (IRICO parent) != 彩虹集团 003023
 "df2021#10", "df2022#47",  # group-level mines/JVs above listed steel firms
 "pilot2016#17", "pilot2017#62",  # FAW Jiefang assets not in 000800 before 2020
 "df2023#181",    # 东风汽车有限公司 (JV) != 600006
 "pilot2015#21" if False else "",
 "pilot2018#12",  # NEEQ, not A-share
}
# --- manual accepts from lower-score candidates (code, note)
MANUAL = {
 "pilot2015#7": "600887", "pilot2015#10": "600718", "pilot2015#11": "600019",
 "pilot2015#18": "600707", "pilot2015#46": "600337",
 "pilot2016#2": "300445", "pilot2016#4": "600535", "pilot2016#5": "000709",
 "pilot2016#21": "002154", "pilot2016#29": "605365", "pilot2016#32": "601766",
 "pilot2016#49": "000100", "pilot2016#51": "000528",
 "pilot2017#3": "000725", "pilot2017#10": "300024", "pilot2017#13": "600019",
 "pilot2017#31": "603001", "pilot2017#44": "000850", "pilot2017#53": "002217",
 "pilot2017#58": "300918", "pilot2017#60": "000977", "pilot2017#61": "002984",
 "pilot2017#69": "000100", "pilot2017#72": "000651", "pilot2017#75": "000063",
 "pilot2017#84": "002583", "pilot2017#91": "688333", "pilot2017#96": "300750",
 "pilot2017#41": "000521",
 "pilot2018#6": "002459", "pilot2018#20": "600282", "pilot2018#27": "002236",
 "pilot2018#28": "600596", "pilot2018#30": "688819", "pilot2018#33": "002131",
 "pilot2018#34": "002434", "pilot2018#40": "000525", "pilot2018#72": "002422",
 "pilot2018#73": "000932", "pilot2018#76": "301223", "pilot2018#80": "603100",
 "pilot2018#81": "000725", "pilot2018#96": "002719", "pilot2018#99": "688303",
 "df2021#1": "000959", "df2021#3": "600100", "df2021#8": "600337",
 "df2021#9": "600690", "df2021#17": "600887", "df2021#19": "600201",
 "df2021#26": "600741", "df2021#27": "002527", "df2021#30": "600282",
 "df2021#32": "000425", "df2021#34": "603013", "df2021#41": "603225",
 "df2021#43": "605055", "df2021#52": "601678", "df2021#64": "000100",
 "df2021#70": "002422", "df2021#73": "601238", "df2021#75": "000333",
 "df2021#82": "688676", "df2021#96": "600887", "df2021#101": "601766",
 "df2021#109": "300207", "df2021#58": "002241",
 "df2022#5": "000725", "df2022#7": "300195", "df2022#9": "600535",
 "df2022#11": "000959", "df2022#21": "600887", "df2022#27": "600841", "df2022#32": "600160", "df2022#37": "000887",
 "df2022#40": "000333", "df2022#41": "000016", "df2022#43": "002674",
 "df2022#52": "002066", "df2022#55": "600019" if False else "",
 "df2022#64": "600019", "df2022#69": "000528", "df2022#76": "301307",
 "df2022#91": "601058", "df2022#92": "002984", "df2022#95": "600699",
 "df2022#98": "000050", "df2023#2": "002599", "df2023#4": "600583", "df2023#8": "002459",
 "df2023#14": "600887", "df2023#22": "002459", "df2023#23": "601877",
 "df2023#29": "601799", "df2023#32": "002459", "df2023#33": "002747",
 "df2023#35": "000425", "df2023#49": "601233",
 "df2023#51": "600808", "df2023#52": "600577", "df2023#68": "000725",
 "df2023#69": "605365", "df2023#72": "600619", "df2023#77": "002595",
 "df2023#78": "000680", "df2023#81": "000977",
 "df2023#85": "601717", "df2023#87": "000708", "df2023#94": "600993",
 "df2023#98": "000050", "df2023#99": "000932", "df2023#100": "300919",
 "df2023#105": "300740", "df2023#107": "002209", "df2023#120": "601127",
 "df2023#121": "000333", "df2023#122": "002064", "df2023#124": "300363",
 "df2023#129": "300750", "df2023#132": "600438", "df2023#150": "000921",
 "df2023#153": "600933", "df2023#159": "002594", "df2023#174": "601808",
 "df2023#185": "000629", "df2023#204": "688187",
 "df2023#209": "000400", "df2023#25": "600690", "df2023#147": "000039",
}
final = {}
for k, c in auto.items():
    if k in DROP: continue
    final[k] = OVERRIDE.get(k, c)
for k, c in MANUAL.items():
    if c: final[k] = c
rows = []
lists = pd.concat([pd.read_csv(f) for f in
    ["pilot_2015_2018.csv", "df_2021.csv", "df_2022.csv", "df_2023.csv"]])
lists["k"] = lists.list + "#" + lists.serial.astype(str)
for r in lists.itertuples():
    if r.k not in final: continue
    lt = r.list
    yr = int(lt[-4:])
    prog = "pilot" if lt.startswith("pilot") else "demo_factory"
    # pilot lists were announced mid-year; demonstration-factory lists for
    # year X were announced around the turn of X/X+1 -> exposure from X+1.
    first = yr if prog == "pilot" else yr + 1
    sub = ("分公司" in r.company) or not any(t in r.company for t in ["股份有限公司", "股份公司"])
    rows.append({"stock_code": final[r.k], "first_year": first, "list_type": lt,
                 "program": prog, "entity_type": "subsidiary_or_branch" if sub else "listed_parent",
                 "matched_unit_name": r.company})
out = pd.DataFrame(rows)
out.to_csv("recognition_all_events.csv", index=False)
first = out.sort_values("first_year").drop_duplicates("stock_code")
first.to_csv("recognition.csv", index=False)
print(len(out), "matched events;", first.stock_code.nunique(), "unique listed firms")
print(first.groupby(["program", "first_year"]).size().to_string())
