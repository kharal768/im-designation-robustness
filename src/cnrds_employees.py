"""Recover employee counts from CNRDS fields (Section 4.1; Table A2).

CNRDS defines average employee pay (EmpSalary) as
  (cash paid to employees PYE + payroll payable PRP_t - PRP_{t-1}) / total employees,
so employees = (PYE + PRP_t - PRP_{t-1}) / EmpSalary.

  python -I src/cnrds_employees.py <cnrds_dir> <out.csv>

cnrds_dir holds the CNRDS balance-sheet (PRP), cash-flow (PYE) and employee-pay
exports. Output: firm-year employee counts (licensed-data derivative; keep it
outside the repository, e.g. data_private/employees_derived.csv)."""
import sys, glob, pathlib
import numpy as np
import pandas as pd


def rd(p):
    d = pd.concat([pd.read_csv(f, dtype=str, skiprows=[1], encoding="utf-8-sig") for f in sorted(glob.glob(p))],
                  ignore_index=True)
    d = d[d.Date.str.endswith("12-31")].copy()
    d["year"] = d.Date.str[:4].astype(int)
    return d.drop_duplicates(["Scode", "year"])


def main(src, out):
    src = pathlib.Path(src)
    bs, cf = rd(str(src / "资产负债表_*.csv")), rd(str(src / "现金流量表_*.csv"))
    s = pd.read_csv(src / "高管及员工薪酬.csv", dtype=str, skiprows=[1], encoding="utf-8-sig").rename(columns={"SCode": "Scode"})
    s["year"] = pd.to_numeric(s.Year)
    s["EmpSalary"] = pd.to_numeric(s.EmpSalary.str.strip(), errors="coerce")
    bs["PRP"] = pd.to_numeric(bs.PRP, errors="coerce"); cf["PYE"] = pd.to_numeric(cf.PYE, errors="coerce")
    bs = bs.sort_values(["Scode", "year"]); g = bs.groupby("Scode")
    bs["PRP_lag"] = g.PRP.shift(1).where(g.year.diff() == 1)
    m = cf.merge(bs[["Scode", "year", "PRP", "PRP_lag"]], on=["Scode", "year"], how="left") \
          .merge(s[["Scode", "year", "EmpSalary"]], on=["Scode", "year"])
    m["employees"] = (m.PYE + m.PRP - m.PRP_lag) / m.EmpSalary
    m.loc[m.employees <= 0, "employees"] = np.nan
    m = m[["Scode", "year", "employees"]].dropna()
    m.to_csv(out, index=False)
    print(len(m), "firm-years with employees")


if __name__ == "__main__":
    main(*sys.argv[1:3])
