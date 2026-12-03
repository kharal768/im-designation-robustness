"""Convert CNRDS CNFS exports (balance sheet, income statement, cash flow) into
the flat CSMAR-coded firm-year file read by build_panel.py.

  python -I src/cnrds_to_csmar.py <cnrds_dir> <out.csv> [employees.csv]

Only fiscal year-end rows (Date ending 12-31) are kept; statements are
consolidated. The optional employees file is the output of cnrds_employees.py.
Output is a licensed-data derivative (keep it in data_private/)."""
import sys, glob, pathlib
import pandas as pd

MAP = {  # CNRDS code -> CSMAR code
    "AT": "A001000000", "INVY": "A001123000", "PPE": "A001212000", "CA": "A001100000",
    "CL": "A002100000", "LB": "A002000000",
    "OPREV": "B001101000", "COGS": "B001201000", "OI": "B001300000",
    "SMEXP": "B001209000", "GAEXP": "B001210000",
    "NCPOA": "C001000000", "AQPIA": "C002006000", "DFAOGA": "dep",
}


def _read(pattern):
    fs = sorted(glob.glob(pattern))
    if not fs:
        return None
    out = []
    for f in fs:
        if f.endswith((".xlsx", ".xls")):
            d = pd.read_excel(f, dtype=str).iloc[1:]
        else:
            d = pd.read_csv(f, dtype=str, skiprows=[1], encoding="utf-8-sig")
        out.append(d)
    d = pd.concat(out, ignore_index=True)
    d = d[d.Date.astype(str).str.endswith("12-31")]
    return d.drop_duplicates(["Scode", "Date"])


def main(src, out):
    src = pathlib.Path(src)
    parts = [_read(str(src / p)) for p in ("资产负债表_*.csv", "利润表_*.csv", "现金流量表*.*")]
    emp = _read(str(src / "*员工*.*"))
    if emp is not None:
        col = [c for c in emp.columns if c not in ("Scode", "Date")][0]
        parts.append(emp[["Scode", "Date", col]].rename(columns={col: "Y0601b"}))
    d = parts[0]
    for p in parts[1:]:
        if p is not None:
            d = d.merge(p, on=["Scode", "Date"], how="outer")
    d = d.rename(columns=MAP).rename(columns={"Scode": "Stkcd", "Date": "Accper"})
    if len(sys.argv) > 3:                       # employees recovered by cnrds_employees.py
        e = pd.read_csv(sys.argv[3], dtype={"Scode": str})
        e["Accper"] = e.year.astype(int).astype(str) + "-12-31"
        d = d.drop(columns=["Y0601b"], errors="ignore").merge(
            e.rename(columns={"Scode": "Stkcd", "employees": "Y0601b"})[["Stkcd", "Accper", "Y0601b"]],
            on=["Stkcd", "Accper"], how="left")
    d["Stkcd"] = d.Stkcd.astype(str).str.zfill(6)
    keep = ["Stkcd", "Accper"] + [c for c in list(MAP.values()) + ["Y0601b"] if c in d.columns]
    d = d[keep]
    for c in keep[2:]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d.to_csv(out, index=False)
    print(d.shape, d.Stkcd.nunique(), "firms;", d.Accper.min(), "-", d.Accper.max())
    print(d.notna().mean().round(3).to_dict())


if __name__ == "__main__":
    main(*sys.argv[1:3])
