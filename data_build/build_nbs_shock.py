"""NBS industry revenue-growth shock (all above-scale industrial enterprises,
~400k firms) by 2-digit manufacturing industry, 2015-2023, transcribed from
NBS annual industrial-enterprise profit releases (Table 3, by industry).
Sources (accessed 2026-11-28):
 2014 stats.gov.cn/english/PressRelease/201501/t20150129_676090.html (Table III, principal business revenue; C41-C43 not reported)
 2015 stats.gov.cn/sj/zxfb/202302/t20230203_1899027.html (主营业务收入)
 2016 stats.gov.cn/xxgk/sjfb/zxfb2020/201708/t20170816_1768161.html (主营业务收入)
 2017 cs.com.cn/xwzx/201801/t20180126_5685725.html (NBS table reprint, 主营业务收入)
 2018 stats.gov.cn/sj/zxfb/202302/t20230203_1900227.html (主营业务收入)
 2019 stats.gov.cn/sj/zxfb/202302/t20230203_1900628.html (营业收入)
 2020 stats.gov.cn/sj/zxfb/202302/t20230203_1900985.html
 2021 stats.gov.cn/sj/zxfb/202302/t20230203_1901360.html
 2022 stats.gov.cn/sj/zxfb/202302/t20230203_1901735.html
 2023 stats.gov.cn/sj/zxfb/202401/t20240126_1946914.html
Growth rates are NBS 'comparable-basis' rates, so sample-composition changes
are already adjusted. Shock S = -(growth) so higher = worse."""
import pandas as pd
codes = list(range(13, 44))
nan = float("nan")
G = {  # C13..C43 in order
2014: [7.0,12.2,7.0,7.4,7.0,8.0,9.2,10.9,10.9,6.4,9.5,12.4,-0.6,8.5,12.9,3.5,8.0,9.9,-0.4,9.4,9.5,8.3,7.1,12.3,14.0,8.8,8.9,11.0,nan,nan,nan],
2015: [3.5,6.3,6.4,5.5,5.4,5.6,6.1,6.4,9.3,3.4,7.0,3.7,-16.3,2.3,9.1,1.2,4.1,2.8,-13.0,0.7,4.5,0.3,2.9,4.8,5.3,4.8,6.9,5.8,8.0,1.5,15.1],
2016: [6.0,8.0,6.3,-7.1,3.9,4.6,3.5,6.0,8.6,6.5,4.5,4.5,-0.5,5.6,9.7,3.7,5.0,5.4,-0.7,5.5,4.9,2.9,4.9,14.1,0.9,6.3,8.4,9.1,6.4,6.5,4.1],
2017: [5.8,8.3,7.7,2.4,3.7,1.1,3.6,2.3,10.1,13.6,6.5,7.6,24.1,13.9,12.5,15.7,7.3,9.3,22.4,15.7,6.7,8.5,10.2,10.8,6.3,12.2,13.2,10.6,6.4,16.9,11.3],
2018: [3.6,7.3,8.7,4.9,-0.5,4.1,4.8,2.0,4.3,8.3,5.1,5.0,21.2,9.1,12.6,12.4,3.6,15.2,15.0,8.9,9.9,7.7,11.0,2.9,4.0,6.4,9.0,8.6,4.4,21.6,6.3],
2019: [4.0,4.2,5.0,6.1,-1.8,-3.4,-1.1,0.6,1.5,-3.0,1.6,2.0,4.0,-1.0,7.4,4.0,2.0,9.9,6.8,7.2,4.9,3.9,6.3,-1.8,4.5,5.9,4.5,5.5,-0.3,8.8,12.8],
2020: [2.2,1.6,-2.6,3.1,-6.7,-11.3,-14.5,-6.2,-6.0,-2.2,-5.2,-4.4,-13.4,-3.7,4.5,-10.4,-1.0,-0.1,5.2,4.2,1.8,3.2,7.6,3.4,-0.6,4.5,8.3,3.5,0.7,14.2,-6.7],
2021: [12.6,10.0,13.1,6.6,10.0,6.5,8.2,12.5,13.5,14.7,10.3,15.6,32.3,31.1,20.1,27.8,12.9,13.8,32.2,31.6,22.3,15.1,12.8,6.7,11.1,23.7,14.7,15.9,16.1,52.3,4.7],
2022: [6.5,4.0,4.9,5.4,-1.1,-4.6,-0.4,-0.1,-8.1,0.4,-1.5,-1.9,17.3,10.4,-1.6,5.3,-1.7,-1.9,-9.8,10.3,-1.3,-2.2,1.8,6.8,3.0,20.7,5.5,4.2,2.9,14.2,7.3],
2023: [1.1,2.5,7.4,4.1,-1.6,-5.4,-5.8,-2.2,-4.4,-2.4,-4.7,-1.5,-1.0,-3.5,-3.7,6.8,0.5,-7.7,-2.2,4.6,-0.7,2.8,0.7,11.9,6.7,9.6,-1.5,4.0,-2.6,12.3,10.4],
}
rows = [{"INDCD": f"C{c}", "year": y, "nbs_rev_growth": v}
        for y, vals in G.items() for c, v in zip(codes, vals)]
for y, v in G.items(): assert len(v) == 31, y
df = pd.DataFrame(rows)
df.to_csv("nbs_industry_shock.csv", index=False)
df = df.dropna()
print(df.pivot(index="INDCD", columns="year", values="nbs_rev_growth").describe().round(1).to_string())
