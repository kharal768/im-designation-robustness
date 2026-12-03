# Data sources and construction

## MIIT designation lists

| File | List | Entries | Source |
|---|---|---|---|
| `pilot_2015_2018.csv` | Pilot demonstration projects 2015–2018 | 46 / 64 / 97 / 99 | Reprints of the MIIT announcements: rfidworld.com.cn (2015), sohu.com/a/110566091 (2016), laserfair.com (2017), sohu.com/a/256509757 (2018) |
| `df_2021.csv`, `df_2022.csv`, `df_2023.csv` | Demonstration factories | 110 / 99 / 212 | MIIT list PDFs mirrored on file.smejs.cn |

The 2016 reprint has 64 entries, whereas MIIT reported 63 projects. The entry that differs from the final list could not be identified.

**Matching:**
1. `match_miit.py` writes `miit_match_candidates.csv`.
2. `curate_matches.py` applies the manual decisions, all of which are listed in the code, and writes `recognition_all_events.csv` and `recognition.csv`.

## Industry shocks

| File | Built by | Source |
|---|---|---|
| `nbs_industry_shock.csv` | `build_nbs_shock.py` | NBS annual releases on profits of above-scale industrial enterprises, by industry, 2014–2023 (URLs in the script) |
| `tariff_exposure.csv`, `covid_industry.csv`, `lockdown_province.csv` | `build_other_shocks.py` | Coarse tariff indicator: USITC (2023), Pub. 5405, Table 6.3. COVID-19 shortfall: NBS. Lockdown provinces: Hubei 2020; Shanghai and Jilin 2022 |
| `trade_shocks.csv`, `trade_exposure_industry.csv`, `trade_hs6_inputs.csv` | `build_trade_shocks.py` | See below |
| `foreign_demand_baci.csv` | `build_foreign_demand.py` | CEPII BACI HS12 with `hs12_to_csrc.csv` |

### HS-level trade shocks: inputs (not included)

| File | Content | Source |
|---|---|---|
| `rf.dta` | HS6 × exporter trade, 2-year sums (2016–17, 2018–19), USD million | Replication files of Fajgelbaum, Goldberg, Kennedy, Khandelwal and Taglioni (2024), *AER: Insights* 6(2), 295–312, doi:10.1257/aeri.20230094 (AEA Data and Code Repository) |
| `z_usch_w.dta`, `z_chus_w.dta` | Import-weighted US tariff on Chinese goods and Chinese retaliatory tariff, by HS6 | Same |
| `hs5_isic3.RData` | HS2017 6-digit → ISIC Rev.3 4-digit concordance | R package `concordance` (Liao, Kim, Miyano and Zhang), GitHub `insongkim/concordance`, folder `data/` |
| NBS 2017 revenue by industry | Principal-business revenue, C13–C43 | NBS 2017 industrial-profit release; hard-coded as `REV17` |

`trade_hs6_inputs.csv` is the compact HS6-level intermediate (5,203 lines). The industry measures can be rebuilt from it without the large source files.

**Mapping to CSRC/CIC divisions.** `isic_to_cic()` maps ISIC Rev.3 to CIC 2017 2-digit manufacturing divisions. HS 8541–8542, 852351–52, 851770 and 901380 are assigned to electronics (C39). C42 and C43 have zero exposure. Mapped lines cover 97.9% of China's 2016–17 exports to the United States.

**Measures** (λ_t = 0.5 in 2018 and 1 from 2019; exports converted at 6.75 CNY/USD):
- `tariff_hs` = λ_t Σ_h X^US_h Δτ^US_h / Rev_j × 100
- `tariff_avg` = λ_t Σ_h X^US_h Δτ^US_h / Σ_h X_h × 100
- `retal_hs` = λ_t Σ_h M^US_h Δτ^CN_h / Rev_j × 100
- `fd_shock` = −1{t ∈ 2018, 2019} Σ_h (X^RW_h / Rev_j) g_h × 100. Here g_h is the log growth of third-market purchases of h from the 49 largest exporters other than China, the United States and Hong Kong, winsorized at 1/99.
