# Does Intelligent-Manufacturing Designation Change How Firms Absorb External Shocks?

Replication code and public data for the article *Does Intelligent-Manufacturing Designation Change How Firms Absorb External Shocks? Evidence from staggered MIIT designations in China*.

The paper studies 3,885 Chinese listed manufacturers over 2012–2023, 191 of which were designated in the national intelligent-manufacturing pilot (2015–2018) and demonstration-factory (2021–2023) lists. It uses a stacked triple-difference design to estimate the change in firms' sensitivity to external industry shocks after designation, net of any pre-existing sensitivity gap. Inference uses the restricted wild-cluster bootstrap, Holm and Benjamini–Hochberg adjustment, and TOST equivalence bounds.

## Folder layout

```
data_build/        public inputs (MIIT lists, matches, industry shocks) and the scripts that build them
  README.md        sources and construction of every data file
src/               analysis pipeline, figures and Supplement tables
paper/templates/   text blocks inserted into the Supplement by make_appendix.py
outputs/           created by the pipeline (not tracked)
data_private/      licensed data and their derivatives (not tracked; create it yourself)
```

## Installation

Python 3.13 was used.

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Run all commands from the repository root with `python -I`.

## Data

**Public, included in `data_build/`** (see `data_build/README.md`):
- the transcribed MIIT lists (`pilot_2015_2018.csv`, `df_2021.csv`, `df_2022.csv`, `df_2023.csv`);
- candidate and curated matches to listed firms (`miit_match_candidates.csv`, `recognition_all_events.csv`, `recognition.csv`);
- the NBS industry shock (`nbs_industry_shock.csv`);
- the coarse tariff, COVID-19 and lockdown shocks;
- the HS-level trade shocks (`trade_shocks.csv`, `trade_exposure_industry.csv`, `trade_hs6_inputs.csv`);
- the BACI foreign-demand shock (`foreign_demand_baci.csv`) and its HS12–CSRC concordance.

**Public, not included** (needed only to rebuild the trade and foreign-demand shocks):
- the replication files of Fajgelbaum et al. (2024) (`rf.dta`, `z_usch_w.dta`, `z_chus_w.dta`);
- the HS–ISIC concordance `hs5_isic3.RData` from the R package `concordance`;
- CEPII BACI HS12.

Download locations are given in `data_build/README.md`.

**Licensed, not redistributable:**
1. `ControlVarsDetail.dta`: the public research file derived from CSMAR (Shutter Zor, 2024), with firm-year ratios, industry and province.
2. CNRDS financial statements (CNFS balance sheet, income statement, cash flow) and the employee-pay table for all A-share firms, fiscal years 2008–2023.
3. A CSMAR four-province extract with reported employee counts (Zhejiang, Jiangsu, Shanghai and Anhui, 2006–2021). This is used only to validate the recovered employee counts (Table A2).

Place these in `data_private/`.

## Reproducing the results

Below, `DTA=data_private/ControlVarsDetail.dta`, `CODED=data_private/cnrds_csmar_coded.csv` and `PANEL=outputs/national/national_panel.parquet`.

```
# 0. Optional: rebuild the public inputs (the outputs are already in data_build/)
cd data_build
python -I match_miit.py ../$DTA pilot_2015_2018.csv df_2021.csv df_2022.csv df_2023.csv
python -I curate_matches.py
python -I build_nbs_shock.py
python -I build_other_shocks.py
python -I build_trade_shocks.py rf.dta z_usch_w.dta z_chus_w.dta hs5_isic3.RData .
python -I build_foreign_demand.py path/to/BACI_HS12_V2025xx.zip
cd ..

# 1. Licensed full statements
python -I src/cnrds_employees.py data_private/cnrds data_private/employees_derived.csv
python -I src/cnrds_to_csmar.py data_private/cnrds $CODED data_private/employees_derived.csv

# 2. Main estimates
python -I src/run_national.py $DTA data_build/recognition.csv data_build/nbs_industry_shock.csv outputs/national
python -I src/adjust_multiplicity_national.py outputs/national/national_triple_diff.csv
python -I src/run_full_statements.py $CODED $DTA data_build outputs/csmar_national
python -I src/run_winsorized_outcomes.py $CODED $DTA data_build outputs/csmar_national/csmar_national_winsorized.csv
python -I src/run_foreign_demand.py data_build/foreign_demand_baci.csv $PANEL $CODED $DTA data_build outputs/baci
python -I src/run_trade_shocks.py $PANEL data_build/trade_shocks.csv outputs/national
python -I src/event_studies.py $PANEL $CODED $DTA data_build
python -I src/level_event_study.py $PANEL $CODED $DTA data_build outputs/level_event_study.csv
python -I src/benchmark_magnitudes.py $PANEL $CODED $DTA data_build outputs/benchmark_magnitudes.csv

# 3. Supplementary analyses (output folder outputs/supplementary)
S=outputs/supplementary
python -I src/descriptives.py $PANEL $CODED $DTA data_build $S
python -I src/robustness_industry_timing.py $PANEL $CODED $DTA data_build data_private/csmar_4prov.xlsx data_private/employees_derived.csv $S
python -I src/robustness_windows_matches.py $PANEL data_build $S
python -I src/window_sensitivity.py $PANEL $S
python -I src/timing_decomposition.py $PANEL $S
python -I src/bounds_asymmetry_selection.py $PANEL $CODED $DTA data_build $S
python -I src/selection_asymmetry_followup.py $PANEL $CODED $DTA data_build $S
python -I src/employee_outlier_check.py $CODED $DTA data_build $S/employee_outlier_check.csv
python -I src/monte_carlo_validation.py $PANEL $S/mc_national
python -I src/stack_weights.py $PANEL $S/wing_weights.csv

# 4. Figures and Supplement
python -I src/make_level_figure.py outputs/level_event_study.csv paper/figures/fig1_level_event_study.png
python -I src/make_event_figure.py outputs/national/national_event_study.csv paper/figures/fig2_sensitivity_event_study.png
python -I src/make_summary_figure.py
python -I src/make_appendix.py
```

Run time: each wild-cluster bootstrap call uses 4,999 draws, so most scripts take minutes. The Monte Carlo validation (500 replications × 3 effect sizes, 999 bootstrap draws each) is by far the slowest step.

## Script-to-result map

| Script | Paper content |
|---|---|
| `data_build/match_miit.py`, `curate_matches.py` | Designation coding and matching (Section 4.2) |
| `data_build/build_nbs_shock.py`, `build_other_shocks.py`, `build_trade_shocks.py`, `build_foreign_demand.py` | Shock construction (Section 4.4) |
| `src/cnrds_employees.py`, `src/cnrds_to_csmar.py` | Full-statement sample and recovered employees (Section 4.1) |
| `src/run_national.py` + `adjust_multiplicity_national.py` | Table 3; Tables A15, A16; dated shocks (Tables A17–A18) |
| `src/run_foreign_demand.py` | Table 4 (pre-specified foreign-demand shock) |
| `src/run_full_statements.py` | Table 5 (split sample); Tables A1, A12 |
| `src/run_winsorized_outcomes.py` | Winsorized operating margin (Figure 1, Table 6) |
| `src/run_trade_shocks.py` | HS-level tariff and third-market shocks (Section 6.7; Tables A17–A18) |
| `src/level_event_study.py` | Figure 1; Table A9 |
| `src/event_studies.py` | Figure 2; Figure A1; event-study reconciliation (Table A6) |
| `src/benchmark_magnitudes.py` | Table 6 |
| `src/bounds_asymmetry_selection.py` | Figure 3 inputs; Tables A8, A9 (breakdown M̄), A10, A13, A14; power (Section 8) |
| `src/selection_asymmetry_followup.py` | Tables A10, A13; exposure concentration (Supplement S6) |
| `src/descriptives.py` | Tables A3, A4 |
| `src/robustness_industry_timing.py` | Tables A2, A5, A6, A11 |
| `src/robustness_windows_matches.py`, `window_sensitivity.py`, `timing_decomposition.py` | Timing and window checks (Section 6.3; Table A6) |
| `src/employee_outlier_check.py` | Table A2 (last rows) |
| `src/monte_carlo_validation.py` | Estimator validation (Section 5.9; Table A7) |
| `src/stack_weights.py` | Corrective stack weights (Section 6.7; Table A19) |
| `src/make_level_figure.py`, `make_event_figure.py`, `make_summary_figure.py` | Figures 1–3 |
| `src/make_appendix.py` | Supplement tables A1–A19 and Figure A1 |
| `src/estimators.py`, `treatment.py`, `build_panel.py`, `build_panel_public.py` | Shared modules |

## Citation

See `CITATION.cff`.
