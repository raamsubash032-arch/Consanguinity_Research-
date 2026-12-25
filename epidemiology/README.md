# Survey-weighted epidemiological analysis

Code for the survey-weighted part of the manuscript *Consanguinity and pregnancy outcomes in South India: a survey-weighted analysis with explainable machine learning*.

This folder covers data extraction, sample construction, prevalence, risk ratios, sensitivity analyses, Tables 1–5 and Figure 1. The prediction analysis (Table 6, XGBoost tuning, calibration, net benefit and SHAP) is in [`../prediction`](../prediction/README.md).

## Data (not included)

The NFHS-4 and NFHS-5 microdata are distributed by the DHS Program under terms that forbid redistribution. Request access at <https://dhsprogram.com> and download these India files in Stata format:

| Round | Women's recode | Births recode |
| --- | --- | --- |
| NFHS-4 (2015–16) | `IAIR74DT/IAIR74FL.DTA` | `IABR74DT/IABR74FL.DTA` |
| NFHS-5 (2019–21) | `IAIR7EDT/IAIR7EFL.DTA` | `IABR7EDT/IABR7EFL.DTA` |

`v3/01_extract.py` and `v3/00_inventory.py` read these from the folder set on their second line (`B=os.path.expanduser("~/mnt/Downloads")`). Change that one line to the folder that holds the four `IA…DT` folders. No other change is needed.

Never commit `.DTA`, `.pkl` or exported `.csv` files. The `.gitignore` here blocks them.

## How to run

Run every command from this folder (the scripts expect `v3/` and `results/` beside them):

```bash
pip install -r requirements.txt
bash run_pipeline.sh
```

`run_pipeline.sh` runs, in order:

| Step | Script | What it does | Output |
| --- | --- | --- | --- |
| 0 | `v3/00_inventory.py` | Lists termination, calendar, caste and religion variables in the recode metadata (optional check) | printed |
| 1 | `v3/01_extract.py <round> <IR\|BR>` | Selects the six regions **by value label** (state codes differ between rounds) and the variables used | `v3/<round>_<IR\|BR>.pkl` |
| 2 | `v3/02_step0.py` | Sample sizes by state and round, checked against the national reports; s310/s311 coding | `v3/step0_table.csv` |
| 3 | `v3/03_build.py` | Builds the analysis files: ever-married women, births, and pregnancies from the reproductive calendar | `v3/women.pkl`, `v3/births.pkl`, `v3/pregnancies.pkl` |
| 4 | `v3/04_stats.py` | Weighted risks, crude and adjusted risk ratios, E-values, relationship-type models with Benjamini–Hochberg q values | `results/v3_stats.json` |
| 5 | `v3/05_extra.py` | Prevalence by state and round, relationship-type distribution, birth-weight missingness | `results/v3_stats.json` (`extra`) |
| 6 | `v3/09_loss_adjustment.py` | Why adjustment raised the pregnancy-loss ratio (age-only and education-only models, loss by age and education) | `results/v3_loss_adjustment.json` |
| 7 | `v3/10_export.py` | Exports the three analysis files as CSV with `in_*_sample` flags | `export_v3/*.csv` |
| 8 | `manuscript_checks/sensitivity_continuous_terms_and_unknown_terminations.py export_v3` | Second implementation: zero-contribution PSUs, continuous age and birth order, unknown terminations bounded, Bonferroni p values | printed |
| 9 | `manuscript_checks/tables_2_3_characteristics_and_sample_flow.py export_v3` | Tables 2 and 3 (characteristics) and the sample counts in Figure 1 | printed |
| 10 | `manuscript_checks/figure1_participant_flow.py` | Draws Figure 1 at 300 DPI | `Figure1_participant_flow.png` |

`v3/svy.py` holds the shared functions: survey-weighted modified Poisson regression with Taylor-linearised variance (strata and PSUs), risk ratios, E-values and the Benjamini–Hochberg adjustment.

## Where each manuscript number comes from

| Manuscript item | Source |
| --- | --- |
| Table 1, prevalence in the text, 19.8% first-cousin share | `results/v3_stats.json` → `extra` (step 5) |
| Tables 2 and 3, Figure 1 counts | step 9 |
| Table 4 (N, events, weighted risks, risk differences, crude RR, aRR), E-values, p values | `results/v3_stats.json` (step 4) |
| Table 5 (relationship type, q values) | `results/v3_stats.json` → `<outcome>.type` (step 4) |
| Age-only and education-only ratios, loss by age and education | `results/v3_loss_adjustment.json` (step 6) |
| Birth weight recorded for 97.7%; missing-weight aRR | `results/v3_stats.json` → `extra` (step 5) |
| Bonferroni p values (0.048, 0.080), continuous-term results (1.15, 1.08; corrected 0.014, 0.048), unknown-termination bounds (1.14, 1.16) | `v3_stats.json` p values × 2; step 8 |
| Table 6, calibration, net benefit, SHAP; calendar-to-birth-history match (52,002 of 52,016) | [`../prediction`](../prediction/README.md) |

`results/` and `v3/step0_table.csv` are committed because they contain only aggregate numbers.

## Notes

- The scripts in `v3/` are byte-for-byte the versions that produced the manuscript's numbers. The folder name `v3` is kept because the scripts refer to it.
- `manuscript_checks/sensitivity_continuous_terms_and_unknown_terminations.py` reads the CSV files with `keep_default_na=False`, so that the caste category `None` (no caste or tribe) stays a separate category instead of being read as missing.
- `results/v3_stats.json` → `extra` also holds birth-interval-adjusted mortality ratios. They are not reported in the manuscript.
- `svy.py` estimates variance from the PSUs that contain eligible records. The second implementation in step 8 keeps every PSU in the design with a zero contribution and groups four or more previous births; its ratios and confidence limits are within 0.003 of `v3_stats.json`.
- Survey weights are `v005` divided by the national number of women interviewed in each round (699,686 in NFHS-4; 724,115 in NFHS-5). PSU and stratum identifiers are made unique within round.
- Outcome samples use women married only once (`v503 == 1`). Infant death uses births 12–119 months before interview, neonatal death births 1–59 months, and low birth weight singleton births 0–59 months with a recorded weight.

## Software

Pipeline (`v3/`) run with Python 3.10.12, pandas 2.3.3, NumPy 2.2.6, SciPy 1.15.3, statsmodels 0.15.0 and pyreadstat 1.3.6. The scripts in `manuscript_checks/` were run with pandas 3.0.5, NumPy 2.5.3, SciPy 1.18.1, statsmodels 0.15.0, Matplotlib 3.11.2 and Pillow 13.0.0.
