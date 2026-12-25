# Consanguinity and pregnancy outcomes in South India

Analysis code for the manuscript *Consanguinity and pregnancy outcomes in South India: a survey-weighted analysis with explainable machine learning*.

The study uses two rounds of India's National Family Health Survey (NFHS-4, 2015–16, and NFHS-5, 2019–21) for Andhra Pradesh, Karnataka, Kerala, Tamil Nadu, Telangana and Puducherry.

## Repository layout

| Folder | Manuscript content | Details |
| --- | --- | --- |
| [`epidemiology/`](epidemiology/README.md) | Tables 1–5, Figure 1, prevalence, risk ratios, E-values, sensitivity analyses | Survey-weighted modified Poisson regression from the NFHS microdata |
| [`prediction/`](prediction/README.md) | Table 6, calibration, net benefit, SHAP, later-birth check, calendar match | Logistic regression and XGBoost, M3 versus M4 |

Each folder has its own README, `requirements.txt` and `.gitignore`.

## Data

No survey data are included. The NFHS microdata are distributed by the DHS Program, whose terms of use do not allow redistribution. Researchers can register and request the India datasets at <https://dhsprogram.com>.

1. `epidemiology/` starts from the four NFHS Stata files and ends by exporting three analysis files (`export_v3/*.csv`).
2. `prediction/` starts from those three files packed in one ZIP (`NFHS_SouthIndia_consanguinity_datasets_v3.zip`). The code checks the ZIP's SHA-256 fingerprint before use.

Only aggregate results are committed (`epidemiology/results/`, `prediction/results/`, `prediction/reference/`).

## Reproducing the results

```bash
# 1. Survey-weighted analysis (needs the NFHS .DTA files)
cd epidemiology
pip install -r requirements.txt
bash run_pipeline.sh

# 2. Prediction analysis (needs the export ZIP), in a separate environment
cd ../prediction
pip install -r requirements.txt
python run_all.py PATH/TO/NFHS_SouthIndia_consanguinity_datasets_v3.zip ../prediction_run
```

The two parts were developed with different package versions, so install each folder's requirements in its own virtual environment.

## License

Code: MIT License (see `LICENSE`). The license does not cover the NFHS data.
