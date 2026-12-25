# Prediction analysis

Code for the prediction part of the manuscript: whether reported blood relationship between spouses improves prediction of low birth weight (LBW) and infant death. It produces Table 6 and the prediction results reported in the text.

- **Models.** M3 holds the baseline predictors plus an indicator for relatives by marriage. M4 adds indicators for first cousin, second cousin, uncle–niece and other blood relative.
- **Algorithms.** Unpenalised survey-weighted logistic regression and XGBoost. No class rebalancing is used.
- **Designs.** In the cluster design, PSUs are split 60:20:20 into training, calibration and test sets. In the transfer design, the model is trained on 80% of NFHS-4 PSUs, calibrated on the other 20%, and tested on all eligible NFHS-5 births.

## Input (not included)

The input is `NFHS_SouthIndia_consanguinity_datasets_v3.zip`: the three CSV files written by `../epidemiology` (step 7), packed together. `src/derived.py` checks the ZIP's SHA-256 fingerprint before any analysis and stops if it differs. The NFHS data cannot be redistributed (see the top-level README).

## How to run

```bash
pip install -r requirements.txt
python run_all.py PATH/TO/NFHS_SouthIndia_consanguinity_datasets_v3.zip NEW_OUTPUT_DIR
```

`NEW_OUTPUT_DIR` must not exist yet. It also receives fitted model files (`private-models/`), so keep it out of Git. The full run took about 10 minutes on a two-core machine. `run_all.py` runs these steps in order:

| Step | Script | What it does | Output in `NEW_OUTPUT_DIR` |
| --- | --- | --- | --- |
| 1 | `checks.py` | Rebuilds the cohorts and links the pregnancy calendar to the birth history | `checks.json` |
| 2 | `splits.py` | Builds the PSU-grouped splits and checks the logistic-regression infant result across five seeds | `splits.json` |
| 3 | `search43.py` | Searches 48 XGBoost settings using survey-weighted log loss in three PSU-grouped folds of the training data | `search/` |
| 4 | `selection43.py` | Locks the chosen settings for each outcome, design and model | `locked/` |
| 5 | `evaluate43.py` | Fits the final models and applies logistic recalibration. Computes test metrics, 2,000 paired PSU bootstrap resamples, net benefit and TreeSHAP | `results/` |
| 6 | `later43.py` | Transfer test restricted to NFHS-5 births after the last NFHS-4 birth | `results/later.json` |
| 7 | `verify_results.py` | Compares every result with the archived copy in `reference/` and prints `PASS`, or the first difference it finds | printed |
| 8 | `extract43.py` | Writes the aggregate tables | `tables/*.csv` |

Shared code is in `src/`:

- `cohort.py`: cohorts, features and splits;
- `derived.py`: loads the ZIP and checks its fingerprint;
- `intake.py`: national interview totals used for the weights, from `audit/regions.tsv`;
- `models.py`: model fitting;
- `metrics.py`: performance measures and recalibration;
- `export_ci.py`: the PSU bootstrap.

`uncertainty43.py` and `replay43.py` are helpers used by steps 5 and 6.

Unit tests use artificial rows only, no survey data: `python -m pytest test_43.py tests`.

## Where each manuscript number comes from

| Manuscript item | File (committed copy) |
| --- | --- |
| Table 6: test births | `reference/results/<evaluation>.json` → `partitions` (third entry is the test set) |
| Table 6: AUROC for M4, change in AUROC (M4 − M3) with 95% interval | `results/heldout.csv` (`block` M4, `calibration` logit, `algorithm` lr or xgb, column `auc`); `results/intervals.csv` (`contrast` lr4-lr3 or xgb4-xgb3, `metric` auc) |
| Calibration slopes and observed-to-expected ratios | `results/heldout.csv`, columns `slope` and `oe` |
| Change in net benefit, including 0.32 per 1,000 (0.06–0.59) at the 2% infant-death threshold | `results/intervals.csv`, `metric` nb_<threshold>, contrast xgb4-xgb3 |
| SHAP ranking (state, wealth, education) | `results/shap.csv` |
| Later-birth test: 19,158 births, 441 deaths, +0.0055 (−0.0002 to +0.0119) | `reference/results/later.json` → infant |
| Calendar linkage: 52,002 of 52,016 live births matched | `reference/checks.json` → births |
| Chosen XGBoost settings and the full search | `results/selected.csv`, `results/search.csv` |

`results/` holds the aggregate tables (`extract43.py` output). `reference/` holds the archived run outputs, which step 7 compares against.

In `results/heldout.csv`, `lr` is logistic regression and `xgb` is the tuned XGBoost. The file also reports, for completeness, a random forest (`rf`), a spline logistic regression (`linear`), a probability blend (`mix`) and an earlier untuned XGBoost (`prior`). The manuscript reports `lr` and `xgb` only. `baseline/` holds that earlier untuned run; step 5 reads it as an input, and step 1 reads `baseline/stats.json` for its comparison.

## Reproducibility notes

- Seed 4204 is used throughout, and every model runs on a single thread.
- The archived results in `reference/` and `results/` were produced on 64-bit Windows with Python 3.11 and the package versions in `requirements.txt`.
- **Bootstrap tie order.** The bootstrap in `src/export_ci.py` orders PSUs by stratum with `np.argsort`. How numpy breaks ties in that sort depends on the CPU: its AVX-512 kernel orders tied values differently from its AVX2 kernel. The archived results used the AVX2 kernel, so `run_all.py` switches off numpy's AVX-512 kernels where the CPU has them (`NPY_DISABLE_CPU_FEATURES`). With that setting, a rerun on Linux (x86-64, Python 3.13, same package versions) reproduced the archived logistic-regression results exactly, including every bootstrap interval.
- **Tuned XGBoost.** Two reruns on the same Linux machine gave identical results, but tuned XGBoost is not bit-for-bit reproducible across operating systems. On the Linux rerun, fold losses in the hyperparameter search first differed at about the 11th decimal place. Over the 252 search steps this changed some of the selected settings, and the tuned XGBoost results moved as a result:
  - AUROC by up to 0.0023;
  - change in AUROC (M4 − M3) by up to 0.0018, with no interval changing sign;
  - change in net benefit at the 2% infant-death threshold: 0.36 (−0.02 to 0.78) per 1,000 births, against the archived 0.32 (0.06 to 0.59).

  Step 7 reports these differences, and the tables are still written so they can be compared with `results/*.csv`.
