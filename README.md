# GKRS Delta radiomics

Python analysis and plotting code for Figures 2–5 of *Predicting Long-Term Progression after Gamma Knife Radiosurgery for Meningiomas Using Multimodal MRI Delta Radiomics*.

The scripts analyze paired MRI features from pretreatment (T0) and early follow-up (T1). They calculate each Delta feature as T1 minus T0. Predictions use information available at T1, with follow-up measured from T0.

Figures 2–5 focus on Model 1-Delta. Figure 2H–I also compares progression-event coverage with Model 1-Pre and Model 2-CS. See [Cohorts and model inputs](docs/methods.md#cohorts-and-model-inputs) for the study groups and the feature sets used in these analyses.

The public example generates artificial records from a fixed random seed. It fits new demonstration models and produces four figures labeled **SYNTHETIC EXAMPLE**. The study feature matrix, clinical records, MRI tiles and fitted study models are excluded. Reproducing the study results and case images in Figures 2–5 requires the controlled study inputs described in [Methods and inputs](docs/methods.md).

## Run the example

Use Python 3.12 in a new virtual environment. Run these commands in the repository root.

```bash
python -m venv .venv
```

Activate with `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on Linux or macOS. Then run

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run.py
python predict.py
```

On Windows, you can use `.venv\Scripts\python.exe` without activating the environment. The manuscript specifies Python 3.12.13 and XGBoost 3.3.0. The dependencies are pinned in [requirements.txt](requirements.txt). The figures use Arial. Font substitution can change text spacing.

Open `results/demo/figures/` for previews, `results/demo/tables/` for numerical results and `results/demo/verification.json` for consistency checks. Use an empty directory for each run. To add PDF, SVG and 600 dpi TIFF, run `python run.py --full --out results/full`. To render one figure, use e.g. `python run.py --figures 3 --out results/atlas`. All runs fit the three models used by this analysis.

## Figure guide

| Figure | Analysis | Code | Selected output |
| --- | --- | --- | --- |
| 2 | A–C. Cumulative progression and hazard ratios · D–F. Patient-level predictions · G. Risk-group composition · H–I. Progression-event coverage | [figure2.py](gkrs/figure2.py) | `Figure2_frozen_risk_summary.csv` |
| 3 | A. Patient atlas and feature importance · B–D. Feature-specific progression curves · E. Flatness dependence · F. Global TreeSHAP summary | [figure3.py](gkrs/figure3.py) | `Figure3_importance.csv` |
| 4 | A. Risk-score mapping · B. Representative cases · C. Model calibration at 2, 3, 4 and 5 years | [figure4.py](gkrs/figure4.py) | `Figure4_calibration_grouped.csv` |
| 5 | A. Predicted risk at MRI confirmation · B. Observed progression by predicted risk · C. Warnings before MRI confirmation · D. Performance at the fixed threshold | [figure5.py](gkrs/figure5.py) | `Figure5_a.csv` through `Figure5_d.csv` |

The study uses an **AFT risk score cutoff of 0.135** for risk groups in Figures 2–4. Figures 5C and 5D use a **24.0% cumulative progression probability** to define warnings from year 2 through year 5. Both thresholds come from training data. The synthetic example produces different thresholds.

Figure 4A displays case scores to three decimal places. Figure 4C groups calibration curves for years 2, 3, 4 and 5. In Figure 5C, open circles indicate first warnings and diamonds indicate MRI confirmation. Dotted vertical lines mark median lead times among patients with a prior warning. Gray curves represent events without a prior warning.

[Model fitting](gkrs/models.py) computes the selected T1 minus T0 differences, fold-specific preprocessing, out-of-fold predictions, calibration and SHAP values. [Synthetic inputs](gkrs/simulate.py) are generated independently of the patient files. [Settings](gkrs/settings.json) list the feature order and fixed model parameters.

## Score two artificial examples

After `python run.py`, [predict.py](predict.py) reads [two example vectors](examples/delta.csv) and uses the locally fitted demonstration model. Each row contains a unique key and 14 unstandardized T1 minus T0 differences. Column names determine the feature mapping. The output gives an AFT score and cumulative probabilities at four horizons. An example from the tested environment is shown below.

| Synthetic row | AFT score | Year 2 | Year 3 | Year 4 | Year 5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| SIM_A | 0.0364 | 0.0001 | 0.0008 | 0.0030 | 0.0075 |
| SIM_B | 0.2974 | 0.2300 | 0.4369 | 0.5998 | 0.7164 |

These arbitrary inputs demonstrate the interface. The two cases shown in the synthetic Figure 4 are selected separately from the generated cohort. The public workflow displays a “No MRI” label in each image position.

## Scope

Research software only. Synthetic results illustrate how to run the code. The workflow begins with selected features and fixed model parameters. It covers Figures 2–5 and excludes image segmentation, voxel-level feature extraction, feature selection, tuning and the full 19-model comparison in Table 2. Keep all participant data and derived study outputs outside this repository. Do not post clinical information in issues or pull requests.
