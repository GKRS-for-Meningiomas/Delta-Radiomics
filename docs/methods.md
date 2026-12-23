# Reproduction notes

## Two execution modes

The default run generates 619 artificial records with NumPy seed 12347. For speed, the example uses two repeats of fivefold cross-validation and 200 bootstrap draws for each analysis that uses resampling. It requires no participant data, clinical images or fitted study models.

The controlled run requires access to the research files and a separate output directory outside the checkout. It performs 20 repeats of five folds per model and one full fit per model, with four CPU threads and fixed seeds. Changing the XGBoost thread count can change the fitted trees. Run with the pinned versions in a fresh environment.

```bash
python run.py --study /secure/study --out /secure/new_run --full
python predict.py --model /secure/new_run/inputs --examples /secure/held_out_delta.csv
```

The second command applies the full-training model to new extracted features. For training participants, use the out-of-fold predictions for evaluation. The output directory contains sensitive derived files in study mode and must be protected accordingly.

## Cohorts and model inputs

Table 2 reports results for 19 XGBoost accelerated failure time (AFT) models. Model 1-Delta had the highest Harrell’s C in the internal validation cohort (0.835). The analysis for Figures 2–5 starts with the feature lists and hyperparameters in [settings.json](../gkrs/settings.json).

| Cohort | Input label | Analysis in Figures 2–5 |
| --- | --- | --- |
| Training (n=371) | `training_oof` | Fit the models and estimate performance using out-of-fold (OOF) predictions. Use OOF predictions for probability calibration and warning threshold estimation. |
| Internal validation (n=93) | `internal` | Evaluate predictions from the fitted models using the training-derived thresholds. |
| External validation (n=155) | `fixed155` | Evaluate predictions using the same thresholds and assess the three leading Delta features in Figure 3B–D. |

## MRI timing and progression

T0 is the pretreatment MRI on the day GKRS starts. The manuscript defines T1 as the first eligible MRI 3–12 months after completion of GKRS. Predictions use T1 features from patients without progression at T1. All time horizons are measured from T0.

For a subsequently confirmed progression, the event date is the first MRI showing a tumor volume increase greater than 15% relative to T0. Patients without progression are censored at the last evaluable MRI. If repeat GKRS precedes progression, the censoring date is the last MRI before retreatment. The code takes cohort eligibility, event status and follow-up times as inputs.

## Controlled inputs

Use UTF-8 CSV files with headers and unique subject keys in the outcome and feature tables. Preserve the input row order to reproduce cross-validation splits, bootstrap samples and the horizontal arrangement of tied points.

| Path | Contents |
| --- | --- |
| `outcomes.csv` | `case_id`, `cohort` (see above), `event` (0 censored, 1 progression), `early_days` (T0 to T1), `followup_frozen_years` (time to event or censoring in years for fitting and Figures 2–4), `followup_current_days` (time to event or censoring in days for Figure 5) and `previous_surgery` (0 or 1). |
| `features.csv` | `case_id` and the union of the two comparator feature lists and paired `PRE__` and `POST__` columns for each `DELTA__` suffix. |
| `offsets.csv` | `case_id`, `feature` and `horizontal_offset` for every plotted SHAP dot. This affects horizontal spacing only. The vertical coordinate and color are recalculated. |
| `cases.csv` | Two validation records with `case_id`, `label` (High risk or Low risk) and `display_followup_days`. |
| `figure4_mri/` | Six display tiles named `high_T0.png` through `high_T2.png` and `low_T0.png` through `low_T2.png`. The third tile shows the outcome visit. The `crops` array in `provenance.json` contains `filename`, `source_box` (left, top, right, bottom) and `roi_source_pixels` (left, top, width, height). |

For Figure 4B, `display_followup_days` supplies the time shown for each representative case. The two outcome visits are displayed only. They do not supply predictors. The public data generator writes example feature and outcome tables under `example_inputs/` and generates the point offsets and demonstration case keys in memory.

## Models and training

| Model | Fixed inputs | Role |
| --- | --- | --- |
| Model 1-Delta | 14 Delta radiomic features | Risk stratification, interpretation, individual prediction, calibration and temporal warnings |
| Model 1-Pre | 12 pretreatment radiomic features | Coverage comparator in Figure 2H–I |
| Model 2-CS | 4 clinical and 8 MRI semantic features | Coverage comparator in Figure 2H–I |

In study mode, the code performs 20 repeats of fivefold cross-validation, stratifying by progression status and follow-up duration in years (<2, 2 to <3, 3 to <4, 4 to <5, and ≥5). Each fold estimates clipping limits, medians for imputation, and means and standard deviations for Z-score normalization from its training subset. Both validation cohorts use the preprocessing parameters from the full training cohort.

## Analysis conventions

1. **Model fitting.** Delta is T1 minus T0. The clipping limits are the 1st and 99th percentiles. The log-normal AFT objective uses exact event times and right censoring. For training participants, the code averages OOF risk percentiles across repeats. For validation participants it uses the full-training model.
2. **Figure 2.** Cumulative progression is one minus Kaplan–Meier survival. Cox models estimate hazard ratios for high versus low risk. The manuscript defines the cutoff by maximizing survival separation in training OOF predictions. The scripts use the resulting percentile, map it to the training score distribution and apply the unrounded cutoff to assign risk groups. A score above the cutoff denotes high risk in the study. The displayed cutoff is 0.135. Validation scores are exp(−μ), where μ is the AFT log-time margin. Coverage is the fraction of progression events captured at a matched selection rate across models (141 of 619 patients overall and 70 of 309 without prior surgery). Study mode uses 3,000 stratified bootstrap draws for coverage.
3. **Figure 3.** Feature importance is normalized mean absolute TreeSHAP. The sign of the log-time contribution is reversed for risk direction. The atlas and contributions use the full fit. The atlas clips standardized Delta values to ±2.5 SD for display. Panels B–D split the external validation cohort at each unrounded training median. The lower group includes ties. The displayed medians use three decimal places. The nonlinearity test compares cohort-stratified Cox models, and LOWESS summarizes the dependence plot.
4. **Figure 4.** For training records, the code averages OOF survival probabilities across repeats and applies the hazard multiplier that minimizes the training OOF integrated Brier score. Cumulative progression probability is one minus the adjusted survival probability. Panel A displays the case scores to three decimal places and uses full precision for the calculations. Panel B pairs the example predictions with the corresponding scans in study mode. Panel C groups predictions into quintiles within each cohort at 2, 3, 4 and 5 years. Each point pairs the mean predicted risk with the Kaplan–Meier estimate of progression. Error bars show 95% confidence intervals. The smooth curves use penalized spline Cox regression with an inverse-probability-weighted fallback. The rug marks show the five-year predictions at each horizon.
5. **Figure 5.** Follow-up in years equals `followup_current_days` divided by 365.25. For the 2–5 year analysis, the code uses training OOF predictions to maximize the Youden index adjusted by inverse probability of censoring weighting (IPCW). Both validation cohorts use the same probability threshold. The first crossing at or after year 2 counts as an advance warning if it precedes MRI confirmation. Trajectories evaluate the T1 prediction over time. Sensitivity, specificity, PPV and NPV use IPCW. The observed warning rate is unweighted. Study mode uses 2,000 bootstrap draws with the threshold held fixed for panel D. NA denotes insufficient Kaplan–Meier support.

## Figure 5 outputs

| Panel | Analysis table | Plot data | Interpretation |
| --- | --- | --- | --- |
| A | `Figure5_A_risk_at_confirmation.csv` | `Figure5_a.csv` | Predicted risk at confirmation for events within 5 years. Diamonds indicate means. |
| B | `Figure5_B_lookup.csv` | `Figure5_b.csv` | Observed progression at 3, 4 and 5 years among those meeting each predicted risk threshold. |
| C | `Figure5_C_warnings.csv` | `Figure5_c.csv` | Lead times for events after year 2 through year 5. Median lead time includes only events with a prior warning. |
| D | `Figure5_D_fixed_threshold.csv` | `Figure5_d.csv` | Sensitivity, specificity, predictive values and observed warning rate. |

The training search in `Figure5_training_threshold_search.csv` operates on cumulative probabilities. The selected warning threshold (24.0% in the study) is distinct from the AFT score cutoff of 0.135 used for risk groups.

## Checks

The [synthetic tests](../tests/test_analysis.py) check cohort sizes, feature counts, risk calculations, censoring and warning timing. They also check that changing the simulated validation inputs leaves training OOF predictions, the fitted Delta model and the warning threshold search unchanged.

A complete run checks output dimensions, probability bounds, SHAP additivity, calibration groups, agreement between the Figure 5A–B analysis and plotting tables, and warning timing. The results are saved to `verification.json`.
