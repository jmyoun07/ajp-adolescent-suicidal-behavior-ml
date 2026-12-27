# Revision analyses

Scripts added during peer review. All estimates in the revised manuscript use the corrected YRBSS response codes (`match_yrbss.py`), the stratified cluster bootstrap (`design.py`), and the 21 predictor models as the principal external validation.

## Workspace

```bash
python revision/setup_workspace.py <workspace folder>
```

This command creates `repo/` (40 predictor analysis and all additional checks) and `repo21/` (integrated comparison with the 21 comparable predictors). Run the scripts from inside these folders. Survey files must then be added to both:

1. Put the KYRBS files `kyrbs2020.sav` to `kyrbs2024.sav` in `Raw data/`, and the WHO 2007 reference files `bmi-boys-z-who-2007-exp.xlsx` and `bmi-girls-z-who-2007-exp.xlsx` in `build/`. Run `python build/build_kyrbs2020_2024_paper_selected.py`.
2. Put `2023XXH-SPSS.sps` and `XXH2023_YRBS_Data.dat` in `data/yrbss_raw/`. Run `python analysis/build_yrbss2023_selected_40predictor_reference.py`.

## Files from the original pipeline

Several scripts take a `<project folder>` or `<raw data folder>` argument. The raw data folder is `<project folder>/raw data`. It holds the outputs of the original pipeline and is not part of this repository, as it contains individual level predictions. It can be rebuilt with the scripts in `analysis/` and needs this layout:

- `01_primary_results/kyrbs_internal/` (including `best_hyperparameters.json`) and `01_primary_results/yrbss_external/`
- `02_sensitivity_analyses/` (results of the 38, 28, and 21 predictor models)
- `03_supplementary_tables/`
- `04_metadata/` (copy of `metadata/`)
- `07_row_level_predictions_REVIEW_BEFORE_UPLOAD/` (`kyrbs_internal_test_predictions.csv` and `yrbss_external_validation_predictions.csv`)

Numbered folders that are named below refer to this local folder. Table and figure numbers refer to the revised manuscript and its supplementary file.

## Integrated staged framework

Run the commands in `repo/` of the workspace described above.

1. `python refit.py <project folder>` refits the three selected models and reports agreement with the stored predictions.
2. `python comparators.py plan`, `python comparators.py attempt`, and `python comparators.py multi` tune the conventional comparators.
3. `python evaluate.py <project folder> 1000 KYRBS` and the same command with `YRBSS` write the results with 1,000 bootstrap resamples.
4. `python figure6.py` draws Fig. S1.

Software used: Python 3.11, scikit-learn 1.9.0, XGBoost 3.2.0, LightGBM 4.6.0, CatBoost 1.2.10, Optuna 4.9.0. T1 is reproduced exactly; T2 and T3 differ slightly from the stored predictions (Note S2).

## Analysis of all suicide response patterns

Run after the integrated staged framework steps, in the same working layout.

1. `python inclusive_tune.py I1`, and the same command with `I2`, `I3`, `IA`, and `IU`, tune the classifiers without hierarchy exclusions (task definitions are at the top of the script).
2. `python inclusive_eval.py 1000` writes the results with 1,000 bootstrap resamples.

## Corrected SHAP analysis

The SHAP part of `scripts/create_ajp_style_figures.py` and `06_figures/Figure5_shap_beeswarm.jpg` are superseded. That code used the wrong rows for T2 and T3 and omitted the category conversion used in model fitting.

1. `python shap_stage.py 1000 <project folder>` writes SHAP values, importance, category means, and checks.
2. `python figure5_shap.py` draws the corrected Fig. 5.
3. For the YRBSS sensitivity analysis (10 predictors, coding in `match_yrbss.py`), use `common_matched_codes.py` in place of `common.py` in a separate copy of the working layout, then run `python evaluate.py <project folder> 1000 YRBSS`.

## Final YRBSS estimates

Every YRBSS estimate in the revised manuscript uses response codes matched to KYRBS (`match_yrbss.py`) and the refitted models. YRBSS files in `01_primary_results/`, `02_sensitivity_analyses/`, `03_supplementary_tables/`, `08_integrated_vs_conventional/`, and `09_all_response_patterns/` use the codes before correction and are kept for comparison only. KYRBS files are unchanged.

1. `python refit_sets.py <raw data folder> 1000` refits the 40, 38, 28, and 21 predictor models and writes the results with 1,000 bootstrap resamples.
2. `python external_tables.py <raw data folder>` writes subgroup results, predictor distributions, calibration points, and Figs. 2 to 4.

## Principal external validation

The principal external validation in the revised manuscript uses the 21 predictor models (direct and derived mappings only). The 28 and 40 predictor external analyses are secondary. Files created before this change describe the 40 predictor analysis as primary.

1. `python harmonization_checks.py <raw data folder> 1000` writes the results of Table S5 and Note S2.
2. `python external_figures.py <raw data folder>` writes Figs. 2 to 4 with both predictor sets and replaces the figure section of `external_tables.py`.
3. Table S9 (hierarchy consistent adolescents, 21 predictors): in `repo21/`, run `comparators.py` (plan, attempt, multi) and `python evaluate.py <project folder> 1000 KYRBS` (also `YRBSS`). `setup_workspace.py` installs the 21 predictor list and `evaluate_21predictors.py` under these names. The fitted 21 predictor models must be present as `repo21/results/staged_primary.joblib`.

## Alcohol recoding

In `build_yrbss2023_selected_40predictor_reference.py` the skip code 9999 is overwritten by the recorded answer for `AC_DAYS` and `AC_DRUNK`. `match_yrbss.py` corrects this, and all revised YRBSS results use the corrected codes.

`python alcohol_checks.py <raw data folder> 1000 <folder with KYRBS .sav files> <40, 28, 21, or verify>` writes the results of Note S2.

## Reference periods

`python recall_checks.py <raw data folder> 1000 <40 or 21>` writes the inputs for Note S2. Outcomes and predictors come from the same survey, and no result describes future behavior.

## Comparison between stages

`python stage_checks.py <raw data folder> <40 or 21> <own, logistic_regression, or xgboost> 50` writes the inputs of Table S8 and Note S2. The selected models of `own` are the stored refitted models.

## Single characteristics

`python correlate_effects.py` writes the input for Note S2 and requires the files built by the earlier steps.

## Excluded participants

`python exclusion_checks.py 1000` writes the input of Table S3 and Note S2 and requires the files built by the earlier steps.

## Predictor set and algorithm

`python algorithm_checks.py <raw data folder> fit` and then `python algorithm_checks.py <raw data folder> boot 1000` write the input of Table S5 and Note S2. `refit_sets.py` must be run first. The analysis requires the files built by the earlier steps.

## Class weights and hyperparameters

`python class_balance_checks.py <raw data folder> 1000` and `python integrated_hyperparameters.py <results folder, 40 predictors> <results folder, 21 predictors>` write the input of Table S4 and Note S2. `refit_sets.py` and `algorithm_checks.py` must be present and the first must be run before. The analysis requires the files built by the earlier steps.

## Threshold selection

`python threshold_checks.py <raw data folder> 1000` writes the input of Note S2. `refit_sets.py` must be run first, and `class_balance_checks.py` must be present. The analysis requires the files built by the earlier steps.

## Stratified bootstrap

`design.py` provides the stratified cluster bootstrap and is used by every analysis script. All confidence intervals in folders 08 to 21 that belong to the revised manuscript were recalculated; files listed as superseded above and the original interval files in `01_primary_results/` and `02_sensitivity_analyses/` keep the unstratified procedure.

`python bootstrap_checks.py <raw data folder> 1000 10000` writes the input of Table S7 and Note S2. `refit_sets.py` must be run first.

XGBoost fits depend on the number of threads. The stored result of `alcohol_checks.py` for the 40 predictor set requires `OMP_NUM_THREADS=4`.

## Candidate algorithms

`python candidate_checks.py <raw data folder> fit`, then `python candidate_checks.py <raw data folder> boot 1000`, then `python candidate_extra_checks.py <raw data folder> mask` and `threads`.

`refit_sets.py`, `evaluate.py`, `shap_stage.py`, and `algorithm_checks.py` must be run first.

## Brier score and calibration

`python brier_checks.py <raw data folder> 1000`, then `python external_figures.py <raw data folder>`.

`refit_sets.py` must be run first.

## Threshold free discrimination

`python discrimination_checks.py 1000`.

`refit_sets.py` and `algorithm_checks.py` must be run first.

## Distress items, prevalence, and local development

`python distress_checks.py <raw data folder> 1000` and `python prevalence_checks.py <raw data folder> 1000`.

`refit_sets.py` and `algorithm_checks.py` must be run first.

## Risk groups

`python strata_checks.py <raw data folder> 1000`

`refit_sets.py` and `algorithm_checks.py` must be run first.

## Framework without the plan item

`python planfree_tune.py A1 40`, `python planfree_tune.py A1 21`, `python planfree_tune.py A2 21`

`python planfree_eval.py <folder with staged_primary.joblib of the 21 predictor models> 1000`

`inclusive_tune.py IA` must be run first; it supplies the second model with 40 predictors.

## One algorithm at every stage

`python uniform_checks.py <raw data folder> boot 1000`

`python uniform_checks.py <raw data folder> shap 1000`

`candidate_checks.py` and `algorithm_checks.py` must be run first; their stored predictions are reused.

## Differences between the surveys

`python country_checks.py <raw data folder> 1000 profile` (also `mix`, `items`, `extra`; `recal` with 500)

`python country_figure.py <raw data folder> 0`

`refit_sets.py` must be run first.

## Data processing checks

`python editor_checks.py 1000 <folder with the raw KYRBS .sav files>`

## Order of the suicide items

`python order_checks.py 1000 order`

`python order_checks.py 1000 add 40 <folder of the 40 predictor analysis>` (also `add 21` with the folder of the 21 predictor analysis)

The fitted models of the integrated comparison must exist first.

## Logistic regression and independent SHAP check

`python explain_checks.py <raw data folder> lr 1000`

`python explain_checks.py <raw data folder> shap 500 40`

`python explain_checks.py <raw data folder> rows`

Run `candidate_checks.py` and `shap_stage.py` first.

## Mapping quality, number of predictors, and calibration

`python harmonization_number_checks.py <raw data folder> 100 number`

`python harmonization_number_checks.py <raw data folder> 1000 cal`

Run `candidate_checks.py` first.
