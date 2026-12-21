# EOBC classification in Kuwait, 2000–2019

Analysis accompanying *Population-Level Classification of Early-Onset Breast Cancer Using National Cancer Registry Data: A Comparative Analysis of Epidemiologic and Machine Learning Models in Kuwait, 2000–2019* (Hamad Abouelhassan, Eiman Alawadhi, Nourah M. Alsheridah, Ahmad Alsaber).

## Scope
Case-only classification of early versus later onset among diagnosed women; not population incidence prediction or causal inference. Primary cutoff <45; sensitivity <40. The corrected analytic extract contains 8,429 cases. Tumor behavior is excluded. The notebook preserves the original modeling functions, settings and seeds from version 7.

## Run locally with authorized data
1. Install Python 3.11 and R with Rscript on PATH. Create a virtual environment and run `pip install -r requirements.txt`.
2. Run `Rscript setup_R.R`. Original recorded R package versions: mice 3.19.0, broom 1.0.13. The setup script installs available versions, not a locked R environment.
3. Set environment variable `EOBC_DATA_PATH` to the authorized corrected CSV (or place it locally as `early-onset_dta_CORRECT.csv`). Do not commit it.
4. Start JupyterLab and execute `EOBC_analysis.ipynb` from a fresh kernel in order. Nested CV is computationally expensive. Use a fresh output directory for each run (rename/archive the existing directory before starting).

## Data access and confidentiality
Registry data are restricted and not supplied. Access requires appropriate institutional and registry authorization. The notebook expects the harmonized corrected analytic extract, not raw registry extracts. See the configuration cell for required predictor and auxiliary names; validation also requires age, both outcome columns, id_rand and behav. Generated outputs include patient-level intermediate datasets, imputation inputs and out-of-fold predictions. Keep the entire output directory private. Clear notebook outputs before committing. The ignore file is a safeguard, not a substitute for inspecting staged files.

## Analysis sequence
Data checks; preprocessing and model definitions; held-out models, bootstrap comparisons and calibration; repeated nested CV; R mice pooled logistic regression; domain and missingness sensitivity analyses; alternative age cutoff; interpretation and publication exports.

## Reproducibility status
Source cells were reorganized and syntax-checked, not executed end-to-end after reorganization. Python, scikit-learn, XGBoost and SHAP versions are recorded from the original notebook; other dependency versions are not known and are not pinned. Confirm a clean run before release. No license is assigned here pending author/institution approval. Cite the manuscript and version-specific Zenodo DOI once issued.
