# Reorganization from analysis notebook version 7
- Cleared all saved outputs and original notebook metadata.
- Grouped age-cutoff sensitivity with other sensitivity analyses; moved missingness audit to data checks.
- Removed empty/retired cells, redundant reload and exploratory file discovery, and redundant under-40 MICE input preparation (the actual R helper prepares its own input).
- Moved R installation to a separate setup script; retained modeling functions and seeds.
- Removed duplicate nested-CV publication export (retained the final export); corrected ROC figure and SHAP table file labels; added canonical held-out and combined sensitivity exports.
- Source cell indices retained in metadata for traceability. No end-to-end equivalence test performed.
