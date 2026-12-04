"""
display_names.py — single source of truth for how each model/classifier
"key" (the short, lowercase name used in production_seed2_v2's folder
names, summarise_production_seed2.py's "model" CSV column, and
scripts/summarise_grid_seed1.py's GROUP_FILE_TAG) is rendered in prose,
LaTeX table headers, and plot labels.

Imported by scripts/summarise_grid_seed1.py, scripts/summarise_production_seed2.py,
scripts/plot_forest_seed2.py, scripts/plot_encoder_vs_projection.py, and
notebooks/classification_v2.ipynb -- changing a name here changes it
everywhere those read from. Never used as a key for file paths, JSON/CSV
column values, or directory names -- those all stay as the lowercase keys
below (e.g. "mlp256", not "MLP1"), so renaming a display label here never
touches any existing on-disk result.
"""

DISPLAY_NAMES = {
    "linear": "Linear probe",
    "mlp256": "MLP1",
    "mlp512x256": "MLP2",
    "knn": "KNN",
    "rf": "RF",
    "supervised": "Supervised",
}
