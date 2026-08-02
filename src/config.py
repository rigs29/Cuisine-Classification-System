# ============================================================================
#  AUTHOR      : Rugved Kulkarni
#  DATE        : 02 August 2026
#  PROJECT     : Cognifyz Machine Learning Internship - Task 3
#  MODULE      : Central Configuration
# ----------------------------------------------------------------------------
#  DESCRIPTION :
#  Every module in this project used to build file paths with 'os.getcwd()',
#  which breaks when scripts live inside the 'src/' folder. This single
#  configuration module centralises ALL file paths so that every script works
#  no matter which working directory the user launches it from.
#
#  Directory layout:
#      Cuisine-Classification-System/
#      |-- app.py                  (Streamlit application)
#      |-- data/raw/               (original dataset)
#      |-- data/processed/         (preprocessed/engineered/split files)
#      |-- models/                 (trained model .pkl files)
#      |-- src/                    (this package: pipeline scripts)
#      |-- visualizations/         (interactive Plotly HTML charts)
#      |-- reports/                (markdown reports)
#      |-- tests/                  (pytest test suite)
#      |-- notebooks/              (experiment notebook)
#      |-- demo/                   (demo video + thumbnail)
#      |-- assets/                 (banners/logos/icons)
# ============================================================================


# ----------------------------------------------------------------------------
# 1. IMPORTS
# ----------------------------------------------------------------------------
# os.path : builds cross-platform file paths.
# pathlib : provides the modern, reliable way to compute the project root.
import os
from pathlib import Path

# ----------------------------------------------------------------------------
# 2. PROJECT ROOT
# ----------------------------------------------------------------------------
# config.py lives in  <root>/src/config.py  -> parent is 'src', parent.parent
# is the project root. Path.resolve() removes any '..' so the path is absolute.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ----------------------------------------------------------------------------
# 3. FOLDER PATHS
# ----------------------------------------------------------------------------
DATA_DIR           = PROJECT_ROOT / "data"
RAW_DIR            = DATA_DIR / "raw"
PROCESSED_DIR      = DATA_DIR / "processed"
EXTERNAL_DIR       = DATA_DIR / "external"
NOTEBOOKS_DIR      = PROJECT_ROOT / "notebooks"
SRC_DIR            = PROJECT_ROOT / "src"
MODELS_DIR         = PROJECT_ROOT / "models"
VISUALIZATIONS_DIR = PROJECT_ROOT / "visualizations"
REPORTS_DIR        = PROJECT_ROOT / "reports"
TESTS_DIR          = PROJECT_ROOT / "tests"
DEMO_DIR           = PROJECT_ROOT / "demo"
ASSETS_DIR         = PROJECT_ROOT / "assets"

# ----------------------------------------------------------------------------
# 4. FILE PATHS (data)
# ----------------------------------------------------------------------------
RAW_DATASET_FILENAME       = "Dataset.csv"
PREPROCESSED_FILENAME      = "Dataset_Preprocessed.csv"
FEATURES_FILENAME          = "Dataset_Features.csv"
TRAIN_TEST_FILENAME        = "Dataset_TrainTest.npz"

# Raw dataset (candidate names checked in order by the loaders).
RAW_DATASET_CANDIDATES = [
    RAW_DIR / RAW_DATASET_FILENAME,
    RAW_DIR / "Cognifyz Dataset.csv",
]

# The canonical path to the original raw file used by the whole pipeline.
RAW_DATASET_PATH    = RAW_DIR / RAW_DATASET_FILENAME
PREPROCESSED_PATH   = PROCESSED_DIR / PREPROCESSED_FILENAME
FEATURES_PATH       = PROCESSED_DIR / FEATURES_FILENAME
TRAIN_TEST_PATH     = PROCESSED_DIR / TRAIN_TEST_FILENAME

# ----------------------------------------------------------------------------
# 5. FILE PATHS (models)
# ----------------------------------------------------------------------------
LR_MODEL_FILENAME = "logistic_regression.pkl"
RF_MODEL_FILENAME = "random_forest.pkl"

LR_MODEL_PATH = MODELS_DIR / LR_MODEL_FILENAME
RF_MODEL_PATH = MODELS_DIR / RF_MODEL_FILENAME

# ----------------------------------------------------------------------------
# 6. FILE PATHS (visualizations / reports)
# ----------------------------------------------------------------------------
# EDA charts.
CUISINE_DISTRIBUTION_CHART    = VISUALIZATIONS_DIR / "cuisine_distribution.html"
TOP_15_CUISINES_CHART         = VISUALIZATIONS_DIR / "top_15_cuisines.html"
CITY_VS_CUISINE_CHART         = VISUALIZATIONS_DIR / "city_vs_cuisine_heatmap.html"
RATING_VS_CUISINE_CHART       = VISUALIZATIONS_DIR / "rating_vs_cuisine.html"
PRICE_RANGE_VS_CUISINE_CHART  = VISUALIZATIONS_DIR / "price_range_vs_cuisine.html"
VOTES_VS_CUISINE_CHART        = VISUALIZATIONS_DIR / "votes_vs_cuisine.html"

# Confusion matrices.
LR_CONFUSION_CHART = VISUALIZATIONS_DIR / "confusion_matrix_top10.html"
RF_CONFUSION_CHART = VISUALIZATIONS_DIR / "confusion_matrix_rf_top10.html"

# Model-comparison charts.
COMPARISON_ACCURACY_CHART  = VISUALIZATIONS_DIR / "comparison_accuracy.html"
COMPARISON_PRECISION_CHART = VISUALIZATIONS_DIR / "comparison_precision.html"
COMPARISON_RECALL_CHART    = VISUALIZATIONS_DIR / "comparison_recall.html"
COMPARISON_F1_CHART        = VISUALIZATIONS_DIR / "comparison_f1.html"
COMPARISON_DASHBOARD_CHART = VISUALIZATIONS_DIR / "comparison_dashboard.html"

# Reports.
CODE_REVIEW_REPORT_PATH = REPORTS_DIR / "CODE_REVIEW_REPORT.md"
MODEL_EVALUATION_PATH   = REPORTS_DIR / "MODEL_EVALUATION.md"
PROJECT_REPORT_PATH     = REPORTS_DIR / "PROJECT_REPORT.md"

# ----------------------------------------------------------------------------
# 7. SHARED PIPELINE CONSTANTS
# ----------------------------------------------------------------------------
# Random seed used by EVERY module so results are reproducible.
RANDOM_STATE = 42

# 20% of the data is held out for testing, 80% for training.
TEST_SIZE = 0.20

# ----------------------------------------------------------------------------
# 8. FEATURE DEFINITIONS (shared by feature_engineering.py and app.py)
# ----------------------------------------------------------------------------
# Numeric features, in the EXACT order used during training.
NUMERIC_FEATURES = [
    "Longitude",
    "Latitude",
    "Average Cost for two",
    "Price range",
    "Aggregate rating",
    "Votes",
]

# Heavily right-skewed numeric columns that were log1p-transformed.
LOG_TRANSFORM_COLUMNS = ["Average Cost for two", "Votes"]

# Nominal categorical features (no natural order) to be one-hot encoded.
CATEGORICAL_FEATURES = [
    "City",
    "Country Code",
    "Currency",
    "Has Table booking",
    "Has Online delivery",
    "Is delivering now",
]

# Rare categories appearing fewer than this many times are grouped into a
# single 'infrequent' dummy column.
OHE_MIN_FREQUENCY = 20

# The two target-related columns are NOT input features.
TARGET_COLUMNS = ["Primary_Cuisine", "Cuisine_Label"]


# ----------------------------------------------------------------------------
# 9. PATH HELPER
# ----------------------------------------------------------------------------
def ensure_dir(path: Path) -> Path:
    """Create the directory (and parents) for a given path if missing.

    Args:
        path: A Path or str pointing to a file or folder.

    Returns:
        The same path (as a Path), ready to use.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


# Simple alias that works from anywhere.
def resolve(path) -> str:
    """Convert a Path or str to an absolute string path.

    Args:
        path: A Path or string.

    Returns:
        The absolute path as a string (for os.path.join compatibility).
    """
    return str(Path(path).resolve())


# Keep a string version of the project root for scripts that use os.path.
PROJECT_ROOT_STR = str(PROJECT_ROOT)

# Show the resolved root once when imported directly (useful for debugging).
if __name__ == "__main__":
    print(f"Project root : {PROJECT_ROOT}")
    print(f"Raw dataset  : {RAW_DATASET_PATH}")
    print(f"Preprocessed : {PREPROCESSED_PATH}")
    print(f"Features     : {FEATURES_PATH}")
    print(f"Train/test   : {TRAIN_TEST_PATH}")
    print(f"LR model     : {LR_MODEL_PATH}")
    print(f"RF model     : {RF_MODEL_PATH}")

