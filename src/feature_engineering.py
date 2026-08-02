# ============================================================================
#  AUTHOR      : Rugved Kulkarni
#  DATE        : 02 August 2026
#  PROJECT     : Cognifyz Machine Learning Internship - Task 3
#  MODULE      : Feature Engineering
# ----------------------------------------------------------------------------
#  DESCRIPTION :
#  This script performs FEATURE ENGINEERING on the preprocessed dataset
#  (Dataset_Preprocessed.csv) to create a final feature matrix that is ready
#  for the machine-learning model in the next module.
#
#  The feature-engineering pipeline performs these professional steps:
#    1. LOAD the preprocessed dataset.
#    2. SELECT useful features / REMOVE unnecessary columns
#         - Drop identifiers (Restaurant ID).
#         - Drop high-cardinality text-derived codes (Name, Address,
#           Locality, Locality Verbose) that carry little generalisable
#           signal for cuisine classification.
#         - Drop rating-derived columns (Rating color, Rating text) that
#           simply restate Aggregate rating.
#         - Drop constant columns (Switch to order menu) with no variance.
#    3. ENCODE remaining categorical variables
#         - One-hot encode City, Country Code, Currency and the Yes/No
#           booking/delivery flags (readable labels restored from the raw
#           file so the columns have meaningful names).
#         - Rare categories are grouped into a single "infrequent" column
#           to avoid exploding the feature space.
#    4. SCALE numerical features when required
#         - log1p() reduces the skew of 'Average Cost for two' and 'Votes'.
#         - StandardScaler standardises every numeric feature (mean 0,
#           standard deviation 1) so distance-based models treat them
#           equally.
#    5. DISPLAY the final feature matrix (shape, head, dtypes).
#    6. DISPLAY the target labels distribution.
#    7. SAVE the engineered data as Dataset_Features.csv.
#
#  IMPORTANT:
#    - NO model is trained in this module; training happens next.
#    - Every transformation is implemented as its own function and is
#      explained in plain, beginner-friendly language as the script runs.
# ============================================================================


# ----------------------------------------------------------------------------
# 1. IMPORTS
# ----------------------------------------------------------------------------
# os              : builds file paths that work on any operating system.
# numpy / pandas  : numerical and tabular data handling.
# OneHotEncoder   : converts categorical values into 0/1 dummy columns.
# StandardScaler  : standardises numeric features to mean 0, std 1.
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Allow direct execution (e.g. 'python src/feature_engineering.py') by adding
# the project root to sys.path so 'from src import config' always resolves.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config


# ----------------------------------------------------------------------------
# 2. CONSTANTS & CONFIGURATION
# ----------------------------------------------------------------------------
# The input file produced by the preprocessing module.
PREPROCESSED_FILENAME = config.PREPROCESSED_FILENAME

# The raw file is loaded ONLY to recover readable category names (e.g. the
# actual city name instead of an ordinal code). If it is not present, the
# script falls back gracefully to the encoded integer categories.
RAW_FILENAMES = ["Dataset.csv", "Cognifyz Dataset.csv"]

# The output file produced by this module.
OUTPUT_FILENAME = config.FEATURES_FILENAME

# ---------------------------------------------------------------------------
# COLUMN ROLES
# ---------------------------------------------------------------------------
# Columns that are NOT useful as generalisable features for cuisine
# classification. Each is removed for a documented reason.
DROP_COLUMNS = [
    "Restaurant ID",          # unique identifier, no predictive meaning
    "Restaurant Name",        # every restaurant has its own name (high cardinality)
    "Address",                # too specific, does not generalise
    "Locality",               # too specific, does not generalise
    "Locality Verbose",       # duplicate of Locality at a finer grain
    "Rating color",           # derived directly from Aggregate rating
    "Rating text",            # derived directly from Aggregate rating
    "Switch to order menu",   # same value for every row (zero variance)
]

# Numeric features that will be standardised (and log-transformed where
# heavily skewed).
NUMERIC_FEATURES = [
    "Longitude",
    "Latitude",
    "Average Cost for two",
    "Price range",
    "Aggregate rating",
    "Votes",
]

# Heavily right-skewed numeric columns. A log1p transform makes them far
# more Gaussian-like so the scaler works better.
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
# single 'infrequent' dummy column. This keeps the feature matrix compact.
OHE_MIN_FREQUENCY = 20


# ----------------------------------------------------------------------------
# 3. HELPER / UTILITY FUNCTIONS
# ----------------------------------------------------------------------------
def print_section(title: str) -> None:
    """Print a clear section banner so the output is easy to read.

    Args:
        title: The heading text to display for this section.
    """
    print("\n" + "=" * 80)
    print(title.upper())
    print("=" * 80)


def print_info(message: str) -> None:
    """Print a beginner-friendly explanation of the current step.

    Args:
        message: The plain-language explanation to display.
    """
    print(f"\n[INFO] {message}")


def load_preprocessed_data() -> pd.DataFrame:
    """Load Dataset_Preprocessed.csv from disk.

    Returns:
        A pandas DataFrame containing the preprocessed dataset.

    Raises:
        FileNotFoundError: If the preprocessed file does not exist.
        ValueError:       If the file exists but cannot be parsed.
    """
    file_path = config.PROCESSED_DIR / PREPROCESSED_FILENAME

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"'{PREPROCESSED_FILENAME}' not found in the current directory. "
            "Please run preprocessing.py first."
        )

    print(f"[OK] Found dataset: {file_path}")
    try:
        # 'utf-8-sig' correctly handles the BOM written by the previous module.
        df = pd.read_csv(file_path, encoding="utf-8-sig")
        if df.empty:
            raise ValueError(f"'{PREPROCESSED_FILENAME}' contains no data rows.")
        print(f"[OK] Successfully loaded {len(df):,} rows from "
              f"'{PREPROCESSED_FILENAME}'.")
        return df
    except UnicodeDecodeError as decode_error:
        raise ValueError(
            f"'{PREPROCESSED_FILENAME}' could not be decoded. "
            f"Decode error: {decode_error}"
        ) from decode_error
    except pd.errors.ParserError as parse_error:
        raise ValueError(
            f"'{PREPROCESSED_FILENAME}' could not be parsed as CSV. "
            f"Parser error: {parse_error}"
        ) from parse_error


def load_raw_data_safely():  # -> pd.DataFrame | None
    """Try to load the raw dataset purely to recover readable category names.

    This is optional. If the raw file is missing, the script simply uses the
    encoded integer categories (with a warning) and continues normally.

    Returns:
        A DataFrame of readable raw columns, or None if unavailable.
    """
    for file_name in RAW_FILENAMES:
        file_path = os.path.join(str(config.RAW_DIR), file_name)
        if os.path.exists(file_path):
            try:
                raw = pd.read_csv(file_path, encoding="utf-8-sig")
                print(f"[OK] Raw file '{file_name}' loaded so that category "
                      f"columns can be given readable names.")
                return raw[
                    [
                        "Restaurant ID",
                        "City",
                        "Country Code",
                        "Currency",
                        "Has Table booking",
                        "Has Online delivery",
                        "Is delivering now",
                    ]
                ]
            except Exception:  # noqa: BLE001 - fall back to encoded labels
                pass
    print("[WARN] Raw file not found - using ordinal-encoded categories "
          "for one-hot encoding.")
    return None


def merge_readable_labels(df: pd.DataFrame, raw_df):  # -> pd.DataFrame
    """Attach readable category names to the preprocessed rows.

    The preprocessed file stores City/Currency/Yes-No flags as ordinal codes.
    For professional, interpretable one-hot column names we merge the original
    text values from the raw file, joined on Restaurant ID.

    Args:
        df:     The preprocessed DataFrame.
        raw_df: The raw DataFrame subset, or None to skip.

    Returns:
        A DataFrame with extra readable '*_lbl' columns (when raw_df is given).
    """
    if raw_df is None:
        return df.copy()

    # suffixes: left (preprocessed) keeps no suffix, right (raw) gets '_lbl'.
    merged = df.merge(raw_df, on="Restaurant ID", how="left", suffixes=("", "_lbl"))

    # The '_lbl' columns hold the readable names for the encoded columns.
    lbl_columns = ["City_lbl", "Currency_lbl", "Has Table booking_lbl",
                   "Has Online delivery_lbl", "Is delivering now_lbl"]
    for col in lbl_columns:
        # Any row that could not be matched is labelled clearly as unknown.
        merged[col] = merged[col].fillna("Unknown")

    print("Readable category names attached: "
          + ", ".join(lbl_columns))
    return merged


def drop_unnecessary_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Remove columns that are not useful features for the model.

    Args:
        df: DataFrame with readable labels attached.

    Returns:
        DataFrame containing only candidate feature + target columns.
    """
    print_section("Step 2 - Select Useful Features / Remove Unnecessary Columns")

    # Columns we actually intend to keep.
    keep_columns = (
        NUMERIC_FEATURES
        + CATEGORICAL_FEATURES
        + ["Primary_Cuisine", "Cuisine_Label"]
    )

    # Drop the explicitly listed unnecessary columns (if present).
    dropped = []
    for col in DROP_COLUMNS:
        if col in df.columns:
            dropped.append(col)
            df = df.drop(columns=[col])

    print(f"Dropped {len(dropped)} unnecessary column(s):")
    for col in dropped:
        print(f"  - {col}")

    # Layer 2: automatically drop any remaining constant column (zero variance)
    # because a feature that never changes cannot help a model.
    constant_cols = [col for col in df.columns if df[col].nunique() <= 1]
    for col in constant_cols:
        if col not in ("Primary_Cuisine", "Cuisine_Label"):
            print(f"  - {col} (constant value, zero variance)")
            df = df.drop(columns=[col])

    # Layer 3: safety check - make sure the target columns are still present.
    missing_expected = [c for c in ("Primary_Cuisine", "Cuisine_Label")
                        if c not in df.columns]
    if missing_expected:
        raise KeyError(f"Missing expected target column(s): {missing_expected}")

    print(f"\nColumns remaining: {df.shape[1]} (features + target)")

    print_info(
        "Why remove these? Identifiers and free-text fields (name, address) "
        "have a unique value for almost every row, so a model cannot learn a "
        "generalisable pattern from them. Rating color/text simply repeat the "
        "Aggregate rating, and a constant column provides zero information. "
        "Removing them reduces noise and prevents overfitting."
    )
    return df


def one_hot_encode(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode the remaining categorical variables.

    Nominal categories (city, currency, Yes/No flags) have NO natural order,
    so ordinal codes would mislead the model. One-hot encoding creates a
    0/1 column per category instead. Rare categories are grouped together
    with 'infrequent_if_exist' to keep the feature count under control.

    Args:
        df: DataFrame after column removal.

    Returns:
        A DataFrame with the encoded dummy columns added, and the original
        categorical columns removed.
    """
    print_section("Step 3 - Encode Remaining Categorical Variables")

    # Decide which columns hold the actual category values to encode.
    # Prefer the readable *_lbl column when it exists, else the encoded one.
    encode_map = {}
    for cat in CATEGORICAL_FEATURES:
        lbl_col = f"{cat}_lbl"
        if cat == "Country Code":
            # Country Code is already the real numeric code; keep it as-is.
            encode_map[cat] = df[cat]
        elif lbl_col in df.columns:
            encode_map[cat] = df[lbl_col]
        else:
            # Fall back to the ordinal code with a readable-ish label.
            encode_map[cat] = df[cat]

    cat_df = pd.DataFrame(encode_map)

    print(f"Categorical features to encode: {len(cat_df.columns)}")
    for col in cat_df.columns:
        print(f"  - {col} ({cat_df[col].nunique():,} unique values)")

    # 'infrequent_if_exist' tells the encoder to absorb rare categories into
    # one shared dummy column (they carry little signal on their own).
    encoder = OneHotEncoder(
        handle_unknown="infrequent_if_exist",
        min_frequency=OHE_MIN_FREQUENCY,
        sparse_output=False,  # return a dense array we can turn into a DataFrame
    )

    encoded_array = encoder.fit_transform(cat_df)

    # Build readable feature names, e.g. 'City_New Delhi' or 'Currency_USD'.
    # We sanitise the raw names so they are safe as CSV/model column names.
    def sanitize(name: str) -> str:
        return "".join(ch if ch.isalnum() or ch == " " else "_"
                       for ch in name).strip().replace(" ", "_")

    raw_names = encoder.get_feature_names_out(cat_df.columns.tolist())
    feature_names = [sanitize(name) for name in raw_names]

    encoded_df = pd.DataFrame(encoded_array, columns=feature_names, index=df.index)
    encoded_df = encoded_df.astype(int)  # 0/1 dummy columns

    infrequent_cols = [c for c in feature_names if "infrequent" in c]
    if infrequent_cols:
        print(f"\nRare categories grouped into: {infrequent_cols}")

    print(f"\nOne-hot encoding produced {encoded_df.shape[1]} dummy columns.")

    # Remove the original categorical columns (and any *_lbl helpers).
    cols_to_drop = [col for col in df.columns
                    if col in CATEGORICAL_FEATURES or col.endswith("_lbl")]
    df = df.drop(columns=cols_to_drop)

    # Attach the dummy columns to what remains (numeric features + target).
    df = pd.concat([df, encoded_df], axis=1)

    print_info(
        "Why one-hot encode instead of using the ordinal codes? Columns like "
        "'City' or 'Currency' have no natural order - 'New Delhi' is not "
        "'greater than' 'Mumbai'. Giving them 0/1 dummy columns lets the model "
        "treat every category fairly. Rare categories are merged into one "
        "'infrequent' bucket so we do not create hundreds of near-empty columns."
    )
    return df


def scale_numeric_features(df: pd.DataFrame) -> pd.DataFrame:
    """Log-transform (where needed) and standardise the numeric features.

    Steps:
      1. log1p() on heavily skewed columns (Average Cost for two, Votes)
         to pull in the long tail.
      2. StandardScaler on all numeric features so each has mean ~0 and
         standard deviation ~1.

    Args:
        df: DataFrame after one-hot encoding.

    Returns:
        A DataFrame with the scaled numeric columns, original numeric
        columns replaced, and non-numeric columns untouched.
    """
    print_section("Step 4 - Scale Numerical Features")

    # --- 4a. log1p transform for skewed columns ----------------------------
    print("Applying log1p transform to heavily skewed numeric columns:")
    for col in LOG_TRANSFORM_COLUMNS:
        if col in df.columns:
            before_skew = df[col].skew()
            df[col] = np.log1p(df[col])
            after_skew = df[col].skew()
            print(f"  - {col}: skew {before_skew:,.2f} -> {after_skew:,.2f}")

    print_info(
        "Why log1p? 'Average Cost for two' and 'Votes' are right-skewed "
        "(a few huge values, many small ones). log1p compresses the scale, "
        "so the model is not dominated by a handful of extremely expensive "
        "or extremely popular restaurants."
    )

    # --- 4b. StandardScaler on all numeric features ------------------------
    # The remaining numeric columns are the original continuous / ordinal
    # features (the one-hot columns are already 0/1 and need no scaling).
    numeric_cols = [col for col in NUMERIC_FEATURES if col in df.columns]

    print(f"\nStandard scaling applied to numeric columns: {numeric_cols}")

    scaler = StandardScaler()
    scaled_array = scaler.fit_transform(df[numeric_cols])

    # Keep the original column names, but they now contain scaled values.
    scaled_df = pd.DataFrame(scaled_array, columns=numeric_cols, index=df.index)

    df = df.drop(columns=numeric_cols)
    df = pd.concat([scaled_df, df], axis=1)

    print("\nAfter scaling, each numeric feature has mean ~0 and std ~1.")
    print("Example (first row, first 3 numeric features):")
    print(df[numeric_cols].head(1).to_string(index=False))

    print_info(
        "Why standardise? Features are measured on very different scales "
        "(e.g. longitude spans hundreds, votes span thousands, ratings span "
        "0-5). StandardScaler rescales each feature to mean 0 and standard "
        "deviation 1, which is essential for distance-based algorithms "
        "(e.g. logistic regression, SVM) so no single feature dominates."
    )
    return df


def display_feature_matrix(df: pd.DataFrame) -> None:
    """Display the final feature matrix.

    Args:
        df: The complete DataFrame after encoding and scaling.
    """
    print_section("Step 5 - Feature Matrix")

    # Everything except the two target columns is an input feature.
    feature_cols = [c for c in df.columns
                    if c not in ("Primary_Cuisine", "Cuisine_Label")]
    feature_df = df[feature_cols]

    print(f"Feature matrix shape : {feature_df.shape[0]:,} rows "
          f"x {feature_df.shape[1]:,} features")
    print(f"Missing values       : {int(feature_df.isna().sum().sum()):,}")

    print("\nFirst 5 rows of the feature matrix (scaled/encoded values):")
    with pd.option_context("display.max_columns", None, "display.width", 200):
        print(feature_df.head(5).to_string())

    print("\nData types summary:")
    print(feature_df.dtypes.value_counts().to_string())

    print_info(
        "This is what the model will actually see. Every column is now "
        "numeric: scaled continuous features, standardised ordinal features "
        "and 0/1 one-hot dummies. There are no missing values, so the data "
        "is ready for model training."
    )


def display_target_labels(df: pd.DataFrame) -> None:
    """Display the target labels and their class distribution.

    Args:
        df: The complete DataFrame after encoding and scaling.
    """
    print_section("Step 6 - Target Labels")

    num_classes = df["Cuisine_Label"].nunique()
    print(f"Number of cuisine classes : {num_classes:,}")
    print(f"Target column             : Cuisine_Label (numeric)")

    print("\nClass distribution (top 10 cuisines):")
    distribution = df["Primary_Cuisine"].value_counts().head(10)
    print(distribution.to_string())

    print_info(
        "The target is 'Cuisine_Label' - a number for each primary cuisine. "
        "We keep the readable 'Primary_Cuisine' column alongside it so we can "
        "always translate a predicted number back to a real cuisine name. "
        "Notice the class imbalance: North Indian dominates, which is "
        "important for the model-building step."
    )


def save_features(df: pd.DataFrame) -> str:
    """Save the engineered feature matrix to a CSV file.

    Args:
        df: The final engineered DataFrame.

    Returns:
        The full path where the file was saved.
    """
    print_section("Step 7 - Save Processed Data")

    output_path = config.PROCESSED_DIR / OUTPUT_FILENAME

    # index=False avoids writing row numbers; utf-8-sig keeps Excel compatibility.
    df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"[OK] Engineered dataset saved to : {output_path}")
    print(f"     Rows : {len(df):,}  |  Columns : {df.shape[1]:,}")

    print_info(
        "The engineered features (scaled numerical + one-hot categorical) "
        "are saved together with the target labels ('Cuisine_Label' and the "
        "readable 'Primary_Cuisine') so the model-building module can load "
        "one single, model-ready file."
    )
    return output_path


def print_engineering_summary(df: pd.DataFrame, original_cols: int) -> None:
    """Print a professional summary of the whole feature-engineering pipeline.

    Args:
        df:            The final engineered DataFrame.
        original_cols: The number of columns in the preprocessed file.
    """
    print_section("Feature Engineering Summary")

    rows, cols = df.shape
    feature_cols = [c for c in df.columns
                    if c not in ("Primary_Cuisine", "Cuisine_Label")]
    num_features = len(feature_cols)
    num_classes = df["Cuisine_Label"].nunique()

    top_cuisine = df["Primary_Cuisine"].value_counts().idxmax()
    top_count = int(df["Primary_Cuisine"].value_counts().iloc[0])

    print("Feature Engineering - Final Recap")
    print("-" * 62)
    print(f"  1. Source file             : {PREPROCESSED_FILENAME}")
    print(f"     Column count            : {original_cols:,} -> {cols:,}")
    print(f"  2. Output matrix           : {rows:,} rows x {cols:,} cols")
    print(f"  3. Input features created  : {num_features:,}")
    print(f"     (scaled numeric + one-hot categorical)      ")
    print(f"  4. Target classes          : {num_classes:,} cuisines")
    print(f"  5. Most common cuisine     : '{top_cuisine}' "
          f"({top_count:,} restaurants)")
    print(f"  6. Missing values          : {int(df.isna().sum().sum()):,}")
    print(f"  7. Output file             : {OUTPUT_FILENAME}")
    print("-" * 62)
    print("Note: No model has been trained yet. The feature matrix is ready")
    print("for the model-building module (train/test split etc.).")


# ----------------------------------------------------------------------------
# 4. MAIN FUNCTION (orchestrates the whole feature-engineering pipeline)
# ----------------------------------------------------------------------------
def main() -> None:
    """Run the full feature-engineering workflow.

    The pipeline loads the preprocessed data, then applies, in order:
      1. selecting useful features / removing unnecessary columns,
      2. one-hot encoding categorical variables,
      3. log1p + standard scaling of numeric variables,
      4. displaying the feature matrix,
      5. displaying the target labels,
      6. saving the engineered dataset,
    and finally prints a professional summary.
    """
    print("=" * 80)
    print("COGNIFYZ ML INTERNSHIP - TASK 3 : CUISINE CLASSIFICATION")
    print("Module: Feature Engineering")
    print("Author: Rugved Kulkarni | Date: 02 August 2026")
    print("=" * 80)

    try:
        # --------------------------------------------------------------------
        # LOAD the preprocessed dataset.
        # --------------------------------------------------------------------
        df = load_preprocessed_data()
        original_cols = df.shape[1]

        # Attach readable category names (optional, improves interpretability).
        raw_df = load_raw_data_safely()
        df = merge_readable_labels(df, raw_df)

        # --------------------------------------------------------------------
        # APPLY each feature-engineering step in a logical order.
        # --------------------------------------------------------------------
        df = drop_unnecessary_columns(df)
        df = one_hot_encode(df)
        df = scale_numeric_features(df)

        # --------------------------------------------------------------------
        # DISPLAY the feature matrix and the target labels.
        # --------------------------------------------------------------------
        display_feature_matrix(df)
        display_target_labels(df)

        # --------------------------------------------------------------------
        # SAVE the engineered data.
        # --------------------------------------------------------------------
        save_features(df)

        # --------------------------------------------------------------------
        # PRINT the final professional summary.
        # --------------------------------------------------------------------
        print_engineering_summary(df, original_cols)

    except FileNotFoundError as file_error:
        print("\n[ERROR] A required data file was not found.")
        print(str(file_error))
        raise SystemExit(1) from file_error
    except ValueError as value_error:
        print("\n[ERROR] Could not process the dataset.")
        print(str(value_error))
        raise SystemExit(1) from value_error
    except KeyError as key_error:
        print("\n[ERROR] A required column is missing.")
        print(f"Missing column: {key_error}")
        raise SystemExit(1) from key_error
    except ModuleNotFoundError as module_error:
        print("\n[ERROR] A required Python library is missing.")
        print(str(module_error))
        print("Please install it with:  pip install pandas scikit-learn")
        raise SystemExit(1) from module_error
    except Exception as unexpected_error:  # noqa: BLE001 - keep script robust
        print("\n[ERROR] An unexpected error occurred.")
        print(f"Details: {unexpected_error}")
        raise SystemExit(1) from unexpected_error
    else:
        print("\n" + "=" * 80)
        print("FEATURE ENGINEERING COMPLETED SUCCESSFULLY")
        print("=" * 80)


# ----------------------------------------------------------------------------
# 5. ENTRY POINT
# ----------------------------------------------------------------------------
# Ensures main() runs only when this file is executed directly
# (e.g. 'python feature_engineering.py'), not when imported elsewhere.
if __name__ == "__main__":
    main()

