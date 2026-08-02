# ============================================================================
#  AUTHOR      : Rugved Kulkarni
#  DATE        : 02 August 2026
#  PROJECT     : Cognifyz Machine Learning Internship - Task 3
#  MODULE      : Dataset Preprocessing
# ----------------------------------------------------------------------------
#  DESCRIPTION :
#  This script preprocesses the ORIGINAL raw restaurant dataset (Dataset.csv)
#  and prepares it for the "Cuisine Classification" machine-learning task.
#
#  The preprocessing pipeline performs these professional steps:
#    1. Handle missing values      -> drop rows with missing TARGET (Cuisines),
#                                     fill any remaining input-cell gaps.
#    2. Remove duplicate records   -> keep only the first occurrence.
#    3. Extract the PRIMARY cuisine -> "North Indian, Chinese" becomes
#                                      "North Indian" (the first item).
#    4. Encode categorical input features -> OrdinalEncoder (text -> numbers).
#    5. Encode target labels       -> LabelEncoder maps each cuisine name to
#                                     a numeric class label.
#    6. Save the cleaned dataset   -> Dataset_Preprocessed.csv
#    7. Print a preprocessing summary.
#
#  IMPORTANT:
#    - The dataset is NOT split into train/test sets yet. That is done in a
#      separate model-building module later.
#    - Every step is implemented as its own function and is explained in
#      plain, beginner-friendly language as the script runs.
# ============================================================================


# ----------------------------------------------------------------------------
# 1. IMPORTS
# ----------------------------------------------------------------------------
# os            : builds file paths that work on any operating system.
# pandas        : loads and manipulates tabular (CSV) data.
# OrdinalEncoder: converts categorical TEXT input features into NUMBERS
#                 while preserving their natural order (ordinal scale).
# LabelEncoder  : converts the target cuisine names into numeric class labels.
import os
import sys
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder

# Allow direct execution (e.g. 'python src/preprocessing.py') by adding the
# project root to sys.path so 'from src import config' always resolves.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config


# ----------------------------------------------------------------------------
# 2. CONSTANTS & CONFIGURATION
# ----------------------------------------------------------------------------
# Candidate file names. The official task says "Dataset.csv", but the file
# provided for this internship is named "Cognifyz Dataset.csv".
# We try them one by one until we find one that exists.
DATASET_FILENAMES = ["Dataset.csv", "Cognifyz Dataset.csv"]

# Name of the file we will save after preprocessing is complete.
OUTPUT_FILENAME = config.PREPROCESSED_FILENAME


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


def load_dataset(file_names: list) -> pd.DataFrame:
    """Load the raw dataset from disk into a pandas DataFrame.

    The function tries each candidate file name until one is found and
    handles common problems (missing file, wrong encoding, empty file)
    gracefully with a clear error message.

    Args:
        file_names: A list of candidate CSV file names to try.

    Returns:
        A pandas DataFrame containing the raw dataset.

    Raises:
        FileNotFoundError: If none of the candidate files exist.
        ValueError:       If a file exists but cannot be parsed properly.
    """
    attempted_paths = []

    for file_name in file_names:
        file_path = os.path.join(str(config.RAW_DIR), file_name)
        attempted_paths.append(file_path)

        if not os.path.exists(file_path):
            print(f"[SKIP] '{file_name}' not found in the current directory.")
            continue

        print(f"[OK] Found dataset: {file_path}")
        try:
            # 'utf-8-sig' removes the invisible BOM character from the file,
            # so the very first column name ("Restaurant ID") is read correctly.
            df = pd.read_csv(file_path, encoding="utf-8-sig")

            if df.empty:
                raise ValueError(
                    f"'{file_name}' exists but contains no data rows."
                )

            print(f"[OK] Successfully loaded {len(df):,} rows from '{file_name}'.")
            return df

        except UnicodeDecodeError as decode_error:
            raise ValueError(
                f"'{file_name}' could not be decoded with 'utf-8-sig'. "
                f"Encoding error: {decode_error}"
            ) from decode_error
        except pd.errors.ParserError as parse_error:
            raise ValueError(
                f"'{file_name}' could not be parsed as a CSV file. "
                f"Parser error: {parse_error}"
            ) from parse_error

    raise FileNotFoundError(
        "Could not find a dataset file. Tried:\n  - "
        + "\n  - ".join(attempted_paths)
    )


# ----------------------------------------------------------------------------
# 4. PREPROCESSING STEPS
# ----------------------------------------------------------------------------
# STEP 1 - HANDLE MISSING VALUES
def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Handle missing values in the dataset.

    The 'Cuisines' column is our TARGET. If the target is missing we cannot
    invent a cuisine label, so those rows are safely DROPPED. For any other
    (input) column that still has gaps, we defensively fill numeric columns
    with their median and text columns with their mode (most common value).

    Args:
        df: The raw DataFrame.

    Returns:
        A cleaned DataFrame with no missing values.
    """
    print_section("Step 1 - Handle Missing Values")

    # Record how many missing values we start with.
    missing_before = int(df.isna().sum().sum())
    print(f"Missing values BEFORE cleaning : {missing_before:,}")

    # --- 1a. Drop rows with a missing/blank TARGET (Cuisines) ----------
    # Blank strings ('') are also treated as missing for the target column.
    before_rows = len(df)
    df = df.dropna(subset=["Cuisines"])
    df = df[df["Cuisines"].astype(str).str.strip() != ""]
    removed_target_missing = before_rows - len(df)
    print(f"Rows removed because 'Cuisines' was empty/missing : "
          f"{removed_target_missing:,}")

    # --- 1b. Defensively fill any remaining input-cell gaps ------------
    remaining_missing = int(df.isna().sum().sum())
    if remaining_missing > 0:
        # Numeric columns: fill with the median (robust to outliers).
        numeric_cols = df.select_dtypes(include=["number"]).columns
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

        # Text columns: fill with the mode (most frequent value).
        text_cols = df.select_dtypes(include=["object"]).columns
        for col in text_cols:
            if df[col].isna().any():
                mode_value = df[col].mode().iloc[0]
                df[col] = df[col].fillna(mode_value)

        print(f"Filled {remaining_missing:,} remaining input-cell gaps "
              f"(numeric -> median, text -> mode).")
    else:
        print("No other missing values found in the input columns.")

    missing_after = int(df.isna().sum().sum())
    print(f"Missing values AFTER cleaning  : {missing_after:,}")

    print_info(
        "Why do this? Machine-learning models cannot handle blank cells. "
        "For the TARGET column (Cuisines) we must DROP missing rows because "
        "guessing a cuisine label would corrupt the model. Any remaining "
        "input gaps are filled with sensible statistics (median/mode) so "
        "the dataset becomes 100% complete."
    )
    return df


# STEP 2 - REMOVE DUPLICATE RECORDS
def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove fully duplicate rows from the dataset.

    Args:
        df: The DataFrame after missing-value handling.

    Returns:
        A DataFrame without duplicate rows.
    """
    print_section("Step 2 - Remove Duplicate Records")

    duplicate_count = int(df.duplicated().sum())
    print(f"Duplicate rows found : {duplicate_count:,}")

    # keep='first' keeps the FIRST occurrence and removes the rest.
    df = df.drop_duplicates(keep="first")

    print(f"Rows remaining after duplicate removal : {len(df):,}")

    print_info(
        "Why do this? A duplicate row is an EXACT copy of another row. "
        "Training a model on the same example twice gives that restaurant "
        "double influence, which skews the learned patterns. Keeping the "
        "first copy of each unique restaurant is the standard approach."
    )
    return df


# STEP 3 - EXTRACT ONLY THE PRIMARY CUISINE
def extract_primary_cuisine(df: pd.DataFrame) -> pd.DataFrame:
    """Extract the PRIMARY cuisine from the 'Cuisines' column.

    A restaurant can serve several cuisines separated by commas, e.g.
        "North Indian, Chinese, Mughlai"
    For a single-label classification task we keep only the FIRST cuisine:
        "North Indian"
    The new value is stored in a new column 'Primary_Cuisine' and the
    original 'Cuisines' column is dropped.

    Args:
        df: The DataFrame after duplicate removal.

    Returns:
        A DataFrame with the new 'Primary_Cuisine' column.
    """
    print_section("Step 3 - Extract Primary Cuisine")

    before_cols = df.shape[1]
    unique_before = df["Cuisines"].nunique()

    # Split on comma, take the first item, remove surrounding spaces.
    # Example: "North Indian, Chinese" -> "North Indian"
    df["Primary_Cuisine"] = (
        df["Cuisines"].astype(str).str.split(",").str[0].str.strip()
    )

    # Drop the original multi-cuisine column (replaced by Primary_Cuisine).
    df = df.drop(columns=["Cuisines"])

    unique_after = df["Primary_Cuisine"].nunique()
    print(f"Unique cuisine combinations BEFORE : {unique_before:,}")
    print(f"Unique PRIMARY cuisines AFTER      : {unique_after:,}")
    print(f"Column count: {before_cols} -> {df.shape[1]} "
          f"(original 'Cuisines' replaced by 'Primary_Cuisine')")

    print("\nExample transformations:")
    print("  'North Indian, Chinese'   -> 'North Indian'")
    print("  'Italian, Pizza, Fast Food' -> 'Italian'")
    print("  'Japanese'                -> 'Japanese'")

    print_info(
        "Why do this? Our task is a SINGLE-LABEL classification problem: "
        "each restaurant should be assigned exactly ONE cuisine class. "
        "Taking the first cuisine in the list is the simplest, most "
        "interpretable way to convert multi-label text into one target."
    )
    return df


# STEP 4 - ENCODE CATEGORICAL INPUT FEATURES
def encode_categorical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Encode categorical (text) input features into numbers.

    Any remaining object column that is NOT the target is treated as an
    input feature and converted with an OrdinalEncoder. The encoder
    replaces each unique text value with an integer code (0, 1, 2, ...).

    Args:
        df: The DataFrame after primary-cuisine extraction.

    Returns:
        A DataFrame where every categorical input column is numeric.
    """
    print_section("Step 4 - Encode Categorical Input Features")

    # The target column must NOT be encoded as an input feature.
    target_columns = ["Primary_Cuisine"]

    # Find all remaining text columns that are input features.
    categorical_cols = [
        col
        for col in df.select_dtypes(include=["object"]).columns
        if col not in target_columns
    ]

    print(f"Categorical input columns found : {len(categorical_cols)}")
    for col in categorical_cols:
        print(f"  - {col} ({df[col].nunique():,} unique values)")

    if categorical_cols:
        # OrdinalEncoder converts each text value to a number.
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value",
                                 unknown_value=-1)
        df[categorical_cols] = encoder.fit_transform(df[categorical_cols])
        df[categorical_cols] = df[categorical_cols].astype(int)

    print("\nAll categorical input features have been encoded to numbers.")

    print_info(
        "Why do this? Machine-learning models only understand NUMBERS, not "
        "text. The OrdinalEncoder replaces each unique text value with an "
        "integer code (e.g. 'No' -> 0, 'Yes' -> 1). The target column "
        "'Primary_Cuisine' is deliberately excluded here - it gets its own "
        "special encoding in the next step."
    )
    return df


# STEP 5 - ENCODE TARGET LABELS
def encode_target_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Encode the target cuisine names into numeric class labels.

    The LabelEncoder assigns each unique cuisine a number starting from 0.
    The readable cuisine name is kept in 'Primary_Cuisine', while the new
    numeric label is stored in 'Cuisine_Label'.

    Args:
        df: The DataFrame after input-feature encoding.

    Returns:
        A DataFrame containing the new numeric 'Cuisine_Label' column.
    """
    print_section("Step 5 - Encode Target Labels")

    # How many different primary cuisines (classes) exist?
    num_classes = df["Primary_Cuisine"].nunique()
    print(f"Number of cuisine classes (labels) : {num_classes:,}")

    # LabelEncoder maps each cuisine name to an integer 0..n-1.
    label_encoder = LabelEncoder()
    df["Cuisine_Label"] = label_encoder.fit_transform(df["Primary_Cuisine"])

    # Build a small lookup table so the mapping is transparent.
    mapping = {
        cuisine: int(label)
        for cuisine, label in zip(
            label_encoder.classes_,
            label_encoder.transform(label_encoder.classes_),
        )
    }

    print("\nFirst 10 label mappings (cuisine -> numeric label):")
    for i, (cuisine, label) in enumerate(mapping.items()):
        if i >= 10:
            print("  ...")
            break
        print(f"  {cuisine:>25} -> {label}")

    print(f"\nEncoded target column 'Cuisine_Label' created successfully.")

    print_info(
        "Why do this? The target is a CATEGORY (a cuisine name), not a "
        "number. LabelEncoder gives each cuisine a stable numeric ID so "
        "the model can train on numbers. We keep the readable text column "
        "'Primary_Cuisine' alongside the label so we can always map the "
        "predicted number back to a real cuisine name later."
    )
    return df


# STEP 6 - SAVE THE CLEANED DATASET
def save_dataset(df: pd.DataFrame, output_filename: str = OUTPUT_FILENAME) -> str:
    """Save the cleaned dataset to a CSV file.

    Args:
        df: The final preprocessed DataFrame.
        output_filename: Name of the output CSV file.

    Returns:
        The full path where the file was saved.
    """
    print_section("Step 6 - Save Cleaned Dataset")

    output_path = config.PROCESSED_DIR / output_filename

    # 'utf-8-sig' keeps the file consistent with the original and makes it
    # open cleanly in Excel. index=False avoids writing row numbers.
    df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"[OK] Cleaned dataset saved to : {output_path}")
    print(f"     Rows : {len(df):,}  |  Columns : {df.shape[1]:,}")

    print_info(
        "Why do this? The cleaned, encoded dataset is what we will feed "
        "into the machine-learning model in the next module. Saving it as "
        "Dataset_Preprocessed.csv lets us (and any other script) reload the "
        "prepared data without re-running this whole pipeline."
    )
    return output_path


# ----------------------------------------------------------------------------
# 5. PREPROCESSING SUMMARY
# ----------------------------------------------------------------------------
def print_preprocessing_summary(df_original: pd.DataFrame,
                                df_final: pd.DataFrame) -> None:
    """Print a professional summary of the whole preprocessing pipeline.

    Args:
        df_original: The raw DataFrame as loaded from disk.
        df_final:    The fully preprocessed DataFrame.
    """
    print_section("Preprocessing Summary")

    rows_before, cols_before = df_original.shape
    rows_after, cols_after = df_final.shape

    # Recompute the key numbers so the summary always matches the data.
    missing_before = int(df_original.isna().sum().sum())
    missing_after = int(df_final.isna().sum().sum())
    duplicates_removed = int(df_original.duplicated().sum())

    unique_cuisines_before = df_original["Cuisines"].nunique()
    unique_cuisines_after = df_final["Primary_Cuisine"].nunique()

    # The most common primary cuisine and its numeric label.
    top_cuisine = df_final["Primary_Cuisine"].value_counts().idxmax()
    top_cuisine_count = int(df_final["Primary_Cuisine"].value_counts().iloc[0])
    top_label = int(
        df_final.loc[
            df_final["Primary_Cuisine"] == top_cuisine, "Cuisine_Label"
        ].iloc[0]
    )

    print("Dataset Preprocessing - Final Recap")
    print("-" * 62)
    print(f"  1. Dataset size          : {rows_before:,} rows x {cols_before:,} cols")
    print(f"                           -> {rows_after:,} rows x {cols_after:,} cols")
    print(f"  2. Rows removed          : {rows_before - rows_after:,} "
          f"(missing target + duplicates)")
    print(f"  3. Missing values        : {missing_before:,} -> {missing_after:,}")
    print(f"  4. Duplicate rows found  : {duplicates_removed:,}")
    print(f"  5. Cuisine combinations  : {unique_cuisines_before:,} "
          f"(multi-label)")
    print(f"  6. Primary cuisine classes: {unique_cuisines_after:,} "
          f"(single-label)")
    print(f"  7. Most common cuisine   : '{top_cuisine}' "
          f"({top_cuisine_count:,} restaurants, label {top_label})")
    print(f"  8. Output file           : {OUTPUT_FILENAME}")
    print("-" * 62)
    print("Note: The dataset has NOT been split into train/test sets yet.")
    print("That step happens in the model-building module.")


# ----------------------------------------------------------------------------
# 6. MAIN FUNCTION (orchestrates the whole preprocessing pipeline)
# ----------------------------------------------------------------------------
def main() -> None:
    """Run the full dataset-preprocessing workflow.

    The pipeline loads the raw data, then applies, in order:
      1. missing-value handling,
      2. duplicate removal,
      3. primary-cuisine extraction,
      4. categorical input-feature encoding,
      5. target label encoding,
      6. saving the cleaned dataset,
    and finally prints a professional preprocessing summary.
    """
    print("=" * 80)
    print("COGNIFYZ ML INTERNSHIP - TASK 3 : CUISINE CLASSIFICATION")
    print("Module: Dataset Preprocessing")
    print("Author: Rugved Kulkarni | Date: 02 August 2026")
    print("=" * 80)

    try:
        # --------------------------------------------------------------------
        # LOAD the ORIGINAL raw dataset.
        # --------------------------------------------------------------------
        df_raw = load_dataset(DATASET_FILENAMES)

        # Work on a copy so the original 'df_raw' stays untouched and can
        # still be used for the summary at the end.
        df = df_raw.copy()

        # --------------------------------------------------------------------
        # APPLY each preprocessing step in a logical order.
        # --------------------------------------------------------------------
        df = handle_missing_values(df)
        df = remove_duplicates(df)
        df = extract_primary_cuisine(df)
        df = encode_categorical_features(df)
        df = encode_target_labels(df)
        save_dataset(df)

        # --------------------------------------------------------------------
        # PRINT the final professional summary.
        # --------------------------------------------------------------------
        print_preprocessing_summary(df_raw, df)

    except FileNotFoundError as file_error:
        print("\n[ERROR] Dataset file not found.")
        print(str(file_error))
        print("Please make sure the CSV file is placed in the same folder")
        print("as this script, then run it again.")
        raise SystemExit(1) from file_error

    except ValueError as value_error:
        print("\n[ERROR] Could not process the dataset.")
        print(str(value_error))
        raise SystemExit(1) from value_error

    except KeyError as key_error:
        print("\n[ERROR] The expected column could not be found.")
        print(f"Missing column: {key_error}")
        print("This script expects a restaurant dataset with a 'Cuisines' column.")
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
        print("PREPROCESSING COMPLETED SUCCESSFULLY")
        print("=" * 80)


# ----------------------------------------------------------------------------
# 7. ENTRY POINT
# ----------------------------------------------------------------------------
# Ensures main() runs only when this file is executed directly
# (e.g. 'python preprocessing.py'), not when imported elsewhere.
if __name__ == "__main__":
    main()

