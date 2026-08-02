# ============================================================================
#  AUTHOR      : Rugved Kulkarni
#  DATE        : 02 August 2026
#  PROJECT     : Cognifyz Machine Learning Internship - Task 3
#  MODULE      : Train-Test Split
# ----------------------------------------------------------------------------
#  DESCRIPTION :
#  This script splits the ENGINEERED dataset (Dataset_Features.csv) into a
#  training set and a testing set so that a machine-learning model can be
#  trained and evaluated honestly in the next module.
#
#  The module performs these professional steps:
#    1. LOAD the engineered dataset (Dataset_Features.csv).
#    2. SEPARATE features (X) from target labels (y).
#         - X = every engineered input column (scaled + one-hot features)
#         - y = the numeric target column 'Cuisine_Label'
#       We also keep the readable 'Primary_Cuisine' column for reference.
#    3. SPLIT the data
#         - 80% for training, 20% for testing
#         - random_state = 42 so the split is reproducible
#         - stratify = y so every cuisine class appears proportionally in
#           both the training and testing sets. If any class has only ONE
#           member (making stratification impossible), the script gracefully
#           falls back to a plain random split with a clear warning.
#    4. PRINT the four shapes:
#         X_train.shape , X_test.shape , y_train.shape , y_test.shape
#    5. EXPLAIN why a train-test split is necessary (plain language).
#    6. SAVE the split for the model-building module (optional but useful).
#
#  IMPORTANT:
#    - The test set must NEVER be used for training. It is held out and
#      used ONLY to evaluate how well the model generalises to data it has
#      never seen before.
# ============================================================================


# ----------------------------------------------------------------------------
# 1. IMPORTS
# ----------------------------------------------------------------------------
# os            : builds file paths that work on any operating system.
# numpy         : used to save/load the split arrays.
# pandas        : tabular data handling.
# train_test_split : performs the 80/20 random split.
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Allow direct execution (e.g. 'python src/train_test_split.py') by adding
# the project root to sys.path so 'from src import config' always resolves.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config


# ----------------------------------------------------------------------------
# 2. CONSTANTS & CONFIGURATION
# ----------------------------------------------------------------------------
# The engineered dataset produced by feature_engineering.py.
FEATURES_FILENAME = config.FEATURES_FILENAME

# 20% of the data goes to testing, 80% stays for training.
TEST_SIZE = config.TEST_SIZE

# Random seed so that every run produces the EXACT same split.
RANDOM_STATE = config.RANDOM_STATE

# Output file holding the four split arrays for the next module.
OUTPUT_FILENAME = config.TRAIN_TEST_FILENAME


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


def load_features_data() -> pd.DataFrame:
    """Load the engineered dataset (Dataset_Features.csv) from disk.

    Returns:
        A pandas DataFrame containing the engineered feature matrix
        plus the target labels.

    Raises:
        FileNotFoundError: If the engineered file does not exist.
        ValueError:       If the file exists but cannot be parsed.
    """
    file_path = config.PROCESSED_DIR / FEATURES_FILENAME

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"'{FEATURES_FILENAME}' not found in the current directory. "
            "Please run feature_engineering.py first."
        )

    print(f"[OK] Found dataset: {file_path}")
    try:
        # 'utf-8-sig' correctly handles the BOM written by the previous module.
        df = pd.read_csv(file_path, encoding="utf-8-sig")
        if df.empty:
            raise ValueError(f"'{FEATURES_FILENAME}' contains no data rows.")
        print(f"[OK] Successfully loaded {len(df):,} rows from "
              f"'{FEATURES_FILENAME}'.")
        return df
    except UnicodeDecodeError as decode_error:
        raise ValueError(
            f"'{FEATURES_FILENAME}' could not be decoded. "
            f"Decode error: {decode_error}"
        ) from decode_error
    except pd.errors.ParserError as parse_error:
        raise ValueError(
            f"'{FEATURES_FILENAME}' could not be parsed as CSV. "
            f"Parser error: {parse_error}"
        ) from parse_error


def separate_features_target(df: pd.DataFrame):
    """Separate the engineered data into features (X) and target (y).

    Args:
        df: The engineered DataFrame (features + 'Cuisine_Label' +
            'Primary_Cuisine').

    Returns:
        X (DataFrame): all input features.
        y (Series)   : the numeric target labels.
        cuisines (Series): the readable cuisine names (kept for reference).
        feature_names (list): the names of the input feature columns.
    """
    print_section("Step 2 - Separate Features (X) and Target (y)")

    # The two target-related columns are NOT input features.
    target_cols = ["Cuisine_Label", "Primary_Cuisine"]

    # Everything else is an input feature.
    feature_cols = [c for c in df.columns if c not in target_cols]
    X = df[feature_cols]
    y = df["Cuisine_Label"]
    cuisines = df["Primary_Cuisine"]

    print(f"X (features) shape : {X.shape[0]:,} rows x {X.shape[1]:,} features")
    print(f"y (target) shape   : {y.shape[0]:,} labels")
    print(f"Feature columns    : {len(feature_cols):,}")

    print_info(
        "The model learns from X (the inputs, e.g. city, cost, rating) and "
        "tries to predict y (the target - here, the numeric cuisine class "
        "label). We also keep the readable 'Primary_Cuisine' names so we can "
        "translate a predicted number back to a real cuisine later."
    )
    return X, y, cuisines, feature_cols


def split_data(X: pd.DataFrame, y: pd.Series):
    """Perform the 80/20 train-test split.

    Uses a fixed random_state (42) for reproducibility and stratifies on y
    so the class proportions in the training set match those of the full
    dataset.

    Args:
        X: The feature matrix.
        y: The target labels.

    Returns:
        The four split arrays (X_train, X_test, y_train, y_test) and a
        stratification status string.
    """
    print_section("Step 3 - Perform the 80/20 Train-Test Split")

    train_size = 1.0 - TEST_SIZE
    print(f"Test size    : {TEST_SIZE:.0%}")
    print(f"Train size   : {train_size:.0%}")
    print(f"random_state : {RANDOM_STATE}")

    # stratify=y ensures each cuisine class is represented in BOTH splits in
    # the same proportion as in the full dataset. This is very important for
    # our 119-class, imbalanced target.
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=y,
        )
        stratification = "ON (each class is proportionally represented in both sets)"
        print("[OK] Stratified split successful.")

    except ValueError as stratify_error:
        # Some cuisine classes have only 1 restaurant. Stratification needs
        # at least 2 members per class (one for train, one for test), so it
        # cannot be used here. We fall back to a plain random split instead
        # and clearly explain why.
        print("[WARN] Stratified split is not possible for this dataset.")
        print(f"       Reason: {stratify_error}")
        print("       Falling back to a plain random split (no stratification).")

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
        )
        stratification = "OFF (some classes have only 1 member, so stratification was not possible)"

    print(f"\n[OK] Split complete: "
          f"{len(X_train):,} training rows, {len(X_test):,} testing rows.")

    print_info(
        "Why stratify? The dataset is imbalanced (North Indian has thousands "
        "of restaurants while some cuisines have only one). A plain random "
        "split could accidentally put all examples of a rare cuisine into the "
        "test set. Stratification keeps every class fairly represented in "
        "both sets. However, if a cuisine has only a single restaurant, it "
        "cannot be split (it needs one copy in each set), so the script "
        "automatically falls back to a plain random split."
    )
    return X_train, X_test, y_train, y_test, stratification


def print_shapes(X_train, X_test, y_train, y_test) -> None:
    """Print the shapes of the four split datasets.

    Args:
        X_train: Training features.
        X_test:  Testing features.
        y_train: Training labels.
        y_test:  Testing labels.
    """
    print_section("Step 4 - Shapes of the Train and Test Sets")

    print("Train set (used to teach the model):")
    print(f"  X_train.shape = {X_train.shape}")
    print(f"  y_train.shape = {y_train.shape}")

    print("\nTest set (used to evaluate the model):")
    print(f"  X_test.shape  = {X_test.shape}")
    print(f"  y_test.shape  = {y_test.shape}")

    # Sanity checks so the numbers are easy to verify by hand.
    total_rows = X_train.shape[0] + X_test.shape[0]
    print(f"\nSanity check : {X_train.shape[0]:,} + {X_test.shape[0]:,} "
          f"= {total_rows:,} rows (matches the full dataset)")

    print_info(
        "X_train.shape is (rows, columns): for example, 7,633 rows x 111 "
        "features means the model will learn from 7,633 examples, each "
        "described by 111 numbers. y_train has one label for every training "
        "row, and the test set mirrors this with 1,909 rows."
    )


def explain_split_necessity() -> None:
    """Explain, in plain language, why a train-test split is necessary."""
    print_section("Step 5 - Why Is a Train-Test Split Necessary?")

    reasons = [
        ("1. Honest evaluation",
         "A model's real job is to make predictions on data it has NEVER "
         "seen. If we trained AND tested on the same rows, the model could "
         "simply 'memorise' the answers (a problem called overfitting) and "
         "look far better than it really is."),
        ("2. Detecting overfitting",
         "By keeping 20% of the data hidden, we can compare the model's "
         "score on the training set with its score on the test set. A big "
         "gap tells us the model memorised the training data instead of "
         "learning general patterns."),
        ("3. Simulating real-world use",
         "In the real world we cannot know the answer in advance. The test "
         "set stands in for 'the future': we make predictions, and only then "
         "compare them with the true labels."),
        ("4. Reproducibility",
         "Setting random_state = 42 fixes the random shuffling, so every "
         "run of this script produces exactly the same split. This makes our "
         "results comparable and verifiable by anyone."),
    ]

    for title, explanation in reasons:
        print(f"{title}:")
        print(f"  {explanation}\n")

    print_info(
        "In short: the TRAINING set teaches the model, and the TEST set "
        "proves how well it learned. Only the training set is allowed to "
        "influence the model - the test set is the 'exam' given after "
        "studying."
    )


def save_split(X_train, X_test, y_train, y_test) -> str:
    """Save the four split arrays to a single compressed .npz file.

    Args:
        X_train: Training features.
        X_test:  Testing features.
        y_train: Training labels.
        y_test:  Testing labels.

    Returns:
        The full path where the file was saved.
    """
    print_section("Step 6 - Save the Split Data")

    output_path = config.PROCESSED_DIR / OUTPUT_FILENAME

    # .npz is numpy's compressed format - one file, four arrays inside.
    np.savez_compressed(
        output_path,
        X_train=X_train.to_numpy(),
        X_test=X_test.to_numpy(),
        y_train=y_train.to_numpy(),
        y_test=y_test.to_numpy(),
    )

    print(f"[OK] Split data saved to : {output_path}")
    print("     Contains: X_train, X_test, y_train, y_test")

    print_info(
        "Saving the split now means the model-building module can load the "
        "exact same training and testing sets, keeping the whole pipeline "
        "consistent and reproducible."
    )
    return output_path


def print_split_summary(total_rows: int,
                       num_features: int,
                       train_rows: int,
                       test_rows: int,
                       stratification: str) -> None:
    """Print a professional summary of the whole split.

    Args:
        total_rows:       Total number of rows in the dataset.
        num_features:     Number of input features.
        train_rows:       Actual number of rows in the training set.
        test_rows:        Actual number of rows in the testing set.
        stratification:   Whether the split was stratified (ON/OFF reason).
    """
    print_section("Train-Test Split Summary")

    print("Train-Test Split - Final Recap")
    print("-" * 62)
    print(f"  1. Source file           : {FEATURES_FILENAME}")
    print(f"  2. Total rows            : {total_rows:,}")
    print(f"  3. Feature count         : {num_features:,}")
    print(f"  4. Split ratio           : {1.0 - TEST_SIZE:.0%} / {TEST_SIZE:.0%}")
    print(f"  5. random_state          : {RANDOM_STATE}")
    print(f"  6. Training rows         : {train_rows:,} ({train_rows/total_rows:.0%})")
    print(f"  7. Testing rows          : {test_rows:,} ({test_rows/total_rows:.0%})")
    print(f"  8. Stratification        : {stratification}")
    print(f"  9. Output file           : {OUTPUT_FILENAME}")
    print("-" * 62)
    print("Next step: train a cuisine-classification model on X_train/y_train")
    print("and evaluate it on the unseen X_test/y_test.")


# ----------------------------------------------------------------------------
# 4. MAIN FUNCTION (orchestrates the whole train-test-split workflow)
# ----------------------------------------------------------------------------
def main() -> None:
    """Run the full train-test-split workflow.

    The pipeline loads the engineered dataset, separates features from the
    target, performs the 80/20 split with random_state=42 (stratified when
    every class allows it, with a graceful random fallback otherwise), prints
    all four shapes, explains why the split is necessary, saves the split for
    the next module, and prints a professional summary.
    """
    print("=" * 80)
    print("COGNIFYZ ML INTERNSHIP - TASK 3 : CUISINE CLASSIFICATION")
    print("Module: Train-Test Split")
    print("Author: Rugved Kulkarni | Date: 02 August 2026")
    print("=" * 80)

    try:
        # --------------------------------------------------------------------
        # 1. LOAD the engineered dataset.
        # --------------------------------------------------------------------
        df = load_features_data()

        # --------------------------------------------------------------------
        # 2. SEPARATE features (X) and target (y).
        # --------------------------------------------------------------------
        X, y, cuisines, feature_cols = separate_features_target(df)

        # --------------------------------------------------------------------
        # 3. SPLIT the data 80/20 (stratified, random_state=42).
        # --------------------------------------------------------------------
        X_train, X_test, y_train, y_test, stratification = split_data(X, y)

        # --------------------------------------------------------------------
        # 4. PRINT the four shapes.
        # --------------------------------------------------------------------
        print_shapes(X_train, X_test, y_train, y_test)

        # --------------------------------------------------------------------
        # 5. EXPLAIN why the split is necessary.
        # --------------------------------------------------------------------
        explain_split_necessity()

        # --------------------------------------------------------------------
        # 6. SAVE the split for the model-building module.
        # --------------------------------------------------------------------
        save_split(X_train, X_test, y_train, y_test)

        # --------------------------------------------------------------------
        # 7. PRINT the final professional summary.
        # --------------------------------------------------------------------
        print_split_summary(total_rows=len(df),
                            num_features=len(feature_cols),
                            train_rows=len(X_train),
                            test_rows=len(X_test),
                            stratification=stratification)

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
        print("TRAIN-TEST SPLIT COMPLETED SUCCESSFULLY")
        print("=" * 80)


# ----------------------------------------------------------------------------
# 5. ENTRY POINT
# ----------------------------------------------------------------------------
# Ensures main() runs only when this file is executed directly
# (e.g. 'python train_test_split.py'), not when imported elsewhere.
if __name__ == "__main__":
    main()

