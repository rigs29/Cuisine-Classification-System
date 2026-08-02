# ============================================================================
#  AUTHOR      : Rugved Kulkarni
#  DATE        : 02 August 2026
#  PROJECT     : Cognifyz Machine Learning Internship - Task 3
#  MODULE      : Dataset Exploration
# ----------------------------------------------------------------------------
#  DESCRIPTION :
#  This script explores the ORIGINAL raw restaurant dataset (Dataset.csv)
#  as the very first step of the "Cuisine Classification" task.
#
#  The goal of this module is ONLY to UNDERSTAND the data:
#    - How big is the dataset?
#    - What columns / data types does it contain?
#    - Are there missing values or duplicate rows?
#    - What cuisines exist and how are they distributed?
#    - What do the basic statistics look like?
#
#  NOTE:
#    - We intentionally do NOT perform any preprocessing / cleaning here.
#      That will happen in a later module.
#    - Every printed section is accompanied by a simple, beginner-friendly
#      explanation so that anyone can follow along.
# ============================================================================


# ----------------------------------------------------------------------------
# 1. IMPORTS
# ----------------------------------------------------------------------------
# pandas is the main library we use to load and analyse tabular data (CSV).
# os helps us build file paths in a way that works on every operating system.
import os
import sys
from pathlib import Path

import pandas as pd

# Allow direct execution (e.g. 'python src/explore_dataset.py') by adding the
# project root to sys.path so 'from src import config' always resolves.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config


# ----------------------------------------------------------------------------
# 2. CONSTANTS & CONFIGURATION
# ----------------------------------------------------------------------------
# The raw CSV file name. The official task calls it "Dataset.csv", but the
# file provided for this internship is named "Cognifyz Dataset.csv".
# We define both names and will try them one by one.
# Candidate raw dataset file names (looked up inside data/raw/).
DATASET_FILENAMES = ["Dataset.csv", "Cognifyz Dataset.csv"]

# We also allow the user to pass a different file name from the command line.
# For example:  python explore_dataset.py my_data.csv
# This keeps the script flexible and reusable for other datasets.
IMPORT_FALLBACK = "Dataset.csv"


# ----------------------------------------------------------------------------
# 3. HELPER / UTILITY FUNCTIONS
# ----------------------------------------------------------------------------
def print_section(title: str) -> None:
    """Print a clear section banner so the output is easy to read.

    Args:
        title: The heading text to display for this section.
    """
    # We print a line of '=' characters, then the title, then another line.
    # This visually separates each part of the exploration.
    print("\n" + "=" * 80)
    print(title.upper())  # .upper() makes the heading stand out more
    print("=" * 80)


def print_info(message: str) -> None:
    """Print a beginner-friendly explanation wrapped in square brackets.

    Args:
        message: The plain-language explanation to display.
    """
    # The arrow (->) helps readers see that this line is an explanation,
    # not an actual data output.
    print(f"\n[INFO] {message}")


def load_dataset(file_names: list) -> pd.DataFrame:
    """Load the raw dataset from disk into a pandas DataFrame.

    The function tries each file name in the list until one is found.
    It also handles common problems (wrong encoding, empty file, etc.)
    so that the script fails gracefully with a helpful message.

    Args:
        file_names: A list of candidate CSV file names to try.

    Returns:
        A pandas DataFrame containing the raw dataset.

    Raises:
        FileNotFoundError: If none of the candidate files exist.
        ValueError:       If a file exists but cannot be parsed properly.
    """
    # We remember which paths we already tried, so the error message
    # at the end lists every candidate we checked.
    attempted_paths = []

    for file_name in file_names:
        # os.path.join builds a valid path for the current operating system.
        file_path = os.path.join(str(config.RAW_DIR), file_name)
        attempted_paths.append(file_path)

        if not os.path.exists(file_path):
            # File is not there -> move on to the next candidate name.
            print(f"[SKIP] '{file_name}' not found in the current directory.")
            continue

        print(f"[OK] Found dataset: {file_path}")
        try:
            # Why 'utf-8-sig'? The CSV starts with a special invisible
            # character called a BOM (Byte Order Mark). Reading with
            # 'utf-8-sig' removes it automatically, so the very first
            # column name ("Restaurant ID") is read correctly.
            df = pd.read_csv(file_path, encoding="utf-8-sig")

            if df.empty:
                # An empty DataFrame means the file had a header but no rows.
                raise ValueError(
                    f"'{file_name}' exists but contains no data rows."
                )

            # If we reach this line, loading was successful.
            print(f"[OK] Successfully loaded {len(df):,} rows from '{file_name}'.")
            return df

        except UnicodeDecodeError as decode_error:
            # Some CSVs use a different encoding. We explain this clearly.
            raise ValueError(
                f"'{file_name}' could not be decoded with 'utf-8-sig'. "
                f"Encoding error: {decode_error}"
            ) from decode_error
        except pd.errors.ParserError as parse_error:
            # pandas could not read the table structure (e.g. bad quotes).
            raise ValueError(
                f"'{file_name}' could not be parsed as a CSV file. "
                f"Parser error: {parse_error}"
            ) from parse_error

    # If we exit the loop, every candidate failed.
    raise FileNotFoundError(
        "Could not find a dataset file. Tried:\n  - "
        + "\n  - ".join(attempted_paths)
    )


# ----------------------------------------------------------------------------
# 4. EXPLORATION FUNCTIONS
# ----------------------------------------------------------------------------
def explore_shape(df: pd.DataFrame) -> None:
    """Display the number of rows (restaurants) and columns (features)."""
    print_section("1. Dataset Shape")

    # .shape returns a tuple: (number of rows, number of columns).
    rows, cols = df.shape
    print(f"Number of rows (restaurants)    : {rows:,}")
    print(f"Number of columns (attributes)  : {cols:,}")

    print_info(
        "Each ROW is one restaurant and each COLUMN is one attribute "
        "(e.g. name, city, cuisines, rating). Knowing the size tells us "
        "how much data we have to work with."
    )


def explore_first_rows(df: pd.DataFrame) -> None:
    """Display the first 5 rows of the dataset."""
    print_section("2. First 5 Rows")
    print(df.head(5))

    print_info(
        "The .head(5) method shows the first 5 rows. This gives us a "
        "quick peek at what the data actually looks like - the column "
        "headers and a few sample values."
    )


def explore_last_rows(df: pd.DataFrame) -> None:
    """Display the last 5 rows of the dataset."""
    print_section("3. Last 5 Rows")
    print(df.tail(5))

    print_info(
        "The .tail(5) method shows the last 5 rows. Together with head() "
        "we can be sure the data was loaded in the correct order and get "
        "a quick look at the end of the table."
    )


def explore_columns(df: pd.DataFrame) -> None:
    """Display the names of all columns in the dataset."""
    print_section("4. Column Names")

    # df.columns is an index of all column labels; list() turns it into
    # a normal list that prints neatly.
    columns = list(df.columns)
    for i, col in enumerate(columns, start=1):
        print(f"{i:>2}. {col}")

    print_info(
        "These are all the attributes recorded for every restaurant. "
        "For our cuisine-classification task, the 'Cuisines' column will "
        "become our TARGET (what we want to predict)."
    )


def explore_dtypes(df: pd.DataFrame) -> None:
    """Display the data type of each column."""
    print_section("5. Data Types")

    # df.dtypes shows the type of every column. Values like int64/float64
    # are numbers, while object usually means text.
    print(df.dtypes)

    print_info(
        "Data types tell us how pandas stores each column. "
        "'int64' = whole numbers, 'float64' = decimal numbers, "
        "'object' = text (or mixed values). This matters because "
        "machine-learning models can only work with numbers, so text "
        "columns will need to be converted in a later step."
    )


def explore_info(df: pd.DataFrame) -> None:
    """Print the pandas info() summary of the dataset."""
    print_section("6. Dataset Information")

    # .info() is a compact summary: column names, non-null counts and
    # data types all in one place. show_counts lets us see exactly how
    # many non-missing values each column has.
    df.info(verbose=True, show_counts=True)

    print_info(
        "The 'Non-Null Count' column is very important: it shows how many "
        "values are present (not missing) in each column. If a column has "
        "fewer values than the total number of rows, then some data is "
        "missing and we will investigate that next."
    )


def explore_missing(df: pd.DataFrame) -> None:
    """Check and report missing values in the dataset."""
    print_section("7. Missing Values")

    # .isna() returns True where a value is missing; .sum() counts those
    # True values per column. We keep only columns with at least one gap.
    missing_counts = df.isna().sum()
    columns_with_missing = missing_counts[missing_counts > 0]

    total_missing = int(missing_counts.sum())
    total_cells = int(df.shape[0] * df.shape[1])

    print(f"Total missing values in the whole dataset: {total_missing:,}")
    print(f"Total cells in the dataset                 : {total_cells:,}")

    if columns_with_missing.empty:
        print("\nGood news! No column has missing values.")
    else:
        print("\nColumns containing missing values:")
        print(columns_with_missing.to_string())

    print_info(
        "Missing values are blank cells. Many ML algorithms cannot handle "
        "them, so we must know exactly where they are before cleaning. "
        "Notice that the 'Cuisines' column (our target) has some empty "
        "values - we will deal with those in the preprocessing module, "
        "NOT here."
    )


def explore_duplicates(df: pd.DataFrame) -> None:
    """Check how many duplicate rows exist in the dataset."""
    print_section("8. Duplicate Rows")

    # .duplicated() marks rows that are exact copies of an earlier row.
    # .sum() counts how many such rows exist.
    duplicate_count = int(df.duplicated().sum())
    print(f"Number of fully duplicate rows: {duplicate_count:,}")

    print_info(
        "A duplicate row is a row that is an EXACT copy of another row. "
        "Duplicates can make a model learn the same example twice, which "
        "skews the results. We only count them here; removal happens later."
    )


def explore_unique_cuisines(df: pd.DataFrame) -> None:
    """Display the unique cuisine combinations found in the dataset."""
    print_section("9. Unique Cuisines")

    # The 'Cuisines' column can hold combinations like
    # "French, Japanese, Desserts". We first drop empty values so we only
    # look at restaurants that actually have a cuisine listed.
    cuisine_values = df["Cuisines"].dropna()

    # .unique() returns one of each different value; .nunique() gives the
    # total number of distinct values.
    unique_combinations = cuisine_values.unique()
    print(f"Total unique cuisine combinations: {len(unique_combinations):,}")

    # Print every unique value on its own line so we can scan the list.
    print("\nAll unique cuisine values:")
    for value in unique_combinations:
        print(f"  - {value}")

    print_info(
        "Each line above is a DIFFERENT combination of cuisines found in "
        "the dataset, e.g. 'North Indian, Mughlai' or 'Japanese, Sushi'. "
        "The same restaurant can serve several cuisines at once."
    )


def explore_cuisine_distribution(df: pd.DataFrame) -> None:
    """Show how often each cuisine combination appears (class distribution)."""
    print_section("10. Class Distribution of Cuisines")

    cuisine_values = df["Cuisines"].dropna()

    # .value_counts() sorts each unique value by how many times it appears,
    # with the most common combination first.
    distribution = cuisine_values.value_counts()
    print("How often each cuisine combination appears:")
    print(distribution.to_string())

    # --- Insight-only: individual cuisine tags -------------------------
    # Each cell can hold several cuisines separated by a comma. For extra
    # insight we count how often each INDIVIDUAL cuisine appears across
    # all restaurants. This only analyses the text - we are NOT changing
    # the DataFrame in any way.
    tag_counter = {}
    for cell in cuisine_values:
        # Split on comma and strip surrounding spaces, e.g.
        # "French, Japanese" -> ["French", "Japanese"]
        for tag in str(cell).split(","):
            tag = tag.strip()
            if tag:  # ignore any empty pieces
                tag_counter[tag] = tag_counter.get(tag, 0) + 1

    # Turn the dictionary into a sorted Series (most frequent first).
    tag_series = pd.Series(tag_counter).sort_values(ascending=False)

    print("\nMost common individual cuisines (across all restaurants):")
    print(tag_series.head(15).to_string())

    print_info(
        "The first table is the raw CLASS DISTRIBUTION - it shows which "
        "cuisine combinations are common (e.g. North Indian) and which are "
        "rare. The second table counts each individual cuisine tag across "
        "every restaurant. A very unbalanced distribution tells us that "
        "some cuisines have far more examples than others, which is "
        "important to remember when we build the classifier."
    )


def explore_statistics(df: pd.DataFrame) -> None:
    """Display descriptive statistics for numeric and text columns."""
    print_section("11. Descriptive Statistics")

    # .describe() on all numeric columns gives count, mean, standard
    # deviation, min, 25%/50%/75% percentiles and max.
    print("Numeric columns:")
    print(df.describe().to_string())

    # .describe(include='object') does the same for text columns:
    # count, number of unique values, most frequent value and its count.
    print("\nText (object) columns:")
    print(df.describe(include="object").to_string())

    print_info(
        "For NUMERIC columns: 'mean' is the average, 'std' is how spread "
        "out the values are, and the 25/50/75% rows are percentiles "
        "(e.g. 50% of restaurants cost at or below the '50%' value). "
        "For TEXT columns: 'unique' is the number of distinct values and "
        "'top' is the most common value. This gives a quick numerical "
        "summary of everything in the dataset."
    )


def print_completion_summary(df: pd.DataFrame) -> None:
    """Print a professional summary of the whole exploration session."""
    print_section("12. Completion Summary")

    rows, cols = df.shape

    # Re-compute the key numbers so the summary always matches the data.
    total_missing = int(df.isna().sum().sum())
    duplicate_count = int(df.duplicated().sum())

    cuisine_values = df["Cuisines"].dropna()
    unique_cuisines = cuisine_values.nunique()

    # The most common cuisine combination.
    top_cuisine = cuisine_values.value_counts().idxmax()
    top_cuisine_count = int(cuisine_values.value_counts().iloc[0])

    print("Exploration complete! Here is a quick recap of what we learned:")
    print("-" * 60)
    print(f"  1. Dataset size          : {rows:,} restaurants x {cols:,} features")
    print(f"  2. Missing values        : {total_missing:,} empty cells in total")
    print(f"  3. Duplicate rows        : {duplicate_count:,}")
    print(f"  4. Unique cuisine combos : {unique_cuisines:,}")
    print(f"  5. Most common cuisine   : '{top_cuisine}' "
          f"({top_cuisine_count:,} restaurants)")
    print("-" * 60)
    print("Next step: clean the data (handle missing values, duplicates and")
    print("text encoding) and then build the cuisine-classification model.")


# ----------------------------------------------------------------------------
# 5. MAIN FUNCTION (orchestrates the whole exploration)
# ----------------------------------------------------------------------------
def main() -> None:
    """Run the full dataset-exploration workflow.

    This function is called automatically when the script is executed.
    It loads the raw dataset and then runs every exploration step in a
    logical order, while keeping the script safe with try/except handling.
    """
    print("=" * 80)
    print("COGNIFYZ ML INTERNSHIP - TASK 3 : CUISINE CLASSIFICATION")
    print("Module: Dataset Exploration (raw data only - no cleaning)")
    print("Author: Rugved Kulkarni | Date: 02 August 2026")
    print("=" * 80)

    try:
        # --------------------------------------------------------------------
        # Load the ORIGINAL raw dataset. Nothing is cleaned or modified.
        # --------------------------------------------------------------------
        df = load_dataset(DATASET_FILENAMES)

        # --------------------------------------------------------------------
        # Run each exploration step in a logical order.
        # --------------------------------------------------------------------
        explore_shape(df)
        explore_first_rows(df)
        explore_last_rows(df)
        explore_columns(df)
        explore_dtypes(df)
        explore_info(df)
        explore_missing(df)
        explore_duplicates(df)
        explore_unique_cuisines(df)
        explore_cuisine_distribution(df)
        explore_statistics(df)

        # --------------------------------------------------------------------
        # Wrap everything up with a professional summary.
        # --------------------------------------------------------------------
        print_completion_summary(df)

    except FileNotFoundError as file_error:
        # We reach this block only if no dataset file could be found.
        print("\n[ERROR] Dataset file not found.")
        print(str(file_error))
        print("Please make sure the CSV file is placed in the same folder")
        print("as this script, then run it again.")
        raise SystemExit(1) from file_error

    except ValueError as value_error:
        # We reach this block if the file existed but could not be read.
        print("\n[ERROR] Could not read the dataset.")
        print(str(value_error))
        raise SystemExit(1) from value_error

    except KeyError as key_error:
        # We reach this block if the 'Cuisines' column is missing, which
        # would mean we are looking at a different (unexpected) dataset.
        print("\n[ERROR] The expected column could not be found.")
        print(f"Missing column: {key_error}")
        print("This script expects a restaurant dataset with a 'Cuisines' column.")
        raise SystemExit(1) from key_error

    except Exception as unexpected_error:  # noqa: BLE001 - keep script robust
        # A safety net for anything we did not anticipate.
        print("\n[ERROR] An unexpected error occurred.")
        print(f"Details: {unexpected_error}")
        raise SystemExit(1) from unexpected_error

    else:
        # The 'else' block runs only if no exception was raised above.
        print("\n" + "=" * 80)
        print("EXPLORATION COMPLETED SUCCESSFULLY - NO PREPROCESSING PERFORMED")
        print("=" * 80)


# ----------------------------------------------------------------------------
# 6. ENTRY POINT
# ----------------------------------------------------------------------------
# The line below ensures the main() function runs ONLY when this file is
# executed directly (e.g. 'python explore_dataset.py'), not when it is
# imported as a module by another script.
if __name__ == "__main__":
    main()

