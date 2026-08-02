# ============================================================================
#  AUTHOR      : Rugved Kulkarni
#  DATE        : 02 August 2026
#  PROJECT     : Cognifyz Machine Learning Internship - Task 3
#  MODULE      : Shared Utilities
# ----------------------------------------------------------------------------
#  DESCRIPTION :
#  Small helper functions shared by several pipeline modules so we do not
#  repeat the same code in every script. Currently provides:
#     1. print_section(title)   - print a clear banner around a section.
#     2. print_info(message)    - print a beginner-friendly explanation.
#     3. load_dataframe(path)   - robust CSV loading with helpful errors.
#     4. build_cuisine_mapping() - Cuisine_Label -> Primary_Cuisine dict.
# ============================================================================


# ----------------------------------------------------------------------------
# 1. IMPORTS
# ----------------------------------------------------------------------------
# pandas : tabular data handling.
import pandas as pd

# ----------------------------------------------------------------------------
# 2. OUTPUT HELPERS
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
    """Print a beginner-friendly explanation wrapped in square brackets.

    Args:
        message: The plain-language explanation to display.
    """
    print(f"\n[INFO] {message}")


# ----------------------------------------------------------------------------
# 3. CSV LOADING HELPERS
# ----------------------------------------------------------------------------
def load_dataframe(path, required_columns=None):
    """Load a CSV file into a pandas DataFrame with helpful error messages.

    Args:
        path: Path to the CSV file (str or Path).
        required_columns: Optional list of column names that must be present.

    Returns:
        A pandas DataFrame containing the file contents.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError:       If the file cannot be parsed or is empty.
    """
    import os
    from pathlib import Path

    file_path = Path(path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"'{file_path}' not found. Please make sure the expected data "
            "files exist before running this module."
        )

    print(f"[OK] Found dataset: {file_path}")
    try:
        # 'utf-8-sig' removes the invisible BOM character, so the very first
        # column name ("Restaurant ID") is read correctly.
        df = pd.read_csv(file_path, encoding="utf-8-sig")

        if df.empty:
            raise ValueError(f"'{file_path.name}' exists but contains no data rows.")

        print(f"[OK] Successfully loaded {len(df):,} rows from "
              f"'{file_path.name}'.")

        if required_columns:
            missing = [c for c in required_columns if c not in df.columns]
            if missing:
                raise KeyError(f"Missing expected column(s): {missing}")

        return df

    except UnicodeDecodeError as decode_error:
        raise ValueError(
            f"'{file_path}' could not be decoded with 'utf-8-sig'. "
            f"Encoding error: {decode_error}"
        ) from decode_error
    except pd.errors.ParserError as parse_error:
        raise ValueError(
            f"'{file_path}' could not be parsed as a CSV file. "
            f"Parser error: {parse_error}"
        ) from parse_error


def build_cuisine_mapping(features_df: pd.DataFrame) -> dict:
    """Build a dictionary mapping Cuisine_Label -> readable Primary_Cuisine.

    The numeric labels in the split file are meaningless on their own. This
    mapping lets every module display real cuisine names.

    Args:
        features_df: The engineered DataFrame (must contain 'Cuisine_Label'
                     and 'Primary_Cuisine' columns).

    Returns:
        A dictionary {numeric_label: readable_cuisine_name}.
    """
    mapping_df = features_df[["Cuisine_Label", "Primary_Cuisine"]].drop_duplicates()
    mapping = dict(
        zip(mapping_df["Cuisine_Label"], mapping_df["Primary_Cuisine"])
    )
    print(f"[OK] Cuisine-name mapping contains {len(mapping):,} classes.")
    return mapping

