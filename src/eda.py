# ============================================================================
#  AUTHOR      : Rugved Kulkarni
#  DATE        : 02 August 2026
#  PROJECT     : Cognifyz Machine Learning Internship - Task 3
#  MODULE      : Exploratory Data Analysis (EDA)
# ----------------------------------------------------------------------------
#  DESCRIPTION :
#  This script creates PROFESSIONAL, interactive visualizations for the
#  restaurant "Cuisine Classification" task using Plotly.
#
#  We visualize:
#     1. Cuisine distribution          - how all 119 cuisines are spread
#     2. Top 15 cuisines               - the most common cuisine classes
#     3. City vs Cuisine               - which cities prefer which cuisines
#     4. Rating vs Cuisine             - how ratings differ across cuisines
#     5. Price Range vs Cuisine        - price-level make-up of each cuisine
#     6. Votes vs Cuisine              - popularity / engagement per cuisine
#
#  Every chart has:
#     - A professional title
#     - Clear axis labels
#     - Clean, consistent colors
#     - Rich hover information
#     - Comments explaining the insight behind each visualization
#
#  Figures are saved as interactive HTML files inside the 'figures' folder,
#  and (if the optional 'kaleido' package is installed) also as PNG images.
#
#  NOTE:
#     - This module is EXPLORATORY - it does NOT change or clean the data.
#     - We use the ORIGINAL raw CSV so that city names are readable labels
#       instead of encoded numbers. The same "first cuisine tag" logic as
#       preprocessing.py is used to derive the primary cuisine.
#     - The 9 rows that have no cuisine at all (blank target) are excluded,
#       exactly like in the preprocessing module.
# ============================================================================


# ----------------------------------------------------------------------------
# 1. IMPORTS
# ----------------------------------------------------------------------------
import os
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Allow direct execution (e.g. 'python src/eda.py') by adding the project
# root to sys.path so 'from src import config' always resolves.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config

# ----------------------------------------------------------------------------
# 2. CONSTANTS & CONFIGURATION
# ----------------------------------------------------------------------------
# Candidate raw dataset file names (same as the other modules).
DATASET_FILENAMES = ["Dataset.csv", "Cognifyz Dataset.csv"]

# Folder where the charts will be saved (see config.py).
FIGURES_DIR = config.VISUALIZATIONS_DIR

# A clean, professional color palette used across all charts.
COLORS = px.colors.qualitative.Set2


# ----------------------------------------------------------------------------
# 3. HELPER / UTILITY FUNCTIONS
# ----------------------------------------------------------------------------
def print_section(title: str) -> None:
    """Print a clear section banner so the output is easy to read."""
    print("\n" + "=" * 80)
    print(title.upper())
    print("=" * 80)


def print_info(message: str) -> None:
    """Print a beginner-friendly explanation wrapped in square brackets."""
    print(f"\n[INFO] {message}")


def load_dataset(file_names: list) -> pd.DataFrame:
    """Load the raw dataset from disk into a pandas DataFrame.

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
            # 'utf-8-sig' removes the BOM so 'Restaurant ID' reads correctly.
            df = pd.read_csv(file_path, encoding="utf-8-sig")

            if df.empty:
                raise ValueError(f"'{file_name}' exists but contains no data rows.")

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


def derive_primary_cuisine(cuisines_series: pd.Series) -> pd.Series:
    """Extract the PRIMARY (first) cuisine from each multi-label string.

    Example: "North Indian, Chinese"  -> "North Indian"
             "Italian, Pizza, Fast Food" -> "Italian"
             "Japanese"               -> "Japanese"

    Args:
        cuisines_series: The raw 'Cuisines' column.

    Returns:
        A Series with the first cuisine tag (stripped of spaces).
    """
    # Split on the comma, take the FIRST element and remove surrounding spaces.
    primary = cuisines_series.str.split(",").str[0].str.strip()
    return primary


def save_figure(fig, file_name: str) -> str:
    """Save a Plotly figure as an HTML file (and PNG if kaleido exists).

    Args:
        fig:      The Plotly figure to save.
        file_name: Base file name (without extension), e.g. 'top_cuisines'.

    Returns:
        The absolute path of the saved HTML figure.
    """
    # Make sure the target folder exists.
    os.makedirs(FIGURES_DIR, exist_ok=True)

    html_path = os.path.join(FIGURES_DIR, f"{file_name}.html")
    fig.write_html(html_path)
    print(f"   [OK] Saved interactive figure -> {html_path}")

    # PNG export is optional - it needs the 'kaleido' package.
    try:
        png_path = os.path.join(FIGURES_DIR, f"{file_name}.png")
        fig.write_image(png_path)
        print(f"   [OK] Saved PNG image          -> {png_path}")
    except Exception:  # noqa: BLE001 - kaleido simply is not installed
        print("   [..] PNG export skipped (install 'kaleido' to enable it).")

    return html_path


# ----------------------------------------------------------------------------
# 4. VISUALIZATION FUNCTIONS
# ----------------------------------------------------------------------------
def plot_cuisine_distribution(df: pd.DataFrame) -> go.Figure:
    """Chart 1 - Full distribution of all cuisine classes.

    We show EVERY primary cuisine (119 classes) on one horizontal bar chart.
    The x-axis uses a LOG scale so that the tiny cuisines remain visible next
    to the giant 'North Indian' bar.

    Insight: the data has a classic LONG TAIL - a handful of cuisines have
    thousands of restaurants, while the vast majority have just a handful.
    """
    # Count how many restaurants belong to each primary cuisine.
    counts = df["Primary_Cuisine"].value_counts()

    # Plotly Express bar chart, horizontal (orientation='h') with log x-axis.
    fig = px.bar(
        x=counts.values,
        y=counts.index,
        orientation="h",
        log_x=True,                       # log axis to fit the long tail
        labels={"x": "Number of Restaurants (log scale)",
                "y": "Primary Cuisine",
                "index": "Cuisine",
                "value": "Restaurants"},
        title="Cuisine Distribution - All 119 Cuisine Classes",
        color=counts.values,              # color by count (clean gradient)
        color_continuous_scale="YlGnBu",
    )

    # Professional layout tweaks (title, margins, transparent background).
    fig.update_layout(
        height=900,
        template="plotly_white",
        coloraxis_colorbar=dict(title="Restaurants"),
        margin=dict(l=140, r=40, t=80, b=40),
    )
    fig.update_traces(hovertemplate="Cuisine: %{y}<br>Restaurants: %{x:,.0f}")
    return fig


def plot_top_cuisines(df: pd.DataFrame) -> go.Figure:
    """Chart 2 - Top 15 most common cuisines.

    A clean horizontal bar chart showing the 15 cuisine classes with the
    most restaurants, with the exact count printed on every bar.

    Insight: 'North Indian' dominates with ~3,000 restaurants, followed by
    'Chinese' and 'Fast Food'. A few well-known cuisines make up most of
    the market; the remaining classes are much rarer.
    """
    # Take the 15 most frequent cuisines, then sort ascending so the largest
    # bar appears at the TOP of the chart.
    top15 = df["Primary_Cuisine"].value_counts().head(15).sort_values()

    fig = px.bar(
        x=top15.values,
        y=top15.index,
        orientation="h",
        text=top15.values,                # show the count on each bar
        color_discrete_sequence=["#2E86AB"],  # single clean brand-blue
        labels={"x": "Number of Restaurants",
                "y": "Primary Cuisine"},
        title="Top 15 Cuisines by Number of Restaurants",
    )

    fig.update_traces(
        texttemplate="%{x:,}",            # thousands separator, e.g. 2,992
        textposition="outside",
        hovertemplate="Cuisine: %{y}<br>Restaurants: %{x:,}",
    )
    fig.update_layout(
        height=650,
        template="plotly_white",
        xaxis=dict(showgrid=True),
        margin=dict(l=140, r=60, t=80, b=40),
    )
    return fig


def plot_city_vs_cuisine(df: pd.DataFrame) -> go.Figure:
    """Chart 3 - City vs Cuisine heatmap.

    We build a heatmap of the 10 most restaurant-dense cities against the
    top 10 cuisine classes. Brighter cells mean more restaurants of that
    cuisine in that city.

    Insight: cities have clear culinary personalities. For example,
    'New Delhi' and 'Gurgaon' dominate North Indian cuisine, while cities
    like 'Mumbai' spread across several cuisines. This shows city is a very
    informative feature for predicting cuisine.
    """
    # Top 10 cities and top 10 cuisines (by overall frequency).
    top_cities = df["City"].value_counts().head(10).index
    top_cuisines = df["Primary_Cuisine"].value_counts().head(10).index

    # Keep only rows that belong to both groups.
    subset = df[df["City"].isin(top_cities) & df["Primary_Cuisine"].isin(top_cuisines)]

    # Build a count matrix: rows = cuisines, columns = cities.
    matrix = pd.crosstab(subset["Primary_Cuisine"], subset["City"])

    fig = px.imshow(
        matrix,
        text_auto=True,                   # print the count inside each cell
        aspect="auto",                    # keep cells readable
        color_continuous_scale="YlOrRd",
        labels={"color": "Restaurants", "x": "City", "y": "Primary Cuisine"},
        title="City vs Cuisine - Heatmap (Top 10 Cities x Top 10 Cuisines)",
    )

    fig.update_layout(
        height=600,
        template="plotly_white",
        xaxis=dict(side="bottom"),
        margin=dict(l=140, r=40, t=80, b=80),
    )
    return fig


def plot_rating_vs_cuisine(df: pd.DataFrame) -> go.Figure:
    """Chart 4 - Rating vs Cuisine box plot.

    Box plots show the spread (min/max/median/quartiles) of the aggregate
    rating for the top 15 cuisines, so we can compare typical quality.

    Insight: the medians are fairly similar (roughly 3.2 - 3.6), but some
    cuisines such as 'Cafe' or 'Bakery' show higher medians, while cuisines
    with lots of low-rated fast outlets (e.g. 'Fast Food') have outliers at
    the bottom. Rating is a useful, though not decisive, feature.
    """
    top15 = df["Primary_Cuisine"].value_counts().head(15).index
    subset = df[df["Primary_Cuisine"].isin(top15)]

    fig = px.box(
        subset,
        x="Primary_Cuisine",
        y="Aggregate rating",
        color="Primary_Cuisine",
        color_discrete_sequence=COLORS,
        labels={"Primary_Cuisine": "Primary Cuisine",
                "Aggregate rating": "Aggregate Rating (0-5)"},
        title="Rating vs Cuisine - Box Plot (Top 15 Cuisines)",
    )

    # Personalize the hover so it is readable.
    fig.update_traces(hovertemplate="Cuisine: %{x}<br>Rating: %{y}<br>")
    fig.update_layout(
        height=600,
        template="plotly_white",
        legend_title_text="Primary Cuisine",
        margin=dict(l=60, r=40, t=80, b=100),
    )
    return fig


def plot_price_range_vs_cuisine(df: pd.DataFrame) -> go.Figure:
    """Chart 5 - Price Range vs Cuisine (100% stacked bar).

    For the top 15 cuisines we show the PROPORTION of restaurants in each
    price band (1 = cheap, 4 = expensive). Stacking to 100% makes it easy to
    compare the price personality of each cuisine.

    Insight: 'Fast Food' and 'Street Food' are dominated by price range 1,
    while 'North Indian', 'Chinese' and 'Cafe' have a much wider spread
    across ranges 2-4. Price range is a strong signal when distinguishing
    budget cuisines from premium ones.
    """
    top15 = df["Primary_Cuisine"].value_counts().head(15).index
    subset = df[df["Primary_Cuisine"].isin(top15)]

    # Count restaurants per (cuisine, price range) combination.
    counts = (
        subset.groupby(["Primary_Cuisine", "Price range"])
        .size()
        .reset_index(name="Count")
    )

    # Convert the proportions to PERCENTAGES within each cuisine.
    total = counts.groupby("Primary_Cuisine")["Count"].transform("sum")
    counts["Percentage"] = counts["Count"] / total * 100

    # Categorical labels for the legend.
    counts["Price band"] = "Range " + counts["Price range"].astype(str)

    fig = px.bar(
        counts,
        x="Primary_Cuisine",
        y="Percentage",
        color="Price band",
        barmode="stack",                  # stacked -> compare proportions
        color_discrete_sequence=px.colors.qualitative.Bold,
        labels={"Primary_Cuisine": "Primary Cuisine",
                "Percentage": "Share of Restaurants (%)",
                "Price band": "Price Range"},
        title="Price Range vs Cuisine - 100% Stacked Bar (Top 15 Cuisines)",
    )

    fig.update_yaxes(ticksuffix="%")
    fig.update_traces(hovertemplate="Cuisine: %{x}<br>%{y:.1f}% of restaurants")
    fig.update_layout(
        height=600,
        template="plotly_white",
        legend_title_text="Price Range",
        margin=dict(l=60, r=40, t=80, b=100),
    )
    return fig


def plot_votes_vs_cuisine(df: pd.DataFrame) -> go.Figure:
    """Chart 6 - Votes vs Cuisine box plot.

    Votes measure how much attention a restaurant has received. Because a
    few restaurants have thousands of votes, we use a LOG scale on the y-axis
    so the spread is readable for every cuisine.

    Insight: popularity is very skewed. 'North Indian', 'Cafe', and 'Bakery'
    contain the popular big-name chains (many votes), while other cuisines
    cluster much lower. This tells us votes are an uneven, long-tail measure.
    """
    top15 = df["Primary_Cuisine"].value_counts().head(15).index
    subset = df[df["Primary_Cuisine"].isin(top15)]

    fig = px.box(
        subset,
        x="Primary_Cuisine",
        y="Votes",
        color="Primary_Cuisine",
        log_y=True,                       # log axis because votes are skewed
        color_discrete_sequence=COLORS,
        labels={"Primary_Cuisine": "Primary Cuisine",
                "Votes": "Number of Votes (log scale)"},
        title="Votes vs Cuisine - Box Plot (Top 15 Cuisines, Log Scale)",
    )

    fig.update_traces(hovertemplate="Cuisine: %{x}<br>Votes: %{y:,.0f}")
    fig.update_layout(
        height=600,
        template="plotly_white",
        legend_title_text="Primary Cuisine",
        margin=dict(l=60, r=40, t=80, b=100),
    )
    return fig


# ----------------------------------------------------------------------------
# 5. MAIN FUNCTION (orchestrates the whole EDA)
# ----------------------------------------------------------------------------
def main() -> None:
    """Run the full EDA workflow and generate all visualizations."""
    print("=" * 80)
    print("COGNIFYZ ML INTERNSHIP - TASK 3 : CUISINE CLASSIFICATION")
    print("Module: Exploratory Data Analysis (EDA) with Plotly")
    print("Author: Rugved Kulkarni | Date: 02 August 2026")
    print("=" * 80)

    try:
        # ------------------------------------------------------------------
        # Load the raw dataset (readable City labels) + derive target.
        # ------------------------------------------------------------------
        df = load_dataset(DATASET_FILENAMES)

        # Extract the primary cuisine exactly like preprocessing.py does.
        df["Primary_Cuisine"] = derive_primary_cuisine(df["Cuisines"])

        # Exclude rows without a cuisine (the 9 blank targets) - same as the
        # preprocessing module, so our charts match the model's dataset.
        df_clean = df[df["Primary_Cuisine"].notna() & (df["Primary_Cuisine"] != "")].copy()

        print(f"[INFO] Rows used for EDA (with a known cuisine): {len(df_clean):,}")
        print(f"[INFO] Unique primary cuisines to visualize   : {df_clean['Primary_Cuisine'].nunique():,}")

        # ------------------------------------------------------------------
        # Generate and save each visualization.
        # ------------------------------------------------------------------
        print_section("1. Cuisine Distribution")
        save_figure(plot_cuisine_distribution(df_clean), "cuisine_distribution")
        print_info(
            "Long tail: a few cuisines have thousands of restaurants while "
            "most have very few. This imbalance is important for the model."
        )

        print_section("2. Top 15 Cuisines")
        save_figure(plot_top_cuisines(df_clean), "top_15_cuisines")
        print_info(
            "North Indian is the clear leader, followed by Chinese and "
            "Fast Food. These top classes will need the most training data."
        )

        print_section("3. City vs Cuisine")
        save_figure(plot_city_vs_cuisine(df_clean), "city_vs_cuisine_heatmap")
        print_info(
            "Cities have distinct culinary personalities - the heatmap "
            "reveals strong city/cuisine pockets that the model can exploit."
        )

        print_section("4. Rating vs Cuisine")
        save_figure(plot_rating_vs_cuisine(df_clean), "rating_vs_cuisine")
        print_info(
            "Median ratings are close across cuisines, but the spread varies. "
            "Cuisines with many cheap outlets have long low-score tails."
        )

        print_section("5. Price Range vs Cuisine")
        save_figure(plot_price_range_vs_cuisine(df_clean), "price_range_vs_cuisine")
        print_info(
            "Price personality differs sharply - 'Fast Food' is almost all "
            "range 1, while 'North Indian' spans every range. Price range is "
            "a strong predictive signal."
        )

        print_section("6. Votes vs Cuisine")
        save_figure(plot_votes_vs_cuisine(df_clean), "votes_vs_cuisine")
        print_info(
            "Votes are heavily skewed: the popular few carry most votes. "
            "This makes log-scaling necessary for readable comparison."
        )

        # ------------------------------------------------------------------
        # Completion summary.
        # ------------------------------------------------------------------
        print_section("EDA COMPLETION SUMMARY")
        html_files = [f for f in os.listdir(FIGURES_DIR) if f.endswith(".html")]
        print(f"Figures folder : {FIGURES_DIR}")
        print(f"Interactive HTML figures generated : {len(html_files)}")
        for f in sorted(html_files):
            print(f"   - {f}")
        print(f"\nInsights collected: long-tail cuisine imbalance, city/cuisine")
        print("specialisation, rating spread, price personality and vote skew.")
        print("\nEDA COMPLETED SUCCESSFULLY - OPEN THE HTML FILES IN A BROWSER")

    except FileNotFoundError as file_error:
        print("\n[ERROR] Dataset file not found.")
        print(str(file_error))
        print("Please make sure the CSV file is placed in the same folder.")
        raise SystemExit(1) from file_error

    except ValueError as value_error:
        print("\n[ERROR] Could not read the dataset.")
        print(str(value_error))
        raise SystemExit(1) from value_error

    except KeyError as key_error:
        print("\n[ERROR] The expected column could not be found.")
        print(f"Missing column: {key_error}")
        print("This script expects a restaurant dataset with a 'Cuisines' column.")
        raise SystemExit(1) from key_error

    except Exception as unexpected_error:  # noqa: BLE001 - keep script robust
        print("\n[ERROR] An unexpected error occurred.")
        print(f"Details: {unexpected_error}")
        raise SystemExit(1) from unexpected_error

    else:
        print("\n" + "=" * 80)
        print("EDA COMPLETED SUCCESSFULLY")
        print("=" * 80)


if __name__ == "__main__":
    main()

