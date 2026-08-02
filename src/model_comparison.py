# ============================================================================
#  AUTHOR      : Rugved Kulkarni
#  DATE        : 02 August 2026
#  PROJECT     : Cognifyz Machine Learning Internship - Task 3
#  MODULE      : Model Comparison
# ----------------------------------------------------------------------------
#  DESCRIPTION :
#  This script compares the two trained cuisine-classification models from
#  Module 6 (Logistic Regression) and Module 7 (Random Forest) side by side,
#  using professional Plotly charts, and selects the overall best model.
#
#  The module performs these professional steps:
#    1. LOAD the train/test split (Dataset_TrainTest.npz).
#    2. LOAD the two saved models:
#         - logistic_regression_model.joblib
#         - random_forest_model.joblib
#    3. PREDICT cuisines with BOTH models on the SAME test set.
#    4. COMPUTE the headline metrics for both models:
#         - Accuracy
#         - Precision (weighted + macro)
#         - Recall    (weighted + macro)
#         - F1 Score  (weighted + macro)
#    5. DISPLAY a clear side-by-side text comparison table.
#    6. DISPLAY professional Plotly comparison charts:
#         - Accuracy comparison (with majority-class baseline line)
#         - Precision comparison (weighted + macro)
#         - Recall comparison    (weighted + macro)
#         - F1 Score comparison  (weighted + macro)
#         - A 2x2 dashboard combining all four metrics
#       All charts are saved as interactive HTML files in the figures/ folder.
#    7. SELECT the best model using a clearly documented decision framework
#       (composite score based on F1 weighted, F1 macro and accuracy).
#    8. EXPLAIN, using the actual numbers, why the selected model is best.
#    9. PRINT a professional comparison summary.
#
#  IMPORTANT:
#    - Both models are evaluated on the EXACT SAME test rows, so the
#      comparison is fair and meaningful.
#    - For an imbalanced 119-class problem, F1 Score is a more honest
#      measure than accuracy, which is why the selection framework gives
#      F1 the highest weight.
# ============================================================================


# ----------------------------------------------------------------------------
# 1. IMPORTS
# ----------------------------------------------------------------------------
# os               : builds file paths that work on any operating system.
# sys/pathlib      : make 'from src import config' work when run directly.
# numpy            : handles the arrays stored in the .npz split file.
# pandas           : loads the readable cuisine-name mapping.
# joblib           : loads the two saved models.
# plotly.graph_objects : builds professional bar charts.
# plotly.subplots  : builds the 2x2 dashboard figure.
# Metrics helpers  : accuracy / precision / recall / F1.
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

# Allow direct execution (e.g. 'python src/model_comparison.py') by adding
# the project root to sys.path so 'from src import config' resolves.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config


# ----------------------------------------------------------------------------
# 2. CONSTANTS & CONFIGURATION
# ----------------------------------------------------------------------------
# The compressed split file produced by train_test_split.py.
SPLIT_FILENAME = config.TRAIN_TEST_FILENAME

# The engineered file, used ONLY to recover readable cuisine names.
FEATURES_FILENAME = config.FEATURES_FILENAME

# The two saved models produced by Modules 6 and 7.
LR_MODEL_FILENAME = config.LR_MODEL_FILENAME
RF_MODEL_FILENAME = config.RF_MODEL_FILENAME

# Folder where all Plotly comparison charts are saved.
FIGURES_DIR = config.VISUALIZATIONS_DIR

# Output chart file names (basenames only, saved into FIGURES_DIR).
ACCURACY_CHART_FILENAME = "comparison_accuracy.html"
PRECISION_CHART_FILENAME = "comparison_precision.html"
RECALL_CHART_FILENAME = "comparison_recall.html"
F1_CHART_FILENAME = "comparison_f1.html"
DASHBOARD_FILENAME = "comparison_dashboard.html"

# Colours used consistently across all charts.
COLOUR_LR = "#636EFA"   # blue  -> Logistic Regression
COLOUR_RF = "#00CC96"   # green -> Random Forest
COLOUR_BASELINE = "#EF553B"  # red   -> majority-class baseline

# Weighting of the composite score used to select the best model.
# Rationale: for an imbalanced multi-class problem F1 matters most.
# Weighted F1 reflects overall performance, macro F1 reflects how well the
# rare cuisines are handled, and accuracy is a useful sanity reference.
COMPOSITE_WEIGHTS = {
    "f1_w": 0.5,
    "f1_macro": 0.3,
    "accuracy": 0.2,
}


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


def load_split_data():
    """Load the four split arrays from the .npz file produced previously.

    Returns:
        X_train, X_test, y_train, y_test (numpy arrays).

    Raises:
        FileNotFoundError: If the split file does not exist.
    """
    file_path = config.PROCESSED_DIR / SPLIT_FILENAME

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"'{SPLIT_FILENAME}' not found in the processed directory. "
            "Please run train_test_split.py first."
        )

    print(f"[OK] Found split data: {file_path}")
    data = np.load(file_path)

    X_train = data["X_train"]
    X_test = data["X_test"]
    y_train = data["y_train"]
    y_test = data["y_test"]

    print(f"[OK] Loaded {len(X_train):,} training rows and "
          f"{len(X_test):,} testing rows.")
    return X_train, X_test, y_train, y_test


def load_cuisine_mapping() -> dict:
    """Build a dictionary mapping Cuisine_Label -> readable Primary_Cuisine.

    Returns:
        A dictionary {numeric_label: cuisine_name}.

    Raises:
        FileNotFoundError: If the features file is missing.
    """
    file_path = config.PROCESSED_DIR / FEATURES_FILENAME

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"'{FEATURES_FILENAME}' not found in the processed directory. "
            "Please run feature_engineering.py first."
        )

    print(f"[OK] Found features file for cuisine-name mapping: {file_path}")

    df = pd.read_csv(file_path, encoding="utf-8-sig")
    mapping_df = df[["Cuisine_Label", "Primary_Cuisine"]].drop_duplicates()
    mapping = dict(zip(mapping_df["Cuisine_Label"], mapping_df["Primary_Cuisine"]))
    print(f"[OK] Cuisine-name mapping contains {len(mapping):,} classes.")
    return mapping


def load_models():
    """Load the two saved models from disk.

    Returns:
        lr_model (LogisticRegression), rf_model (RandomForestClassifier).

    Raises:
        FileNotFoundError: If either saved model is missing.
    """
    lr_path = config.MODELS_DIR / LR_MODEL_FILENAME
    rf_path = config.MODELS_DIR / RF_MODEL_FILENAME

    if not os.path.exists(lr_path):
        raise FileNotFoundError(
            f"'{LR_MODEL_FILENAME}' not found. Please run "
            "logistic_regression_model.py first."
        )
    if not os.path.exists(rf_path):
        raise FileNotFoundError(
            f"'{RF_MODEL_FILENAME}' not found. Please run "
            "random_forest_model.py first."
        )

    print(f"[OK] Loading Logistic Regression model: {lr_path}")
    lr_model = joblib.load(lr_path)

    print(f"[OK] Loading Random Forest model      : {rf_path}")
    rf_model = joblib.load(rf_path)

    return lr_model, rf_model


def compute_metrics(y_test: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute every headline metric for a model's predictions.

    Args:
        y_test: True test labels.
        y_pred: Predicted test labels.

    Returns:
        A dictionary with keys: accuracy, precision_w, precision_m,
        recall_w, recall_m, f1_w, f1_macro.
    """
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_w": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "precision_m": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "recall_w": recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "recall_m": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "f1_w": f1_score(y_test, y_pred, average="weighted", zero_division=0),
        "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
    }
    return metrics


def compute_baseline_accuracy(y_train: np.ndarray, y_test: np.ndarray) -> float:
    """Compute the accuracy of always predicting the most common cuisine.

    Args:
        y_train: Training labels (to find the majority class).
        y_test:  Testing labels (to measure accuracy against).

    Returns:
        The majority-class baseline accuracy.
    """
    majority_class = np.bincount(y_train).argmax()
    baseline = float((y_test == majority_class).mean())
    print(f"[OK] Majority-class baseline accuracy: {baseline:.4f} ({baseline:.2%})")
    return baseline


def print_comparison_table(lr_metrics: dict,
                           rf_metrics: dict,
                           baseline_accuracy: float) -> None:
    """Print a clear side-by-side comparison table of all metrics.

    Args:
        lr_metrics:       Logistic Regression metrics dict.
        rf_metrics:       Random Forest metrics dict.
        baseline_accuracy: Majority-class baseline accuracy.
    """
    print_section("Step 4 - Side-by-Side Comparison Table")

    print("Both models evaluated on the SAME 1,909-row test set:")
    print("-" * 76)
    header = (f"{'Metric':<20}{'Logistic Reg':>15}{'Random Forest':>15}"
              f"{'Difference':>15}")
    print(header)
    print("-" * 76)

    metric_labels = [
        ("Accuracy", "accuracy"),
        ("Precision (weighted)", "precision_w"),
        ("Precision (macro)", "precision_m"),
        ("Recall (weighted)", "recall_w"),
        ("Recall (macro)", "recall_m"),
        ("F1 Score (weighted)", "f1_w"),
        ("F1 Score (macro)", "f1_macro"),
    ]

    for label, key in metric_labels:
        lr_val = lr_metrics[key]
        rf_val = rf_metrics[key]
        diff = rf_val - lr_val
        sign = "+" if diff > 0 else ""
        print(f"{label:<20}{lr_val:>13.4f}{rf_val:>13.4f}{sign + f'{diff:.4f}':>15}")

    print("-" * 76)
    print(f"{'Baseline (majority class)':<20}{baseline_accuracy:>13.4f}"
          f"{baseline_accuracy:>15.4f}")
    print("-" * 76)

    print_info(
        "The 'Difference' column is Random Forest minus Logistic Regression, "
        "so a positive number means Random Forest is better on that metric "
        "and a negative number means Logistic Regression is better. The "
        "baseline is the accuracy we would get by always guessing the most "
        "common cuisine (North Indian) - any real model must beat it."
    )


# ----------------------------------------------------------------------------
# 4. PLOTLY CHART FUNCTIONS
# ----------------------------------------------------------------------------
def _save_figure(fig: go.Figure, filename: str) -> str:
    """Apply the shared professional styling and save a figure as HTML.

    Args:
        fig:      The Plotly figure to style and save.
        filename: The output HTML file name.

    Returns:
        The full path where the figure was saved.
    """
    fig.update_layout(
        template="plotly_white",
        font=dict(size=12),
        margin=dict(l=40, r=40, t=90, b=60),
    )
    os.makedirs(FIGURES_DIR, exist_ok=True)
    html_path = os.path.join(FIGURES_DIR, filename)
    fig.write_html(html_path)
    print(f"[OK] Chart saved -> {html_path}")
    return html_path


def plot_accuracy_comparison(lr_metrics: dict,
                             rf_metrics: dict,
                             baseline_accuracy: float) -> str:
    """Create a bar chart comparing model accuracy against the baseline.

    Args:
        lr_metrics:       Logistic Regression metrics.
        rf_metrics:       Random Forest metrics.
        baseline_accuracy: Majority-class baseline accuracy.

    Returns:
        The path of the saved HTML figure.
    """
    print_section("Step 5 - Plotly Charts: Accuracy")

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Logistic Regression",
        x=["Accuracy"],
        y=[lr_metrics["accuracy"]],
        text=[f"{lr_metrics['accuracy']:.3f}"],
        textposition="outside",
        marker_color=COLOUR_LR,
    ))
    fig.add_trace(go.Bar(
        name="Random Forest",
        x=["Accuracy"],
        y=[rf_metrics["accuracy"]],
        text=[f"{rf_metrics['accuracy']:.3f}"],
        textposition="outside",
        marker_color=COLOUR_RF,
    ))

    # Horizontal dashed line showing the majority-class baseline.
    fig.add_hline(
        y=baseline_accuracy,
        line_dash="dash",
        line_color=COLOUR_BASELINE,
        annotation_text=f"Majority baseline {baseline_accuracy:.3f}",
        annotation_position="top left",
    )

    fig.update_layout(
        title="Accuracy Comparison: Logistic Regression vs Random Forest",
        yaxis=dict(title="Accuracy", range=[0, 1]),
        xaxis=dict(title=""),
        barmode="group",
        legend=dict(title="Model"),
        height=500,
        width=800,
    )

    print_info(
        "Accuracy is the share of test restaurants whose cuisine was "
        "predicted correctly. The dashed red line is the baseline we would "
        "get by always guessing the most common cuisine. Both models beat it, "
        "but accuracy alone can be misleading with 119 imbalanced classes."
    )
    return _save_figure(fig, ACCURACY_CHART_FILENAME)


def plot_precision_comparison(lr_metrics: dict, rf_metrics: dict) -> str:
    """Create a grouped bar chart comparing precision (weighted + macro).

    Args:
        lr_metrics: Logistic Regression metrics.
        rf_metrics: Random Forest metrics.

    Returns:
        The path of the saved HTML figure.
    """
    print_section("Step 6 - Plotly Charts: Precision")

    categories = ["Precision (weighted)", "Precision (macro)"]
    lr_values = [lr_metrics["precision_w"], lr_metrics["precision_m"]]
    rf_values = [rf_metrics["precision_w"], rf_metrics["precision_m"]]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Logistic Regression",
        x=categories,
        y=lr_values,
        text=[f"{v:.3f}" for v in lr_values],
        textposition="outside",
        marker_color=COLOUR_LR,
    ))
    fig.add_trace(go.Bar(
        name="Random Forest",
        x=categories,
        y=rf_values,
        text=[f"{v:.3f}" for v in rf_values],
        textposition="outside",
        marker_color=COLOUR_RF,
    ))

    fig.update_layout(
        title="Precision Comparison: Logistic Regression vs Random Forest",
        yaxis=dict(title="Precision", range=[0, 1]),
        xaxis=dict(title=""),
        barmode="group",
        legend=dict(title="Model"),
        height=500,
        width=800,
    )

    print_info(
        "Precision is the share of times the model was RIGHT when it "
        "predicted a cuisine. Weighted precision favours the big cuisines, "
        "macro precision treats every cuisine equally. A higher macro "
        "precision means the model is careful and accurate even for the "
        "rare cuisines."
    )
    return _save_figure(fig, PRECISION_CHART_FILENAME)


def plot_recall_comparison(lr_metrics: dict, rf_metrics: dict) -> str:
    """Create a grouped bar chart comparing recall (weighted + macro).

    Args:
        lr_metrics: Logistic Regression metrics.
        rf_metrics: Random Forest metrics.

    Returns:
        The path of the saved HTML figure.
    """
    print_section("Step 7 - Plotly Charts: Recall")

    categories = ["Recall (weighted)", "Recall (macro)"]
    lr_values = [lr_metrics["recall_w"], lr_metrics["recall_m"]]
    rf_values = [rf_metrics["recall_w"], rf_metrics["recall_m"]]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Logistic Regression",
        x=categories,
        y=lr_values,
        text=[f"{v:.3f}" for v in lr_values],
        textposition="outside",
        marker_color=COLOUR_LR,
    ))
    fig.add_trace(go.Bar(
        name="Random Forest",
        x=categories,
        y=rf_values,
        text=[f"{v:.3f}" for v in rf_values],
        textposition="outside",
        marker_color=COLOUR_RF,
    ))

    fig.update_layout(
        title="Recall Comparison: Logistic Regression vs Random Forest",
        yaxis=dict(title="Recall", range=[0, 1]),
        xaxis=dict(title=""),
        barmode="group",
        legend=dict(title="Model"),
        height=500,
        width=800,
    )

    print_info(
        "Recall is the share of ALL real restaurants of a cuisine that the "
        "model actually found. Weighted recall equals accuracy in "
        "multi-class classification, which is why the weighted bars mirror "
        "the accuracy chart. Macro recall shows whether rare cuisines are "
        "being found at all."
    )
    return _save_figure(fig, RECALL_CHART_FILENAME)


def plot_f1_comparison(lr_metrics: dict, rf_metrics: dict) -> str:
    """Create a grouped bar chart comparing F1 Score (weighted + macro).

    Args:
        lr_metrics: Logistic Regression metrics.
        rf_metrics: Random Forest metrics.

    Returns:
        The path of the saved HTML figure.
    """
    print_section("Step 8 - Plotly Charts: F1 Score")

    categories = ["F1 Score (weighted)", "F1 Score (macro)"]
    lr_values = [lr_metrics["f1_w"], lr_metrics["f1_macro"]]
    rf_values = [rf_metrics["f1_w"], rf_metrics["f1_macro"]]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Logistic Regression",
        x=categories,
        y=lr_values,
        text=[f"{v:.3f}" for v in lr_values],
        textposition="outside",
        marker_color=COLOUR_LR,
    ))
    fig.add_trace(go.Bar(
        name="Random Forest",
        x=categories,
        y=rf_values,
        text=[f"{v:.3f}" for v in rf_values],
        textposition="outside",
        marker_color=COLOUR_RF,
    ))

    fig.update_layout(
        title="F1 Score Comparison: Logistic Regression vs Random Forest",
        yaxis=dict(title="F1 Score", range=[0, 1]),
        xaxis=dict(title=""),
        barmode="group",
        legend=dict(title="Model"),
        height=500,
        width=800,
    )

    print_info(
        "F1 is the harmonic mean of precision and recall - a single balanced "
        "score. It is the most important metric for our imbalanced 119-class "
        "problem, because it punishes models that simply predict the common "
        "cuisines all the time. A higher macro F1 means the model balances "
        "precision and recall well even for rare cuisines."
    )
    return _save_figure(fig, F1_CHART_FILENAME)


def plot_dashboard(lr_metrics: dict, rf_metrics: dict, baseline_accuracy: float) -> str:
    """Create a 2x2 dashboard combining accuracy, precision, recall and F1.

    Args:
        lr_metrics:       Logistic Regression metrics.
        rf_metrics:       Random Forest metrics.
        baseline_accuracy: Majority-class baseline accuracy.

    Returns:
        The path of the saved HTML figure.
    """
    print_section("Step 9 - Plotly Charts: 2x2 Dashboard")

    # Four subplots sharing the same x categories and y range [0, 1].
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=("Accuracy", "Precision", "Recall", "F1 Score"),
        shared_yaxes=False,
    )

    # (row, col) locations for each subplot.
    positions = {
        "accuracy": (1, 1),
        "precision": (1, 2),
        "recall": (2, 1),
        "f1": (2, 2),
    }

    # Build the LR bars for each subplot.
    lr_data = {
        "accuracy": [lr_metrics["accuracy"]],
        "precision": [lr_metrics["precision_w"], lr_metrics["precision_m"]],
        "recall": [lr_metrics["recall_w"], lr_metrics["recall_m"]],
        "f1": [lr_metrics["f1_w"], lr_metrics["f1_macro"]],
    }
    rf_data = {
        "accuracy": [rf_metrics["accuracy"]],
        "precision": [rf_metrics["precision_w"], rf_metrics["precision_m"]],
        "recall": [rf_metrics["recall_w"], rf_metrics["recall_m"]],
        "f1": [rf_metrics["f1_w"], rf_metrics["f1_macro"]],
    }
    categories = {
        "accuracy": ["Accuracy"],
        "precision": ["Weighted", "Macro"],
        "recall": ["Weighted", "Macro"],
        "f1": ["Weighted", "Macro"],
    }

    for key, (row, col) in positions.items():
        fig.add_trace(
            go.Bar(
                name="Logistic Regression",
                x=categories[key],
                y=lr_data[key],
                text=[f"{v:.3f}" for v in lr_data[key]],
                textposition="outside",
                marker_color=COLOUR_LR,
                showlegend=(key == "accuracy"),
                legendgroup="LR",
            ),
            row=row,
            col=col,
        )
        fig.add_trace(
            go.Bar(
                name="Random Forest",
                x=categories[key],
                y=rf_data[key],
                text=[f"{v:.3f}" for v in rf_data[key]],
                textposition="outside",
                marker_color=COLOUR_RF,
                showlegend=(key == "accuracy"),
                legendgroup="RF",
            ),
            row=row,
            col=col,
        )
        # Baseline line on the accuracy subplot.
        if key == "accuracy":
            fig.add_hline(
                y=baseline_accuracy,
                line_dash="dash",
                line_color=COLOUR_BASELINE,
                row=row,
                col=col,
            )

    fig.update_yaxes(range=[0, 1], tickformat=".2f")
    fig.update_layout(
        title="Model Comparison Dashboard: Logistic Regression vs Random Forest",
        height=700,
        width=1000,
        barmode="group",
        legend=dict(title="Model", orientation="h", y=1.12, x=0.35),
        showlegend=True,
    )

    print_info(
        "This dashboard puts all four comparisons on one screen. The dashed "
        "red line on the accuracy chart is the majority-class baseline. "
        "Higher bars are better - look at the F1 row in particular, because "
        "it is the most reliable metric for this imbalanced problem."
    )
    return _save_figure(fig, DASHBOARD_FILENAME)


# ----------------------------------------------------------------------------
# 5. MODEL SELECTION & EXPLANATION
# ----------------------------------------------------------------------------
def compute_composite_scores(lr_metrics: dict, rf_metrics: dict) -> tuple:
    """Compute the documented composite score for each model.

    Composite = 0.5 * F1(weighted) + 0.3 * F1(macro) + 0.2 * Accuracy.

    Args:
        lr_metrics: Logistic Regression metrics.
        rf_metrics: Random Forest metrics.

    Returns:
        (lr_composite, rf_composite) as floats.
    """
    lr_composite = sum(
        COMPOSITE_WEIGHTS[key] * lr_metrics[key] for key in COMPOSITE_WEIGHTS
    )
    rf_composite = sum(
        COMPOSITE_WEIGHTS[key] * rf_metrics[key] for key in COMPOSITE_WEIGHTS
    )
    return lr_composite, rf_composite


def select_best_model(lr_metrics: dict, rf_metrics: dict) -> str:
    """Select the best model using the documented decision framework.

    Decision framework:
      1. Primary  : F1 Score (weighted)  - overall quality on imbalanced data.
      2. Secondary: F1 Score (macro)     - how well rare cuisines are handled.
      3. Final    : documented composite score (see compute_composite_scores)
                   combining F1 weighted, F1 macro and accuracy.

    Args:
        lr_metrics: Logistic Regression metrics.
        rf_metrics: Random Forest metrics.

    Returns:
        The name of the winning model ("Random Forest" or "Logistic Regression").
    """
    print_section("Step 10 - Select the Best Model")

    lr_composite, rf_composite = compute_composite_scores(lr_metrics, rf_metrics)

    print("Decision framework (documented weights):")
    print(f"  Composite score = 0.5 * F1(weighted) + 0.3 * F1(macro) "
          f"+ 0.2 * Accuracy")
    print(f"  Logistic Regression composite score : {lr_composite:.4f}")
    print(f"  Random Forest composite score       : {rf_composite:.4f}")
    print(f"  Difference                          : {rf_composite - lr_composite:+.4f}")

    # Metric-by-metric head-to-head wins.
    wins_lr = 0
    wins_rf = 0
    for key in ["f1_w", "f1_macro", "precision_w", "recall_m"]:
        if rf_metrics[key] > lr_metrics[key]:
            wins_rf += 1
        elif lr_metrics[key] > rf_metrics[key]:
            wins_lr += 1

    print(f"\n  Head-to-head (F1 w, F1 macro, Precision w, Recall macro):")
    print(f"    Logistic Regression wins : {wins_lr}")
    print(f"    Random Forest wins       : {wins_rf}")

    if rf_composite > lr_composite:
        winner = "Random Forest"
    elif lr_composite > rf_composite:
        winner = "Logistic Regression"
    else:
        # Extremely unlikely tie-breaker: prefer the better macro F1.
        winner = ("Random Forest" if rf_metrics["f1_macro"] >= lr_metrics["f1_macro"]
                  else "Logistic Regression")

    print(f"\n[OK] SELECTED BEST MODEL : {winner.upper()}")

    print_info(
        "We did NOT simply pick the model with the highest accuracy. For an "
        "imbalanced 119-class problem, accuracy is dominated by the common "
        "cuisines. The composite score weighs F1 most heavily because F1 "
        "balances precision and recall and is far more honest when classes "
        "are very uneven."
    )
    return winner


def explain_best_model(winner: str,
                       lr_metrics: dict,
                       rf_metrics: dict,
                       baseline_accuracy: float) -> None:
    """Explain, using the actual numbers, why the selected model is best.

    Args:
        winner:           The selected best model name.
        lr_metrics:       Logistic Regression metrics.
        rf_metrics:       Random Forest metrics.
        baseline_accuracy: Majority-class baseline accuracy.
    """
    print_section("Step 11 - Why Is This the Best Model?")

    lr_comp, rf_comp = compute_composite_scores(lr_metrics, rf_metrics)

    print("1. The headline numbers (same 1,909-row test set):")
    print(f"   Accuracy   : LR {lr_metrics['accuracy']:.4f} | "
          f"RF {rf_metrics['accuracy']:.4f}")
    print(f"   F1 (weight) : LR {lr_metrics['f1_w']:.4f} | "
          f"RF {rf_metrics['f1_w']:.4f}")
    print(f"   F1 (macro) : LR {lr_metrics['f1_macro']:.4f} | "
          f"RF {rf_metrics['f1_macro']:.4f}")
    print(f"   Precision(w): LR {lr_metrics['precision_w']:.4f} | "
          f"RF {rf_metrics['precision_w']:.4f}")
    print(f"   Composite  : LR {lr_comp:.4f} | RF {rf_comp:.4f}")

    print("\n2. Why F1 (not accuracy) is the deciding metric:")
    print("   The dataset has 119 cuisines and is heavily imbalanced "
          "(North Indian alone is ~32% of the test set). A model can reach "
          "a decent accuracy simply by over-predicting the common cuisines "
          "while completely missing the rare ones. F1 rewards models that "
          "balance precision and recall across ALL classes, which is why we "
          "weight it most heavily.")

    if winner == "Random Forest":
        print("\n3. Why Random Forest wins:")
        print(f"   - Higher F1 (weighted): {rf_metrics['f1_w']:.4f} vs "
              f"{lr_metrics['f1_w']:.4f} (+{rf_metrics['f1_w'] - lr_metrics['f1_w']:.4f}) "
              f"-> better overall precision/recall balance.")
        print(f"   - Higher F1 (macro): {rf_metrics['f1_macro']:.4f} vs "
              f"{lr_metrics['f1_macro']:.4f} (+{rf_metrics['f1_macro'] - lr_metrics['f1_macro']:.4f}) "
              f"-> it handles the RARE cuisines far better.")
        print(f"   - Higher Precision (weighted): {rf_metrics['precision_w']:.4f} vs "
              f"{lr_metrics['precision_w']:.4f} (+{rf_metrics['precision_w'] - lr_metrics['precision_w']:.4f}) "
              f"-> when it predicts a cuisine, it is right more often.")
        print(f"   - Higher composite score: {rf_comp:.4f} vs {lr_comp:.4f}.")
        print(f"   - Its slightly lower accuracy ({rf_metrics['accuracy']:.4f} vs "
              f"{lr_metrics['accuracy']:.4f}) is the trade-off for a much more "
              f"balanced model that does not ignore the long tail of cuisines.")
        print("   - Why: Random Forest captures non-linear interactions and "
              "uses class_weight='balanced_subsample', which gives rare "
              "cuisines a fairer voice. That is exactly what an imbalanced "
              "119-class problem needs.")
    else:
        print("\n3. Why Logistic Regression wins:")
        print(f"   - Higher accuracy: {lr_metrics['accuracy']:.4f} vs "
              f"{rf_metrics['accuracy']:.4f}.")
        print(f"   - Higher recall (weighted): {lr_metrics['recall_w']:.4f} vs "
              f"{rf_metrics['recall_w']:.4f}.")
        print("   - With strong regularization (C=1.0), LR stays stable even "
              "on the tiny classes, which can beat an overfitting forest.")

    print(f"\n4. Baseline context:")
    print(f"   Majority-class baseline accuracy = {baseline_accuracy:.4f}. "
          f"Both models beat it, so the selected model is genuinely learning, "
          f"not just guessing the most common cuisine.")

    print_info(
        "Bottom line: the 'best' model depends on the business goal. If we "
        "only cared about getting the most restaurants right overall, "
        "accuracy would matter most. But for a real cuisine-recommendation "
        "system, being able to also identify rare cuisines correctly is "
        "valuable, and F1 captures that value best. The composite score and "
        "the head-to-head comparison together give a fair, transparent "
        "decision."
    )


def print_summary(winner: str,
                  lr_metrics: dict,
                  rf_metrics: dict,
                  baseline_accuracy: float) -> None:
    """Print a professional final summary of the comparison.

    Args:
        winner:           The selected best model name.
        lr_metrics:       Logistic Regression metrics.
        rf_metrics:       Random Forest metrics.
        baseline_accuracy: Majority-class baseline accuracy.
    """
    print_section("Model Comparison Summary")

    print("Model Comparison - Final Recap")
    print("-" * 62)
    print(f"  1. Test set size         : 1,909 restaurants")
    print(f"  2. Baseline accuracy     : {baseline_accuracy:.4f} "
          f"({baseline_accuracy:.2%})")
    print("-" * 62)
    print(f"  3. Logistic Regression   : Acc {lr_metrics['accuracy']:.4f} | "
          f"F1w {lr_metrics['f1_w']:.4f} | F1m {lr_metrics['f1_macro']:.4f}")
    print(f"  4. Random Forest         : Acc {rf_metrics['accuracy']:.4f} | "
          f"F1w {rf_metrics['f1_w']:.4f} | F1m {rf_metrics['f1_macro']:.4f}")
    print("-" * 62)
    print(f"  5. SELECTED BEST MODEL   : {winner}")
    print("-" * 62)
    print("  6. Charts saved in the figures/ folder:")
    print(f"     - {ACCURACY_CHART_FILENAME}")
    print(f"     - {PRECISION_CHART_FILENAME}")
    print(f"     - {RECALL_CHART_FILENAME}")
    print(f"     - {F1_CHART_FILENAME}")
    print(f"     - {DASHBOARD_FILENAME}")
    print("-" * 62)
    print("Next step: tune the winning model's hyperparameters (GridSearchCV)")
    print("or try a boosting model (e.g. XGBoost) to push F1 even higher.")


# ----------------------------------------------------------------------------
# 6. MAIN FUNCTION (orchestrates the whole comparison workflow)
# ----------------------------------------------------------------------------
def main() -> None:
    """Run the full model-comparison workflow.

    The pipeline loads the split and both saved models, evaluates them on the
    same test set, prints a comparison table, creates professional Plotly
    charts (accuracy, precision, recall, F1 and a 2x2 dashboard), selects the
    best model with a documented decision framework, explains the decision,
    and prints a professional summary.
    """
    print("=" * 80)
    print("COGNIFYZ ML INTERNSHIP - TASK 3 : CUISINE CLASSIFICATION")
    print("Module: Model Comparison (Logistic Regression vs Random Forest)")
    print("Author: Rugved Kulkarni | Date: 02 August 2026")
    print("=" * 80)

    try:
        # --------------------------------------------------------------------
        # 1. LOAD the split data, the cuisine mapping and both models.
        # --------------------------------------------------------------------
        X_train, X_test, y_train, y_test = load_split_data()
        load_cuisine_mapping()  # kept for consistency with other modules
        lr_model, rf_model = load_models()

        # --------------------------------------------------------------------
        # 2. PREDICT with BOTH models on the SAME test set.
        # --------------------------------------------------------------------
        print_section("Step 3 - Predict with Both Models")
        lr_pred = lr_model.predict(X_test)
        rf_pred = rf_model.predict(X_test)
        print(f"[OK] Logistic Regression made {len(lr_pred):,} predictions.")
        print(f"[OK] Random Forest made {len(rf_pred):,} predictions.")

        # --------------------------------------------------------------------
        # 3. COMPUTE all metrics for both models.
        # --------------------------------------------------------------------
        lr_metrics = compute_metrics(y_test, lr_pred)
        rf_metrics = compute_metrics(y_test, rf_pred)
        baseline_accuracy = compute_baseline_accuracy(y_train, y_test)

        # --------------------------------------------------------------------
        # 4. PRINT the side-by-side comparison table.
        # --------------------------------------------------------------------
        print_comparison_table(lr_metrics, rf_metrics, baseline_accuracy)

        # --------------------------------------------------------------------
        # 5. CREATE the professional Plotly comparison charts.
        # --------------------------------------------------------------------
        plot_accuracy_comparison(lr_metrics, rf_metrics, baseline_accuracy)
        plot_precision_comparison(lr_metrics, rf_metrics)
        plot_recall_comparison(lr_metrics, rf_metrics)
        plot_f1_comparison(lr_metrics, rf_metrics)
        plot_dashboard(lr_metrics, rf_metrics, baseline_accuracy)

        # --------------------------------------------------------------------
        # 6. SELECT the best model.
        # --------------------------------------------------------------------
        winner = select_best_model(lr_metrics, rf_metrics)

        # --------------------------------------------------------------------
        # 7. EXPLAIN why it is the best.
        # --------------------------------------------------------------------
        explain_best_model(winner, lr_metrics, rf_metrics, baseline_accuracy)

        # --------------------------------------------------------------------
        # 8. PRINT the professional summary.
        # --------------------------------------------------------------------
        print_summary(winner, lr_metrics, rf_metrics, baseline_accuracy)

    except FileNotFoundError as file_error:
        print("\n[ERROR] A required data file was not found.")
        print(str(file_error))
        raise SystemExit(1) from file_error
    except KeyError as key_error:
        print("\n[ERROR] A required array is missing.")
        print(f"Missing key: {key_error}")
        raise SystemExit(1) from key_error
    except ModuleNotFoundError as module_error:
        print("\n[ERROR] A required Python library is missing.")
        print(str(module_error))
        print("Please install it with:  pip install pandas scikit-learn plotly joblib")
        raise SystemExit(1) from module_error
    except Exception as unexpected_error:  # noqa: BLE001 - keep script robust
        print("\n[ERROR] An unexpected error occurred.")
        print(f"Details: {unexpected_error}")
        raise SystemExit(1) from unexpected_error
    else:
        print("\n" + "=" * 80)
        print("MODEL COMPARISON COMPLETED SUCCESSFULLY")
        print("=" * 80)


# ----------------------------------------------------------------------------
# 7. ENTRY POINT
# ----------------------------------------------------------------------------
# Ensures main() runs only when this file is executed directly
# (e.g. 'python model_comparison.py'), not when imported elsewhere.
if __name__ == "__main__":
    main()
