# ============================================================================
#  AUTHOR      : Rugved Kulkarni
#  DATE        : 02 August 2026
#  PROJECT     : Cognifyz Machine Learning Internship - Task 3
#  MODULE      : Logistic Regression Model
# ----------------------------------------------------------------------------
#  DESCRIPTION :
#  This script trains a LOGISTIC REGRESSION classifier to predict the primary
#  cuisine of a restaurant from its engineered features. It is the first
#  model-building module of the pipeline.
#
#  The module performs these professional steps:
#    1. LOAD the train/test split (Dataset_TrainTest.npz) produced by
#       train_test_split.py.
#    2. LOAD the readable cuisine-name mapping (Cuisine_Label -> Primary
#       Cuisine) from Dataset_Features.csv so every report shows real names.
#    3. TRAIN a Logistic Regression model on X_train / y_train
#       (multinomial, 119 cuisine classes, random_state=42).
#    4. PREDICT cuisines on the held-out test set (X_test).
#    5. DISPLAY the headline metrics:
#         - Accuracy
#         - Precision (weighted + macro)
#         - Recall    (weighted + macro)
#         - F1 Score  (weighted + macro)
#    6. DISPLAY the full scikit-learn Classification Report using readable
#       cuisine names.
#    7. DISPLAY a Confusion Matrix using Plotly (an interactive heatmap of
#       the TOP-10 most frequent cuisines - a full 119 x 119 matrix is too
#       large to read) and print the most-confused cuisine pairs.
#    8. EXPLAIN the results in plain, beginner-friendly language.
#    9. SAVE the trained model for reuse (logistic_regression_model.joblib).
#
#  IMPORTANT:
#    - The test set is NEVER used for training. Every metric below is
#      computed on data the model has not seen before.
#    - The dataset is highly imbalanced (North Indian dominates), so we
#      report BOTH 'weighted' and 'macro' averages to be fully transparent.
# ============================================================================


# ----------------------------------------------------------------------------
# 1. IMPORTS
# ----------------------------------------------------------------------------
# os                  : builds file paths that work on any operating system.
# numpy               : handles the arrays stored in the .npz split file.
# pandas              : loads the readable cuisine-name mapping.
# joblib              : saves/loads the trained model.
# LogisticRegression  : the classifier we train in this module.
# Metrics helpers     : accuracy / precision / recall / F1 / report / matrix.
# plotly.express      : interactive heatmap for the confusion matrix.
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import plotly.express as px
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# Allow direct execution (e.g. 'python src/logistic_regression_model.py') by
# adding the project root to sys.path so 'from src import config' resolves.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config


# ----------------------------------------------------------------------------
# 2. CONSTANTS & CONFIGURATION
# ----------------------------------------------------------------------------
# The compressed split file produced by train_test_split.py.
SPLIT_FILENAME = config.TRAIN_TEST_FILENAME

# The engineered file, used ONLY to recover readable cuisine names.
FEATURES_FILENAME = config.FEATURES_FILENAME

# Where the trained model will be saved.
MODEL_FILENAME = config.LR_MODEL_FILENAME

# Folder where the Plotly confusion-matrix figure is saved.
FIGURES_DIR = config.VISUALIZATIONS_DIR
CONFUSION_FIGURE_FILENAME = config.LR_CONFUSION_CHART.name

# Random seed for reproducibility (same value as the split module).
RANDOM_STATE = config.RANDOM_STATE

# A full 119x119 confusion matrix is unreadable, so we only visualise the
# TOP-N most frequent cuisines.
TOP_N_CONFUSION = 10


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
            f"'{SPLIT_FILENAME}' not found in the current directory. "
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

    The labels in the split file are numbers. This mapping lets us display
    real cuisine names in every report and on the confusion matrix.

    Returns:
        A dictionary {numeric_label: cuisine_name}.

    Raises:
        FileNotFoundError: If the features file is missing.
    """
    file_path = config.PROCESSED_DIR / FEATURES_FILENAME

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"'{FEATURES_FILENAME}' not found in the current directory. "
            "Please run feature_engineering.py first."
        )

    print(f"[OK] Found features file for cuisine-name mapping: {file_path}")

    # 'utf-8-sig' handles the BOM written by the previous module.
    df = pd.read_csv(file_path, encoding="utf-8-sig")

    # Each numeric label appears on many rows; one lookup row per label is enough.
    mapping_df = df[["Cuisine_Label", "Primary_Cuisine"]].drop_duplicates()

    # Convert to a plain Python dictionary {label: name}.
    mapping = dict(zip(mapping_df["Cuisine_Label"], mapping_df["Primary_Cuisine"]))
    print(f"[OK] Cuisine-name mapping contains {len(mapping):,} classes.")
    return mapping


def train_model(X_train: np.ndarray, y_train: np.ndarray) -> LogisticRegression:
    """Train a Logistic Regression classifier on the training set.

    Args:
        X_train: Training feature matrix.
        y_train: Training target labels.

    Returns:
        The trained LogisticRegression model.
    """
    print_section("Step 2 - Train the Logistic Regression Model")

    # 'multinomial' (the default when the solver supports it) learns one set
    # of weights per cuisine class. lbfgs is robust and works well with the
    # 111 standardized/one-hot features. max_iter is raised so the optimizer
    # has enough iterations to converge on 119 classes.
    model = LogisticRegression(
        solver="lbfgs",
        max_iter=2000,
        C=1.0,
        random_state=RANDOM_STATE,
    )

    print(f"Solver        : lbfgs")
    print(f"Max iterations: 2000")
    print(f"Regularization: C = 1.0")
    print(f"random_state  : {RANDOM_STATE}")
    print(f"Training set  : {len(X_train):,} rows x {X_train.shape[1]:,} features")

    model.fit(X_train, y_train)

    print(f"\n[OK] Model trained successfully.")
    print(f"     Number of learned classes: {len(model.classes_):,}")

    print_info(
        "Logistic Regression is a linear classifier: it learns a weight for "
        "every feature per cuisine class and combines them to estimate the "
        "probability that a restaurant belongs to each cuisine. The class "
        "with the highest probability is the prediction. The C value controls "
        "regularization - it prevents the weights from growing too large and "
        "overfitting the training data."
    )
    return model


def predict_cuisines(model: LogisticRegression, X_test: np.ndarray) -> np.ndarray:
    """Predict cuisine labels for the test set.

    Args:
        model: The trained LogisticRegression model.
        X_test: Testing feature matrix.

    Returns:
        Array of predicted cuisine labels.
    """
    print_section("Step 3 - Predict Cuisines on the Test Set")

    y_pred = model.predict(X_test)
    print(f"Predictions made : {len(y_pred):,}")
    print(f"Test set size    : {len(X_test):,}")

    print_info(
        "The model uses the patterns it learned during training to guess the "
        "cuisine of each restaurant in the test set. Because the test set was "
        "never shown to the model, these predictions measure how well it "
        "generalises to new, unseen restaurants."
    )
    return y_pred


def display_metrics(model: LogisticRegression,
                    X_train: np.ndarray,
                    y_train: np.ndarray,
                    X_test: np.ndarray,
                    y_test: np.ndarray,
                    y_pred: np.ndarray) -> None:
    """Display the headline classification metrics.

    We report both 'weighted' (weighted by class support - reflects overall
    performance on this dataset) and 'macro' (simple average of every class -
    treats rare cuisines as equally important).

    Args:
        model:   The trained model (used for training accuracy).
        X_train: Training features.
        y_train: Training labels.
        X_test:  Testing features.
        y_test:  Testing labels.
        y_pred:  Predicted labels for the test set.
    """
    print_section("Step 4 - Model Performance: Accuracy, Precision, Recall, F1")

    # Accuracy on the training set tells us whether the model is overfitting.
    train_accuracy = model.score(X_train, y_train)
    test_accuracy = accuracy_score(y_test, y_pred)

    # Weighted averages (each class contributes proportionally to its size).
    precision_w = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    recall_w = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1_w = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    # Macro averages (every class contributes equally, rare classes included).
    precision_m = precision_score(y_test, y_pred, average="macro", zero_division=0)
    recall_m = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1_m = f1_score(y_test, y_pred, average="macro", zero_division=0)

    # A simple baseline: always predict the most common cuisine in training.
    majority_class = np.bincount(y_train).argmax()
    baseline_accuracy = (y_test == majority_class).mean()

    print("On the UNSEEN test set (1,909 restaurants):")
    print("-" * 60)
    print(f"  Accuracy                       : {test_accuracy:.4f} ({test_accuracy:.2%})")
    print(f"  Precision (weighted)           : {precision_w:.4f} ({precision_w:.2%})")
    print(f"  Recall    (weighted)           : {recall_w:.4f} ({recall_w:.2%})")
    print(f"  F1 Score  (weighted)           : {f1_w:.4f} ({f1_w:.2%})")
    print("-" * 60)
    print("  Precision (macro)              : {:.4f} ({:.2%})".format(precision_m, precision_m))
    print("  Recall    (macro)              : {:.4f} ({:.2%})".format(recall_m, recall_m))
    print("  F1 Score  (macro)              : {:.4f} ({:.2%})".format(f1_m, f1_m))
    print("-" * 60)
    print(f"  Training accuracy (reference)  : {train_accuracy:.4f} ({train_accuracy:.2%})")
    print(f"  Majority-class baseline        : {baseline_accuracy:.4f} ({baseline_accuracy:.2%})")
    print("-" * 60)

    print_info(
        "WHAT THESE MEAN: Accuracy is the share of test restaurants whose "
        "cuisine was predicted correctly. Precision is the share of times the "
        "model was right when it predicted a cuisine. Recall is the share of "
        "all real restaurants of a cuisine that the model actually found. "
        "F1 combines both into a single balance score. The 'weighted' numbers "
        "are dominated by the big cuisines (like North Indian), while the "
        "'macro' numbers treat every cuisine equally - so macro being lower "
        "shows the model struggles with the many rare cuisines. The majority "
        "baseline shows what accuracy we would get by always guessing the "
        "most common cuisine, which helps us judge how much better the model "
        "really is."
    )


def display_classification_report(y_test: np.ndarray,
                                  y_pred: np.ndarray,
                                  cuisine_mapping: dict) -> None:
    """Print the full scikit-learn classification report with readable names.

    Args:
        y_test:         True test labels.
        y_pred:         Predicted test labels.
        cuisine_mapping: {label: readable cuisine name} dictionary.
    """
    print_section("Step 5 - Classification Report")

    # Every label that appears in either the true or predicted test labels.
    all_labels = sorted(set(y_test) | set(y_pred))

    # Readable names in the exact same order as 'labels'.
    target_names = [cuisine_mapping.get(int(label), f"Label {label}")
                    for label in all_labels]

    report = classification_report(
        y_test,
        y_pred,
        labels=all_labels,
        target_names=target_names,
        zero_division=0,
        digits=4,
    )

    print(report)

    print_info(
        "For every cuisine, the report shows precision (when the model says "
        "'this is X', how often is it right?), recall (of all the real X "
        "restaurants, how many did the model catch?), F1 (their balance) and "
        "support (how many real X restaurants are in the test set). Rows with "
        "high precision but low recall mean the model is cautious - it rarely "
        "guesses that cuisine, but when it does, it is usually right."
    )


def plot_confusion_matrix(y_test: np.ndarray,
                          y_pred: np.ndarray,
                          cuisine_mapping: dict) -> str:
    """Create and save an interactive Plotly confusion-matrix heatmap.

    A full 119 x 119 matrix is too large to read, so we show the TOP-10 most
    frequent cuisines (by combined train/test frequency) and also print the
    most-confused cuisine pairs.

    Args:
        y_test:         True test labels.
        y_pred:         Predicted test labels.
        cuisine_mapping: {label: readable cuisine name} dictionary.

    Returns:
        The path of the saved HTML figure.
    """
    print_section("Step 6 - Confusion Matrix (Plotly)")

    # Count how often every class appears across the whole dataset so we can
    # pick the most important classes to visualise.
    all_labels = sorted(set(y_test) | set(y_pred))
    combined_counts = pd.Series(
        list(y_test) + list(y_pred)
    ).value_counts().sort_values(ascending=False)

    top_labels = combined_counts.head(TOP_N_CONFUSION).index.tolist()
    top_names = [cuisine_mapping.get(int(label), f"Label {label}")
                 for label in top_labels]

    print(f"Visualising the TOP-{TOP_N_CONFUSION} most frequent cuisines:")
    for name, label in zip(top_names, top_labels):
        print(f"  - {name} (label {label})")

    # Build the full confusion matrix, then subset it to the top classes.
    cm = confusion_matrix(y_test, y_pred, labels=top_labels)
    cm_df = pd.DataFrame(cm, index=top_names, columns=top_names)

    # Interactive heatmap. Rows = true cuisine, columns = predicted cuisine.
    fig = px.imshow(
        cm_df,
        text_auto=True,
        aspect="auto",
        color_continuous_scale="YlOrRd",
        labels={"color": "Count", "x": "Predicted Cuisine", "y": "True Cuisine"},
        title=f"Confusion Matrix - Top {TOP_N_CONFUSION} Cuisines "
              f"(Logistic Regression)",
    )

    fig.update_layout(
        height=650,
        width=900,
        template="plotly_white",
        xaxis=dict(side="bottom", tickangle=-45),
        yaxis=dict(tickangle=0),
        margin=dict(l=40, r=40, t=80, b=140),
    )
    fig.update_traces(
        hovertemplate="True: %{y}<br>Predicted: %{x}<br>Restaurants: %{z}"
    )

    config.ensure_dir(config.LR_CONFUSION_CHART)
    html_path = config.LR_CONFUSION_CHART
    fig.write_html(html_path)
    print(f"\n[OK] Interactive confusion matrix saved -> {html_path}")

    # --- Most-confused pairs (off-diagonal, highest counts) ----------------
    off_diagonal = []
    for i, true_label in enumerate(top_labels):
        for j, pred_label in enumerate(top_labels):
            if i != j and cm[i, j] > 0:
                off_diagonal.append(
                    (int(cm[i, j]),
                     cuisine_mapping.get(int(true_label), true_label),
                     cuisine_mapping.get(int(pred_label), pred_label))
                )

    off_diagonal.sort(reverse=True)

    print("\nMost-confused cuisine pairs (top 5):")
    if off_diagonal:
        for count, true_name, pred_name in off_diagonal[:5]:
            print(f"  - {true_name} misclassified as {pred_name}: {count:,} time(s)")
    else:
        print("  - No misclassifications among the top-10 cuisines.")

    print_info(
        "The diagonal (the darker cells) shows how many restaurants were "
        "classified CORRECTLY - the bigger the diagonal, the better. The "
        "off-diagonal cells are mistakes: the TRUE cuisine is on the row and "
        "the WRONG cuisine the model chose is on the column. Clusters of "
        "bright off-diagonal cells between two cuisines reveal which cuisines "
        "the model confuses most (often similar or overlapping cuisines)."
    )
    return html_path


def explain_results(test_accuracy: float,
                    f1_weighted: float,
                    f1_macro: float,
                    baseline_accuracy: float) -> None:
    """Explain the model results in plain, honest language.

    Args:
        test_accuracy:    Accuracy on the test set.
        f1_weighted:      Weighted F1 score.
        f1_macro:         Macro F1 score.
        baseline_accuracy: Majority-class baseline accuracy.
    """
    print_section("Step 7 - Explaining the Results")

    improvement = test_accuracy - baseline_accuracy

    print("1. How good is the model overall?")
    print(f"   The model correctly predicted the cuisine for "
          f"{test_accuracy:.1%} of the 1,909 unseen restaurants.")
    print(f"   A simple baseline (always guessing the most common cuisine) "
          f"would only reach {baseline_accuracy:.1%}, so the model is "
          f"{improvement:.1%} better than guessing. The improvement is real "
          f"but modest - most of the model's success comes from learning to "
          f"predict the most frequent cuisines, which is what a practical "
          f"model should do first.")

    print("\n2. Why do the weighted and macro F1 scores differ?")
    print(f"   Weighted F1 = {f1_weighted:.3f} vs Macro F1 = {f1_macro:.3f}.")
    print("   Weighted gives more influence to the big cuisines (North "
          "Indian, Chinese, Fast Food), which are easier to predict because "
          "they have thousands of examples. Macro treats every cuisine "
          "equally, so it is dragged down by the dozens of rare cuisines "
          "that have only a handful of restaurants.")

    print("\n3. How does class imbalance affect the model?")
    print("   The dataset is heavily imbalanced. The model sees far more "
          "North Indian restaurants, so it learns those patterns best and "
          "tends to predict common cuisines more often. Rare cuisines are "
          "frequently missed (low recall in the classification report), "
          "which is exactly why the macro scores are lower.")

    print("\n4. Is the model overfitting?")
    print("   Compare the training accuracy with the test accuracy in the "
          "metrics section. If they are close, the model generalises well. "
          "If the training score is much higher, the model has memorised the "
          "training data instead of learning general patterns.")

    print("\n5. What could improve the model next?")
    print("   - Class balancing (e.g. class weights) so rare cuisines get a "
          "fairer chance.")
    print("   - A more powerful model (e.g. Random Forest or XGBoost) that "
          "can capture non-linear patterns.")
    print("   - Focusing the task on the top ~20 cuisines, which is often a "
          "more practical business problem than 119 classes.")

    print_info(
        "Bottom line: Logistic Regression is a solid, interpretable first "
        "model. It comfortably beats the majority baseline, but class "
        "imbalance limits how well it can handle the long tail of rare "
        "cuisines. This gives us a clear, data-driven direction for the "
        "next model."
    )


def save_model(model: LogisticRegression) -> str:
    """Save the trained model to disk with joblib.

    Args:
        model: The trained LogisticRegression model.

    Returns:
        The full path where the model was saved.
    """
    print_section("Step 8 - Save the Trained Model")

    config.ensure_dir(config.LR_MODEL_PATH)
    output_path = config.LR_MODEL_PATH
    joblib.dump(model, output_path)

    print(f"[OK] Model saved to : {output_path}")

    print_info(
        "Saving the model means we can reload it later without retraining, "
        "which is useful for making predictions on brand-new restaurants "
        "or comparing it with future models."
    )
    return output_path


def print_model_summary(test_accuracy: float,
                        precision_w: float,
                        recall_w: float,
                        f1_w: float,
                        f1_macro: float,
                        num_classes: int,
                        model_path: str) -> None:
    """Print a professional summary of the model-building session.

    Args:
        test_accuracy: Test accuracy.
        precision_w:   Weighted precision.
        recall_w:      Weighted recall.
        f1_w:          Weighted F1.
        f1_macro:      Macro F1.
        num_classes:   Number of cuisine classes.
        model_path:    Path where the model was saved.
    """
    print_section("Model Summary - Logistic Regression")

    print("Logistic Regression - Final Recap")
    print("-" * 62)
    print(f"  1. Model type         : Logistic Regression (multinomial)")
    print(f"  2. Cuisine classes    : {num_classes:,}")
    print(f"  3. Test set size      : 1,909 restaurants")
    print(f"  4. Accuracy           : {test_accuracy:.4f} ({test_accuracy:.2%})")
    print(f"  5. Precision (weight) : {precision_w:.4f}")
    print(f"  6. Recall (weighted)  : {recall_w:.4f}")
    print(f"  7. F1 (weighted)      : {f1_w:.4f}")
    print(f"  8. F1 (macro)         : {f1_macro:.4f}")
    print(f"  9. Saved model        : {model_path}")
    print("-" * 62)
    print("Next step: compare this model with a stronger classifier (e.g.")
    print("Random Forest) or tune hyperparameters to improve the F1 score.")


# ----------------------------------------------------------------------------
# 4. MAIN FUNCTION (orchestrates the whole model-building workflow)
# ----------------------------------------------------------------------------
def main() -> None:
    """Run the full logistic-regression workflow.

    The pipeline loads the existing split, trains a Logistic Regression
    classifier, predicts on the unseen test set, displays the headline
    metrics, the full classification report and an interactive Plotly
    confusion matrix, explains the results, and saves the model.
    """
    print("=" * 80)
    print("COGNIFYZ ML INTERNSHIP - TASK 3 : CUISINE CLASSIFICATION")
    print("Module: Logistic Regression Model")
    print("Author: Rugved Kulkarni | Date: 02 August 2026")
    print("=" * 80)

    try:
        # --------------------------------------------------------------------
        # 1. LOAD the split data and the readable cuisine mapping.
        # --------------------------------------------------------------------
        X_train, X_test, y_train, y_test = load_split_data()
        cuisine_mapping = load_cuisine_mapping()

        # --------------------------------------------------------------------
        # 2. TRAIN the Logistic Regression model.
        # --------------------------------------------------------------------
        model = train_model(X_train, y_train)

        # --------------------------------------------------------------------
        # 3. PREDICT cuisines on the test set.
        # --------------------------------------------------------------------
        y_pred = predict_cuisines(model, X_test)

        # --------------------------------------------------------------------
        # 4. DISPLAY the headline metrics.
        # --------------------------------------------------------------------
        display_metrics(model, X_train, y_train, X_test, y_test, y_pred)

        # --------------------------------------------------------------------
        # 5. DISPLAY the full classification report.
        # --------------------------------------------------------------------
        display_classification_report(y_test, y_pred, cuisine_mapping)

        # --------------------------------------------------------------------
        # 6. DISPLAY the Plotly confusion matrix (top-10 cuisines).
        # --------------------------------------------------------------------
        plot_confusion_matrix(y_test, y_pred, cuisine_mapping)

        # --------------------------------------------------------------------
        # 7. EXPLAIN the results.
        # --------------------------------------------------------------------
        test_accuracy = accuracy_score(y_test, y_pred)
        f1_weighted = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
        majority_class = np.bincount(y_train).argmax()
        baseline_accuracy = (y_test == majority_class).mean()
        explain_results(test_accuracy, f1_weighted, f1_macro, baseline_accuracy)

        # --------------------------------------------------------------------
        # 8. SAVE the trained model.
        # --------------------------------------------------------------------
        model_path = save_model(model)

        # --------------------------------------------------------------------
        # 9. PRINT the final professional summary.
        # --------------------------------------------------------------------
        print_model_summary(
            test_accuracy=test_accuracy,
            precision_w=precision_score(y_test, y_pred,
                                        average="weighted", zero_division=0),
            recall_w=recall_score(y_test, y_pred,
                                  average="weighted", zero_division=0),
            f1_w=f1_weighted,
            f1_macro=f1_macro,
            num_classes=len(model.classes_),
            model_path=model_path,
        )

    except FileNotFoundError as file_error:
        print("\n[ERROR] A required data file was not found.")
        print(str(file_error))
        raise SystemExit(1) from file_error
    except KeyError as key_error:
        print("\n[ERROR] A required array/column is missing.")
        print(f"Missing key: {key_error}")
        raise SystemExit(1) from key_error
    except ModuleNotFoundError as module_error:
        print("\n[ERROR] A required Python library is missing.")
        print(str(module_error))
        print("Please install it with:  pip install pandas scikit-learn plotly")
        raise SystemExit(1) from module_error
    except Exception as unexpected_error:  # noqa: BLE001 - keep script robust
        print("\n[ERROR] An unexpected error occurred.")
        print(f"Details: {unexpected_error}")
        raise SystemExit(1) from unexpected_error
    else:
        print("\n" + "=" * 80)
        print("LOGISTIC REGRESSION MODEL COMPLETED SUCCESSFULLY")
        print("=" * 80)


# ----------------------------------------------------------------------------
# 5. ENTRY POINT
# ----------------------------------------------------------------------------
# Ensures main() runs only when this file is executed directly
# (e.g. 'python logistic_regression_model.py'), not when imported elsewhere.
if __name__ == "__main__":
    main()

