# ============================================================================
#  AUTHOR      : Rugved Kulkarni
#  DATE        : 02 August 2026
#  PROJECT     : Cognifyz Machine Learning Internship - Task 3
#  MODULE      : Random Forest Model
# ----------------------------------------------------------------------------
#  DESCRIPTION :
#  This script trains a RANDOM FOREST classifier to predict the primary
#  cuisine of a restaurant from its engineered features. It is the second
#  model-building module of the pipeline, and it is compared directly with
#  the Logistic Regression model built in Module 6.
#
#  The module performs these professional steps:
#    1. LOAD the train/test split produced by train_test_split.py.
#    2. LOAD the readable cuisine-name mapping so reports show real names.
#    3. TRAIN a Random Forest Classifier on X_train / y_train
#       (200 trees, random_state=42, class_weight='balanced_subsample').
#    4. PREDICT cuisines on the held-out test set (X_test).
#    5. DISPLAY the headline metrics.
#    6. DISPLAY the full scikit-learn Classification Report with readable
#       cuisine names.
#    7. DISPLAY a Confusion Matrix using Plotly (top-10 cuisines) and print
#       the most-confused cuisine pairs.
#    8. COMPARE with Logistic Regression: load the saved LR model, re-evaluate
#       it on the SAME test set, and print a side-by-side comparison table.
#    9. EXPLAIN, using the actual numbers, why Random Forest performs better
#       or worse than Logistic Regression.
#   10. SAVE the trained model for reuse.
#
#  IMPORTANT:
#    - The test set is NEVER used for training. Every metric below is
#      computed on data the model has not seen before.
#    - Both models are evaluated on the exact same test split so the
#      comparison is fair and meaningful.
# ============================================================================


# ----------------------------------------------------------------------------
# 1. IMPORTS
# ----------------------------------------------------------------------------
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import plotly.express as px
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# Allow direct execution (e.g. 'python src/random_forest_model.py') by adding
# the project root to sys.path so 'from src import config' resolves.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.utils import print_info, print_section


# ----------------------------------------------------------------------------
# 2. CONSTANTS & CONFIGURATION
# ----------------------------------------------------------------------------
RANDOM_STATE = 42
N_ESTIMATORS = 200
TOP_N_CONFUSION = 10


# ----------------------------------------------------------------------------
# 3. HELPER / UTILITY FUNCTIONS
# ----------------------------------------------------------------------------
def load_split_data():
    """Load the four split arrays from the .npz file produced previously."""
    file_path = config.TRAIN_TEST_PATH
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"'{file_path}' not found. "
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
    """Build a dictionary mapping Cuisine_Label -> readable Primary_Cuisine."""
    file_path = config.FEATURES_PATH
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"'{file_path}' not found. "
            "Please run feature_engineering.py first."
        )
    print(f"[OK] Found features file for cuisine-name mapping: {file_path}")
    df = pd.read_csv(file_path, encoding="utf-8-sig")
    mapping_df = df[["Cuisine_Label", "Primary_Cuisine"]].drop_duplicates()
    mapping = dict(zip(mapping_df["Cuisine_Label"], mapping_df["Primary_Cuisine"]))
    print(f"[OK] Cuisine-name mapping contains {len(mapping):,} classes.")
    return mapping


def train_model(X_train: np.ndarray, y_train: np.ndarray) -> RandomForestClassifier:
    """Train a Random Forest classifier on the training set."""
    print_section("Step 2 - Train the Random Forest Classifier")
    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )
    print(f"Number of trees : {N_ESTIMATORS}")
    print(f"Class weight    : balanced_subsample (helps rare cuisines)")
    print(f"random_state    : {RANDOM_STATE}")
    print(f"Training set    : {len(X_train):,} rows x {X_train.shape[1]:,} features")
    model.fit(X_train, y_train)
    print(f"\n[OK] Model trained successfully.")
    print(f"     Number of learned classes: {len(model.classes_):,}")
    print_info(
        "Each decision tree in the forest sees a different random sample of "
        "the restaurants and a different random subset of the 111 features. "
        "When 200 trees all vote, the majority vote becomes the prediction. "
        "This 'wisdom of the crowd' makes Random Forest very robust and "
        "allows it to learn interactions between features that a linear model "
        "like Logistic Regression simply cannot express."
    )
    return model


def predict_cuisines(model: RandomForestClassifier, X_test: np.ndarray) -> np.ndarray:
    """Predict cuisine labels for the test set."""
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


def display_metrics(model, X_train, y_train, y_test, y_pred) -> None:
    """Display the headline classification metrics."""
    print_section("Step 4 - Model Performance: Accuracy, Precision, Recall, F1")
    train_accuracy = model.score(X_train, y_train)
    test_accuracy = accuracy_score(y_test, y_pred)
    precision_w = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    recall_w = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1_w = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    precision_m = precision_score(y_test, y_pred, average="macro", zero_division=0)
    recall_m = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1_m = f1_score(y_test, y_pred, average="macro", zero_division=0)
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
        "most common cuisine."
    )


def display_classification_report(y_test, y_pred, cuisine_mapping) -> None:
    """Print the full scikit-learn classification report with readable names."""
    print_section("Step 5 - Classification Report")
    all_labels = sorted(set(y_test) | set(y_pred))
    target_names = [cuisine_mapping.get(int(label), f"Label {label}")
                    for label in all_labels]
    report = classification_report(
        y_test, y_pred, labels=all_labels,
        target_names=target_names, zero_division=0, digits=4,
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


def plot_confusion_matrix(y_test, y_pred, cuisine_mapping) -> str:
    """Create and save an interactive Plotly confusion-matrix heatmap."""
    print_section("Step 6 - Confusion Matrix (Plotly)")
    combined_counts = pd.Series(
        list(y_test) + list(y_pred)
    ).value_counts().sort_values(ascending=False)
    top_labels = combined_counts.head(TOP_N_CONFUSION).index.tolist()
    top_names = [cuisine_mapping.get(int(label), f"Label {label}")
                 for label in top_labels]
    print(f"Visualising the TOP-{TOP_N_CONFUSION} most frequent cuisines:")
    for name, label in zip(top_names, top_labels):
        print(f"  - {name} (label {label})")
    cm = confusion_matrix(y_test, y_pred, labels=top_labels)
    cm_df = pd.DataFrame(cm, index=top_names, columns=top_names)
    fig = px.imshow(
        cm_df, text_auto=True, aspect="auto", color_continuous_scale="YlOrRd",
        labels={"color": "Count", "x": "Predicted Cuisine", "y": "True Cuisine"},
        title=f"Confusion Matrix - Top {TOP_N_CONFUSION} Cuisines (Random Forest)",
    )
    fig.update_layout(
        height=650, width=900, template="plotly_white",
        xaxis=dict(side="bottom", tickangle=-45), yaxis=dict(tickangle=0),
        margin=dict(l=40, r=40, t=80, b=140),
    )
    fig.update_traces(hovertemplate="True: %{y}<br>Predicted: %{x}<br>Restaurants: %{z}")
    os.makedirs(config.VISUALIZATIONS_DIR, exist_ok=True)
    html_path = os.path.join(config.VISUALIZATIONS_DIR, "confusion_matrix_rf_top10.html")
    fig.write_html(html_path)
    print(f"\n[OK] Interactive confusion matrix saved -> {html_path}")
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


def compare_with_logistic_regression(X_test, y_test, rf_model) -> dict:
    """Compare the Random Forest with the saved Logistic Regression model."""
    print_section("Step 7 - Compare with Logistic Regression")
    rf_pred = rf_model.predict(X_test)
    rf_metrics = {
        "accuracy": accuracy_score(y_test, rf_pred),
        "precision_w": precision_score(y_test, rf_pred, average="weighted", zero_division=0),
        "recall_w": recall_score(y_test, rf_pred, average="weighted", zero_division=0),
        "f1_w": f1_score(y_test, rf_pred, average="weighted", zero_division=0),
        "f1_macro": f1_score(y_test, rf_pred, average="macro", zero_division=0),
    }
    lr_model_path = config.LR_MODEL_PATH
    if not os.path.exists(lr_model_path):
        raise FileNotFoundError(
            f"'{lr_model_path}' not found. "
            "Please run logistic_regression_model.py first."
        )
    print(f"[OK] Loading Logistic Regression model: {lr_model_path}")
    lr_model = joblib.load(lr_model_path)
    lr_pred = lr_model.predict(X_test)
    lr_metrics = {
        "accuracy": accuracy_score(y_test, lr_pred),
        "precision_w": precision_score(y_test, lr_pred, average="weighted", zero_division=0),
        "recall_w": recall_score(y_test, lr_pred, average="weighted", zero_division=0),
        "f1_w": f1_score(y_test, lr_pred, average="weighted", zero_division=0),
        "f1_macro": f1_score(y_test, lr_pred, average="macro", zero_division=0),
    }
    print("\nSide-by-side comparison (both on the SAME 1,909-row test set):")
    print("-" * 74) 
    header = (f"{'Metric':<18}{'Random Forest':>16}{'Logistic Reg':>16}"
              f"{'Difference':>16}")
    print(header)
    print("-" * 74)
    metric_labels = [
        ("Accuracy", "accuracy"),
        ("Precision (w)", "precision_w"),
        ("Recall (w)", "recall_w"),
        ("F1 (w)", "f1_w"),
        ("F1 (macro)", "f1_macro"),
    ]
    for label, key in metric_labels:
        rf_val = rf_metrics[key]
        lr_val = lr_metrics[key]
        diff = rf_val - lr_val
        sign = "+" if diff > 0 else ""
        print(f"{label:<18}{rf_val:>14.4f}{lr_val:>14.4f}{sign + f'{diff:.4f}':>16}")
    print("-" * 74)
    print_info(
        "Both models were trained on the same 7,633 training rows and "
        "evaluated on the same 1,909 test rows, so this comparison is fair. "
        "A positive difference means Random Forest is better; a negative "
        "difference means Logistic Regression is better."
    )
    return rf_metrics


def explain_performance(rf_metrics, X_test, y_test, rf_model) -> None:
    """Explain, using the actual numbers, why RF beats or loses to LR."""
    print_section("Step 8 - Explaining the Results: Random Forest vs Logistic Regression")
    rf_pred = rf_model.predict(X_test)
    lr_model_path = config.LR_MODEL_PATH
    lr_model = joblib.load(lr_model_path)
    lr_pred = lr_model.predict(X_test)
    lr_accuracy = accuracy_score(y_test, lr_pred)
    lr_f1_macro = f1_score(y_test, lr_pred, average="macro", zero_division=0)
    rf_accuracy = rf_metrics["accuracy"]
    rf_f1_macro = rf_metrics["f1_macro"]
    print("1. Headline comparison (test set):")
    print(f"   Accuracy : Random Forest = {rf_accuracy:.4f} vs "
          f"Logistic Regression = {lr_accuracy:.4f} "
          f"(difference = {rf_accuracy - lr_accuracy:+.4f})")
    print(f"   F1 macro : Random Forest = {rf_f1_macro:.4f} vs "
          f"Logistic Regression = {lr_f1_macro:.4f} "
          f"(difference = {rf_f1_macro - lr_f1_macro:+.4f})")
    print("\n2. Why Random Forest can be better than Logistic Regression:")
    print("   - Captures non-linear interactions. LR draws straight-line "
          "boundaries in feature space. Cuisine choice is often a complex "
          "interaction (e.g. 'high cost AND Indian city' or 'desserts AND "
          "cafe') that a forest of trees can carve out with many small rules.")
    print("   - Handles mixed signal types. The forest does not assume "
          "features are linear or Gaussian, so the one-hot cities and the "
          "scaled numerics work together naturally.")
    print("   - Built-in class balancing. With class_weight='balanced_subsample' "
          "the rare cuisines get more weight inside each tree, which usually "
          "raises macro recall/f1 compared with plain LR.")
    print("\n3. Why Random Forest can be worse than Logistic Regression:")
    print("   - Small data + many rare classes. With only 7,633 training rows "
          "and 119 classes (dozens having 1-5 examples), trees can overfit "
          "the tiny classes. LR's strong regularization (C=1.0) can actually "
          "be more stable on such sparse classes.")
    print("   - Overfitting risk. The training accuracy of a forest is "
          "typically near 100% (it memorises the training rows), and if the "
          "test gap is large the forest is overfitting despite the averaging.")
    print("   - Different classes are weighted differently. balanced_subsample "
          "helps rare cuisines but can slightly hurt the common cuisines "
          "(e.g. North Indian) that dominate the weighted accuracy.")
    print("\n4. What the numbers actually say:")
    if rf_accuracy > lr_accuracy:
        print(f"   Random Forest achieved a HIGHER test accuracy "
              f"({rf_accuracy:.4f} vs {lr_accuracy:.4f}).")
    else:
        print(f"   Logistic Regression achieved a higher (or equal) test "
              f"accuracy ({lr_accuracy:.4f} vs {rf_accuracy:.4f}).")
    if rf_f1_macro > lr_f1_macro:
        print(f"   Random Forest also has a higher macro F1 "
              f"({rf_f1_macro:.4f} vs {lr_f1_macro:.4f}), meaning it handles "
              f"the rare cuisines better.")
    else:
        print(f"   Logistic Regression has a higher macro F1 "
              f"({lr_f1_macro:.4f} vs {rf_f1_macro:.4f}), meaning it is more "
              f"stable on the rare cuisines.")
    print_info(
        "Bottom line: Random Forest is usually the stronger model when there "
        "is enough data and the patterns are non-linear, which is exactly "
        "what we expect for cuisine prediction. The exact winner depends on "
        "the numbers printed above - compare them, and always keep the "
        "majority baseline (32.6%) in mind so we judge the model by real "
        "improvement, not by an absolute accuracy figure."
    )


def save_model(model) -> str:
    """Save the trained Random Forest model to disk with joblib."""
    print_section("Step 9 - Save the Trained Model")
    output_path = config.RF_MODEL_PATH
    config.ensure_dir(os.path.dirname(output_path))
    joblib.dump(model, output_path)
    print(f"[OK] Model saved to : {output_path}")
    print_info(
        "Saving the model means we can reload it later without retraining, "
        "which is useful for making predictions on brand-new restaurants "
        "or comparing it with future models."
    )
    return output_path


def print_model_summary(rf_metrics, num_classes, model_path, lr_f1_w=None) -> None:
    """Print a professional summary of the model-building session."""
    print_section("Model Summary - Random Forest")
    print("Random Forest - Final Recap")
    print("-" * 62)
    print(f"  1. Model type         : Random Forest ({N_ESTIMATORS} trees)")
    print(f"  2. Cuisine classes    : {num_classes:,}")
    print(f"  3. Test set size      : 1,909 restaurants")
    print(f"  4. Accuracy           : {rf_metrics['accuracy']:.4f} "
          f"({rf_metrics['accuracy']:.2%})")
    print(f"  5. Precision (weight) : {rf_metrics['precision_w']:.4f}")
    print(f"  6. Recall (weighted)  : {rf_metrics['recall_w']:.4f}")
    print(f"  7. F1 (weighted)      : {rf_metrics['f1_w']:.4f}")
    print(f"  8. F1 (macro)         : {rf_metrics['f1_macro']:.4f}")
    print(f"  9. Saved model        : {model_path}")
    if lr_f1_w is not None:
        print(f" 10. LR F1 (weighted)   : {lr_f1_w:.4f} (for comparison)")
    print("-" * 62)
    print("Next step: tune hyperparameters (e.g. GridSearchCV) or try a")
    print("boosting model (e.g. XGBoost) to push the F1 score higher.")


# ----------------------------------------------------------------------------
# 4. MAIN FUNCTION
# ----------------------------------------------------------------------------
def main() -> None:
    """Run the full Random Forest workflow."""
    print("=" * 80)
    print("COGNIFYZ ML INTERNSHIP - TASK 3 : CUISINE CLASSIFICATION")
    print("Module: Random Forest Model")
    print("Author: Rugved Kulkarni | Date: 02 August 2026")
    print("=" * 80)

    try:
        X_train, X_test, y_train, y_test = load_split_data()
        cuisine_mapping = load_cuisine_mapping()

        rf_model = train_model(X_train, y_train)
        y_pred = predict_cuisines(rf_model, X_test)
        display_metrics(rf_model, X_train, y_train, y_test, y_pred)
        display_classification_report(y_test, y_pred, cuisine_mapping)
        plot_confusion_matrix(y_test, y_pred, cuisine_mapping)
        rf_metrics = compare_with_logistic_regression(X_test, y_test, rf_model)
        explain_performance(rf_metrics, X_test, y_test, rf_model)
        model_path = save_model(rf_model)

        lr_model_path = config.LR_MODEL_PATH
        lr_f1_w = None
        if os.path.exists(lr_model_path):
            lr_model = joblib.load(lr_model_path)
            lr_pred = lr_model.predict(X_test)
            lr_f1_w = f1_score(y_test, lr_pred, average="weighted", zero_division=0)

        print_model_summary(
            rf_metrics=rf_metrics,
            num_classes=len(rf_model.classes_),
            model_path=model_path,
            lr_f1_w=lr_f1_w,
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
        print("Please install it with:  pip install pandas scikit-learn plotly joblib")
        raise SystemExit(1) from module_error
    except Exception as unexpected_error:
        print("\n[ERROR] An unexpected error occurred.")
        print(f"Details: {unexpected_error}")
        raise SystemExit(1) from unexpected_error
    else:
        print("\n" + "=" * 80)
        print("RANDOM FOREST MODEL COMPLETED SUCCESSFULLY")
        print("=" * 80)


if __name__ == "__main__":
    main()
