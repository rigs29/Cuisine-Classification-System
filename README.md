# Cuisine Classification System

## Cognifyz ML Internship - Task 3

A complete machine-learning pipeline that classifies the primary cuisine of a restaurant based on its features (city, cost, rating, location, etc.). The pipeline runs from raw data exploration through model training, comparison, and an interactive Streamlit web app.

---

## Project Structure

```
Cuisine-Classification-System/
├── app.py                         # Streamlit interactive web app
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
│
├── data/
│   ├── raw/                       # Original restaurant dataset (Dataset.csv)
│   ├── processed/                 # Preprocessed & engineered feature matrices
│   └── external/                  # External data placeholders
│
├── notebooks/
│   └── Task3_Experiment.ipynb     # Jupyter notebook for experimentation
│
├── src/
│   ├── __init__.py
│   ├── config.py                  # Centralized paths & configuration
│   ├── utils.py                   # Shared utility functions
│   ├── explore_dataset.py         # Module 1: Dataset exploration
│   ├── preprocessing.py           # Module 2: Data cleaning & encoding
│   ├── eda.py                     # Module 3: EDA with Plotly charts
│   ├── feature_engineering.py     # Module 4: Feature engineering
│   ├── train_test_split.py        # Module 5: Train-test split
│   ├── logistic_regression_model.py  # Module 6: Logistic Regression
│   ├── random_forest_model.py     # Module 7: Random Forest
│   └── model_comparison.py        # Module 8: Model comparison & selection
│
├── models/
│   ├── logistic_regression.pkl    # Trained Logistic Regression model
│   ├── random_forest.pkl          # Trained Random Forest model (best model)
│   ├── label_encoder.pkl          # Label encoder for cuisine names
│   └── feature_encoder.pkl        # Feature encoders (OneHotEncoder, etc.)
│
├── visualizations/
│   ├── cuisine_distribution.png
│   ├── confusion_matrix.png
│   ├── model_comparison.png
│   └── feature_importance.png
│
├── reports/
│   ├── CODE_REVIEW_REPORT.md
│   ├── MODEL_EVALUATION.md
│   └── PROJECT_REPORT.md
│
├── tests/
│   ├── test_preprocessing.py
│   ├── test_models.py
│   └── test_app.py
│
├── demo/
│   └── task3_demo.mp4            # Demo video (placeholder)
│
└── assets/
    ├── banner.png
    ├── logo.png
    └── icons
```

## Pipeline Overview

| Module | Script                         | Description                                                                                                                                                    |
| ------ | ------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1      | `explore_dataset.py`           | Load and explore the raw dataset (shape, columns, missing values, duplicates, cuisine distribution)                                                            |
| 2      | `preprocessing.py`             | Handle missing values, remove duplicates, extract primary cuisine, encode categorical features and target labels                                               |
| 3      | `eda.py`                       | Generate 6 interactive Plotly visualizations (cuisine distribution, top cuisines, city vs cuisine heatmap, rating/cuisine, price range/cuisine, votes/cuisine) |
| 4      | `feature_engineering.py`       | One-hot encode categorical variables, log1p-transform skewed numerics, standard-scale all numeric features                                                     |
| 5      | `train_test_split.py`          | 80/20 stratified train-test split with random_state=42                                                                                                         |
| 6      | `logistic_regression_model.py` | Train Logistic Regression, evaluate on test set, display confusion matrix                                                                                      |
| 7      | `random_forest_model.py`       | Train Random Forest (200 trees, balanced subsample), compare with Logistic Regression                                                                          |
| 8      | `model_comparison.py`          | Compare both models side-by-side, create Plotly charts, select the best model using composite score                                                            |
| App    | `app.py`                       | Streamlit web app for interactive cuisine prediction                                                                                                           |

## Best Model: Random Forest

The Random Forest classifier was selected as the best model with:

- **Accuracy**: 33.05%
- **F1 (weighted)**: 0.2832
- **F1 (macro)**: 0.1168
- **Composite score**: 0.2428

It outperformed Logistic Regression (composite 0.1863) on every metric except raw accuracy, thanks to its ability to capture non-linear interactions and handle rare cuisines via `class_weight='balanced_subsample'`.

## How to Run

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Pipeline (in order)

```bash
cd Cuisine-Classification-System
python src/explore_dataset.py
python src/preprocessing.py
python src/eda.py
python src/feature_engineering.py
python src/train_test_split.py
python src/logistic_regression_model.py
python src/random_forest_model.py
python src/model_comparison.py
```

### 3. Launch the Web App

```bash
streamlit run app.py
```

## Requirements

- Python 3.8+
- pandas, numpy
- scikit-learn
- plotly
- streamlit
- joblib
- openpyxl, xlsxwriter (for Excel export)

## Author

**Rugved Kulkarni**  
Cognifyz Machine Learning Internship - Task 3  
02 August 2026
