# Project Report

## Cuisine Classification System
### Cognifyz Machine Learning Internship - Task 3

**Author:** Rugved Kulkarni  
**Date:** 02 August 2026

---

## 1. Problem Statement

Build a machine-learning model that can predict the **primary cuisine** of a restaurant given its features (location, cost, rating, price range, etc.). The dataset contains 9,542 restaurants with 119 unique cuisine classes, making this a multi-class classification problem with heavy class imbalance.

---

## 2. Dataset

The dataset includes restaurant information from various cities with features such as:
- Restaurant ID, Name, Address, City, Locality
- Longitude, Latitude
- Cuisines (multi-label, comma-separated)
- Average Cost for two, Currency, Price range
- Aggregate Rating, Rating color, Rating text, Votes
- Has Table booking, Has Online delivery, Is delivering now, Switch to order menu

---

## 3. Pipeline Modules

### Module 1: Dataset Exploration (`explore_dataset.py`)
- Loaded the raw CSV dataset
- Displayed shape, column names, data types, missing values, duplicates, cuisine distribution
- Gained initial understanding of data quality and class imbalance

### Module 2: Preprocessing (`preprocessing.py`)
- Dropped rows with missing target (Cuisines)
- Filled remaining missing values (numeric → median, text → mode)
- Removed duplicate rows
- Extracted primary cuisine (first tag from comma-separated list)
- Ordinal-encoded categorical input features
- Label-encoded target cuisine names → `Cuisine_Label` (0-118)

### Module 3: EDA with Plotly (`eda.py`)
Generated 6 interactive visualizations:
1. **Cuisine distribution** — log-scale bar chart showing the long tail
2. **Top 15 cuisines** — horizontal bar chart
3. **City vs Cuisine heatmap** — reveals city/cuisine pockets
4. **Rating vs Cuisine** — box plot comparison
5. **Price range vs Cuisine** — 100% stacked bar
6. **Votes vs Cuisine** — log-scale box plot

### Module 4: Feature Engineering (`feature_engineering.py`)
- Dropped high-cardinality columns (Name, Address, Locality, etc.)
- Dropped constant columns (Switch to order menu)
- Dropped rating-derived columns (Rating color, Rating text)
- One-hot encoded 6 categorical features with `min_frequency=20` grouping
- log1p-transformed skewed columns (Average Cost for two, Votes)
- StandardScaler on all 6 numeric features
- Result: 111 feature columns

### Module 5: Train-Test Split (`train_test_split.py`)
- 80/20 stratified split with `random_state=42`
- 7,633 training rows, 1,909 testing rows

### Module 6: Logistic Regression (`logistic_regression_model.py`)
- Multinomial Logistic Regression (solver='lbfgs', max_iter=2000, C=1.0)
- Accuracy: 34.31%, F1 (weighted): 0.2075, F1 (macro): 0.0463

### Module 7: Random Forest (`random_forest_model.py`)
- 200 trees, `class_weight='balanced_subsample'`, `random_state=42`
- Accuracy: 33.05%, F1 (weighted): 0.2832, F1 (macro): 0.1168

### Module 8: Model Comparison (`model_comparison.py`)
- Side-by-side metric comparison with Plotly charts
- 2x2 dashboard combining accuracy, precision, recall, F1
- Composite score: 0.5×F1w + 0.3×F1m + 0.2×Accuracy
- **Selected best model: Random Forest** (composite 0.2428 vs 0.1863)

### Streamlit App (`app.py`)
- Interactive web application for real-time cuisine prediction
- Rebuilds exact training-time encoders (OneHotEncoder + StandardScaler)
- Self-check validates pipeline correctness
- Top-5 cuisine predictions with confidence probabilities
- Optional Logistic Regression comparison

---

## 4. Results Summary

| Metric | Logistic Regression | Random Forest |
|--------|-------------------|---------------|
| Accuracy | 34.31% | 33.05% |
| F1 (weighted) | 0.2075 | 0.2832 |
| F1 (macro) | 0.0463 | 0.1168 |
| Composite | 0.1863 | 0.2428 |

**Best Model: Random Forest** — selected for its superior F1 scores and better handling of rare cuisines.

---

## 5. Key Insights

1. **Class imbalance is the main challenge** — North Indian alone accounts for ~32% of restaurants, while dozens of cuisines have fewer than 5 examples
2. **City is a strong predictor** — the city vs cuisine heatmap shows clear culinary personalities per city
3. **Price range adds discriminative power** — budget cuisines (Fast Food, Street Food) cluster in price range 1, while premium cuisines span ranges 2-4
4. **Both models beat the majority baseline** — confirming they learn meaningful patterns beyond guessing the most common cuisine
5. **Random Forest handles rare cuisines better** — its macro F1 (0.1168) is 2.5× higher than Logistic Regression (0.0463)

---

## 6. Future Work

- Hyperparameter tuning (GridSearchCV for Random Forest)
- SMOTE or advanced class balancing
- Reduce to top 20-30 cuisines for a more practical system
- Try XGBoost/LightGBM for potential improvement
- Add restaurant chain information as a feature
- Collect more data for rare cuisines
