# Model Evaluation Report

## Project: Cuisine Classification System
## Author: Rugved Kulkarni
## Date: 02 August 2026

---

## Dataset Summary

| Property | Value |
|----------|-------|
| Total restaurants | 9,542 |
| After preprocessing | 9,542 |
| Training rows | 7,633 (80%) |
| Testing rows | 1,909 (20%) |
| Number of features | 111 |
| Number of cuisine classes | 119 |
| Majority-class baseline | 32.63% (North Indian) |

---

## Model Comparison

### Logistic Regression

| Metric | Value |
|--------|-------|
| Accuracy | 0.3431 (34.31%) |
| Precision (weighted) | 0.1829 |
| Precision (macro) | 0.0507 |
| Recall (weighted) | 0.3431 |
| Recall (macro) | 0.0630 |
| F1 Score (weighted) | 0.2075 |
| F1 Score (macro) | 0.0463 |

### Random Forest (200 trees, balanced_subsample)

| Metric | Value |
|--------|-------|
| Accuracy | 0.3305 (33.05%) |
| Precision (weighted) | 0.2708 |
| Precision (macro) | 0.1333 |
| Recall (weighted) | 0.3305 |
| Recall (macro) | 0.1232 |
| F1 Score (weighted) | 0.2832 |
| F1 Score (macro) | 0.1168 |

### Side-by-Side Comparison

| Metric | Logistic Regression | Random Forest | Difference |
|--------|-------------------|---------------|------------|
| Accuracy | 0.3431 | 0.3305 | -0.0126 |
| Precision (weighted) | 0.1829 | 0.2708 | +0.0880 |
| Precision (macro) | 0.0507 | 0.1333 | +0.0826 |
| Recall (weighted) | 0.3431 | 0.3305 | -0.0126 |
| Recall (macro) | 0.0630 | 0.1232 | +0.0602 |
| F1 Score (weighted) | 0.2075 | 0.2832 | +0.0757 |
| F1 Score (macro) | 0.0463 | 0.1168 | +0.0705 |

### Composite Score (Weighted Selection)

| Component | Weight | LR Score | RF Score |
|-----------|--------|----------|----------|
| F1 (weighted) | 0.5 | 0.2075 | 0.2832 |
| F1 (macro) | 0.3 | 0.0463 | 0.1168 |
| Accuracy | 0.2 | 0.3431 | 0.3305 |
| **Composite** | **1.0** | **0.1863** | **0.2428** |

---

## Selected Best Model: Random Forest

### Why Random Forest Wins

1. **Higher F1 (weighted):** 0.2832 vs 0.2075 (+0.0757) — better overall precision/recall balance
2. **Higher F1 (macro):** 0.1168 vs 0.0463 (+0.0705) — handles rare cuisines far better
3. **Higher Precision (weighted):** 0.2708 vs 0.1829 (+0.0880) — when it predicts a cuisine, it is right more often
4. **Higher composite score:** 0.2428 vs 0.1863

### Key Insights

- Both models beat the majority-class baseline (32.63%), confirming they learn meaningful patterns
- Logistic Regression has slightly higher accuracy (34.31% vs 33.05%), but this is misleading because accuracy is dominated by the common cuisines
- Random Forest's `class_weight='balanced_subsample'` gives rare cuisines a fairer voice, which is critical for a 119-class imbalanced problem
- The macro F1 scores (0.1168 for RF, 0.0463 for LR) are low, indicating that both models struggle with the many cuisines that have only a handful of training examples

### Top-5 Misclassifications (Random Forest)

| True Cuisine | Predicted As | Count |
|-------------|-------------|-------|
| Chinese | North Indian | 108 |
| Fast Food | North Indian | 66 |
| Cafe | North Indian | 50 |
| Bakery | North Indian | 49 |
| North Indian | Cafe | 27 |

---

## Recommendations

1. **Hyperparameter tuning** — GridSearchCV on n_estimators, max_depth, min_samples_split for Random Forest
2. **Class imbalance handling** — SMOTE or class weighting to improve macro F1
3. **Reduce class count** — Focus on top 20-30 cuisines for a more practical business problem
4. **Try XGBoost/LightGBM** — Boosting models often outperform Random Forest on imbalanced data
5. **Add more features** — Restaurant chains, cuisine region tags, or food delivery zone data
