# 🍽️ Cuisine Classification System

> A Machine Learning project that predicts the **primary cuisine** of a restaurant based on its location, pricing, ratings, and other restaurant attributes.

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange?logo=scikitlearn)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red?logo=streamlit)
![Plotly](https://img.shields.io/badge/Plotly-Visualization-blueviolet?logo=plotly)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📌 Project Overview

This project was developed as **Task 3** of the **Cognifyz Technologies Machine Learning Internship**.

The goal is to build a supervised machine learning model capable of predicting the **primary cuisine** served by a restaurant using its geographical location, pricing information, ratings, and customer engagement.

The project includes a complete ML pipeline—from raw data preprocessing to model comparison—and an interactive **Streamlit web application** for real-time cuisine prediction.

---

## ✨ Features

- 📊 Dataset Exploration
- 🧹 Data Cleaning & Preprocessing
- 🔧 Feature Engineering
- 📈 Exploratory Data Analysis (EDA)
- 🤖 Logistic Regression Model
- 🌲 Random Forest Classifier
- 📉 Model Performance Comparison
- 📊 Interactive Plotly Visualizations
- 🌐 Streamlit Web Application
- 📄 Professional Reports & Documentation

---

## 🛠️ Tech Stack

| Category | Technologies |
|----------|--------------|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Visualization | Plotly |
| Web Framework | Streamlit |
| Model Persistence | Joblib |
| Notebook | Jupyter Notebook |

---

# 📂 Project Structure

```text
Cuisine-Classification-System/
│
├── app.py
├── README.md
├── requirements.txt
├── LICENSE
│
├── src/
├── data/
├── reports/
├── visualizations/
├── tests/
├── notebooks/
├── models/
├── demo/
└── assets/
```

---

# ⚙️ Machine Learning Pipeline

```text
Raw Dataset
      │
      ▼
Dataset Exploration
      │
      ▼
Data Preprocessing
      │
      ▼
Feature Engineering
      │
      ▼
Train-Test Split
      │
      ▼
Model Training
(Logistic Regression & Random Forest)
      │
      ▼
Model Evaluation
      │
      ▼
Model Comparison
      │
      ▼
Streamlit Application
```

---

# 📊 Models Used

| Model | Purpose |
|--------|---------|
| Logistic Regression | Baseline Classification |
| Random Forest | Final Classification Model |

---

# 🏆 Best Performing Model

| Metric | Random Forest |
|---------|--------------:|
| Accuracy | **33.05%** |
| Weighted F1 Score | **0.2832** |
| Macro F1 Score | **0.1168** |
| Composite Score | **0.2428** |

Random Forest performed better than Logistic Regression due to its ability to model complex, non-linear relationships and better handle imbalanced cuisine classes.

---

# 📈 Visualizations

The project includes interactive Plotly visualizations such as:

- Cuisine Distribution
- Top 15 Cuisines
- City vs Cuisine Heatmap
- Rating vs Cuisine
- Price Range vs Cuisine
- Votes vs Cuisine
- Model Comparison Dashboard
- Confusion Matrix

---

# 🚀 Getting Started

### Clone Repository

```bash
git clone https://github.com/rigs29/Cuisine-Classification-System.git
```

### Move into Project

```bash
cd Cuisine-Classification-System
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Run the Project

Run the pipeline modules:

```bash
python src/explore_dataset.py
python src/preprocessing.py
python src/eda.py
python src/feature_engineering.py
python src/train_test_split.py
python src/logistic_regression_model.py
python src/random_forest_model.py
python src/model_comparison.py
```

Launch the Streamlit application:

```bash
streamlit run app.py
```

---

# 📁 Dataset

The dataset contains restaurant information including:

- Restaurant Name
- City
- Country
- Latitude & Longitude
- Average Cost for Two
- Currency
- Price Range
- Aggregate Rating
- Votes
- Cuisine Information

---

# 🧪 Testing

Run all tests:

```bash
python -m pytest tests
```

---

# 📷 Demo

📹 Add your demo video or GIF inside the **demo/** folder and showcase the application's workflow.

---

# 📚 Learning Outcomes

Through this project, I gained practical experience in:

- Data Cleaning
- Feature Engineering
- Classification Algorithms
- Hyperparameter Selection
- Model Evaluation
- Plotly Visualizations
- Streamlit Application Development
- Machine Learning Pipeline Design

---

# 👨‍💻 Author

## Rugved Kulkarni

Machine Learning Enthusiast

- GitHub: https://github.com/rigs29
- LinkedIn: https://www.linkedin.com/in/rugved-kulkarni-b0ba03370?utm_source=share_via&utm_content=profile&utm_medium=member_android

---

# 📄 License

This project is licensed under the MIT License.

---

⭐ If you found this project helpful, consider giving it a **Star** on GitHub!
