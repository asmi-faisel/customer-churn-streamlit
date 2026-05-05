# 📉 Customer Churn Prediction Dashboard

## Overview
This project predicts customer churn using machine learning and presents the results through an interactive Streamlit dashboard.

The project includes:
- Data preprocessing pipeline
- Logistic Regression model
- Random Forest model
- Cross-validation
- Model comparison charts
- ROC curve and confusion matrix
- SHAP explainability
- Interactive customer churn prediction

## Tech Stack
- Python
- Pandas
- NumPy
- Scikit-learn
- Plotly
- SHAP
- Streamlit

## Project Features

### 1. Exploratory Data Analysis
The dashboard shows churn distribution, contract-based churn, monthly charges, and support ticket patterns.

### 2. Machine Learning Models
Two models are trained and compared:
- Logistic Regression
- Random Forest Classifier

### 3. Cross-Validation
The models are evaluated using 5-fold stratified cross-validation with:
- Accuracy
- Precision
- Recall
- F1 Score
- ROC AUC

### 4. Explainable AI
SHAP values are used to explain which customer features influence churn predictions the most.

### 5. Interactive Prediction
Users can enter customer details and predict churn risk instantly.

## How to Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py