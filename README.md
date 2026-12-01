# EV Charging Demand Prediction and Usage Pattern Analysis

## Project Overview

This project analyzes EV charging station usage patterns and predicts charging demand using machine learning and time-series forecasting.

It uses historical charging session data to understand demand patterns based on charger type, location, charger company, time-related variables, and historical usage behavior.

An interactive Streamlit dashboard provides data visualizations, demand predictions, forecasting, model comparisons, and model explainability.

## Objectives

- Understand EV charging usage patterns.
- Clean and preprocess charging session data.
- Perform exploratory data analysis.
- Engineer time-based and historical usage features.
- Predict charging demand using regression.
- Classify sessions into High Demand and Normal Demand.
- Forecast future demand using time-series methods.
- Explain model predictions using SHAP and LIME.
- Present results through an interactive dashboard.

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib
- Scikit-learn
- XGBoost
- LightGBM
- Statsmodels
- SHAP
- LIME
- Streamlit
- Joblib
- Git and GitHub

## Project Structure

```text
EV_Charging_Demand_Prediction/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_regression.ipynb
│   ├── 04_classification.ipynb
│   └── 05_time_series.ipynb
│
├── models/
│
├── dashboard/
│   └── app.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Project Workflow

### 1. Data Understanding and Cleaning
- Dataset inspection and descriptive statistics.
- Duplicate and invalid record handling.
- Duration validation.
- Data quality verification.

### 2. Exploratory Data Analysis
- Demand distribution.
- Demand by location and charger type.
- Time-based demand patterns.
- Correlation analysis.

### 3. Feature Engineering
- Hour, day, month and day of week.
- Weekend and time-of-day features.
- Previous charger sessions.
- Previous user sessions.

### 4. Regression
Algorithms:
- Linear Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- XGBoost
- LightGBM

Evaluation metrics:
- MAE
- MSE
- RMSE
- R²

### 5. Classification
Algorithms:
- Logistic Regression
- Decision Tree
- Random Forest
- KNN
- SVM
- XGBoost
- LightGBM

Evaluation metrics:
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

Demand categories:
- High Demand
- Normal Demand

### 6. Time-Series Forecasting
- Hourly and daily demand aggregation.
- Trend and noise analysis.
- Stationarity testing using ADF.
- First-order differencing.
- Moving Average forecasting.
- Exponential Smoothing forecasting.

### 7. Model Explainability
- SHAP summary plots.
- SHAP feature importance.
- LIME individual prediction explanations.
- Regression and classification explanations.

### 8. Interactive Dashboard
The Streamlit dashboard provides:
- Overall charging statistics.
- Interactive filters.
- Demand analysis visualizations.
- Time-based demand analysis.
- Regression predictions.
- Classification predictions.
- Time-series forecasts.
- Model performance comparisons.
- SHAP and LIME explanations.

## Best Model Results

### Regression

LightGBM achieved the best regression performance among the evaluated models.

- MAE: 9.7735
- MSE: 164.4168
- RMSE: 12.8225
- R²: 0.1506

### Classification

LightGBM achieved the best overall classification performance among the evaluated models.

- Accuracy: 0.6527
- Precision: 0.6333
- Recall: 0.6830
- F1-score: 0.6572
- ROC-AUC: 0.7094

### Time-Series Forecasting

Moving Average performed better than Exponential Smoothing on the evaluated test set.

| Model | MAE | RMSE |
|---|---:|---:|
| Moving Average | 568.6918 | 788.9993 |
| Exponential Smoothing | 799.1444 | 1046.4455 |

## Installation and Execution

Clone the repository:

```bash
git clone https://github.com/Shahanaa-0212/EV-Charging-Demand-Prediction.git
cd EV-Charging-Demand-Prediction
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit dashboard:

```bash
streamlit run dashboard/app.py
```

## Conclusion

This project demonstrates an end-to-end approach to EV charging demand analysis and prediction through data preprocessing, exploratory analysis, feature engineering, machine learning, time-series forecasting, explainable AI, and interactive visualization.

The dashboard brings these components together to help users explore charging patterns and understand predicted demand.

## Author

Shahana Anver Sadiq
