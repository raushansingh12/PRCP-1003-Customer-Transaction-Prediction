# PRCP-1003 – Customer Transaction Prediction

## Project Overview

This project focuses on developing a machine learning classification model to predict whether a bank customer will make a transaction in the future.

The objective is to help banks identify potential transaction customers using historical customer data and predictive analytics.

## Problem Statement

Build a binary classification model that predicts whether a customer will make a specific transaction in the future.

- **0:** Customer will not make a transaction.
- **1:** Customer will make a transaction.

## Dataset Information

- Total records: 200,000
- Independent features: 200
- Identifier column: `ID_code`
- Target column: `target`
- Domain: Banking

The dataset contains anonymized features, so their individual business meanings are not available.

## Technologies and Libraries

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- XGBoost
- Jupyter Notebook

## Project Workflow

1. Data loading and inspection
2. Data quality checks
3. Target distribution analysis
4. Feature and target separation
5. Stratified train-test splitting
6. Model development
7. Model evaluation and comparison
8. Classification threshold tuning
9. Feature importance analysis
10. Final model recommendation

## Machine Learning Models

The following classification algorithms were implemented:

- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- XGBoost

## Model Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- ROC-AUC
- PR-AUC

## Final Model Results

XGBoost was selected as the best-performing candidate among the evaluated models.

Final test results at a classification threshold of 0.20:

| Metric | Score |
|---|---:|
| Accuracy | 89.80% |
| Precision (Class 1) | 49% |
| Recall (Class 1) | 54% |
| F1-score (Class 1) | 51% |
| ROC-AUC | 0.8733 |
| PR-AUC | 0.5353 |

## Business Recommendation

The XGBoost model can help the bank identify customers who are more likely to make future transactions. The bank can use these predictions to prioritize customers for targeted campaigns and improve customer engagement.

The classification threshold should be validated against campaign capacity and business costs before production deployment.

## Project Limitations

- Feature names are anonymized, limiting business interpretation.
- The target variable is imbalanced.
- The test set was used in earlier model comparisons, so independent future-period validation is recommended before production deployment.
- Feature importance indicates model-based predictive contribution, not causation.

## How to Run the Project

1. Clone or download this repository.
2. Install the required Python libraries.
3. Open `Customer_transaction_prediction_Final.ipynb` using Jupyter Notebook or VS Code.
4. Execute the notebook cells sequentially.

## Project Deliverable

`Customer_transaction_prediction_Final.ipynb`

This notebook contains the complete data analysis, preprocessing, model development, evaluation, feature importance, challenges, and final recommendation.