# Customer Churn Prediction

End-to-end machine learning project for predicting customer churn with a Streamlit web app.

## What This Project Includes

- Synthetic customer churn data generation when no CSV is provided.
- Data preprocessing for numeric and categorical features.
- Model training with Logistic Regression and Random Forest.
- Evaluation using accuracy, precision, recall, F1 score, ROC AUC, confusion matrix, and ROC curve.
- Single-customer churn prediction form.
- Batch prediction from uploaded CSV files.
- Saved model pipeline for reuse.

## Project Structure

```text
customer churn prediction/
├── app.py
├── train.py
├── requirements.txt
├── README.md
└── src/
    ├── __init__.py
    ├── data.py
    └── model.py
```

## Setup

Install Python 3.10 or newer, then run:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run The Streamlit App

```bash
streamlit run app.py
```

## Train From The Command Line

```bash
python train.py
```

The command saves a trained pipeline to `artifacts/churn_model.joblib`.

## Use Your Own CSV

Your CSV should contain customer columns similar to:

- `gender`
- `SeniorCitizen`
- `Partner`
- `Dependents`
- `tenure`
- `PhoneService`
- `MultipleLines`
- `InternetService`
- `OnlineSecurity`
- `OnlineBackup`
- `DeviceProtection`
- `TechSupport`
- `StreamingTV`
- `StreamingMovies`
- `Contract`
- `PaperlessBilling`
- `PaymentMethod`
- `MonthlyCharges`
- `TotalCharges`

For training and evaluation, include a target column named `Churn` with values like `Yes`/`No` or `1`/`0`.

