from __future__ import annotations

import io

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data import FEATURE_COLUMNS, OPTIONS, generate_sample_data, prepare_prediction_data
from src.model import predict_churn, save_model, train_and_evaluate


st.set_page_config(page_title="Customer Churn Prediction", layout="wide")


@st.cache_data
def default_data() -> pd.DataFrame:
    return generate_sample_data(rows=3000, random_state=42)


def load_training_data(uploaded_file) -> pd.DataFrame:
    if uploaded_file is None:
        return default_data()
    return pd.read_csv(uploaded_file)


def metric_card(label: str, value: float) -> None:
    st.metric(label, f"{value:.3f}")


def build_single_customer_form() -> pd.DataFrame:
    with st.form("single_customer_form"):
        left, middle, right = st.columns(3)

        with left:
            gender = st.selectbox("Gender", OPTIONS.gender)
            senior = st.selectbox("Senior Citizen", [0, 1])
            partner = st.selectbox("Partner", OPTIONS.yes_no)
            dependents = st.selectbox("Dependents", OPTIONS.yes_no)
            tenure = st.slider("Tenure Months", min_value=1, max_value=72, value=12)
            phone_service = st.selectbox("Phone Service", OPTIONS.yes_no)

        with middle:
            multiple_lines = st.selectbox("Multiple Lines", OPTIONS.multiple_lines)
            internet_service = st.selectbox("Internet Service", OPTIONS.internet_service)
            online_security = st.selectbox("Online Security", OPTIONS.internet_addon)
            online_backup = st.selectbox("Online Backup", OPTIONS.internet_addon)
            device_protection = st.selectbox("Device Protection", OPTIONS.internet_addon)
            tech_support = st.selectbox("Tech Support", OPTIONS.internet_addon)

        with right:
            streaming_tv = st.selectbox("Streaming TV", OPTIONS.internet_addon)
            streaming_movies = st.selectbox("Streaming Movies", OPTIONS.internet_addon)
            contract = st.selectbox("Contract", OPTIONS.contract)
            paperless_billing = st.selectbox("Paperless Billing", OPTIONS.yes_no)
            payment_method = st.selectbox("Payment Method", OPTIONS.payment_method)
            monthly_charges = st.number_input("Monthly Charges", min_value=0.0, value=75.0, step=1.0)
            total_charges = st.number_input("Total Charges", min_value=0.0, value=900.0, step=10.0)

        submitted = st.form_submit_button("Predict Churn")

    customer = pd.DataFrame(
        [
            {
                "gender": gender,
                "SeniorCitizen": senior,
                "Partner": partner,
                "Dependents": dependents,
                "tenure": tenure,
                "PhoneService": phone_service,
                "MultipleLines": multiple_lines,
                "InternetService": internet_service,
                "OnlineSecurity": online_security,
                "OnlineBackup": online_backup,
                "DeviceProtection": device_protection,
                "TechSupport": tech_support,
                "StreamingTV": streaming_tv,
                "StreamingMovies": streaming_movies,
                "Contract": contract,
                "PaperlessBilling": paperless_billing,
                "PaymentMethod": payment_method,
                "MonthlyCharges": monthly_charges,
                "TotalCharges": total_charges,
            }
        ]
    )
    return customer if submitted else pd.DataFrame()


st.title("Customer Churn Prediction")

with st.sidebar:
    st.header("Training Data")
    uploaded_training_file = st.file_uploader("Upload churn CSV", type=["csv"])
    model_name = st.selectbox("Model", ["Random Forest", "Logistic Regression"])
    test_size = st.slider("Test size", min_value=0.1, max_value=0.4, value=0.2, step=0.05)
    train_button = st.button("Train Model", type="primary")

df = load_training_data(uploaded_training_file)

top_left, top_right = st.columns([2, 1])
with top_left:
    st.subheader("Dataset Preview")
    st.dataframe(df.head(20), use_container_width=True)

with top_right:
    st.subheader("Dataset Summary")
    st.metric("Rows", f"{len(df):,}")
    st.metric("Columns", f"{len(df.columns):,}")
    if "Churn" in df.columns:
        churn_rate = (df["Churn"].astype(str).str.lower().isin(["yes", "1", "true"]).mean()) * 100
        st.metric("Churn Rate", f"{churn_rate:.1f}%")

if "pipeline" not in st.session_state or train_button:
    try:
        pipeline, metrics = train_and_evaluate(df, model_name=model_name, test_size=test_size)
        st.session_state.pipeline = pipeline
        st.session_state.metrics = metrics
        st.session_state.model_path = save_model(pipeline)
        st.success(f"Model trained and saved to {st.session_state.model_path}")
    except Exception as exc:
        st.error(f"Could not train model: {exc}")
        st.stop()

pipeline = st.session_state.pipeline
metrics = st.session_state.metrics

st.subheader("Model Performance")
metric_columns = st.columns(5)
for column, key, label in zip(
    metric_columns,
    ["accuracy", "precision", "recall", "f1", "roc_auc"],
    ["Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC"],
):
    with column:
        metric_card(label, metrics[key])

chart_left, chart_right = st.columns(2)
with chart_left:
    cm = metrics["confusion_matrix"]
    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=["Predicted No", "Predicted Yes"],
            y=["Actual No", "Actual Yes"],
            colorscale="Blues",
            text=cm,
            texttemplate="%{text}",
        )
    )
    fig.update_layout(title="Confusion Matrix", margin=dict(l=20, r=20, t=45, b=20))
    st.plotly_chart(fig, use_container_width=True)

with chart_right:
    roc_df = metrics["roc_curve"]
    fig = px.line(
        roc_df,
        x="False Positive Rate",
        y="True Positive Rate",
        title="ROC Curve",
    )
    fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash"))
    st.plotly_chart(fig, use_container_width=True)

prediction_tab, batch_tab = st.tabs(["Single Prediction", "Batch Prediction"])

with prediction_tab:
    customer = build_single_customer_form()
    if not customer.empty:
        scored = predict_churn(pipeline, prepare_prediction_data(customer))
        probability = scored.loc[0, "ChurnProbability"]
        prediction = scored.loc[0, "Prediction"]
        st.subheader("Prediction Result")
        st.metric("Churn Probability", f"{probability:.1%}")
        if prediction == "Yes":
            st.warning("This customer is likely to churn.")
        else:
            st.success("This customer is likely to stay.")

with batch_tab:
    st.write("Upload a CSV with the feature columns to score many customers.")
    uploaded_scoring_file = st.file_uploader("Upload scoring CSV", type=["csv"], key="scoring")
    if uploaded_scoring_file is not None:
        try:
            scoring_df = pd.read_csv(uploaded_scoring_file)
            features = prepare_prediction_data(scoring_df)
            scored = predict_churn(pipeline, features)
            st.dataframe(scored, use_container_width=True)

            csv_buffer = io.StringIO()
            scored.to_csv(csv_buffer, index=False)
            st.download_button(
                "Download Predictions",
                data=csv_buffer.getvalue(),
                file_name="churn_predictions.csv",
                mime="text/csv",
            )
        except Exception as exc:
            st.error(f"Could not score CSV: {exc}")

with st.expander("Expected CSV Columns"):
    st.code(", ".join(FEATURE_COLUMNS + ["Churn"]), language="text")
