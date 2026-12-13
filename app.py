

import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
import os

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Transaction Intelligence",
    page_icon="💳",
    layout="wide"
)


# ==========================================
# 2. PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "fintech_transactions.csv"
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "gb_fraud_model.joblib"
)


# ==========================================
# 3. LOAD DATASET AND MODEL
# ==========================================
DATA_URL = "https://huggingface.co/datasets/hari7261/FINTECH-DETAILS-DATASET/resolve/main/fintech_dataset_5000.csv"

@st.cache_data
def load_data():
    if os.path.exists(DATA_PATH):
        return pd.read_csv(DATA_PATH)

    return pd.read_csv(DATA_URL)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


df = load_data()

# Recreate date and time features
df["timestamp"] = pd.to_datetime(df["timestamp"])

df["year"] = df["timestamp"].dt.year
df["month"] = df["timestamp"].dt.month
df["day"] = df["timestamp"].dt.day
df["hour"] = df["timestamp"].dt.hour

df["day_of_week"] = df["timestamp"].dt.day_name()

df["time_period"] = pd.cut(
    df["hour"],
    bins=[-1, 5, 11, 17, 23],
    labels=["Night", "Morning", "Afternoon", "Evening"]
).astype(str)

model_package = load_model()
model = model_package["model"]
preprocessor = model_package["preprocessor"]
features = model_package["features"]


# ==========================================
# 4. DASHBOARD TITLE
# ==========================================

st.title("💳 Transaction Intelligence Dashboard")

st.subheader(
    "Fraud Analytics & Experimental ML Risk Scoring"
)

st.warning(
    "This is an experimental portfolio project. "
    "Its fraud prediction model has shown weak test performance "
    "and must not be used for real financial decisions."
)

st.success(
    "Dataset and ML model loaded successfully!"
)


# ==========================================
# 5. DASHBOARD OVERVIEW - KPIs
# ==========================================

total_transactions = len(df)

fraud_transactions = int(df["is_fraud"].sum())

genuine_transactions = (
    total_transactions - fraud_transactions
)

fraud_rate = (
    fraud_transactions / total_transactions
) * 100

st.write("## Dashboard Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Transactions",
    f"{total_transactions:,}"
)

col2.metric(
    "Fraud Transactions",
    f"{fraud_transactions:,}"
)

col3.metric(
    "Genuine Transactions",
    f"{genuine_transactions:,}"
)

col4.metric(
    "Fraud Rate",
    f"{fraud_rate:.2f}%"
)


# ==========================================
# 6. CHART 1 - FRAUD VS GENUINE TRANSACTIONS
# ==========================================

st.write("## Transaction Distribution")

class_counts = (
    df["is_fraud"]
    .value_counts()
    .reset_index()
)

class_counts.columns = [
    "Transaction Status",
    "Count"
]

class_counts["Transaction Status"] = (
    class_counts["Transaction Status"].apply(
        lambda value: "Fraud" if value else "Genuine"
    )
)

fig_pie = px.pie(
    class_counts,
    names="Transaction Status",
    values="Count",
    title="Fraud vs Genuine Transactions",
    hole=0.45
)

st.plotly_chart(
    fig_pie,
    use_container_width=True,
    key="transaction_distribution"
)



# ==========================================
# 7. CHART 2 - FRAUD RATE BY TRANSACTION TYPE
# ==========================================

st.write("## Fraud Analysis by Transaction Type")

fraud_by_type = (
    df.groupby("transaction_type")["is_fraud"]
    .mean()
    .mul(100)
    .reset_index()
)

fraud_by_type.columns = [
    "Transaction Type",
    "Fraud Rate"
]

fraud_by_type = fraud_by_type.sort_values(
    "Fraud Rate",
    ascending=False
)

fig_bar = px.bar(
    fraud_by_type,
    x="Transaction Type",
    y="Fraud Rate",
    title="Fraud Rate by Transaction Type",
    text_auto=".2f",
    labels={
        "Fraud Rate": "Fraud Rate (%)"
    }
)

st.plotly_chart(
    fig_bar,
    use_container_width=True,
    key="fraud_by_transaction_type"
)

# ==========================================
# 8. INTERACTIVE TRANSACTION EXPLORER
# ==========================================

st.write("## 🔎 Interactive Transaction Explorer")

st.write("Use the filters below to explore transactions.")

# Create four filter columns
filter_col1, filter_col2, filter_col3, filter_col4 = st.columns(4)

# Country filter
with filter_col1:
    selected_country = st.selectbox(
        "Select Country",
        ["All"] + sorted(df["country"].dropna().unique().tolist())
    )

# Transaction type filter
with filter_col2:
    selected_type = st.selectbox(
        "Transaction Type",
        ["All"] + sorted(df["transaction_type"].dropna().unique().tolist())
    )

# Device filter
with filter_col3:
    selected_device = st.selectbox(
        "Device Type",
        ["All"] + sorted(df["device_type"].dropna().unique().tolist())
    )

# Fraud status filter
with filter_col4:
    selected_status = st.selectbox(
        "Transaction Status",
        ["All", "Fraud", "Genuine"]
    )

# Apply filters
filtered_df = df.copy()

if selected_country != "All":
    filtered_df = filtered_df[
        filtered_df["country"] == selected_country
    ]

if selected_type != "All":
    filtered_df = filtered_df[
        filtered_df["transaction_type"] == selected_type
    ]

if selected_device != "All":
    filtered_df = filtered_df[
        filtered_df["device_type"] == selected_device
    ]

if selected_status == "Fraud":
    filtered_df = filtered_df[
        filtered_df["is_fraud"] == True
    ]

elif selected_status == "Genuine":
    filtered_df = filtered_df[
        filtered_df["is_fraud"] == False
    ]

# Display filtered results
st.write("### Filtered Transaction Results")

st.metric(
    "Transactions Found",
    f"{len(filtered_df):,}"
)

st.dataframe(
    filtered_df,
    use_container_width=True
)

# ==========================================
# 9. MODEL EVALUATION
# ==========================================

st.write("## 🤖 Model Evaluation")

st.write(
    "Performance of the Gradient Boosting model "
    "on the final test dataset."
)

# Final test evaluation metrics
roc_auc = 0.4868
average_precision = 0.0158

metric_col1, metric_col2 = st.columns(2)

metric_col1.metric(
    "ROC-AUC Score",
    f"{roc_auc:.4f}"
)

metric_col2.metric(
    "Average Precision",
    f"{average_precision:.4f}"
)

st.warning(
    "The model currently has weak predictive performance. "
    "Its results are experimental and are not suitable "
    "for real-world fraud detection."
)

# ==========================================
# 10. CONFUSION MATRIX
# ==========================================

st.write("### Confusion Matrix")

confusion_data = pd.DataFrame(
    [[984, 1], [15, 0]],
    index=["Actual Genuine", "Actual Fraud"],
    columns=["Predicted Genuine", "Predicted Fraud"]
)

fig_cm = px.imshow(
    confusion_data,
    text_auto=True,
    color_continuous_scale="Blues",
    title="Gradient Boosting - Confusion Matrix",
    labels={
        "x": "Predicted Class",
        "y": "Actual Class",
        "color": "Transactions"
    }
)

st.plotly_chart(
    fig_cm,
    use_container_width=True,
    key="confusion_matrix"
)

# ==========================================
# 11. CLASSIFICATION REPORT
# ==========================================

st.write("### Classification Report")

report_data = pd.DataFrame({
    "Class": ["Genuine", "Fraud"],
    "Precision": [0.98, 0.00],
    "Recall": [1.00, 0.00],
    "F1-Score": [0.99, 0.00],
    "Support": [985, 15]
})

st.dataframe(
    report_data.set_index("Class").style.format({
        "Precision": "{:.2f}",
        "Recall": "{:.2f}",
        "F1-Score": "{:.2f}"
    }),
    use_container_width=True
)

st.info(
    "The model failed to identify any fraud cases "
    "at the default classification threshold of 0.50. "
    "Accuracy alone would therefore be misleading."
)

# ==========================================
# 12. EXPERIMENTAL FRAUD RISK PREDICTION
# ==========================================

st.write("## 🔮 Experimental Fraud Risk Prediction")

st.write(
    "Enter transaction details to generate an experimental "
    "fraud probability using the trained Gradient Boosting model."
)

st.info(
    "This model has weak test performance. "
    "Its prediction is for educational demonstration only, "
    "not for real financial decisions."
)

with st.form("fraud_prediction_form"):

    st.write("### Numerical Transaction Details")

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input(
            "Customer Age",
            min_value=0,
            max_value=120,
            value=int(df["age"].median())
        )

        amount = st.number_input(
            "Transaction Amount",
            min_value=0.0,
            value=float(df["amount"].median()),
            step=10.0
        )

    with col2:
        account_balance = st.number_input(
            "Account Balance",
            min_value=0.0,
            value=float(df["account_balance"].median()),
            step=100.0
        )

        credit_score = st.number_input(
            "Credit Score",
            min_value=0,
            max_value=1000,
            value=int(df["credit_score"].median())
        )

    with col3:
        month = st.number_input(
            "Transaction Month",
            min_value=1,
            max_value=12,
            value=int(df["month"].median())
        )

        hour = st.number_input(
            "Transaction Hour",
            min_value=0,
            max_value=23,
            value=int(df["hour"].median())
        )

    st.write("### Categorical Transaction Details")

    col4, col5, col6 = st.columns(3)

    with col4:
        currency = st.selectbox(
            "Currency",
            sorted(df["currency"].dropna().unique())
        )

        country = st.selectbox(
            "Country",
            sorted(df["country"].dropna().unique())
        )

        transaction_type = st.selectbox(
            "Transaction Type",
            sorted(df["transaction_type"].dropna().unique())
        )

    with col5:
        category = st.selectbox(
            "Category",
            sorted(df["category"].dropna().unique())
        )

        bank_name = st.selectbox(
            "Bank Name",
            sorted(df["bank_name"].dropna().unique())
        )

        device_type = st.selectbox(
            "Device Type",
            sorted(df["device_type"].dropna().unique())
        )

    with col6:
        kyc_level = st.selectbox(
            "KYC Level",
            sorted(df["kyc_level"].dropna().unique())
        )

        day_of_week = st.selectbox(
            "Day of Week",
            sorted(df["day_of_week"].dropna().unique())
        )

        time_period = st.selectbox(
            "Time Period",
            sorted(df["time_period"].dropna().unique())
        )

    predict_button = st.form_submit_button(
        "Predict Fraud Probability",
        use_container_width=True
    )


# ==========================================
# 13. GENERATE PREDICTION
# ==========================================

# ==========================================
# 13. GENERATE PREDICTION
# ==========================================

if predict_button:

    input_data = {
        "age": age,
        "amount": amount,
        "account_balance": account_balance,
        "credit_score": credit_score,
        "currency": currency,
        "country": country,
        "transaction_type": transaction_type,
        "category": category,
        "bank_name": bank_name,
        "device_type": device_type,
        "kyc_level": kyc_level,
        "month": month,
        "hour": hour,
        "day_of_week": day_of_week,
        "time_period": time_period
    }

    input_df = pd.DataFrame([input_data])
    input_df = input_df[features]

    transformed_input = preprocessor.transform(input_df)

    probabilities = model.predict_proba(transformed_input)

    fraud_index = list(model.classes_).index(1)

    fraud_probability = probabilities[0][fraud_index] * 100
    genuine_probability = 100 - fraud_probability

    # Prediction result
    st.write("---")
    st.write("## 🔍 Prediction Result")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Fraud Probability",
            f"{fraud_probability:.2f}%"
        )

    with col2:
        st.metric(
            "Genuine Probability",
            f"{genuine_probability:.2f}%"
        )

    # Probability visualization
    st.write("### Probability Distribution")

    probability_data = pd.DataFrame({
        "Category": ["Fraud", "Genuine"],
        "Probability": [
            fraud_probability,
            genuine_probability
        ]
    })

    fig_probability = px.bar(
        probability_data,
        x="Category",
        y="Probability",
        color="Category",
        text_auto=".2f",
        range_y=[0, 100],
        title="Model Estimated Class Probabilities"
    )

    st.plotly_chart(
        fig_probability,
        use_container_width=True,
        key="prediction_probability_chart"
    )

    # Experimental classification
    st.write("### Experimental Classification")

    if fraud_probability >= 50:
        st.error(
            "Model classification: Fraud (experimental)"
        )
    else:
        st.success(
            "Model classification: Genuine (experimental)"
        )

    st.warning(
        "This is an experimental model output. "
        "The model has weak test performance and its "
        "probabilities are not calibrated or reliable "
        "for real-world financial decisions."
    )


# ==========================================
# 8. DATASET PREVIEW
# ==========================================

st.write("### Dataset Preview")

st.dataframe(
    df.head(10),
    use_container_width=True
)


# ==========================================
# 9. DATASET INFORMATION
# ==========================================

st.write("### Dataset Information")

st.write(
    f"Total Transactions: {len(df):,}"
)

st.write(
    f"Total Features: {len(df.columns)}"
)
