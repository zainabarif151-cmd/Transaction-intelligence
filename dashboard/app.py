
import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Transaction Intelligence",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# 2. PROJECT PATHS
# =========================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(BASE_DIR, "data", "fintech_transactions.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "gb_fraud_model.joblib")

# =========================================================
# 3. PROFESSIONAL UI THEME
# =========================================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #f9f7ff, #eee9ff);
    color: #26184f;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #241653, #49327f);
}

section[data-testid="stSidebar"] * {
    color: white !important;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #2d1b62;
    margin-bottom: 0;
}

.sub-title {
    font-size: 16px;
    color: #78699e;
    margin-top: 5px;
    margin-bottom: 22px;
}

.section-heading {
    color: #38236f;
    font-size: 23px;
    font-weight: 750;
    margin-top: 15px;
    margin-bottom: 12px;
}

div[data-testid="stMetric"] {
    background: white;
    padding: 20px;
    border-radius: 16px;
    border: 1px solid #e5ddfa;
    box-shadow: 0 4px 14px rgba(64, 42, 120, 0.08);
}

div[data-testid="stMetricLabel"] {
    color: #75649c;
    font-weight: 600;
}

div[data-testid="stMetricValue"] {
    color: #35216e;
    font-weight: 800;
}

div[data-testid="stPlotlyChart"] {
    background: white;
    border-radius: 15px;
    padding: 10px;
}

.stButton > button,
.stFormSubmitButton > button {
    background: linear-gradient(90deg, #6544b8, #8b6be0);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 600;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: #49318e;
    color: white;
}

div[data-testid="stDataFrame"] {
    background: white;
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# 4. LOAD DATA AND MODEL
# =========================================================

DATA_URL = "https://huggingface.co/datasets/hari7261/FINTECH-DETAILS-DATASET/resolve/main/fintech_dataset_5000.csv"
@st.cache_data
def load_data():
    if os.path.exists(DATA_PATH):
        return pd.read_csv(DATA_PATH)
    return pd.read_csv(DATA_URL)
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)
if not os.path.exists(MODEL_PATH):
    st.error(f"Model not found: {MODEL_PATH}")
    st.stop()
try:
    df = load_data()
    model_package = load_model()

    model = model_package["model"]
    preprocessor = model_package["preprocessor"]
    features = model_package["features"]

except Exception as e:
    st.error(f"Error loading project files: {e}")
    st.stop()
# =========================================================
# 5. FEATURE ENGINEERING
# =========================================================

if "timestamp" in df.columns:

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce"
    )

    df["year"] = df["timestamp"].dt.year
    df["month"] = df["timestamp"].dt.month
    df["day"] = df["timestamp"].dt.day
    df["hour"] = df["timestamp"].dt.hour

    df["day_of_week"] = df["timestamp"].dt.day_name()

    df["time_period"] = pd.cut(
        df["hour"],
        bins=[-1, 5, 11, 17, 23],
        labels=[
            "Night",
            "Morning",
            "Afternoon",
            "Evening"
        ]
    ).astype(str)

# Validate required columns
required_columns = features + ["is_fraud"]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    st.error(f"Missing required columns: {missing_columns}")
    st.stop()

df["is_fraud"] = df["is_fraud"].astype(int)

# =========================================================
# 6. SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:

    st.markdown("# 💳")
    st.markdown("## Transaction Intelligence")
    st.caption("Fraud Analytics & Risk Scoring")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Transaction Explorer",
            "Model Evaluation",
            "Fraud Prediction",
            "Dataset Information"
        ]
    )

    st.divider()

    st.markdown("### 🧠 Model")
    st.write("Gradient Boosting Classifier")

    st.markdown("### 🛠️ Technology")
    st.write("Python | Pandas | Scikit-learn")
    st.write("Streamlit | Plotly")

    st.divider()

    st.caption("Experimental academic portfolio project")

# =========================================================
# 7. CALCULATE KPI VALUES
# =========================================================

total_transactions = len(df)

fraud_transactions = int(df["is_fraud"].sum())

genuine_transactions = (
    total_transactions - fraud_transactions
)

fraud_rate = (
    fraud_transactions / total_transactions * 100
    if total_transactions > 0 else 0
)

# =========================================================
# 8. HEADER
# =========================================================

st.markdown(
    '<div class="main-title">💳 Transaction Intelligence</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">'
    'Machine Learning-Based Fraud Analytics & Risk Scoring Dashboard'
    '</div>',
    unsafe_allow_html=True
)

# =========================================================
# 9. OVERVIEW PAGE
# =========================================================

if page == "Overview":

    st.markdown(
        '<div class="section-heading">📊 Dashboard Overview</div>',
        unsafe_allow_html=True
    )

    # KPI Cards

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "💳 Total Transactions",
        f"{total_transactions:,}"
    )

    col2.metric(
        "🚨 Fraudulent",
        f"{fraud_transactions:,}"
    )

    col3.metric(
        "✅ Genuine",
        f"{genuine_transactions:,}"
    )

    col4.metric(
        "📈 Fraud Rate",
        f"{fraud_rate:.2f}%"
    )

    st.divider()

    # Main charts

    st.markdown(
        '<div class="section-heading">Transaction Analytics</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        fraud_data = pd.DataFrame({
            "Transaction Type": ["Genuine", "Fraud"],
            "Count": [
                genuine_transactions,
                fraud_transactions
            ]
        })

        fig1 = px.pie(
            fraud_data,
            names="Transaction Type",
            values="Count",
            hole=0.65,
            title="Transaction Distribution",
            color="Transaction Type",
            color_discrete_map={
                "Genuine": "#8064d9",
                "Fraud": "#f27b9b"
            }
        )

        fig1.update_layout(
            paper_bgcolor="white",
            plot_bgcolor="white",
            font_color="#35216e"
        )

        st.plotly_chart(
            fig1,
            use_container_width=True
        )

    with col2:

        fraud_by_type = (
            df.groupby(
                "transaction_type",
                observed=True
            )["is_fraud"]
            .mean()
            .mul(100)
            .reset_index()
        )

        fraud_by_type.columns = [
            "Transaction Type",
            "Fraud Rate"
        ]

        fig2 = px.bar(
            fraud_by_type,
            x="Transaction Type",
            y="Fraud Rate",
            title="Fraud Rate by Transaction Type",
            color="Fraud Rate",
            color_continuous_scale=[
                "#c5b5f5",
                "#6846b8"
            ]
        )

        fig2.update_layout(
            paper_bgcolor="white",
            plot_bgcolor="white",
            font_color="#35216e",
            coloraxis_showscale=False
        )

        st.plotly_chart(
            fig2,
            use_container_width=True
        )

    # Additional insights

    st.markdown(
        '<div class="section-heading">🔍 Transaction Insights</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        if "country" in df.columns:

            country_data = (
                df.groupby(
                    "country",
                    observed=True
                )["is_fraud"]
                .mean()
                .mul(100)
                .reset_index()
            )

            country_data.columns = [
                "Country",
                "Fraud Rate"
            ]

            fig3 = px.bar(
                country_data.sort_values(
                    "Fraud Rate",
                    ascending=False
                ),
                x="Country",
                y="Fraud Rate",
                title="Fraud Rate by Country",
                color="Fraud Rate",
                color_continuous_scale="Purples"
            )

            fig3.update_layout(
                paper_bgcolor="white",
                plot_bgcolor="white",
                coloraxis_showscale=False
            )

            st.plotly_chart(
                fig3,
                use_container_width=True
            )

    with col2:

        if "time_period" in df.columns:

            time_data = (
                df.groupby(
                    "time_period",
                    observed=True
                )["is_fraud"]
                .mean()
                .mul(100)
                .reset_index()
            )

            time_data.columns = [
                "Time Period",
                "Fraud Rate"
            ]

            fig4 = px.bar(
                time_data,
                x="Time Period",
                y="Fraud Rate",
                title="Fraud Rate by Time Period",
                color="Fraud Rate",
                color_continuous_scale="Purples"
            )

            fig4.update_layout(
                paper_bgcolor="white",
                plot_bgcolor="white",
                coloraxis_showscale=False
            )

            st.plotly_chart(
                fig4,
                use_container_width=True
            )

# =========================================================
# 10. TRANSACTION EXPLORER
# =========================================================

elif page == "Transaction Explorer":

    st.markdown(
        '<div class="section-heading">🔎 Transaction Explorer</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Explore transactions using interactive filters."
    )

    filtered_df = df.copy()

    col1, col2 = st.columns(2)

    with col1:

        country_options = sorted(
            df["country"].dropna().astype(str).unique()
        )

        selected_country = st.selectbox(
            "Select Country",
            ["All"] + country_options
        )

        type_options = sorted(
            df["transaction_type"].dropna().astype(str).unique()
        )

        selected_type = st.selectbox(
            "Transaction Type",
            ["All"] + type_options
        )

    with col2:

        device_options = sorted(
            df["device_type"].dropna().astype(str).unique()
        )

        selected_device = st.selectbox(
            "Device Type",
            ["All"] + device_options
        )

        status_options = ["All"] + sorted(
            df["status"].dropna().astype(str).unique()
        ) if "status" in df.columns else ["All"]

        selected_status = st.selectbox(
            "Transaction Status",
            status_options
        )

    if selected_country != "All":
        filtered_df = filtered_df[
            filtered_df["country"].astype(str) == selected_country
        ]

    if selected_type != "All":
        filtered_df = filtered_df[
            filtered_df["transaction_type"].astype(str) == selected_type
        ]

    if selected_device != "All":
        filtered_df = filtered_df[
            filtered_df["device_type"].astype(str) == selected_device
        ]

    if selected_status != "All":
        filtered_df = filtered_df[
            filtered_df["status"].astype(str) == selected_status
        ]

    st.divider()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Filtered Transactions",
        f"{len(filtered_df):,}"
    )

    col2.metric(
        "Fraud Cases",
        f"{int(filtered_df['is_fraud'].sum()):,}"
    )

    filtered_rate = (
        filtered_df["is_fraud"].mean() * 100
        if len(filtered_df) > 0 else 0
    )

    col3.metric(
        "Filtered Fraud Rate",
        f"{filtered_rate:.2f}%"
    )

    st.markdown("### Transaction Records")

    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "⬇️ Download Filtered Transactions",
        data=filtered_df.to_csv(index=False).encode("utf-8"),
        file_name="filtered_transactions.csv",
        mime="text/csv"
    )

# =========================================================
# 11. MODEL EVALUATION
# =========================================================

elif page == "Model Evaluation":

    st.markdown(
        '<div class="section-heading">🧠 Model Evaluation</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Performance of the trained Gradient Boosting model "
        "on the held-out test dataset."
    )

    # Actual recorded model evaluation results

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("ROC-AUC", "0.4868")
    col2.metric("Average Precision", "0.0158")
    col3.metric("Precision", "0.0000")
    col4.metric("Recall", "0.0000")

    st.divider()

    st.markdown("### Confusion Matrix")

    cm = np.array([
        [984, 1],
        [15, 0]
    ])

    fig_cm = px.imshow(
        cm,
        text_auto=True,
        x=["Predicted Genuine", "Predicted Fraud"],
        y=["Actual Genuine", "Actual Fraud"],
        color_continuous_scale="Purples",
        title="Confusion Matrix"
    )

    fig_cm.update_layout(
        paper_bgcolor="white",
        font_color="#35216e"
    )

    st.plotly_chart(
        fig_cm,
        use_container_width=True
    )

    st.markdown("### Classification Performance")

    performance_data = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1-Score"
        ],
        "Score": [
            0.984,
            0.0,
            0.0,
            0.0
        ]
    })

    st.dataframe(
        performance_data,
        use_container_width=True,
        hide_index=True
    )

    st.warning(
        "Important: Despite high accuracy, the model failed to "
        "identify fraud cases at the evaluated threshold. "
        "ROC-AUC and Average Precision also indicate weak "
        "discrimination. This experimental model is not suitable "
        "for real-world financial decisions."
    )

# =========================================================
# 12. FRAUD PREDICTION
# =========================================================

elif page == "Fraud Prediction":

    st.markdown(
        '<div class="section-heading">🔐 Experimental Fraud Prediction</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Enter transaction details to obtain an experimental "
        "prediction from the trained model."
    )

    st.warning(
        "Predictions are experimental model estimates, "
        "not calibrated real-world fraud probabilities."
    )

    numerical_features = [
        "age",
        "amount",
        "account_balance",
        "credit_score",
        "month",
        "hour"
    ]

    categorical_features = [
        "currency",
        "country",
        "transaction_type",
        "category",
        "bank_name",
        "device_type",
        "kyc_level",
        "day_of_week",
        "time_period"
    ]

    with st.form("fraud_prediction_form"):

        st.markdown("### 💰 Financial Details")

        col1, col2, col3 = st.columns(3)

        with col1:
            age = st.number_input(
                "Age",
                min_value=18,
                max_value=100,
                value=30
            )

            amount = st.number_input(
                "Transaction Amount",
                min_value=0.0,
                value=1000.0,
                step=100.0
            )

        with col2:
            account_balance = st.number_input(
                "Account Balance",
                min_value=0.0,
                value=10000.0,
                step=500.0
            )

            credit_score = st.number_input(
                "Credit Score",
                min_value=300,
                max_value=850,
                value=650
            )

        with col3:
            month = st.selectbox(
                "Transaction Month",
                list(range(1, 13)),
                index=0
            )

            hour = st.slider(
                "Transaction Hour",
                0,
                23,
                12
            )

        st.divider()

        st.markdown("### 🏦 Transaction Details")

        col1, col2 = st.columns(2)

        input_data = {
            "age": age,
            "amount": amount,
            "account_balance": account_balance,
            "credit_score": credit_score,
            "month": month,
            "hour": hour
        }

        with col1:

            for feature in categorical_features[:4]:

                options = sorted(
                    df[feature].dropna().astype(str).unique().tolist()
                )

                if not options:
                    st.error(f"No values available for {feature}.")
                    st.stop()

                input_data[feature] = st.selectbox(
                    feature.replace("_", " ").title(),
                    options,
                    key=f"prediction_{feature}"
                )

        with col2:

            for feature in categorical_features[4:]:

                options = sorted(
                    df[feature].dropna().astype(str).unique().tolist()
                )

                if not options:
                    st.error(f"No values available for {feature}.")
                    st.stop()

                input_data[feature] = st.selectbox(
                    feature.replace("_", " ").title(),
                    options,
                    key=f"prediction_{feature}"
                )

        predict_button = st.form_submit_button(
            "🔍 Analyze Transaction",
            use_container_width=True
        )

    if predict_button:

        try:

            input_df = pd.DataFrame([input_data])

            # Preserve exact training feature order
            input_df = input_df[features]

            transformed_input = preprocessor.transform(input_df)

            probabilities = model.predict_proba(
                transformed_input
            )

            classes = list(model.classes_)

            fraud_index = next(
                (
                    i for i, value in enumerate(classes)
                    if str(value).lower() in ["1", "true"]
                ),
                None
            )

            if fraud_index is None:
                st.error("Could not identify the fraud class.")
                st.stop()

            fraud_probability = (
                probabilities[0][fraud_index] * 100
            )

            genuine_probability = 100 - fraud_probability

            st.divider()

            st.markdown("### 📊 Prediction Result")

            col1, col2 = st.columns(2)

            col1.metric(
                "🚨 Fraud Probability",
                f"{fraud_probability:.2f}%"
            )

            col2.metric(
                "✅ Genuine Probability",
                f"{genuine_probability:.2f}%"
            )

            result_data = pd.DataFrame({
                "Category": ["Fraud", "Genuine"],
                "Probability": [
                    fraud_probability,
                    genuine_probability
                ]
            })

            fig_prediction = px.bar(
                result_data,
                x="Category",
                y="Probability",
                color="Category",
                text_auto=".2f",
                color_discrete_map={
                    "Fraud": "#ed7798",
                    "Genuine": "#8064d9"
                },
                title="Experimental Prediction Probabilities"
            )

            fig_prediction.update_layout(
                paper_bgcolor="white",
                plot_bgcolor="white",
                yaxis_range=[0, 100],
                font_color="#35216e",
                showlegend=False
            )

            st.plotly_chart(
                fig_prediction,
                use_container_width=True
            )

            if fraud_probability >= 50:
                st.error(
                    "Model classification: Fraud "
                    "(experimental threshold)"
                )
            else:
                st.success(
                    "Model classification: Genuine "
                    "(experimental threshold)"
                )

            st.caption(
                "The 50% threshold is a demonstration threshold, "
                "not an optimized operational threshold. "
                "The model is weak and its probabilities are "
                "not calibrated."
            )

        except Exception as e:

            st.error(f"Prediction error: {e}")

# =========================================================
# 13. DATASET INFORMATION
# =========================================================

elif page == "Dataset Information":

    st.markdown(
        '<div class="section-heading">📁 Dataset Information</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Rows",
        f"{df.shape[0]:,}"
    )

    col2.metric(
        "Total Columns",
        f"{df.shape[1]:,}"
    )

    col3.metric(
        "Missing Values",
        f"{df.isnull().sum().sum():,}"
    )

    st.divider()

    st.markdown("### Dataset Preview")

    st.dataframe(
        df.head(20),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Column Information")

    column_info = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Missing Values": df.isnull().sum().values,
        "Unique Values": df.nunique().values
    })

    st.dataframe(
        column_info,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Dataset Statistics")

    st.dataframe(
        df.describe(include="all").T,
        use_container_width=True
    )

    st.download_button(
        "⬇️ Download Dataset",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="transaction_dataset.csv",
        mime="text/csv"
    )

# =========================================================
# 14. FOOTER
# =========================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#78699e; padding:15px;">
        <b>Transaction Intelligence</b><br>
        Machine Learning | Fraud Analytics | Data Science<br>
        Built with Python, Scikit-learn, Streamlit & Plotly
    </div>
    """,
    unsafe_allow_html=True
)


