import streamlit as st
import pandas as pd
import pickle

# ---------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------
model = pickle.load(open("model.pkl", "rb"))
columns = pickle.load(open("columns.pkl", "rb"))

# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------
st.set_page_config(
    page_title="Customer Churn Platform",
    page_icon="🚀",
    layout="wide"
)

# ---------------------------------------------------
# CUSTOM CSS
# ---------------------------------------------------
st.markdown("""
<style>
.main {
    background-color: #0e1117;
}

.block-container {
    padding-top: 2rem;
}

h1 {
    color: #00C6FF;
    text-align: center;
    font-size: 42px;
}

h3 {
    color: white;
    text-align: center;
}

div.stButton > button {
    background: linear-gradient(90deg,#00C6FF,#0072FF);
    color: white;
    border-radius: 10px;
    height: 3em;
    width: 100%;
    font-size: 18px;
    font-weight: bold;
    border: none;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------
# HEADER
# ---------------------------------------------------
st.markdown("<h1>Customer Churn Prediction Platform</h1>", unsafe_allow_html=True)
st.markdown("<h3>AI-Powered Retention Intelligence System</h3>", unsafe_allow_html=True)
st.markdown("---")

# ---------------------------------------------------
# SIDEBAR
# ---------------------------------------------------
menu = st.sidebar.selectbox(
    "Navigation",
    ["Single Customer Prediction", "Bulk CSV Prediction"]
)

# ===================================================
# SINGLE CUSTOMER PREDICTION
# ===================================================
if menu == "Single Customer Prediction":

    st.subheader("🔍 Enter Customer Details")

    col1, col2 = st.columns(2)

    with col1:
        tenure = st.number_input("Tenure (Months)", 1, 100, 12)
        monthly = st.number_input("Monthly Charges", 0.0, 10000.0, 4500.0)

    with col2:
        contract = st.selectbox(
            "Contract Type",
            ["Month-to-month", "One year", "Two year"]
        )

        internet = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

    if st.button("🚀 Predict Churn Risk"):

        data = pd.DataFrame(columns=columns)
        data.loc[0] = 0

        data["tenure"] = tenure
        data["MonthlyCharges"] = monthly

        # Contract Encoding
        if contract == "One year" and "Contract_One year" in data.columns:
            data["Contract_One year"] = 1

        if contract == "Two year" and "Contract_Two year" in data.columns:
            data["Contract_Two year"] = 1

        # Internet Encoding
        if internet == "Fiber optic" and "InternetService_Fiber optic" in data.columns:
            data["InternetService_Fiber optic"] = 1

        if internet == "No" and "InternetService_No" in data.columns:
            data["InternetService_No"] = 1

        # Prediction
        prob = model.predict_proba(data)[0][1]
        score = round(prob * 100, 2)

        st.markdown("---")
        st.subheader("📈 Prediction Result")

        c1, c2 = st.columns(2)

        with c1:
            st.metric("Risk Score", f"{score}%")

        with c2:
            if score >= 70:
                st.metric("Status", "HIGH RISK")
            elif score >= 40:
                st.metric("Status", "MEDIUM RISK")
            else:
                st.metric("Status", "LOW RISK")

        # Recommendation
        if score >= 70:
            st.error("⚠ Recommendation: Offer discount + Annual Plan Upgrade")
        elif score >= 40:
            st.warning("⚠ Recommendation: Launch retention campaign")
        else:
            st.success("✅ Recommendation: Maintain loyalty benefits")

# ===================================================
# BULK CSV PREDICTION
# ===================================================
else:

    st.subheader("📂 Upload CSV File for Bulk Prediction")

    uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])

    if uploaded_file is not None:

        df = pd.read_csv(uploaded_file)
        original = df.copy()

        st.write("### Uploaded Data Preview")
        st.write(df.head())

        # Drop customerID if exists
        if "customerID" in df.columns:
            df.drop("customerID", axis=1, inplace=True)

        # Clean TotalCharges
        if "TotalCharges" in df.columns:
            df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
            df["TotalCharges"] = df["TotalCharges"].fillna(0)

        # Convert text columns
        df = pd.get_dummies(df)

        # Match model columns
        for col in columns:
            if col not in df.columns:
                df[col] = 0

        df = df[columns]

        # Predict
        probs = model.predict_proba(df)[:, 1]

        original["Risk Score %"] = (probs * 100).round(2)

        original["Status"] = original["Risk Score %"].apply(
            lambda x: "HIGH RISK" if x >= 70 else
            "MEDIUM RISK" if x >= 40 else
            "LOW RISK"
        )

        st.write("## 📊 Prediction Results")
        st.write(original)

        # Chart
        st.write("## 📈 Risk Distribution")
        st.bar_chart(original["Status"].value_counts())

        # Top High Risk
        st.write("## 🚨 Top 10 High Risk Customers")

        top10 = original.sort_values(
            by="Risk Score %",
            ascending=False
        ).head(10)

        st.write(top10)

        # Download CSV
        csv = original.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇ Download Results CSV",
            csv,
            "churn_predictions.csv",
            "text/csv"
        )