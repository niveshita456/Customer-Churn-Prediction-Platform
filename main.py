import streamlit as st
import pandas as pd
import pickle

# Load model
model = pickle.load(open("model.pkl", "rb"))
columns = pickle.load(open("columns.pkl", "rb"))

st.set_page_config(page_title="Customer Churn Prediction", layout="wide")

st.title("🚀 Customer Churn Prediction Platform")
st.subheader("AI-Powered Retention Intelligence System")

menu = st.sidebar.selectbox(
    "Navigation",
    ["Single Customer Prediction", "Bulk CSV Prediction"]
)

# -------------------------
# SINGLE CUSTOMER
# -------------------------
if menu == "Single Customer Prediction":

    st.header("Enter Customer Details")

    tenure = st.number_input("Tenure (Months)", 1, 100, 12)
    monthly = st.number_input("Monthly Charges", 0.0, 10000.0, 4500.0)

    contract = st.selectbox(
        "Contract Type",
        ["Month-to-month", "One year", "Two year"]
    )

    internet = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )

    if st.button("Predict Churn Risk"):

        data = pd.DataFrame(columns=columns)
        data.loc[0] = 0

        data["tenure"] = tenure
        data["MonthlyCharges"] = monthly

        if "Contract_One year" in data.columns and contract == "One year":
            data["Contract_One year"] = 1

        if "Contract_Two year" in data.columns and contract == "Two year":
            data["Contract_Two year"] = 1

        if "InternetService_Fiber optic" in data.columns and internet == "Fiber optic":
            data["InternetService_Fiber optic"] = 1

        if "InternetService_No" in data.columns and internet == "No":
            data["InternetService_No"] = 1

        prob = model.predict_proba(data)[0][1]
        score = round(prob * 100, 2)

        st.success(f"Churn Risk Score: {score}%")

        if score >= 70:
            st.error("Status: HIGH RISK")
            st.warning("Recommendation: Offer discount + Annual Plan Upgrade")

        elif score >= 40:
            st.warning("Status: MEDIUM RISK")
            st.info("Recommendation: Customer engagement campaign")

        else:
            st.success("Status: LOW RISK")
            st.info("Recommendation: Maintain loyalty benefits")

# -------------------------
# BULK CSV
# -------------------------
else:

    st.header("Upload CSV File")

    file = st.file_uploader("Upload Customer CSV", type=["csv"])

    if file is not None:
        df = pd.read_csv(file)
        st.write(df.head())
        st.info("Bulk prediction module can be extended next.")