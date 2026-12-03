import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Loan Approval Prediction", page_icon="🏦")

@st.cache_resource
def load_model():
    return joblib.load("model/loan_model.joblib")

model = load_model()
FEATURES = ["income", "credit_score", "loan_amount", "employment_years"]

st.title("🏦 Loan Approval Prediction")
st.write("Enter applicant information to get an approval probability and decision.")

st.sidebar.header("Applicant Information")
income = st.sidebar.slider("Annual Income ($)", 20000, 120000, 60000, 1000)
credit_score = st.sidebar.slider("Credit Score", 300, 850, 650, 5)
loan_amount = st.sidebar.slider("Loan Amount ($)", 5000, 60000, 25000, 1000)
employment_years = st.sidebar.slider("Employment (years)", 0, 25, 5)
threshold = st.sidebar.slider("Decision Threshold", 0.1, 0.9, 0.5, 0.05)

def predict(inc, cs, la, ey):
    row = pd.DataFrame([[inc, cs, la, ey]], columns=FEATURES)
    return model.predict_proba(row)[0, 1]

if st.button("Predict Loan Approval", type="primary"):
    prob = predict(income, credit_score, loan_amount, employment_years)

    st.subheader("Applicant Summary")
    st.table(pd.DataFrame({
        "Field": ["Annual Income", "Credit Score", "Loan Amount", "Employment"],
        "Value": [f"${income:,}", credit_score, f"${loan_amount:,}", f"{employment_years} years"],
    }))

    col1, col2 = st.columns(2)
    col1.metric("Approval Probability", f"{prob:.1%}")
    col2.metric("Rejection Probability", f"{1 - prob:.1%}")
    st.progress(float(prob))

    if prob >= threshold:
        st.success(f"✅ Decision: APPROVED (threshold {threshold})")
    else:
        st.error(f"❌ Decision: REJECTED (threshold {threshold})")

with st.expander("Multiple test cases"):
    cases = pd.DataFrame([
        ["Strong applicant", 100000, 780, 15000, 15],
        ["Average applicant", 60000, 600, 30000, 5],
        ["Weak applicant", 40000, 500, 40000, 2],
        ["Very weak applicant", 25000, 400, 50000, 1],
    ], columns=["Case"] + FEATURES)
    cases["Prob_Approved"] = [round(predict(*r[1:]), 3) for r in cases.itertuples(index=False)]
    cases["Decision"] = cases["Prob_Approved"].apply(lambda p: "Approved" if p >= 0.5 else "Rejected")
    st.dataframe(cases)