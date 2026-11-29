from pathlib import Path

import streamlit as st

from model_pipeline import load_pipeline


st.set_page_config(page_title="Complaint Classifier", page_icon="💬", layout="centered")

st.title("Customer Complaint Classifier")
st.write("Classify a complaint and get a first-step resolution recommendation.")

pipeline_files = [
    Path("complaint_pipeline.joblib"),
    Path("complaint_classifier.joblib"),
    Path("tfidf_vectorizer.joblib"),
]

if not any(path.exists() for path in pipeline_files):
    st.info("Run all notebook cells first. The notebook creates the trained model files used by this app.")
    st.stop()

complaint = st.text_area(
    "Customer complaint",
    placeholder="Example: I do not recognize a charge on my credit card.",
    height=160,
)

if st.button("Classify complaint", type="primary", use_container_width=True):
    if not complaint.strip():
        st.error("Please enter a complaint first.")
    else:
        category = load_pipeline().predict([complaint])[0]
        lower = complaint.lower()

        if category == "credit_card" and any(word in lower for word in ["fraud", "unauthorized", "not mine"]):
            resolution = "Secure the card, investigate the transaction, and start the appropriate dispute process."
        elif category == "credit_reporting" and any(word in lower for word in ["wrong", "incorrect", "error"]):
            resolution = "Review the disputed credit-report entry and start the appropriate correction process."
        elif category == "debt_collection":
            resolution = "Verify the debt and account history, then provide the relevant dispute or servicing information."
        elif category == "mortgages_and_loans":
            resolution = "Review the loan account and payment history, then correct or escalate the servicing issue."
        elif category == "retail_banking":
            resolution = "Review the banking account and transaction history, then investigate or escalate the issue."
        else:
            resolution = "Review the account and transaction details and route the case for further investigation."

        st.subheader("Result")
        st.success(category.replace("_", " ").title())
        st.subheader("Recommended resolution")
        st.write(resolution)

st.caption("This demonstration provides informational recommendations and does not replace human review.")
