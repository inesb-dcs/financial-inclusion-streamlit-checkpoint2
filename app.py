import streamlit as st
import pandas as pd
import joblib

st.title("Financial Inclusion Predictor")
st.write("Predict if someone is likely to have a bank account.")

model = joblib.load("bank_account_model.joblib")

# Options based on your dataset
countries = ["Kenya", "Rwanda", "Tanzania", "Uganda"]
location_types = ["Rural", "Urban"]
cellphone_opts = ["No", "Yes"]
genders = ["Female", "Male"]
relationships = ["Child", "Head of Household", "Other non-relatives", "Other relative", "Parent", "Spouse"]
maritals = ["Divorced/Seperated", "Dont know", "Married/Living together", "Single/Never Married", "Widowed"]
educations = ["No formal education", "Other/Dont know/RTA", "Primary education", "Secondary education",
              "Tertiary education", "Vocational/Specialised training"]
jobs = ["Dont Know/Refuse to answer", "Farming and Fishing", "Formally employed Government",
        "Formally employed Private", "Government Dependent", "Informally employed", "No Income",
        "Other Income", "Remittance Dependent", "Self employed"]

st.header("Enter person details")

country = st.selectbox("country", countries)
year = st.selectbox("year", [2016, 2017, 2018])  # your dataset years
uniqueid = st.text_input("uniqueid (optional)", value="uniqueid_x")  # not used by model (we drop it)

location_type = st.selectbox("location_type", location_types)
cellphone_access = st.selectbox("cellphone_access", cellphone_opts)

household_size = st.number_input("household_size", min_value=1, max_value=21, value=3, step=1)
age = st.number_input("age_of_respondent", min_value=16, max_value=100, value=30, step=1)

gender = st.selectbox("gender_of_respondent", genders)
relationship = st.selectbox("relationship_with_head", relationships)
marital = st.selectbox("marital_status", maritals)
education = st.selectbox("education_level", educations)
job = st.selectbox("job_type", jobs)

# Create dataframe with EXACT feature columns (same as training)
input_df = pd.DataFrame([{
    "country": country,
    "year": year,
    "location_type": location_type,
    "cellphone_access": cellphone_access,
    "household_size": household_size,
    "age_of_respondent": age,
    "gender_of_respondent": gender,
    "relationship_with_head": relationship,
    "marital_status": marital,
    "education_level": education,
    "job_type": job
}])

if st.button("Predict"):
    proba = model.predict_proba(input_df)[0, 1]
    pred = model.predict(input_df)[0]
    st.subheader("Result")
    st.write("Prediction:", "Has bank account ✅" if pred == 1 else "No bank account ❌")
    st.write("Probability (Yes):", round(proba, 3))
