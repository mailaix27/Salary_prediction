import streamlit as st
import requests

API_URL = "http://192.168.1.20:8000/predict"

st.title("Salary Prediction")

experience = st.number_input("Experience", 0, 50, 2)

skill = st.selectbox(
    "Skill",
    ["Python", "Java", "Data Science", "AWS", "DevOps"]
)

education = st.selectbox(
    "Education",
    ["Bachelor", "Master", "PhD"]
)

location = st.selectbox(
    "Location",
    ["Delhi", "Bangalore", "Pune", "Hyderabad"]
)

age = st.number_input("Age", 18, 60, 25)

if st.button("Predict"):

    payload = {
        "experience": experience,
        "skill": skill,
        "education": education,
        "location": location,
        "age": age
    }

    try:
        response = requests.post(API_URL, json=payload)

        st.write("Status Code:", response.status_code)
        st.write("Response:", response.text)

        if response.status_code == 200:
            st.success(
                f"Predicted Salary: ₹{response.json()['predicted_salary']:,.0f}"
            )
        else:
            st.error("API Error")

    except Exception as e:
        st.error(str(e))
