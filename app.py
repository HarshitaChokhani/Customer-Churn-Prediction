#Gender 0 is male and 1 is female
#Churn 1 is yes and 0 is no
#Scaler is exported as scaler.pkl
#Model is exported as best_model.pkl
#Order of the x ['Age', 'Gender', 'Tenure', 'MonthlyCharges'], dtype='object']


import joblib
import streamlit as st
import numpy as np

scaler = joblib.load("scaler.pkl")
model = joblib.load("best_model.pkl")

st.markdown("# 📊 Customer Churn Prediction App")
st.markdown("##### Predict whether a customer is likely to **stay** or **leave**")

st.divider()

st.markdown("### 🔢 Enter Customer Details")

age = st.number_input(" Enter Age", min_value=10, max_value=100, value=30)
gender = st.selectbox("Enter the Gender", ["Male", "Female"])
tenure = st.number_input("Enter the Tenure", min_value=0, max_value=130, value=10)
monthly_charges = st.number_input("Enter the Monthly Charges", min_value=30.0, max_value=150.0)

st.divider()

predictbutton = st.button("🔍 Predict!")

if predictbutton:
    
    gender_selected = 1 if gender == "Female" else 0
    
    x = [age, gender_selected, tenure, monthly_charges]
    
    x1 = np.array(x)
    
    x_array = scaler.transform([x1])
    
    prediction = model.predict_proba(x_array)[0][1]
    
    predicted = "Yes" if prediction >= 0.5 else "No"

    st.markdown("### 📋 Prediction Result")
    st.markdown(f"**Churn Risk: {prediction * 100:.1f}%**")
    
    if predicted == "Yes":
        st.warning("⚠️ Customer is likely to **leave**.")
    else:
        st.success("✅ Customer is likely to **stay**.")
    
else:
    st.info("👆 Please enter the values and hit the **Predict** button to get the prediction.")