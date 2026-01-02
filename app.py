import streamlit as st
import numpy as np
import pandas as pd
import joblib
import os

# ------------------------------
# Paths
# ------------------------------
current_dir = os.path.dirname(__file__)
model_path = os.path.join(current_dir, "models", "predictive_maintenance_model.pkl")
rf_model_path = os.path.join(current_dir, "models", "rf_predictive_maintenance_model.pkl")

# ------------------------------
# Load Models
# ------------------------------
model = joblib.load(model_path)

try:
    rf_model = joblib.load(rf_model_path)
    show_feature_importance = True
except:
    show_feature_importance = False

# ------------------------------
# Streamlit Page Setup
# ------------------------------
st.set_page_config(page_title="Predictive Maintenance Dashboard", layout="wide")
st.title("Predictive Maintenance Dashboard")
st.markdown("Enter machine sensor readings to predict if maintenance is required:")

# ------------------------------
# User Inputs
# ------------------------------
col1, col2, col3 = st.columns(3)

with col1:
    air_temp = st.number_input("Air temperature [K]", value=300.0)
    rot_speed = st.number_input("Rotational speed [rpm]", value=1500)
    TWF = st.number_input("TWF", value=0)

with col2:
    process_temp = st.number_input("Process temperature [K]", value=310.0)
    torque = st.number_input("Torque [Nm]", value=50.0)
    HDF = st.number_input("HDF", value=0)

with col3:
    tool_wear = st.number_input("Tool wear [min]", value=100)
    PWF = st.number_input("PWF", value=0)
    OSF = st.number_input("OSF", value=0)
    RNF = st.number_input("RNF", value=0)

# ------------------------------
# Prepare Data
# ------------------------------
input_data = np.array([[air_temp, process_temp, rot_speed, torque, tool_wear,
                        TWF, HDF, PWF, OSF, RNF]])
input_df = pd.DataFrame(input_data, columns=[
    'Air temp', 'Process temp', 'Rot speed', 'Torque', 'Tool wear',
    'TWF', 'HDF', 'PWF', 'OSF', 'RNF'
])

# ------------------------------
# Predict Button
# ------------------------------
if st.button("Predict Failure"):
    prediction = model.predict(input_data)[0]

    if prediction == 1:
        st.error("⚠️ Machine is likely to FAIL!")
        st.markdown("### ⚡ Check sensor readings carefully!")
        # Highlight critical readings
        st.dataframe(input_df.style.applymap(lambda x: 'background-color: red', subset=input_df.columns))
    else:
        st.success("✅ Machine is OK!")
        st.dataframe(input_df)

    # Option to download CSV
    csv = input_df.copy()
    csv['Prediction'] = prediction
    csv_file = csv.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="Download Prediction as CSV",
        data=csv_file,
        file_name='prediction.csv',
        mime='text/csv'
    )

# ------------------------------
# Feature Importance Section
# ------------------------------
if show_feature_importance:
    st.subheader("Feature Importance (Random Forest)")
    import matplotlib.pyplot as plt

    importances = rf_model.feature_importances_
    feature_names = ['Air temp', 'Process temp', 'Rot speed', 'Torque', 'Tool wear',
                     'TWF', 'HDF', 'PWF', 'OSF', 'RNF']
    
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    }).sort_values(by='Importance', ascending=True)

    st.bar_chart(importance_df.set_index('Feature'))
