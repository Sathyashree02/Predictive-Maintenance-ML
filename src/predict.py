import joblib
import numpy as np
import os

# Load model and scaler
current_dir = os.path.dirname(__file__)
model = joblib.load(os.path.join(current_dir, "../models/predictive_maintenance_model.pkl"))
scaler = joblib.load(os.path.join(current_dir, "../models/scaler.pkl"))

def predict_failure(input_array):
    """
    Predicts machine failure.
    input_array: numpy array of shape (1,10)
    Returns: prediction (0 or 1)
    """
    input_scaled = scaler.transform(input_array)
    prediction = model.predict(input_scaled)
    return prediction[0]