import pandas as pd
from sklearn.preprocessing import StandardScaler

def load_data(path):
    """
    Load CSV dataset.
    """
    df = pd.read_csv(path)
    return df

def preprocess_features(df):
    """
    Drop unnecessary columns and scale numeric features.
    Returns X, y, and scaled X.
    """
    # Features (remove object columns)
    X = df[['Air temperature [K]', 'Process temperature [K]', 'Rotational speed [rpm]',
            'Torque [Nm]', 'Tool wear [min]', 'TWF', 'HDF', 'PWF', 'OSF', 'RNF']]
    
    y = df['Machine failure']  # Target

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    return X, y, X_scaled, scaler