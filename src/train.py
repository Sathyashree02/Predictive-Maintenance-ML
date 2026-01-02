import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from preprocessing import load_data, preprocess_features

def train_model(data_path):
    # Load and preprocess
    df = load_data(data_path)
    X, y, X_scaled, scaler = preprocess_features(df)
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    
    # Handle imbalance
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    
    # Train Random Forest
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_res, y_res)
    
    # Save model and scaler
    joblib.dump(model, "models/predictive_maintenance_model.pkl")
    joblib.dump(scaler, "models/scaler.pkl")
    
    print("Model and scaler saved!")

if __name__ == "__main__":
    train_model("data/ai4i2020.csv")