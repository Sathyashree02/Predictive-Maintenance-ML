# Predictive Maintenance Machine Learning Dashboard

![Predictive Maintenance](<Screenshot 2026-01-02 112504.png>)  

## Table of Contents
- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Features & Target](#features--target)
- [Machine Learning Model](#machine-learning-model)
- [Folder Structure](#folder-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Dashboard Features](#dashboard-features)
- [Future Improvements](#future-improvements)
- [License](#license)

---

## Project Overview
This project is an **end-to-end Predictive Maintenance system** using machine learning.  
It predicts whether a machine is likely to fail based on sensor readings and operational data.  

The project includes:
- Data preprocessing and exploratory data analysis (EDA)
- Machine learning model training (Random Forest / Logistic Regression)
- A Streamlit dashboard for interactive predictions
- Feature importance visualization (if Random Forest model is used)
- CSV download of predictions

---

## Dataset
The dataset used is [AI4I 2020 Predictive Maintenance dataset](https://www.kaggle.com/datasets/uciml/predictive-maintenance-dataset).  

It contains:
- **Sensor readings:** Air temperature, Process temperature, Rotational speed, Torque, Tool wear
- **Target labels:** Machine failure types (TWF, HDF, PWF, OSF, RNF)

---

## Features & Target

**Features:**
- Air temperature [K]
- Process temperature [K]
- Rotational speed [rpm]
- Torque [Nm]
- Tool wear [min]
- TWF, HDF, PWF, OSF, RNF  

**Target:**
- Machine failure (binary: 0 → OK, 1 → Failure)

---

## Machine Learning Model
- Trained using **Random Forest Classifier**  
- Handles class imbalance using **SMOTE (Synthetic Minority Oversampling)**  
- Model saved as `predictive_maintenance_model.pkl` in the `models/` folder  

Performance on test set:

| Class | Precision | Recall | F1-score |
|-------|-----------|--------|----------|
| 0     | 1.00      | 1.00   | 1.00     |
| 1     | 1.00      | 0.97   | 0.99     |
| **Accuracy** | **1.00** | - | - |

---

## Folder Structure
Predictive-Maintenance-ML/
│
├── data/
│ └── ai4i2020.csv # Raw dataset
│
├── models/
│ └── predictive_maintenance_model.pkl
│
├── notebooks/
│ └── 01_EDA.ipynb # EDA and preprocessing exploration
│
├── src/
│ ├── predict.py # Prediction functions
│ ├── preprocessing.py # Data preprocessing functions
│ └── train.py # Model training script
│
├── app.py # Streamlit dashboard
├── README.md 
└── requirements.txt # Required packages

---