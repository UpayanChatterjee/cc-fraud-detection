import joblib
import pandas as pd
import numpy as np

# Load the trained model and scaler
try:
    model = joblib.load('models/fraud_detection_model.pkl')
    scaler = joblib.load('models/scaler.pkl')
    train_cols = joblib.load('models/train_cols.pkl')
except FileNotFoundError:
    print("Error: Model, scaler or training columns not found. Please run 'pipeline.py' first to train and save the model.")
    exit()

# Create a sample transaction (you can replace this with actual data)
# This sample is based on the structure of the Kaggle dataset
sample_transaction = {
    'V1': -1.359807, 'V2': -0.072781, 'V3': 2.536347, 'V4': 1.378155, 
    'V5': -0.338321, 'V6': 0.462388, 'V7': 0.239599, 'V8': 0.098698, 
    'V9': 0.363787, 'V10': 0.090794, 'V11': -0.551600, 'V12': -0.617801, 
    'V13': -0.991390, 'V14': -0.311169, 'V15': 1.468177, 'V16': -0.470401, 
    'V17': 0.207971, 'V18': 0.025791, 'V19': 0.403993, 'V20': 0.251412, 
    'V21': -0.018307, 'V22': 0.277838, 'V23': -0.110474, 'V24': 0.066928, 
    'V25': 0.128539, 'V26': -0.189115, 'V27': 0.133558, 'V28': -0.021053,
    'Amount': 149.62
}

# Convert to DataFrame
transaction_df = pd.DataFrame([sample_transaction])

# Reorder columns to match the training data
transaction_df = transaction_df[train_cols]

# Scale the 'Amount'
transaction_df['Amount'] = scaler.transform(transaction_df['Amount'].values.reshape(-1, 1))

# Make a prediction
prediction = model.predict(transaction_df)
prediction_proba = model.predict_proba(transaction_df)

# Output the prediction
if prediction[0] == 1:
    print("Prediction: Fraudulent Transaction")
else:
    print("Prediction: Non-Fraudulent Transaction")

print("Prediction Probability:", prediction_proba)
