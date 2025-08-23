import joblib
import numpy as np

# --- GPU/CPU Detection ---
# We check the type of the saved model to decide which libraries to use.
try:
    model_check = joblib.load('models/fraud_detection_model.pkl')
    if 'cuml' in str(type(model_check)):
        import cudf
        import cupy as cp
        GPU_ENABLED = True
        print("GPU mode: cuML model detected. Using RAPIDS for prediction.")
    else:
        import pandas as pd
        GPU_ENABLED = False
        print("CPU mode: Scikit-learn model detected. Using pandas for prediction.")
    del model_check # Free up memory
except FileNotFoundError:
    print("Error: Model file not found. Please run 'pipeline.py' first.")
    exit()
except Exception as e:
    print(f"An error occurred during library setup: {e}")
    exit()
# --- End of Detection ---


# Load the trained model, scaler, and training columns
try:
    model = joblib.load('models/fraud_detection_model.pkl')
    scaler = joblib.load('models/scaler.pkl')
    train_cols = joblib.load('models/train_cols.pkl')
except FileNotFoundError:
    print("Error: Model, scaler or training columns not found. Please run 'pipeline.py' first to train and save the model.")
    exit()

# Create a sample transaction (you can replace this with actual data)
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

# Convert to DataFrame (cudf or pandas based on availability)
if GPU_ENABLED:
    transaction_df = cudf.DataFrame([sample_transaction])
else:
    transaction_df = pd.DataFrame([sample_transaction])

# Reorder columns to match the training data
transaction_df = transaction_df[train_cols]

# Scale the 'Amount'
if GPU_ENABLED:
    # cuML scaler expects a 2D cupy array and returns one
    amount_reshaped = transaction_df['Amount'].to_cupy().reshape(-1, 1)
    scaled_amount = scaler.transform(amount_reshaped)
    transaction_df['Amount'] = scaled_amount.flatten()
    # Convert the entire DataFrame to a cupy array for prediction
    transaction_data = transaction_df.to_cupy()
else:
    # Scikit-learn scaler expects a 2D numpy array and returns one
    amount_reshaped = transaction_df['Amount'].values.reshape(-1, 1)
    scaled_amount = scaler.transform(amount_reshaped)
    transaction_df['Amount'] = scaled_amount.flatten()
    transaction_data = transaction_df

# Make a prediction
prediction = model.predict(transaction_data)
prediction_proba = model.predict_proba(transaction_data)

# Convert prediction to a numpy array for consistent handling
if GPU_ENABLED:
    prediction = prediction.get() # .get() moves cupy array to host (numpy)
    prediction_proba = prediction_proba.get()

# Output the prediction
if prediction[0] == 1:
    print("Prediction: Fraudulent Transaction")
else:
    print("Prediction: Non-Fraudulent Transaction")

print("Prediction Probability:", prediction_proba)