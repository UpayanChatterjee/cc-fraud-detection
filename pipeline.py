import pandas as pd
import os

# --- Attempt to use GPU (RAPIDS) ---
try:
    import cudf
    from cuml.model_selection import train_test_split
    from cuml.preprocessing import StandardScaler
    from cuml.ensemble import RandomForestClassifier
    from cuml.metrics import confusion_matrix
    import cupy as cp
    GPU_ENABLED = True
    print("GPU enabled. Using RAPIDS (cuDF, cuML).")
except ImportError:
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import confusion_matrix, precision_score, recall_score
    from imblearn.over_sampling import SMOTE
    GPU_ENABLED = False
    print("GPU not available. Falling back to CPU (pandas, scikit-learn).")
# --- End of GPU check ---

import joblib

# Create directories if they don't exist
os.makedirs('data', exist_ok=True)
os.makedirs('models', exist_ok=True)

# Load the dataset
# Assuming 'creditcard.csv' is in the 'data' directory
try:
    if GPU_ENABLED:
        data = cudf.read_csv('data/creditcard.csv')
    else:
        data = pd.read_csv('data/creditcard.csv')
except FileNotFoundError:
    print("Error: 'creditcard.csv' not found in 'data' directory.")
    print("Please download the dataset from Kaggle and place it in the 'data' directory.")
    exit()

# Preprocessing
# Drop the 'Time' column as it's not needed for this barebones version
data = data.drop(['Time'], axis=1)

# Scale the 'Amount' feature
scaler = StandardScaler()
# Note: cuML's StandardScaler expects a 2D array, so we reshape.
if GPU_ENABLED:
    scaled_amount = scaler.fit_transform(data['Amount'].values.reshape(-1, 1))
    data['Amount'] = scaled_amount.flatten()
else:
    scaled_amount = scaler.fit_transform(data['Amount'].values.reshape(-1, 1))
    data['Amount'] = scaled_amount.flatten()


# Split data into features (X) and target (y)
X = data.drop('Class', axis=1)
y = data['Class']

# Split data into features (X) and target (y)
X = data.drop('Class', axis=1)
y = data['Class']

# Split data into training and testing sets
if GPU_ENABLED:
    # Ensure the target variable 'y' is a numeric type before converting to cupy
    y = y.astype('int32')

    # Save column names before converting to a cupy array
    train_cols_list = X.columns.to_list()
    # Convert to cupy arrays using the explicit .to_cupy() method
    X_cupy = X.to_cupy()
    y_cupy = y.to_cupy()
    X_train, X_test, y_train, y_test = train_test_split(X_cupy, y_cupy, test_size=0.2, random_state=42, stratify=y_cupy)
else:
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    # Get column names from the resulting pandas DataFrame
    train_cols_list = X_train.columns.tolist()


if GPU_ENABLED:
    # Manual oversampling to handle class imbalance on GPU
    # Find indices of minority (1) and majority (0) classes
    majority_indices = cp.where(y_train == 0)[0]
    minority_indices = cp.where(y_train == 1)[0]

    # Calculate how many samples to add to balance the classes
    n_to_add = len(majority_indices) - len(minority_indices)

    if n_to_add > 0:
        # Randomly choose with replacement from the minority class
        resample_indices = cp.random.choice(minority_indices, size=n_to_add, replace=True)
        
        # Get the feature and label data for the new samples
        X_resampled = X_train[resample_indices]
        y_resampled = y_train[resample_indices]
        
        # Concatenate the original training data with the new samples
        X_train_res = cp.vstack([X_train, X_resampled])
        y_train_res = cp.hstack([y_train, y_resampled])
    else:
        # If already balanced or minority is larger (unlikely), use original data
        X_train_res = X_train
        y_train_res = y_train

    # Train a Random Forest classifier on GPU with the balanced data
    # Removed the unsupported 'class_weight' parameter
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train_res, y_train_res)
else:
    # Handle class imbalance with SMOTE for CPU
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    # Train a Random Forest classifier on CPU
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train_res, y_train_res)


# Evaluate the model
y_pred = model.predict(X_test)

# For GPU, metrics need data on the host (CPU)
if GPU_ENABLED:
    # confusion_matrix works directly with cuDF Series/cuPy arrays
    cm = confusion_matrix(y_test, y_pred)
    
    # The output `cm` is a cupy array of shape (2, 2)
    # [[TN, FP],
    #  [FN, TP]]
    # We can calculate precision and recall from its elements.
    tn, fp, fn, tp = cm.ravel()
    
    # Avoid division by zero if there are no positive predictions
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    
    # Use .get() to move the confusion matrix to the CPU (as a NumPy array) for printing
    print("Confusion Matrix:")
    print(cm.get())
    print(f"\nPrecision Score: {precision}")
    print(f"Recall Score: {recall}")
else:
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nPrecision Score:", precision_score(y_test, y_pred))
    print("Recall Score:", recall_score(y_test, y_pred))


# Save the trained model
joblib.dump(model, 'models/fraud_detection_model.pkl')
joblib.dump(scaler, 'models/scaler.pkl')
joblib.dump(train_cols_list, 'models/train_cols.pkl')

print("\nModel training complete and model saved to 'models/fraud_detection_model.pkl'")