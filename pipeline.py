import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_score, recall_score
from imblearn.over_sampling import SMOTE
import joblib
import os

# Create directories if they don't exist
os.makedirs('data', exist_ok=True)
os.makedirs('models', exist_ok=True)

# Load the dataset
# Assuming 'creditcard.csv' is in the 'data' directory
try:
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
data['Amount'] = scaler.fit_transform(data['Amount'].values.reshape(-1, 1))

# Split data into features (X) and target (y)
X = data.drop('Class', axis=1)
y = data['Class']

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Handle class imbalance with SMOTE
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

# Train a Random Forest classifier
model = RandomForestClassifier(random_state=42)
model.fit(X_train_res, y_train_res)

# Evaluate the model
y_pred = model.predict(X_test)
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nPrecision Score:", precision_score(y_test, y_pred))
print("Recall Score:", recall_score(y_test, y_pred))

# Save the trained model
joblib.dump(model, 'models/fraud_detection_model.pkl')
joblib.dump(scaler, 'models/scaler.pkl')
joblib.dump(X_train.columns.tolist(), 'models/train_cols.pkl')

print("\nModel training complete and model saved to 'models/fraud_detection_model.pkl'")
