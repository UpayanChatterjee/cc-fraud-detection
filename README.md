# Credit Card Fraud Detection - Barebones

This project is a barebones implementation of a credit card fraud detection pipeline. It includes scripts for training a machine learning model and making predictions on new transactions.

## Project Structure

- `data/`: This directory should contain the `creditcard.csv` dataset.
- `models/`: This directory will store the trained model, scaler, and training columns.
- `pipeline.py`: This script handles the end-to-end process of data loading, preprocessing, model training, evaluation, and saving the model artifacts.
- `predict.py`: This script loads the saved model and makes a prediction on a sample transaction.
- `requirements.txt`: This file lists the required Python packages for this project.

## How to Run

1.  **Download the Dataset:**
    Download the Credit Card Fraud Detection dataset from Kaggle: [https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
    Place the `creditcard.csv` file into the `data/` directory.

2.  **Install Dependencies:**
    Create a virtual environment and install the required packages:

    ```bash
    python -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
    ```

3.  **Train the Model:**
    Run the `pipeline.py` script to train the model and save the necessary files.

    ```bash
    python pipeline.py
    ```

    This will output the confusion matrix, precision, and recall of the model on the test set.

4.  **Make a Prediction:**
    Run the `predict.py` script to see a prediction on a sample transaction.
    ```bash
    python predict.py
    ```

## Model Performance

The Random Forest model is evaluated on the test set. The metrics printed to the console by `pipeline.py` will give you an idea of its performance. These metrics are crucial for understanding how well the model can distinguish between fraudulent and non-fraudulent transactions.
