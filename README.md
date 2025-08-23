# Credit Card Fraud Detection

This project implements a credit card fraud detection pipeline that can be accelerated using NVIDIA GPUs with RAPIDS, while maintaining full functionality on CPU-only systems. It includes scripts for training a machine learning model and making predictions on new transactions.

The scripts will automatically detect if a GPU environment with RAPIDS is available and leverage it for significantly faster processing. If not, they will seamlessly fall back to using standard CPU-based libraries like Scikit-learn and Pandas.

## Project Structure

- `data/`: This directory should contain the `creditcard.csv` dataset.
- `models/`: This directory stores the trained model, scaler, and training columns. The model saved will be a `cuml` model if trained on GPU, or a `scikit-learn` model if trained on CPU.
- `pipeline.py`: This script handles the end-to-end process of data loading, preprocessing, model training, evaluation, and saving the model artifacts.
- `predict.py`: This script loads a saved model and makes a prediction on a sample transaction, automatically using GPU or CPU based on the model type.
- `requirements.txt`: This file lists the required Python packages for a CPU-only environment.

## How to Run

### 1. Download the Dataset

Download the Credit Card Fraud Detection dataset from Kaggle: [https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
Place the `creditcard.csv` file into the `data/` directory.

### 2. Install Dependencies

You can set up either a GPU-accelerated environment (recommended for speed) or a CPU-only environment.

#### Option A: GPU-Accelerated Environment (with Conda)

This is the recommended approach for users with a compatible NVIDIA GPU. The RAPIDS libraries are best installed using `conda`.

1.  **Install Conda**: If you don't have it, install [Miniconda](https://docs.conda.io/en/latest/miniconda.html) or [Anaconda](https://www.anaconda.com/products/distribution).
2.  **Create Conda Environment**: Create a new environment and install the necessary packages. Visit the official [RAPIDS installation guide](https://rapids.ai/start.html) to get the most up-to-date command for your system. A typical command looks like this:

    ```bash
    # This is an example command, please get the latest from the RAPIDS website
    conda create -n ccfraud -c rapidsai -c conda-forge \
        rapids=24.06 python=3.10 cudatoolkit=11.8
    ```

3.  **Activate the Environment**:
    ```bash
    conda activate ccfraud
    ```

#### Option B: CPU-Only Environment (with Pip)

If you do not have a compatible GPU, you can use the standard CPU-based libraries.

1.  **Create and Activate a Virtual Environment**:
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```
2.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

### 3. Train the Model

Run the `pipeline.py` script to train the model. The script will automatically detect your environment.

```bash
python pipeline.py
```

You will see a message indicating whether the GPU or CPU is being used. The script will output the confusion matrix, precision, and recall of the model on the test set.

### 4. Make a Prediction

Run the `predict.py` script to see a prediction on a sample transaction. It will automatically use the correct libraries based on the model that was saved during training.

```bash
python predict.py
```

## Model Performance

The Random Forest model is evaluated on the test set. The metrics printed to the console by `pipeline.py` will give you an idea of its performance. These metrics are crucial for understanding how well the model can distinguish between fraudulent and non-fraudulent transactions.