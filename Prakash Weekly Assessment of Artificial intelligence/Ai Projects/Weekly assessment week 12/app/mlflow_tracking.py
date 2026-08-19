# ============================================================
# MLflow Model Monitoring - Diabetes Prediction
# ============================================================

import time
import os

import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


# ============================================================
# 1. Configure MLflow
# ============================================================

print("Configuring MLflow...")

# SQLite database for MLflow tracking
mlflow.set_tracking_uri("sqlite:///mlflow.db")

# Create or select experiment
mlflow.set_experiment("Diabetes Prediction Monitoring")

print("MLflow configured successfully!")


# ============================================================
# 2. Load Dataset
# ============================================================

print("\nLoading dataset...")

try:
    df = pd.read_csv("diabetes.csv")

    print("Dataset loaded successfully!")
    print("Dataset shape:", df.shape)

except FileNotFoundError:
    print("ERROR: diabetes.csv was not found.")
    print("Make sure diabetes.csv is inside the app folder.")
    exit()


# ============================================================
# 3. Prepare Dataset
# ============================================================

print("\nPreparing dataset...")

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

print("Features:")
print(X.columns.tolist())

print("\nTarget variable: Outcome")


# ============================================================
# 4. Train-Test Split
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# ============================================================
# 5. Train Logistic Regression Model
# ============================================================

print("\nTraining Logistic Regression model...")

model = LogisticRegression(
    max_iter=1000
)

start_time = time.time()

model.fit(X_train, y_train)

training_time = time.time() - start_time

print("Model training completed!")
print("Training time:", round(training_time, 4), "seconds")


# ============================================================
# 6. Make Predictions
# ============================================================

predictions = model.predict(X_test)

probabilities = model.predict_proba(X_test)[:, 1]


# ============================================================
# 7. Calculate Metrics
# ============================================================

accuracy = accuracy_score(
    y_test,
    predictions
)

precision = precision_score(
    y_test,
    predictions,
    zero_division=0
)

recall = recall_score(
    y_test,
    predictions,
    zero_division=0
)

f1 = f1_score(
    y_test,
    predictions,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_test,
    probabilities
)


# ============================================================
# 8. Display Results
# ============================================================

print("\nModel Results")
print("--------------------------------")

print("Accuracy :", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall   :", round(recall, 4))
print("F1 Score :", round(f1, 4))
print("ROC-AUC  :", round(roc_auc, 4))
print("Training Time:", round(training_time, 4), "seconds")


# ============================================================
# 9. Start MLflow Run
# ============================================================

print("\nStarting MLflow run...")

with mlflow.start_run(
    run_name="Initial Logistic Regression"
) as run:

    # --------------------------------------------------------
    # Log model parameters
    # --------------------------------------------------------

    mlflow.log_params({
        "model": "Logistic Regression",
        "max_iter": 1000,
        "test_size": 0.20,
        "random_state": 42,
        "dataset_rows": df.shape[0],
        "dataset_columns": df.shape[1]
    })

    # --------------------------------------------------------
    # Log performance metrics
    # --------------------------------------------------------

    mlflow.log_metrics({
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "training_time_seconds": training_time
    })

    # --------------------------------------------------------
    # Log model
    # --------------------------------------------------------

    mlflow.sklearn.log_model(
        model,
        "model"
    )

    # --------------------------------------------------------
    # Add tags
    # --------------------------------------------------------

    mlflow.set_tags({
        "project": "Diabetes Prediction",
        "model_type": "Logistic Regression",
        "dataset": "Pima Indians Diabetes Dataset",
        "purpose": "Model Performance Monitoring",
        "environment": "Windows Local Machine"
    })

    # --------------------------------------------------------
    # Get run ID
    # --------------------------------------------------------

    run_id = run.info.run_id


# ============================================================
# 10. Display Run Information
# ============================================================

print("\n==========================================")
print("MLflow run completed successfully!")
print("==========================================")

print("\nRun ID:")
print(run_id)


# ============================================================
# 11. Retrieve Run Details
# ============================================================

run_details = mlflow.get_run(run_id)

print("\n==========================================")
print("MLflow Run Details")
print("==========================================")

print("\nRun ID:")
print(run_details.info.run_id)

print("\nMetrics:")
print(run_details.data.metrics)

print("\nParameters:")
print(run_details.data.params)

print("\nTags:")
print(run_details.data.tags)


# ============================================================
# 12. Final Information
# ============================================================

print("\n==========================================")
print("MLflow tracking database:")
print("mlflow.db")
print("==========================================")

print("\nTo start the MLflow UI, run:")

print(
    "python -m mlflow ui "
    "--backend-store-uri sqlite:///mlflow.db"
)

print("\nThen open:")
print("http://127.0.0.1:5000")