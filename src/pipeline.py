"""
pipeline.py
-----------
MLOps Pipeline using MLflow.
Orchestrates data loading, processing, training, and tracking.
"""
import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from preprocess import load_data, preprocess_data
import os

# Define Protocol mapping for demonstration logging
PROTOCOLS = {0: 'TCP', 1: 'UDP', 2: 'ICMP'}

def run_pipeline(data_path, n_estimators=100, max_depth=None, experiment_name="CyberThreatDetector"):
    """
    Execute the full training pipeline and log to MLflow.
    """
    # 1. Setup MLflow
    mlflow.set_experiment(experiment_name)
    
    with mlflow.start_run():
        print(f"🚀 Starting Run: {mlflow.active_run().info.run_id}")
        
        # 2. Load Data
        print("📂 Loading Data...")
        # Fix path if running from root or src
        if not os.path.exists(data_path):
             # Try relative to src if needed
             data_path = os.path.join(os.path.dirname(__file__), "..", data_path)

        df = load_data(data_path)
        # Using a subset for speed in demo, or full dataset
        df = df.head(10000) 
        
        # 3. Preprocess
        print("⚙️  Preprocessing...")
        X_scaled, y, scaler = preprocess_data(df)
        
        # Split
        X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
        
        # 4. Train Model
        print(f"🧠 Training Random Forest (n_est={n_estimators})...")
        model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
        model.fit(X_train, y_train)
        
        # 5. Evaluate
        print("📉 Evaluating...")
        y_pred = model.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        
        print(f"   Accuracy: {acc:.4f}")
        print(f"   F1-Score: {f1:.4f}")

        # 6. Log to MLflow
        print("📝 Logging to MLflow...")
        
        # Params
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_param("data_size", len(df))
        
        # Metrics
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("precision", prec)
        mlflow.log_metric("recall", rec)
        mlflow.log_metric("f1_score", f1)
        
        # Model
        mlflow.sklearn.log_model(model, "random_forest_model")
        
        print("✅ Pipeline Completed Successfully.")

if __name__ == "__main__":
    # Default execution
    # Assuming running from project root: python src/pipeline.py
    # Path to data
    DATA_PATH = "data/KDDTrain+.txt" 
    
    run_pipeline(DATA_PATH, n_estimators=50, max_depth=15)
