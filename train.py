import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
import os

# 1. Chargement du vrai dataset RH
data = pd.read_csv("hr_data.csv")
print(f"📊 Dataset chargé : {data.shape[0]} lignes, {data.shape[1]} colonnes")
print(data.head())

X = data.drop("churn", axis=1)
y = data["churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 2. MLflow Tracking
mlflow.set_experiment("smart-predictor")

with mlflow.start_run():
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    f1  = f1_score(y_test, preds, zero_division=0)

    mlflow.log_param("n_estimators", 100)
    mlflow.log_param("features", list(X.columns))
    mlflow.log_metric("accuracy", acc)
    mlflow.log_metric("f1_score", f1)
    mlflow.sklearn.log_model(model, "model")

    os.makedirs("logs", exist_ok=True)
    X_train.to_csv("logs/reference_data.csv", index=False)
    mlflow.log_artifact("logs/reference_data.csv")

    run_id = mlflow.active_run().info.run_id
    print(f"\n✅ Modèle entraîné | Accuracy: {acc:.2f} | F1: {f1:.2f}")
    print(f"👉 RUN ID : {run_id}")