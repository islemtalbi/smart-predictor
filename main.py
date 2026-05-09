import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
import os, csv

app = FastAPI()

# Charger le modèle depuis MLflow
model = mlflow.sklearn.load_model("mlruns/2/models/m-3a46f2d2bcd043358c8be676d369c09b/artifacts")

# Schéma des données d'entrée
class EmployeeData(BaseModel):
    satisfaction: float
    last_evaluation: float
    projects: int
    monthly_hours: int
    tenure: int
    work_accident: int
    promoted_last_5years: int
    salary_level: int

os.makedirs("logs", exist_ok=True)
LOG_FILE = "logs/current_data.csv"

@app.post("/predict")
def predict(data: EmployeeData):
    row = data.dict()
    df = pd.DataFrame([row])
    proba = model.predict_proba(df)[0][1]
    prediction = int(proba > 0.5)

    # Sauvegarder pour le monitoring
    row["churn_proba"] = proba
    file_exists = os.path.isfile(LOG_FILE)
    with open(LOG_FILE, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)

    return {"churn_probability": round(proba, 3), "prediction": prediction}

@app.get("/health")
def health():
    return {"status": "ok"}