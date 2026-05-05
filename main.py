import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
import os, csv
from datetime import datetime

app = FastAPI()

model = joblib.load("model.pkl")
print("✅ Modèle chargé avec succès !")

os.makedirs("logs", exist_ok=True)

class Client(BaseModel):
    satisfaction: float
    last_evaluation: float
    projects: int
    monthly_hours: int
    tenure: int
    work_accident: int
    promoted_last_5years: int
    salary_level: int

@app.get("/")
def home():
    return {"status": "API opérationnelle 🚀"}

@app.post("/predict")
def predict(client: Client):
    df = pd.DataFrame([client.dict()])
    proba = model.predict_proba(df)[0][1]
    result = "Churn ⚠️" if proba > 0.5 else "Fidèle ✅"

    with open("logs/current_data.csv", "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            datetime.now(),
            client.satisfaction, client.last_evaluation,
            client.projects, client.monthly_hours,
            client.tenure, client.work_accident,
            client.promoted_last_5years, client.salary_level,
            round(proba, 3)
        ])

    return {
        "probabilite_churn": round(proba, 3),
        "prediction": result
    }