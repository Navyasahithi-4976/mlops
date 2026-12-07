
from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib
from pathlib import Path

app = FastAPI(title="Used Car Price Prediction API")

# Load trained model
model_path = Path("models/best_model.pkl")

if not model_path.exists():
    model_path = Path("models/prefect_model.pkl")

model = joblib.load(model_path)


# Input data
class CarDetails(BaseModel):
    vehicle_age_years: float
    kilometers_driven: float
    engine_cc: float
    owner_type: str
    fuel_type: str
    transmission: str
    service_history: str


# Home endpoint
@app.get("/")
def home():
    return {"message": "Used Car Price Prediction API is running"}


# Prediction endpoint
@app.post("/predict")
def predict_price(data: CarDetails):
    input_data = pd.DataFrame([data.model_dump()])

    prediction = model.predict(input_data)

    return {
        "predicted_price_band": str(prediction[0])
    }
