from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pickle
import numpy as np
import json

# Load model, scaler, and feature columns
with open("linear_regression_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

with open("feature_columns.json", "r") as f:
    feature_columns = json.load(f)

# Define request schema with base and new direct input features only
class InputData(BaseModel):
    Injection_Temperature: float
    Injection_Pressure: float
    Cycle_Time: float
    Cooling_Time: float
    Material_Viscosity: float
    Ambient_Temperature: float
    Machine_Age: float
    Operator_Experience: float
    Maintenance_Hours: float
    Day_of_Week: int
    Hour: int
    Month: int
    Machine_Type_Encoded: int
    Material_Grade_Encoded: int
    Shift_Day: bool
    Shift_Evening: bool
    Shift_Night: bool

# Initialize FastAPI app
app = FastAPI()

@app.get("/")
def read_root():
    return {"message": "Welcome to the Manufacturing Output Prediction API!"}

@app.post("/predict")
def predict(data: InputData):
    try:
        input_data = data.dict()

        # Compute derived features inside API
        input_data["Temperature_Pressure_Ratio"] = input_data["Injection_Temperature"] / input_data["Injection_Pressure"]
        input_data["Total_Cycle_Time"] = input_data["Cycle_Time"] + input_data["Cooling_Time"]
        input_data["Efficiency_Score"] = input_data["Operator_Experience"] / (input_data["Cycle_Time"] + 1)
        input_data["Machine_Utilization"] = 1 - (input_data["Maintenance_Hours"] / 200)

        # Convert boolean shifts to int (model likely expects numeric)
        input_data["Shift_Day"] = int(input_data["Shift_Day"])
        input_data["Shift_Evening"] = int(input_data["Shift_Evening"])
        input_data["Shift_Night"] = int(input_data["Shift_Night"])

        # Prepare features in order expected by model
        input_list = [input_data[col] for col in feature_columns]

        # Scale and predict
        scaled_input = scaler.transform([input_list])
        prediction = model.predict(scaled_input)

        return {"Predicted_Output_Parts_Per_Hour": round(float(prediction[0]), 2)}

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/health")
def health_check():
    return {"status": "Model is loaded and API is healthy"}
