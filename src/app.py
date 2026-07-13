# create app.py
from fastapi import FastAPI
import joblib

app = FastAPI()
model = joblib.load("models/Churn_model_pkl")

# create input schema
from pydantic import BaseModel
class CustomerData(BaseModel): 
    tenure : int
    monthly_charges : float

# create home route
@app.get("/")
def home():
    return {
        "message" : "Customer churn prediction API"
    }

# # creates prediction endpoint
# @app.post("/predict")
# def predict(data : CustomerData):
#     features = [[
#         data.tenure,
#         data.monthly_charges
#     ]]
#     prediction = model.predict(features)
#     result = ("Churn"
#               if prediction[0] == 1
#               else "No Churn")
#     return {"prediction" : result}

# add input validation
@app.post("/predict")
def predict(data : CustomerData):
    if data.tenure < 0:
        return {"error": "invalid tenure"}
    features = [[
        data.tenure,
        data.monthly_charges
    ]]
    prediction = model.predict(features)
    return {
        "prediction": 
        "Churn"
        if prediction[0] == 1
        else "No Churn"
    }



