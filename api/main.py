from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

app = FastAPI()

model = joblib.load("/Project_salary/Salary_prediction/model/Salary_model_latest.pkl")


class EmployeeInput(BaseModel):
    experience: float
    skill: str
    education: str
    location: str
    age: int


@app.post("/predict")
def predict(data: EmployeeInput):

    input_df = pd.DataFrame(
        {
            "experience": [data.experience],
            "skill": [data.skill],
            "education": [data.education],
            "location": [data.location],
            "age": [data.age],
        }
    )

    prediction = model.predict(input_df)

    return {
        "predicted_salary": round(
            float(prediction[0]), 2
        )
    }
