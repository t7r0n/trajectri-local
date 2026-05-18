from __future__ import annotations

from fastapi import FastAPI

from trajectri_local.engine import predict
from trajectri_local.fixtures import load_cohort
from trajectri_local.models import PatientTrajectory, Prediction


app = FastAPI(title="Trajectri Local", version="0.1.0")


@app.post("/trajectri/predict", response_model=Prediction)
def predict_endpoint(patient: PatientTrajectory, horizon_weeks: int = 36) -> Prediction:
    return predict(patient, horizon_weeks=horizon_weeks, cohort=load_cohort())
