"""FastAPI service: POST /predict and GET /health."""
import joblib
from fastapi import FastAPI, HTTPException

from app.schemas import PredictRequest, PredictResponse
from fishcatch.config import load_params, path_of
from fishcatch.predictor import predict_one

app = FastAPI(title="Catch prediction API", version="1.0")
_model = None


def get_model():
    """Load models/model.joblib once. Tests replace `_model` with a tiny fake model."""
    global _model
    if _model is None:
        path = path_of("model_path", load_params())
        if not path.exists():
            raise HTTPException(status_code=503, detail="model file not found")
        _model = joblib.load(path)
    return _model


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    model = get_model()
    return PredictResponse(prediction=predict_one(model, req.model_dump()))
