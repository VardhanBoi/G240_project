"""FastAPI service: POST /predict and GET /health. One JSON log line per prediction (stdout)."""
import logging
import time

import joblib
from fastapi import FastAPI, HTTPException

from app.schemas import PredictRequest, PredictResponse
from fishcatch.config import load_params, path_of
from fishcatch.logging_config import configure_logging
from fishcatch.predictor import predict_one

configure_logging()
log = logging.getLogger("catch.api")
app = FastAPI(title="Catch prediction API", version="1.0")
_model = None


def get_model():
    """Load models/model.joblib once. Tests replace `_model` with a tiny fake model."""
    global _model
    if _model is None:
        path = path_of("model_path", load_params())
        if not path.exists():
            log.error("model file not found", extra={"event": "model_missing", "path": str(path)})
            raise HTTPException(status_code=503, detail="model file not found")
        _model = joblib.load(path)
        log.info("model loaded", extra={"event": "model_loaded", "path": str(path)})
    return _model


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    started = time.perf_counter()
    model = get_model()
    payload = req.model_dump()
    value = predict_one(model, payload)
    log.info("prediction", extra={"event": "prediction", "prediction": round(value, 3),
                                  "latency_ms": round((time.perf_counter() - started) * 1000, 3), **payload})
    return PredictResponse(prediction=value)
