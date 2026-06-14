import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from typing import List

from config  import (APP_TITLE, APP_VERSION, APP_DESCRIPTION,
                     MODEL_PATH, SCALER_PATH,
                     FEATURE_ORDER, SCALE_COLS, WEATHER_LABELS)
from schema  import WeatherInput, WeatherOutput, BatchOutput

app = FastAPI(
    title       = APP_TITLE,
    version     = APP_VERSION,
    description = APP_DESCRIPTION,
)


try:
    model  = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
except FileNotFoundError as e:
    raise RuntimeError(f"Model file missing: {e}")


#Helper
def preprocess(data: dict) -> pd.DataFrame:
    """Scale numeric columns exactly as done during training."""
    df = pd.DataFrame([data])[FEATURE_ORDER]
    df[SCALE_COLS] = scaler.transform(df[SCALE_COLS])
    return df

@app.get("/", tags=["Health"])
def root():
    """Root — confirms API is live."""
    return {
        "status":  "ok",
        "message": "Seattle Weather Prediction API is running.",
        "docs":    "/docs",
    }


@app.get("/health", tags=["Health"])
def health():
    """Health check with model metadata."""
    return {
        "status":   "healthy",
        "model":    "GradientBoostingClassifier",
        "accuracy": "83.3%",
        "classes":  list(WEATHER_LABELS.keys()),
    }


@app.post("/predict", response_model=WeatherOutput, tags=["Prediction"])
def predict(data: WeatherInput):
    """
    Predict weather for a **single** input record.

    Returns predicted class, emoji label, and confidence score.
    """
    try:
        df         = preprocess(data.model_dump())
        prediction = model.predict(df)[0]
        confidence = round(float(model.predict_proba(df).max()), 4)

        return WeatherOutput(
            prediction       = prediction,
            prediction_label = WEATHER_LABELS.get(prediction, prediction),
            confidence       = confidence,
            input_received   = data.model_dump(),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.post("/predict/batch", response_model=List[BatchOutput], tags=["Prediction"])
def predict_batch(data: List[WeatherInput]):
    """
    Predict weather for **multiple inputs** in one request (max 100).

    Returns results in the same order as the input list.
    """
    if len(data) == 0:
        raise HTTPException(status_code=400, detail="Input list cannot be empty.")
    if len(data) > 100:
        raise HTTPException(status_code=400, detail="Max 100 records per batch.")

    try:
        df = pd.DataFrame([d.model_dump() for d in data])[FEATURE_ORDER]
        df[SCALE_COLS] = scaler.transform(df[SCALE_COLS])

        predictions   = model.predict(df)
        probabilities = model.predict_proba(df).max(axis=1)

        return [
            BatchOutput(
                index            = i,
                prediction       = pred,
                prediction_label = WEATHER_LABELS.get(pred, pred),
                confidence       = round(float(prob), 4),
            )
            for i, (pred, prob) in enumerate(zip(predictions, probabilities))
        ]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction error: {str(e)}")