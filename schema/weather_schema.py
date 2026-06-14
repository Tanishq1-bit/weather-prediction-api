from pydantic import BaseModel, Field
from typing import List

class WeatherInput(BaseModel):
    precipitation: float = Field(..., ge=0.0,description="Precipitation in mm",example=3.5)
    temp_max:      float = Field(..., ge=-100.0, le=100.0, description="Max temperature in °C",example=15.0)
    temp_min:      float = Field(..., ge=-100.0, le=100.0, description="Min temperature in °C",example=7.0)
    wind:          float = Field(..., ge=0.0,description="Wind speed in m/s",example=3.2)
    year:          int   = Field(..., ge=2000,description="Year",example=2024)
    month:         int   = Field(..., ge=1, le=12,description="Month (1-12)",example=6)
    day:           int   = Field(..., ge=1, le=31,description="Day of month (1-31)",example=15)

    class Config:
        json_schema_extra = {
            "example": {
                "precipitation": 3.5,
                "temp_max":      15.0,
                "temp_min":      7.0,
                "wind":          3.2,
                "year":          2024,
                "month":         6,
                "day":           15,
            }
        }


# Single Predict Output Schema
class WeatherOutput(BaseModel):
    prediction:str   = Field(..., description="Predicted weather class")
    prediction_label: str   = Field(..., description="Human-readable emoji label")
    confidence:float = Field(..., description="Model confidence score (0-1)")
    input_received:dict  = Field(..., description="Echo of the input values")


# Batch Predict Output Schema
class BatchOutput(BaseModel):
    index:  int   = Field(..., description="Index of the input record")
    prediction: str   = Field(..., description="Predicted weather class")
    prediction_label: str   = Field(..., description="Human-readable emoji label")
    confidence: float = Field(..., description="Model confidence score (0-1)")
