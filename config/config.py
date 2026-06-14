import os

#App Metadata
APP_TITLE       = "Seattle Weather Prediction API"
APP_VERSION     = "1.0.0"
APP_DESCRIPTION = """
## 🌤️ Seattle Weather Prediction API

Predicts Seattle weather using a **GradientBoostingClassifier** (83.3% accuracy).

### Possible Predictions
| Label     | Meaning        |
|-----------|----------------|
| `drizzle` | 🌦️ Light rain  |
| `fog`     | 🌫️ Foggy       |
| `rain`    | 🌧️ Rain        |
| `snow`    | ❄️ Snow        |
| `sun`     | ☀️ Sunny       |
"""

#Model and scaler paths
BASE_DIR        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH      = os.path.join(BASE_DIR, "model", "weather_model.pkl")
SCALER_PATH     = os.path.join(BASE_DIR, "model", "scaler.pkl")

#Feature configuration
FEATURE_ORDER   = ["precipitation", "temp_max", "temp_min", "wind", "year", "month", "day"]
SCALE_COLS      = ["precipitation", "temp_max", "temp_min", "wind"]

# Weather Label Map
WEATHER_LABELS  = {
    "drizzle": "🌦️ Drizzle",
    "fog":     "🌫️ Fog",
    "rain":    "🌧️ Rain",
    "snow":    "❄️ Snow",
    "sun":     "☀️ Sunny",
}
