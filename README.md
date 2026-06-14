# Weather Prediction API

A machine learning API that predicts weather conditions based on 
temperature and wind data. Built with FastAPI and deployed using Docker.

## About the Project

Weather prediction is a classic classification problem but getting it 
right needs the right model. I tested multiple classifiers and 
GradientBoostingClassifier came out on top with 83% accuracy.

The API takes daily weather measurements and predicts one of five 
weather conditions: **rain, drizzle, fog, sun, or snow.**

**Model Accuracy: 83.27%**

## Tech Stack

- Python, Scikit-learn, Pandas
- FastAPI
- Docker & Docker Hub

## Input Features

| Feature | Description |
|---------|-------------|
| precipitation | Precipitation amount |
| temp_max | Maximum temperature of the day |
| temp_min | Minimum temperature of the day |
| wind | Wind speed |

## How to Run Locally

**Clone the repo**
```bash
git clone https://github.com/Tanishq1-bit/weather-prediction-api.git
cd weather-prediction-api
```

**Install dependencies**
```bash
pip install -r requirements.txt
```

**Run the API**
```bash
uvicorn app:app --reload
```

API will be live at `http://localhost:8000`

## Using Docker

```bash
docker pull officialchief/weather-prediction-api
docker run -p 8000:8000 officialchief/weather-prediction-api
```

## API Usage

Send a POST request to `/predict` with the following JSON:

```json
{
  "precipitation": 10.9,
  "temp_max": 10.6,
  "temp_min": 2.8,
  "wind": 4.5
}
```

Response:
```json
{
  "predicted_weather": "rain"
}
```

## API Docs

Once running, visit `http://localhost:8000/docs` for the interactive 
Swagger UI to test all endpoints.
