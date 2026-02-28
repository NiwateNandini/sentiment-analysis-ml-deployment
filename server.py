from fastapi import FastAPI
import joblib
import os

BASE_DIR = os.path.dirname(__file__)

model = joblib.load(os.path.join(BASE_DIR, "model.joblib"))
vectorizer = joblib.load(os.path.join(BASE_DIR, "vectorizer.joblib"))

app = FastAPI()

@app.get("/")
def home():
    return {"message": "Sentiment Analysis API"}

@app.post("/predict")
def predict(data: dict):
    text = data["text"]
    vectorized_text = vectorizer.transform([text])
    prediction = model.predict(vectorized_text)[0]

    sentiment = "positive" if prediction == 1 else "negative"

    return {"sentiment": sentiment}