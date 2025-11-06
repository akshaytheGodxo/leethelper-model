from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
import joblib
import numpy as np
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()
model = joblib.load("leet_helper_model.pkl")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class TopicData(BaseModel):
    topic: str
    solved_easy: int
    solved_medium: int
    solved_hard: int
    total_problems: int
    solved: int
    accuracy: float
    avg_accept_rate: float

class PredictionRequest(BaseModel):
    topics: List[TopicData]

@app.post("/predict")
def predict(data: PredictionRequest):
    weak_topics = []
    for t in data.topics:
        X = np.array([
            t.solved_easy,
            t.solved_medium,
            t.solved_hard,
            t.total_problems,
            t.solved,
            t.accuracy,
            t.avg_accept_rate
        ]).reshape(1, -1)
        pred = model.predict(X)[0]
        if pred == 1:
            weak_topics.append(t.topic)

    return {"weak_topics": weak_topics}
