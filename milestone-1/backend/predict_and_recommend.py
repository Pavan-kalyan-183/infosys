from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter()

emotion_to_songs = {
    "Happy": [
        "Happy – Pharrell Williams",
        "Uptown Funk – Bruno Mars",
        "Can't Stop the Feeling – Justin Timberlake"
    ],
    "Sad": [
        "Someone Like You – Adele",
        "Fix You – Coldplay",
        "Let Her Go – Passenger"
    ],
    "Angry": [
        "Breaking the Habit – Linkin Park",
        "Killing in the Name – Rage Against The Machine",
        "Duality – Slipknot"
    ],
    "Neutral": [
        "Weightless – Marconi Union",
        "Clocks – Coldplay",
        "Photograph – Ed Sheeran"
    ],
    "Fear": [
        "The Sound of Silence – Disturbed",
        "Creep – Radiohead",
        "Boulevard of Broken Dreams – Green Day"
    ],
    "Surprise": [
        "Viva La Vida – Coldplay",
        "Shake It Off – Taylor Swift",
        "Happy Now – Kygo"
    ],
    "Disgust": [
        "Smells Like Teen Spirit – Nirvana",
        "Boulevard of Broken Songs – Mashup",
        "In The End – Linkin Park"
    ]
}

class PredictRequest(BaseModel):
    image_b64: str

# You should import your existing predict() function from app.py or ml_model.py
from backend.app import predict

@router.post("/predict-and-recommend")
def predict_and_recommend(req: PredictRequest):
    # Step 1: Get prediction using existing function
    result = predict(req)
    emotion = result["emotion"]
    confidence = result["confidence"]

    # Step 2: Map emotion → songs
    songs = emotion_to_songs.get(emotion, ["No songs found"])

    # Step 3: Return combined response
    return {
        "emotion": emotion,
        "confidence": confidence,
        "songs": songs
    }
