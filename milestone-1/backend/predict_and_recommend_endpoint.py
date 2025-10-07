from fastapi import APIRouter

from ml.ml_model import predict_emotion
# from backend.schemas import ImageRequest
from pydantic import BaseModel

class ImageRequest(BaseModel):
    image_b64: str

router = APIRouter()

@router.post("/predict-and-recommend")
def predict_and_recommend(req: ImageRequest):
    try:
        # Step 1: Predict emotion
        result = predict_emotion(req.image_b64)
        emotion = result["emotion"]

        # Step 2: Hardcoded emotion-to-songs mapping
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
        songs = emotion_to_songs.get(emotion, ["No songs found"])

        # Step 3: Return both
        return {
            "emotion": emotion,
            "confidence": result["confidence"],
            "all_probs": result.get("all_probs", result.get("probabilities", {})),
            "recommendations": songs
        }
    except Exception as e:
        return {"error": str(e)}
