import os
import numpy as np
import cv2
from tensorflow.keras.models import load_model

# Path to model
MODEL_PATH = os.path.join("models", "model.h5")

# Emotion labels (same order as training)
emotion_labels = {
    0: "Angry",
    1: "Disgust",
    2: "Fear",
    3: "Happy",
    4: "Sad",
    5: "Surprise",
    6: "Neutral"
}

# Load trained model
print("🔄 Loading model...")
model = load_model(MODEL_PATH)
print("✅ Model loaded from:", MODEL_PATH)



import base64
from io import BytesIO

def preprocess_image_array(img_array):
    img = cv2.resize(img_array, (48, 48))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = img / 255.0
    img = np.expand_dims(img, axis=-1)
    img = np.expand_dims(img, axis=0)
    return img

def predict_emotion(image_b64: str):
    try:
        # Remove prefix if it exists
        if image_b64.startswith("data:image"):
            image_b64 = image_b64.split(",", 1)[1]

        # Decode base64 → bytes
        img_data = base64.b64decode(image_b64)
        img_array = np.frombuffer(img_data, np.uint8)

        # Convert to OpenCV image
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Could not decode base64 image")

        # Preprocess
        img_processed = preprocess_image_array(img)

        # Predict
        preds = model.predict(img_processed)[0]  # all class scores
        EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
        class_idx = np.argmax(preds)
        emotion = EMOTIONS[class_idx]
        confidence = float(preds[class_idx])

        # return top emotion + all predictions
        return {
            "emotion": emotion,
            "confidence": confidence,
            "probabilities": {EMOTIONS[i]: float(preds[i]) for i in range(len(EMOTIONS))}
        }

    except Exception as e:
        return {"error": str(e)}


# --- Step 2: Add test code for predict_emotion_from_image ---
def predict_emotion_from_image(img_path):
    emotion, confidence = predict_emotion(img_path)
    return {"emotion": emotion, "confidence": confidence}

if __name__ == "__main__":
    test_image_path = "sample_images/myface.jpg"  # change if different
    result = predict_emotion_from_image(test_image_path)
    print("🧑 Predicted Emotion:", result["emotion"])
    print("✅ Confidence:", result["confidence"])
