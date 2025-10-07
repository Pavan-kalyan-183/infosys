import base64
from fastapi import APIRouter, UploadFile, File
from pydantic import BaseModel
from ml.ml_model import predict_emotion

router = APIRouter()

# JSON input (base64 encoded image)
class PredictRequest(BaseModel):
    image_b64: str

@router.post("/predict_json")
def predict_json(req: PredictRequest):
    """
    Accepts base64-encoded image in JSON.
    Example:
    {
      "image_b64": "/9j/4AAQSkZJRgABAQAAAQABAAD..."
    }
    """
    return predict_emotion(req.image_b64)


# Existing /predict_file endpoint above

@router.post("/predict-file")
async def predict_file_v2(file: UploadFile = File(...)):
    # ✅ Read uploaded image
    contents = await file.read()

    # Convert to numpy array
    import numpy as np
    import cv2
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None:
        return {"error": "Invalid image file"}

    # Convert to base64 internally
    _, buffer = cv2.imencode(".jpg", img)
    img_b64 = base64.b64encode(buffer).decode("utf-8")

    # Reuse existing ML pipeline
    result = predict_emotion(img_b64)
    return result
