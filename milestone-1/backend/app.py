# Hardcoded songs fallback (keys are lowercase)
EMOTION_TO_SONGS = {
    "happy": [
        {"title": "Happy", "artist": "Pharrell Williams"},
        {"title": "Uptown Funk", "artist": "Mark Ronson ft. Bruno Mars"},
        {"title": "Can't Stop the Feeling!", "artist": "Justin Timberlake"}
    ],
    "sad": [
        {"title": "Someone Like You", "artist": "Adele"},
        {"title": "Fix You", "artist": "Coldplay"},
        {"title": "Let Her Go", "artist": "Passenger"}
    ],
    "angry": [
        {"title": "Killing In The Name", "artist": "Rage Against The Machine"},
        {"title": "Duality", "artist": "Slipknot"},
        {"title": "Break Stuff", "artist": "Limp Bizkit"}
    ],
    "neutral": [
        {"title": "Weightless", "artist": "Marconi Union"},
        {"title": "Clocks", "artist": "Coldplay"},
        {"title": "Photograph", "artist": "Ed Sheeran"}
    ],
    "surprise": [
        {"title": "Viva La Vida", "artist": "Coldplay"},
        {"title": "Shake It Off", "artist": "Taylor Swift"},
        {"title": "Wake Me Up", "artist": "Avicii"}
    ],
    "fear": [
        {"title": "The Sound of Silence", "artist": "Disturbed"},
        {"title": "Creep", "artist": "Radiohead"},
        {"title": "Everybody Wants to Rule the World", "artist": "Tears for Fears"}
    ],
    "disgust": [
        {"title": "Smells Like Teen Spirit", "artist": "Nirvana"},
        {"title": "In the End", "artist": "Linkin Park"},
        {"title": "Take Me Out", "artist": "Franz Ferdinand"}
    ],
}
from fastapi import Body
from fastapi import FastAPI, Request
from fastapi.responses import RedirectResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from urllib.parse import urlencode
from ml.ml_model import predict_emotion

import base64
import requests
import os
import time
import logging
from typing import List, Optional, Dict, Any
from dotenv import load_dotenv

# --- Predict and Recommend Endpoint ---

# ================== ENV CONFIG ==================
env_path = os.path.join(os.path.dirname(__file__), ".env")
load_dotenv(dotenv_path=env_path)

print("=== DEBUG: Loaded Spotify Config ===")
print("CLIENT_ID:", os.getenv("SPOTIFY_CLIENT_ID"))
print("CLIENT_SECRET:", "SET" if os.getenv("SPOTIFY_CLIENT_SECRET") else "MISSING")
print("REDIRECT_URI:", os.getenv("SPOTIFY_REDIRECT_URI"))
print("====================================")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("emo-tune-backend")

# ================== CONFIG ==================
CLIENT_ID = os.getenv("SPOTIFY_CLIENT_ID")
CLIENT_SECRET = os.getenv("SPOTIFY_CLIENT_SECRET")
SPOTIFY_REDIRECT_URI = os.getenv("SPOTIFY_REDIRECT_URI", "http://127.0.0.1:8000/callback")

SPOTIFY_AUTH_URL = "https://accounts.spotify.com/authorize"
SPOTIFY_TOKEN_URL = "https://accounts.spotify.com/api/token"
SPOTIFY_RECOMMEND_URL = "https://api.spotify.com/v1/recommendations"
SPOTIFY_ME_URL = "https://api.spotify.com/v1/me"
SPOTIFY_PLAYER_URL = "https://api.spotify.com/v1/me/player"

SPOTIFY_SCOPES = (
    "user-read-private user-read-email user-modify-playback-state user-read-playback-state"
)

# ================== TOKEN STORAGE ==================
_tokens: Optional[Dict[str, Any]] = None

def set_tokens(tokens: Dict[str, Any]) -> None:
    global _tokens
    _tokens = tokens
    _tokens["_fetched_at"] = time.time()
    logger.info("Saved Spotify tokens (in-memory).")

def get_access_token() -> Optional[str]:
    if _tokens and "access_token" in _tokens:
        return _tokens["access_token"]
    return None

def get_refresh_token() -> Optional[str]:
    if _tokens and "refresh_token" in _tokens:
        return _tokens["refresh_token"]
    return None

def refresh_access_token() -> Dict[str, Any]:
    refresh_token = get_refresh_token()
    if not refresh_token:
        raise RuntimeError("No refresh token available; user must /login again.")

    auth = base64.b64encode(f"{CLIENT_ID}:{CLIENT_SECRET}".encode()).decode()
    resp = requests.post(
        SPOTIFY_TOKEN_URL,
        headers={"Authorization": f"Basic {auth}"},
        data={"grant_type": "refresh_token", "refresh_token": refresh_token},
        timeout=10,
    )
    resp.raise_for_status()
    new = resp.json()
    if "refresh_token" not in new and _tokens and "refresh_token" in _tokens:
        new["refresh_token"] = _tokens["refresh_token"]
    set_tokens(new)
    return new

def _get_client_token() -> str:
    auth = base64.b64encode(f"{CLIENT_ID}:{CLIENT_SECRET}".encode()).decode()
    r = requests.post(
        SPOTIFY_TOKEN_URL,
        headers={"Authorization": f"Basic {auth}"},
        data={"grant_type": "client_credentials"},
        timeout=10,
    )
    r.raise_for_status()
    return r.json()["access_token"]

# ================== EMOTION → GENRE MAPPING ==================
EMOTION_TO_GENRES: Dict[str, List[str]] = {
    "happy": ["pop", "dance", "edm", "hiphop"],
    "sad": ["acoustic", "piano", "classical"],
    "angry": ["metal", "rock", "punk"],
    "neutral": ["indie", "chill", "ambient"],
    "surprise": ["electronic", "techno", "house"],
    "fear": ["ambient", "jazz", "classical"],
    "disgust": ["grunge", "alternative", "punk"],
}

STATIC_GENRES = [
    "pop", "rock", "dance", "hiphop", "chill",
    "edm", "classical", "acoustic", "jazz",
    "metal", "punk", "indie", "house", "techno", "ambient"
]

SAFE_GENRES = [
    "pop", "rock", "jazz", "classical", "indie", 
    "house", "techno", "ambient", "metal", "punk"
]

# ================== HELPERS ==================
def _call_recommendations(token: str, genres: List[str], limit: int = 6) -> requests.Response:
    params = {"seed_genres": ",".join(genres[:5]), "limit": limit}
    headers = {"Authorization": f"Bearer {token}"}
    return requests.get(SPOTIFY_RECOMMEND_URL, headers=headers, params=params, timeout=10)

def recommend_for_emotion(emotion: str, limit: int = 6) -> Dict[str, Any]:

    emotion = (emotion or "neutral").lower()
    genres = EMOTION_TO_GENRES.get(emotion, ["pop"])
    # filter only SAFE_GENRES
    genres = [g for g in genres if g in SAFE_GENRES] or ["pop"]

    token = get_access_token()
    if not token:
        return {"error": "No token available. Please /login first."}

    r = _call_recommendations(token, genres, limit)
    if r.status_code != 200:
        # fallback to "pop" if error
        r = _call_recommendations(token, ["pop"], limit)

    if r.status_code != 200:
        return {"error": f"Spotify returned {r.status_code}", "details": r.text, "genres": genres}

    data = r.json()
    tracks = [
        {
            "id": t.get("id"),
            "name": t.get("name"),
            "artists": [a.get("name") for a in t.get("artists", []) if a],
            "preview_url": t.get("preview_url"),
            "spotify_url": t.get("external_urls", {}).get("spotify"),
            "album": {
                "name": t.get("album", {}).get("name"),
                "images": t.get("album", {}).get("images", []),
            },
        }
        for t in data.get("tracks", [])
    ]
    return {"emotion": emotion, "genres": genres, "tracks": tracks}

def _spotify_request(method: str, endpoint: str, token: str, json: dict = None) -> requests.Response:
    url = f"{SPOTIFY_PLAYER_URL}{endpoint}"
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    return requests.request(method, url, headers=headers, json=json, timeout=10)

# ================== FASTAPI APP ==================
class PredictRequest(BaseModel):
    image_b64: Optional[str] = None


app = FastAPI()
# app.include_router(predict_router)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(req: PredictRequest):
    if not req.image_b64:
        return {"emotion": "no_image", "confidence": 0.0, "all_probs": {}}
    try:
        result = predict_emotion(req.image_b64)
        return {
            "emotion": result.get("emotion"),
            "confidence": result.get("confidence"),
            "all_probs": result.get("probabilities", {})
        }
    except Exception as e:
        return {"error": str(e)}

# ----------------- Spotify Auth -----------------
@app.get("/login")
def login():
    params = {
        "client_id": CLIENT_ID,
        "response_type": "code",
        "redirect_uri": SPOTIFY_REDIRECT_URI,
        "scope": SPOTIFY_SCOPES,
        "show_dialog": "true",
    }
    return RedirectResponse(f"{SPOTIFY_AUTH_URL}?{urlencode(params)}")

@app.get("/callback")
def callback(request: Request):
    code = request.query_params.get("code")
    if not code:
        return JSONResponse({"error": "No code returned from Spotify"}, status_code=400)
    auth_str = f"{CLIENT_ID}:{CLIENT_SECRET}"
    b64_auth_str = base64.b64encode(auth_str.encode()).decode()
    response = requests.post(
        SPOTIFY_TOKEN_URL,
        data={"grant_type": "authorization_code", "code": code, "redirect_uri": SPOTIFY_REDIRECT_URI},
        headers={"Authorization": f"Basic {b64_auth_str}"},
        timeout=10,
    )
    if response.status_code != 200:
        return JSONResponse({"error": "Failed to get token", "details": response.json()}, status_code=400)
    tokens = response.json()
    set_tokens(tokens)
    return {"tokens": tokens}

@app.get("/me")
def me():
    token = get_access_token()
    if not token:
        return JSONResponse({"error": "No token available. Please visit /login first."}, status_code=400)
    r = requests.get(SPOTIFY_ME_URL, headers={"Authorization": f"Bearer {token}"}, timeout=10)
    if r.status_code == 401:
        refresh_access_token()
        token = get_access_token()
        r = requests.get(SPOTIFY_ME_URL, headers={"Authorization": f"Bearer {token}"}, timeout=10)
    r.raise_for_status()
    return r.json()

# ----------------- Spotify Extras -----------------
@app.get("/spotify/genres")
def spotify_genres():
    """Return a fixed list of genres (since Spotify removed the API)."""
    return {"genres": STATIC_GENRES}

@app.get("/spotify/recommend")
def spotify_recommend(emotion: str = "neutral", limit: int = 6):
    """Recommend tracks based on emotion → genre mapping."""
    try:
        return recommend_for_emotion(emotion, limit=limit)
    except Exception as e:
        logger.exception("recommend error")
        return JSONResponse({"error": str(e)}, status_code=500)

@app.put("/play")
def play(track_uri: str = None):
    token = get_access_token()
    if not token:
        return JSONResponse({"error": "No token available. Please /login first."}, status_code=400)
    body = {"uris": [track_uri]} if track_uri else None
    r = _spotify_request("PUT", "/play", token, json=body)
    if r.status_code not in (200, 204):
        return JSONResponse({"error": "Failed to start playback", "details": r.json()}, status_code=r.status_code)
    return {"status": "playing", "track_uri": track_uri}

@app.put("/pause")
def pause():
    token = get_access_token()
    if not token:
        return JSONResponse({"error": "No token available. Please /login first."}, status_code=400)
    r = _spotify_request("PUT", "/pause", token)
    if r.status_code not in (200, 204):
        return JSONResponse({"error": "Failed to pause playback", "details": r.json()}, status_code=r.status_code)
    return {"status": "paused"}

@app.post("/predict-and-recommend")
def predict_and_recommend(req: PredictRequest):
    # 1) Predict emotion from the model
    if not req.image_b64:
        return JSONResponse({"error": "No image provided"}, status_code=422)

    try:
        pred = predict_emotion(req.image_b64)   # returns dict like {"emotion": "Happy", "confidence": 0.98, "all_probs": {...}}
    except Exception as e:
        logger.exception("prediction failed")
        return JSONResponse({"error": "Prediction failed", "details": str(e)}, status_code=500)

    # Normalize emotion key
    emotion = str(pred.get("emotion", "neutral")).lower()

    # 2) Try Spotify recommendations first (if Spotify is configured and works)
    sp_recs = []
    try:
        rec_resp = recommend_for_emotion(emotion, limit=6)  # your existing function
        # If the response contains tracks, use them
        if isinstance(rec_resp, dict) and rec_resp.get("tracks"):
            sp_recs = rec_resp.get("tracks", [])
    except Exception:
        logger.exception("spotify recommendation call failed")

    # 3) Fallback to local songs if Spotify returned nothing
    if sp_recs:
        recommendations = sp_recs
        source = "spotify"
    else:
        # Use local fallback songs (EMOTION_TO_SONGS keys are lowercase)
        recommendations = EMOTION_TO_SONGS.get(emotion, EMOTION_TO_SONGS.get("neutral", []))
        source = "local"

    # 4) Return combined result
    out = {
        "emotion": pred.get("emotion"),
        "confidence": pred.get("confidence"),
        "all_probs": pred.get("all_probs", {}),
        "recommendations": recommendations,
        "source": source
    }
    return out
