# backend/spotify_client.py
import os
import time
import base64
import requests
from dotenv import load_dotenv
from backend.spotify_auth import get_access_token, refresh_access_token, set_tokens

load_dotenv()
CLIENT_ID = os.getenv("SPOTIFY_CLIENT_ID")
CLIENT_SECRET = os.getenv("SPOTIFY_CLIENT_SECRET")
TOKEN_URL = "https://accounts.spotify.com/api/token"
RECOMMEND_URL = "https://api.spotify.com/v1/recommendations"

# tweak this mapping to your taste
EMOTION_TO_GENRES = {
    "happy": ["pop","dance","happy"],
    "sad": ["acoustic","piano","sad"],
    "angry": ["metal","hardcore","rock"],
    "neutral": ["indie","ambient","chill"],
    "surprise": ["electronic","dance","edm"],
    "fear": ["ambient","cinematic","dark"],
    "disgust": ["punk","grunge","alternative"]
}

def _get_client_token() -> str:
    auth = base64.b64encode(f"{CLIENT_ID}:{CLIENT_SECRET}".encode()).decode()
    r = requests.post(TOKEN_URL, headers={"Authorization": f"Basic {auth}"}, data={"grant_type":"client_credentials"}, timeout=10)
    r.raise_for_status()
    return r.json()["access_token"]

def _call_recommendations(token: str, genres: list[str], limit: int = 6):
    params = {"seed_genres": ",".join(genres[:5]), "limit": limit}
    headers = {"Authorization": f"Bearer {token}"}
    r = requests.get(RECOMMEND_URL, headers=headers, params=params, timeout=10)
    return r

def recommend_for_emotion(emotion: str, limit: int = 6):
    emotion = (emotion or "neutral").lower()
    genres = EMOTION_TO_GENRES.get(emotion, EMOTION_TO_GENRES["neutral"])

    # try user token first (if user completed /login)
    token = get_access_token()
    if token:
        r = _call_recommendations(token, genres, limit)
        if r.status_code == 401:  # token expired -> try refresh
            try:
                refresh_access_token()
                token = get_access_token()
                r = _call_recommendations(token, genres, limit)
            except Exception:
                # fallback to client credentials
                token = _get_client_token()
                r = _call_recommendations(token, genres, limit)
        r.raise_for_status()
        data = r.json()
    else:
        # fallback to client credentials if no user token
        token = _get_client_token()
        r = _call_recommendations(token, genres, limit)
        r.raise_for_status()
        data = r.json()

    tracks = []
    for t in data.get("tracks", []):
        tracks.append({
            "id": t.get("id"),
            "name": t.get("name"),
            "artists": [a["name"] for a in t.get("artists", [])],
            "preview_url": t.get("preview_url"),
            "spotify_url": t.get("external_urls", {}).get("spotify"),
            "album": {
                "name": t.get("album", {}).get("name"),
                "images": t.get("album", {}).get("images", []),
            }
        })
    return {"emotion": emotion, "genres": genres, "tracks": tracks}
