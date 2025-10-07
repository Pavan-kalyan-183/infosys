# backend/spotify_auth.py
import os
import requests
import base64
from dotenv import load_dotenv

load_dotenv()

CLIENT_ID = os.getenv("SPOTIFY_CLIENT_ID")
CLIENT_SECRET = os.getenv("SPOTIFY_CLIENT_SECRET")
TOKEN_URL = "https://accounts.spotify.com/api/token"

_tokens: dict | None = None

def set_tokens(tokens: dict):
    global _tokens
    _tokens = tokens

def get_tokens() -> dict | None:
    return _tokens

def get_access_token() -> str | None:
    if _tokens:
        return _tokens.get("access_token")
    return None

def get_refresh_token() -> str | None:
    if _tokens:
        return _tokens.get("refresh_token")
    return None

def refresh_access_token() -> dict:
    """
    Uses refresh_token to get a new access token; updates and returns tokens.
    """
    refresh_token = get_refresh_token()
    if not refresh_token:
        raise RuntimeError("No refresh token available; user must login again.")

    auth = base64.b64encode(f"{CLIENT_ID}:{CLIENT_SECRET}".encode()).decode()
    resp = requests.post(
        TOKEN_URL,
        headers={"Authorization": f"Basic {auth}"},
        data={"grant_type": "refresh_token", "refresh_token": refresh_token},
        timeout=10,
    )
    resp.raise_for_status()
    new = resp.json()
    # tokens from refresh may only include access_token and expires_in
    # preserve refresh_token if not provided
    if "refresh_token" not in new and _tokens and "refresh_token" in _tokens:
        new["refresh_token"] = _tokens["refresh_token"]
    set_tokens(new)
    return new
