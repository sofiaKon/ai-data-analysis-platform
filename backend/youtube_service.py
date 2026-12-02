import os
import re
from urllib.parse import parse_qs, urlparse

import requests
from dotenv import load_dotenv

load_dotenv()


def extract_video_id(value: str) -> str:
    value = value.strip()
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", value):
        return value
    url = urlparse(value)
    host = (url.hostname or "").lower()
    if host in {"youtu.be", "www.youtu.be"}:
        candidate = url.path.strip("/").split("/")[0]
    elif host in {"youtube.com", "www.youtube.com", "m.youtube.com"}:
        parts = url.path.strip("/").split("/")
        candidate = parse_qs(url.query).get("v", [""])[0] if url.path == "/watch" else (parts[1] if len(parts) == 2 and parts[0] in {"shorts", "live", "embed"} else "")
    else:
        candidate = ""
    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", candidate):
        raise ValueError("Provide a valid YouTube video URL or 11-character video ID")
    return candidate


def fetch_comments(video_id: str, limit: int = 20) -> list[dict]:
    api_key = os.getenv("YOUTUBE_API_KEY")
    if not api_key:
        raise RuntimeError("YOUTUBE_API_KEY is not configured")
    comments = []
    token = None
    while len(comments) < limit:
        params = {
            "part": "snippet", "videoId": video_id, "key": api_key,
            "maxResults": min(100, limit - len(comments)), "order": "time",
            "textFormat": "plainText",
        }
        if token:
            params["pageToken"] = token
        response = requests.get("https://www.googleapis.com/youtube/v3/commentThreads", params=params, timeout=20)
        if not response.ok:
            try:
                detail = response.json().get("error", {}).get("message", "YouTube API error")
            except ValueError:
                detail = "YouTube API error"
            raise RuntimeError(f"YouTube API ({response.status_code}): {detail}")
        payload = response.json()
        for item in payload.get("items", []):
            top = item["snippet"]["topLevelComment"]
            snippet = top["snippet"]
            comments.append({
                "comment_id": "yt-" + top["id"],
                "post_id": video_id,
                "author": snippet.get("authorDisplayName", "Unknown"),
                "content": snippet.get("textDisplay", ""),
                "platform": "youtube",
            })
        token = payload.get("nextPageToken")
        if not token:
            break
    return comments[:limit]
