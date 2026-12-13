"""Import existing timed YouTube captions into the lecture index."""

import math
import re
import time
from urllib.parse import parse_qs, quote, urlsplit

from requests import Session

import rag


VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{11}")
HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"}


SUPADATA_URL = "https://api.supadata.ai/v1/transcript"


def youtube_id(link: str) -> str:
    url = urlsplit(link.strip())
    parts = url.path.strip("/").split("/")
    candidate = ""
    if url.scheme in {"http", "https"} and not url.username and not url.password:
        if url.hostname == "youtu.be" and len(parts) == 1:
            candidate = parts[0]
        elif url.hostname in HOSTS:
            if url.path == "/watch":
                candidate = parse_qs(url.query).get("v", [""])[0]
            elif len(parts) == 2 and parts[0] in {"shorts", "live", "embed"}:
                candidate = parts[1]
    if not VIDEO_ID.fullmatch(candidate):
        raise ValueError("Enter a YouTube video link, such as https://www.youtube.com/watch?v=VIDEO_ID.")
    return candidate


def transcript_response(response):
    if response.status_code == 206:
        raise ValueError("No captions are available for this video. AI transcription is disabled.")
    if response.status_code in {401, 403}:
        raise ValueError("Supadata denied access. Check your SUPADATA_API_KEY and video visibility.")
    if response.status_code == 402:
        raise ValueError("The Supadata credit balance is exhausted.")
    if response.status_code == 429:
        raise ValueError("Supadata rate-limited the request. Wait a moment and try again.")
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError("Supadata returned an invalid transcript response.")
    return payload


def fetch_parts(video: str, language: str, api_key: str | None) -> list[dict]:
    if not api_key or not api_key.strip():
        raise ValueError("Set SUPADATA_API_KEY in Streamlit Secrets to import a new lecture.")
    with Session() as session:
        session.headers["x-api-key"] = api_key.strip()
        response = session.get(
            SUPADATA_URL,
            params={
                "url": f"https://www.youtube.com/watch?v={video}",
                "lang": language,
                "text": "false",
                "mode": "native",
            },
            timeout=(5, 25),
            allow_redirects=False,
        )
        payload = transcript_response(response)
        if response.status_code == 202:
            job_id = payload.get("jobId")
            if not isinstance(job_id, str) or not job_id:
                raise ValueError("Supadata returned a caption job without an ID.")
            job_url = f"{SUPADATA_URL}/{quote(job_id, safe='')}"
            for _ in range(15):
                time.sleep(2)
                payload = transcript_response(session.get(job_url, timeout=(5, 10), allow_redirects=False))
                if payload.get("status") == "completed":
                    payload = payload.get("result", payload)
                    break
                if payload.get("status") == "failed":
                    raise ValueError("The Supadata caption job failed.")
            else:
                raise ValueError("The Supadata caption job is still pending.")

    if not isinstance(payload, dict) or not isinstance(payload.get("content"), list):
        raise ValueError("Supadata did not return timestamped captions.")
    actual_language = payload.get("lang")
    if not payload["content"]:
        raise ValueError("Supadata returned no usable captions.")
    if not isinstance(actual_language, str) or actual_language.lower().split("-")[0] != language:
        raise ValueError(f"Supadata returned {actual_language or 'an unknown language'} instead of {language}.")
    segments = []
    for segment in payload["content"]:
        if not isinstance(segment, dict) or not isinstance(segment.get("text"), str):
            continue
        offset, duration = segment.get("offset"), segment.get("duration")
        if not all(isinstance(value, (int, float)) and math.isfinite(value) and value >= 0
                   for value in (offset, duration)):
            continue
        segments.append((offset / 1000, duration / 1000, segment["text"]))

    windows = {}
    for start, duration, raw_text in sorted(segments):
        text = " ".join(raw_text.split())
        if not text:
            continue
        end = start + duration
        number = int(start // 60)
        part = windows.setdefault(number, {
            "start_s": start, "end_s": end, "lines": [], "language": actual_language
        })
        part["end_s"] = max(part["end_s"], end)
        part["lines"].append(text)

    parts = []
    for part in windows.values():
        lines = part.pop("lines")
        parts.append({**part, "text": " ".join(lines)})
    if not parts:
        raise ValueError("This video has no usable captions.")
    return parts


def import_lecture(link, name, language, library, client, progress, *, api_key=None):
    video = youtube_id(link)
    language = language.strip().lower()
    if not re.fullmatch(r"[a-z]{2,3}", language):
        raise ValueError("Enter a caption language code such as en or hi.")
    video_id = f"youtube-{video}-{language}"
    existing = library.lecture(video_id).get(timeout=15).to_dict()
    if existing and existing.get("status") == "ready":
        return video_id, existing["filename"]

    progress("Fetching existing captions from Supadata")
    parts = fetch_parts(video, language, api_key)
    progress("Building the lecture search index")
    rag.ensure_index(library, client, video_id, parts)
    name = name.strip() or f"YouTube · {video}"
    # Publish the library entry only after every transcript part is saved.
    progress("Saving the lecture")
    for number, part in enumerate(parts):
        library.save_part(video_id, number, part)
    library.save_lecture(video_id, name, max(part["end_s"] for part in parts), len(parts), youtube_video_id=video)
    return video_id, name
