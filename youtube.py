"""Import existing timed YouTube captions into the lecture index."""

import math
import re
from urllib.parse import parse_qs, urlsplit

from requests import Session
from youtube_transcript_api import YouTubeTranscriptApi, YouTubeTranscriptApiException

import rag


VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{11}")
HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"}


class CaptionSession(Session):
    def request(self, *args, **kwargs):
        kwargs.setdefault("timeout", 15)
        return super().request(*args, **kwargs)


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


def fetch_parts(video: str, language: str) -> list[dict]:
    with CaptionSession() as session:
        tracks = YouTubeTranscriptApi(http_client=session).list(video)
        options = [track for track in tracks if track.language_code.lower().split("-")[0] == language]
        if not options:
            available = ", ".join(sorted({track.language_code for track in tracks}))
            raise ValueError(f"No {language} captions are available. Available tracks: {available or 'none'}.")
        track = min(options, key=lambda item: (item.is_generated, item.language_code.lower() != language))
        segments = track.fetch()

    windows = {}
    for segment in sorted(segments, key=lambda segment: segment.start):
        start, duration = segment.start, segment.duration
        text = " ".join(segment.text.split())
        if not text or not math.isfinite(start) or not math.isfinite(duration) or start < 0 or duration < 0:
            continue
        end = start + duration
        number = int(start // 60)
        part = windows.setdefault(number, {
            "start_s": start, "end_s": end, "lines": [], "language": track.language_code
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


def import_lecture(link, name, language, library, client, progress):
    video = youtube_id(link)
    language = language.strip().lower()
    if not re.fullmatch(r"[a-z]{2,3}", language):
        raise ValueError("Enter a caption language code such as en or hi.")
    video_id = f"youtube-{video}-{language}"
    existing = library.lecture(video_id).get(timeout=15).to_dict()
    if existing and existing.get("status") == "ready":
        return video_id, existing["filename"]

    progress("Fetching YouTube captions")
    try:
        parts = fetch_parts(video, language)
    except YouTubeTranscriptApiException as error:
        raise ValueError(f"Could not fetch captions for this video ({type(error).__name__}).") from error
    progress("Building the lecture search index")
    rag.ensure_index(library, client, video_id, parts)
    name = name.strip() or f"YouTube · {video}"
    # Publish the library entry only after every transcript part is saved.
    progress("Saving the lecture")
    for number, part in enumerate(parts):
        library.save_part(video_id, number, part)
    library.save_lecture(video_id, name, max(part["end_s"] for part in parts), len(parts), youtube_video_id=video)
    return video_id, name
