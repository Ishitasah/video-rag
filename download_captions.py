"""Download a caption track from the official YouTube API using Desktop OAuth."""

import argparse
import json
import os
from pathlib import Path
import re

from google.auth.transport.requests import AuthorizedSession
from google_auth_oauthlib.flow import InstalledAppFlow
from requests import HTTPError


PROJECT = Path(__file__).resolve().parent
DEFAULT_CLIENT = PROJECT / ".streamlit" / "youtube-oauth-client.json"
CAPTIONS_URL = "https://www.googleapis.com/youtube/v3/captions"
SCOPE = "https://www.googleapis.com/auth/youtube.force-ssl"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video_id", help="11-character YouTube video ID")
    parser.add_argument("language", nargs="?", default="hi", help="Caption language code")
    parser.add_argument("--client-file", type=Path, default=DEFAULT_CLIENT)
    args = parser.parse_args()

    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", args.video_id):
        parser.error("Use the 11-character video ID, such as the value after v= in the YouTube link.")
    if not re.fullmatch(r"[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})*", args.language):
        parser.error("Use a caption language code such as hi, en, or en-US.")

    try:
        config = json.loads(args.client_file.expanduser().read_text())
    except (OSError, ValueError):
        parser.exit(1, f"Cannot read OAuth client JSON at {args.client_file}.\n")
    if not isinstance(config, dict) or not config.get("installed"):
        parser.exit(1, "Download an OAuth client JSON with application type Desktop app.\n")

    credentials = InstalledAppFlow.from_client_config(config, [SCOPE]).run_local_server(port=0)
    try:
        with AuthorizedSession(credentials) as session:
            response = session.get(
                CAPTIONS_URL, params={"part": "snippet", "videoId": args.video_id}, timeout=20
            )
            response.raise_for_status()
            tracks = response.json().get("items", [])
            requested = args.language.casefold()
            exact = [track for track in tracks if track["snippet"]["language"].casefold() == requested]
            candidates = exact or [
                track for track in tracks
                if track["snippet"]["language"].casefold().split("-")[0] == requested
            ]
            if not candidates:
                available = sorted({track["snippet"]["language"] for track in tracks})
                parser.exit(1, f"No track for {args.language}. Available: {', '.join(available) or 'none'}.\n")
            track = min(candidates, key=lambda item: item["snippet"].get("trackKind") == "ASR")
            caption = session.get(
                CAPTIONS_URL + "/" + track["id"], params={"tfmt": "vtt"}, timeout=30
            )
            caption.raise_for_status()
    except HTTPError as error:
        status = error.response.status_code
        message = " Confirm that this YouTube account can edit the video's captions." if status == 403 else ""
        parser.exit(1, f"YouTube captions API returned HTTP {status}.{message}\n")

    if not caption.content.removeprefix(b"\xef\xbb\xbf").startswith(b"WEBVTT"):
        parser.exit(1, "The response was not a valid WebVTT file.\n")

    output_directory = PROJECT / ".data" / "official-captions"
    output_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    target = output_directory / f"{args.video_id}.{args.language}.vtt"
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as file:
        file.write(caption.content)
    print(f"Saved {target}")


if __name__ == "__main__":
    main()
