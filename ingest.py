"""Save and index a lecture in bounded, independently saved audio intervals."""

import json
import math
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import wave

import rag


WINDOW_SECONDS = 60
MAX_SECONDS = 2 * 60 * 60


def ingest_lecture(upload, library, client, model, progress):
    progress("Checking the video")
    with TemporaryDirectory() as directory:
        source = Path(directory) / "lecture.mp4"
        audio = Path(directory) / "interval.wav"
        upload.seek(0)
        with source.open("wb") as destination:
            shutil.copyfileobj(upload, destination)
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
             "stream=index:format=duration", "-of", "json", str(source)],
            check=True, capture_output=True, timeout=30,
        )
        media = json.loads(probe.stdout)
        if not media.get("streams"):
            raise ValueError("Choose a video with an audio track.")
        duration = float(media.get("format", {}).get("duration") or 0)
        if not math.isfinite(duration) or not 0 < duration <= MAX_SECONDS:
            raise ValueError("Choose a video with a readable duration of up to 2 hours.")

        progress("Saving the MP4 on this Mac")
        video_id = library.save_video(source)
        saved = library.parts(video_id)
        parts = []
        count = math.ceil(duration / WINDOW_SECONDS)
        for number in range(count):
            start = number * WINDOW_SECONDS
            end = min(start + WINDOW_SECONDS, duration)
            previous = saved.get(f"{number:04d}")
            if previous and previous.get("window_version") == 1:
                parts.append(previous)
                progress(f"Reused transcript interval {number + 1} of {count}")
                continue

            progress(f"Extracting audio · interval {number + 1} of {count}")
            subprocess.run(
                ["ffmpeg", "-y", "-nostdin", "-loglevel", "error", "-ss", str(start),
                 "-i", str(source), "-t", str(end - start), "-map", "0:a:0",
                 "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(audio)],
                check=True, capture_output=True, timeout=90,
            )
            with wave.open(str(audio), "rb") as clip:
                has_audio = clip.getnframes() > 0
            text = ""
            if has_audio:
                progress(f"Transcribing · interval {number + 1} of {count}")
                with audio.open("rb") as clip:
                    text = client.audio.transcriptions.create(model=model, file=clip).text.strip()
            part = {"start_s": start, "end_s": end, "text": text, "model": model, "window_version": 1}
            library.save_part(video_id, number, part)
            parts.append(part)

        progress("Building the search index in Firestore")
        rag.ensure_index(library, client, video_id, parts)
        library.save_lecture(video_id, upload.name, duration, count)
        return video_id
