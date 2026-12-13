"""Server-side storage for uploaded videos and transcript intervals."""

from hashlib import file_digest
import json
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile

import firebase_admin
from firebase_admin import credentials, firestore
from google.api_core.exceptions import InvalidArgument


class FirebaseLibrary:
    def __init__(self, credentials_file: str, video_directory: Path, *, service_account_json: str = ""):
        self.video_directory = video_directory
        source = json.loads(service_account_json) if service_account_json else str(Path(credentials_file).expanduser())
        credential = credentials.Certificate(source)
        app = firebase_admin.initialize_app(credential)
        try:
            self.db = firestore.client(app)
        except Exception:
            firebase_admin.delete_app(app)
            raise

    def save_video(self, path: Path) -> str:
        with path.open("rb") as file:
            video_id = file_digest(file, "sha256").hexdigest()
        destination = self.video_directory / video_id / "original.mp4"
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            staged = None
            try:
                with NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
                    staged = Path(temporary.name)
                    with path.open("rb") as source:
                        copyfileobj(source, temporary)
                staged.replace(destination)
            finally:
                if staged is not None:
                    staged.unlink(missing_ok=True)
        return video_id

    def lecture(self, video_id: str):
        return self.db.collection("videos").document(video_id)

    def parts(self, video_id: str):
        return {
            doc.id: doc.to_dict()
            for doc in self.lecture(video_id).collection("parts").stream(timeout=20)
        }

    def save_part(self, video_id: str, number: int, part: dict):
        self.lecture(video_id).collection("parts").document(f"{number:04d}").set(part, timeout=15)

    def save_lecture(self, video_id: str, filename: str, duration: float, part_count: int, *, youtube_video_id: str | None = None):
        self.lecture(video_id).set({
            "filename": filename,
            "video_storage": "youtube" if youtube_video_id else "local",
            **({"youtube_video_id": youtube_video_id} if youtube_video_id else {}),
            "duration_s": duration,
            "part_count": part_count,
            "status": "ready",
            "updated_at": firestore.SERVER_TIMESTAMP,
        }, merge=True, timeout=15)

    def saved_lectures(self):
        query = self.db.collection("videos").order_by("updated_at", direction="DESCENDING")
        return {video.id: video.to_dict()["filename"] for video in query.stream(timeout=30)}

    def load_index(self, video_id: str, index_id: str):
        index = self.db.collection("videos").document(video_id).collection("indexes").document(index_id)
        manifest = index.get(timeout=15).to_dict()
        if manifest is None:
            return None
        chunks = [doc.to_dict() for doc in index.collection("chunks").stream(timeout=15)]
        if len(chunks) != manifest["chunk_count"]:
            raise ValueError("The saved index is incomplete.")
        return sorted(chunks, key=lambda chunk: chunk["position"])

    def save_index(self, video_id: str, index_id: str, chunks: list[dict], model: str, dimensions: int):
        index = self.db.collection("videos").document(video_id).collection("indexes").document(index_id)
        def write_chunks(start: int, end: int):
            batch = self.db.batch()
            for position in range(start, end):
                chunk = chunks[position]
                batch.set(index.collection("chunks").document(f"{position:04d}"), {**chunk, "position": position})
            try:
                batch.commit(timeout=30)
            except InvalidArgument as error:
                if end - start <= 1 or "transaction too big" not in str(error).lower():
                    raise
                middle = (start + end) // 2
                write_chunks(start, middle)
                write_chunks(middle, end)

        # Firestore counts index updates toward the transaction size.
        batch_size = 20
        for start in range(0, len(chunks), batch_size):
            write_chunks(start, min(start + batch_size, len(chunks)))
        index.set({"chunk_count": len(chunks), "model": model, "dimensions": dimensions}, timeout=15)
