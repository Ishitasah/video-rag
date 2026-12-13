# Video RAG · Chat with Lecture

Paste a YouTube lecture link, import its existing captions, and ask questions about the lecture. The app saves timestamped transcript parts and searchable excerpts in Firestore. Each chat turn retrieves up to five excerpts from the selected lecture and uses them to answer, explain, summarize, or generate practice questions. The UI shows the excerpts passed to the answer stage and marks the ones cited in the response.

[Open the Streamlit app](https://lecture-rag-ishi.streamlit.app/)

## Stack and source files

| Component | Role | Source |
| --- | --- | --- |
| Python 3.11+ | Application runtime. The retained MP4 helper uses `hashlib.file_digest`, available from Python 3.11. | [app.py](app.py), [ingest.py](ingest.py) |
| Streamlit | Dashboard, import progress, chat bubbles, animated source previews, expandable citations, server-side session state. The same entry point runs on localhost and Streamlit Community Cloud. | [app.py](app.py) |
| Supadata and Requests | Server-side HTTPS request for existing YouTube captions with timestamps. | [youtube.py](youtube.py) |
| Firebase Admin SDK and Cloud Firestore | Service-account authentication, lecture library, transcript parts, and embedding documents. | [storage.py](storage.py) |
| OpenAI Python SDK and Embeddings API | `client.embeddings.create()` with `text-embedding-3-small`, 512 dimensions, and float encoding. Used for both excerpts and search queries. | [rag.py](rag.py) |
| OpenAI Responses API | `client.responses.create()` for the lecture overview, search-query rewriting, and structured answers. The configured default model ID is `gpt-6-luna`; override it with `RAG_ANSWER_MODEL` if your API account requires another compatible model. | [app.py](app.py), [rag.py](rag.py) |
| tiktoken | `cl100k_base` token counting when constructing Unicode-safe chunks. | [rag.py](rag.py) |
| NumPy and scikit-learn | Vector validation, cosine similarity, lecture coverage, and maximal marginal relevance (MMR) in the app process. | [rag.py](rag.py) |
| FFmpeg, FFprobe, and Python `wave` | Retained local MP4 ingestion helper. The current dashboard imports from a YouTube URL. | [ingest.py](ingest.py), [packages.txt](packages.txt) |

Python dependencies are listed in [requirements.txt](requirements.txt). GitHub holds the source. Streamlit Community Cloud runs `app.py` from `main`.

## Run locally

Create a Firestore database in a Firebase project and obtain server credentials for that project. Put the service-account JSON at `.streamlit/firebase-service-account.json`, or supply its contents through `FIREBASE_SERVICE_ACCOUNT_JSON`. Use a Supadata key for captions and an OpenAI key with access to the embeddings and answer models.

```bash
git clone https://github.com/Ishitasah/video-rag.git
cd video-rag
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p .streamlit
```

Create `.streamlit/secrets.toml` with your own values. Keep credentials in local ignored files or Streamlit Secrets. The examples below contain placeholders.

```toml
OPENAI_API_KEY = "your_openai_key"
SUPADATA_API_KEY = "your_supadata_key"
# Optional override:
# RAG_ANSWER_MODEL = "your_responses_model_id"
```

```bash
python -m streamlit run app.py
```

For Streamlit Community Cloud, deploy `Ishitasah/video-rag` from branch `main` with entry point `app.py`. Add the same top-level API key settings in **Manage app → Settings → Secrets**. Add the complete Firebase service-account JSON as a string, for example `FIREBASE_SERVICE_ACCOUNT_JSON = '''{"...":"..."}'''`, replacing the placeholder with the actual JSON. The triple single quotes preserve JSON escapes such as the private key's newline sequences. A credentials-file path on your laptop is local to that machine.

At startup, `setting()` reads Streamlit Secrets first and then checks environment variables. `connect_firebase()` is cached with `st.cache_resource`. `FirebaseLibrary.__init__()` initializes the Firebase Admin SDK using the supplied JSON string or a certificate file, which can be overridden with `FIREBASE_CREDENTIALS_FILE`. `openai_client()` initializes the OpenAI client with a 75-second timeout.

## 1. Import a lecture

1. **Submit the dashboard form.** `app.dashboard()` accepts a YouTube URL, an optional display name, and a caption language such as `en` or `hi`. It calls `youtube.import_lecture()` and displays the importer’s progress using `st.status`.
2. **Validate the URL and check Firestore.** `youtube.youtube_id()` accepts supported YouTube watch, short, live, embed, and `youtu.be` URLs and extracts an 11-character video ID. The importer lowercases and validates the two- or three-letter language code. It uses `youtube-{video_id}-{language}` as the document ID, so the same video in different caption languages has separate records. A `ready` record returns its original saved title immediately and skips the Supadata request and index build.
3. **Fetch timed captions.** `youtube.fetch_parts()` calls `GET https://api.supadata.ai/v1/transcript` with a canonical YouTube URL, `lang`, `text=false`, and `mode=native`. The key is sent in the `x-api-key` header. The initial connection and read timeouts are 5 and 25 seconds. For HTTP 202, the code polls `GET /v1/transcript/{jobId}` up to 15 times with a two-second pause before each poll and separate network timeouts. Native mode uses existing captions, including YouTube-generated caption tracks when available. Captionless videos stop at import. The YouTube URL workflow uses no YouTube Data API credentials, downloads no MP4, and starts no AI speech-to-text job.
4. **Normalize and group cues.** `fetch_parts()` expects a list of caption cues and a returned language matching the requested base code, so `en-US` can satisfy `en`. It skips malformed cues, normalizes whitespace, converts milliseconds to seconds, sorts the cues, and groups them by `floor(start_s / 60)`. It stores each nonempty part's first cue start, latest cue end, concatenated text, and language. A part can cross a minute boundary because the code keeps each cue intact. Empty minutes produce no part. The current YouTube importer has no hardcoded two-hour or three-excerpt cap.
5. **Build the index and publish the lecture.** `rag.ensure_index()` saves the search index first. Then `FirebaseLibrary.save_part()` writes each transcript part by sequential ordinal and `save_lecture()` writes the top-level record with `status=ready`. The saved duration is the latest caption end time. These are separate writes, with the ready record published last. The dashboard opens a fresh chat via `open_chat()` and calls `st.rerun()`. Clicking a saved lecture also starts a fresh chat.

### Caption and import errors

`youtube.transcript_response()` maps HTTP 206 to captions unavailable, 401/403 to access denied, 402 to exhausted credits, and 429 to rate limiting. The importer also reports a missing key, wrong caption language, empty captions, and pending or failed jobs. The dashboard displays descriptive validation errors and caught network, OpenAI, or Firestore error types. A saved lecture may open from the shared Firestore database even if the hosted app lacks the Supadata key. To test fresh imports on the hosted service, use a captioned video and language combination absent from the library.

## 2. Chunk, embed, and store

A **caption cue** is one timed item returned by Supadata. A **transcript part** groups cues that begin in the same minute. A **search excerpt** is a substring of one transcript part, indexed independently.

- `rag.index_id()` hashes sorted JSON containing the ordered transcript parts, the `unicode-word-v2` chunking version, embedding model, vector dimensions, and chunk parameters. Transcript or algorithm changes can produce a new index key. A single part is hashed directly and multiple parts are hashed as a list.
- `rag.chunk_transcript()` collapses whitespace and slices the original Unicode string at whole-word boundaries. It targets at most 220 tokens per excerpt, prefers punctuation near the end when possible, and retains up to 30 tokens of word-aligned overlap. This preserves Hindi text and avoids token-by-token decoding artifacts. Each excerpt inherits its part’s time bounds, so the displayed range is approximate and multiple excerpts can share it.
- `rag.embed()` sends the excerpt text to the OpenAI Embeddings API in batches of up to 64 excerpts. It restores API row order and verifies response coverage, matrix shape, finite values, and nonzero norms. The server sends text to OpenAI and stores the returned vectors alongside their excerpts.
- `FirebaseLibrary.save_index()` writes up to 20 chunk documents per Firestore batch. It splits a batch recursively if Firestore reports that the transaction is too big. After the chunk writes finish, it publishes an index manifest. `load_index()` checks the manifest’s chunk count and returns documents ordered by `position`. `ensure_index()` reuses the saved index whenever its key matches, or builds it when the manifest is absent.

### Firestore layout

| Document | Fields |
| --- | --- |
| `videos/{lecture_id}` | `filename` (display title), `video_storage`, `youtube_video_id` for a YouTube lecture, `duration_s`, `part_count`, `status`, `updated_at` |
| `videos/{lecture_id}/parts/{ordinal}` | Zero-padded ordinal such as `0000`; YouTube parts contain `start_s`, `end_s`, `text`, `language` |
| `videos/{lecture_id}/indexes/{index_id}` | Manifest with `chunk_count`, `model`, and `dimensions` |
| `videos/{lecture_id}/indexes/{index_id}/chunks/{ordinal}` | `position`, `text`, `start_s`, `end_s`, and `embedding` |

`FirebaseLibrary.saved_lectures()` orders entries by descending `updated_at`. Firestore acts as persistence. Cosine and MMR run in Python on the selected lecture’s vectors.

## 3. Ask a question and retrieve evidence

1. **Load the saved lecture.** `app.chat()` displays the current session's messages and accepts a question up to 1,000 characters. On submission it reads Firestore metadata, orders transcript parts by their expected ordinals, checks the part count, and calls `ensure_index()` to load or build the index.
2. **Infer the lecture topic once per lecture per session.** `rag.lecture_context()` selects up to 12 samples using `coverage_positions()`. That function sorts excerpts by start time, divides the ordered list into groups of similar excerpt count, and picks a vector representative from each group. The model receives sample text and start times and produces a brief English topic and keyword overview. The overview is cached in `st.session_state`. If this optional OpenAI call fails, the app continues with indexed captions.
3. **Choose and rewrite the search query.** `rag.is_broad_request()` recognizes patterns for summaries, notes, quizzes, and similar requests. `rag.prepare_query()` uses the inferred topic directly for a broad request when a usable topic is available. Otherwise it sends the current question, lecture language, topic, and up to three recent question/answer pairs to the Responses API. Prior answers are truncated to 800 characters each. The prompt asks for pronoun resolution, expansion of acronyms into likely spoken terms, preserved formulas, and keywords matching the caption language, including Hindi equivalents or transliterations when relevant. On a completed nonempty rewrite, the app embeds the original question and rewrite together as one string. On an empty or incomplete rewrite it embeds the original question.
4. **Score candidates.** `rag.search()` uses scikit-learn cosine similarity between the query vector and every excerpt vector of the selected lecture. For a focused question it takes the 20 most similar candidates, picks the highest-ranked excerpt first, and adds up to four using MMR. For each candidate, its score is `0.7 × query similarity − 0.3 × max similarity to any already-selected excerpt`. For broad requests, the app instead picks from up to five time-ordered groups, scoring representatives with 40% group-centroid similarity and 60% query similarity. There is no fixed cosine threshold.
5. **Handle language-only follow-ups.** After fresh retrieval, `rag.keep_restatement_sources()` can merge excerpts cited in the preceding answer with the newly retrieved ones, deduplicating by excerpt number and keeping up to five. The app previews each selected excerpt with its time range and a short snippet while the answer stage runs.

## 4. Generate the answer and render citations

`rag.answer_question()` normally makes one OpenAI Responses API call with `store=False`, a maximum of 1,800 output tokens, and a strict JSON schema named `lecture_answer`. The request supplies the question, target language, quiz flag, inferred lecture overview, recent turns, and the selected excerpt text labeled `S1` through `S5` as available. It uses up to three preceding turns, or one longer preceding answer for a recognized translation request. The excerpt objects sent for answering contain IDs and text. The app retains timestamp metadata separately for playback links. A same-language restatement can reuse the preceding answer and remap its citations without another answer-generation call.

An explicit English or Hindi request sets the response language. Otherwise, the app uses Hindi for questions containing Devanagari and English for other questions. The prompt tells the model to treat captions, user text, and past turns as data. It directs the model to use lecture evidence for claims about the speaker, give general background for related concepts when evidence is weak, ask for clarification on vague follow-ups, and make quizzes self-contained. The quiz default is three to five questions with a separate answer key.

| JSON field | Meaning |
| --- | --- |
| `status` | `answered` for evidence-grounded responses, `supplemented` for evidence plus general background, `general_knowledge` for related background alone, `clarification` for a follow-up question, or `insufficient_evidence` when a request cannot be verified or is unrelated |
| `answer` | Plain-text answer, questions, or clarification |
| `answer_key` | Separate solutions for quiz responses |
| `source_ids` | IDs of the supplied excerpts cited by the model |

The code checks that the response completed, validates citation IDs for grounded responses, deduplicates them, and checks for a nonempty answer and required quiz key. It appends citation markers and shows the message with `app.show_answer()`. **Excerpts Used** lists the full selected source text, the cosine similarity or carried-source label, a citation indicator, and a YouTube link that seeks to the excerpt’s start. Similarity measures query relevance. It cannot establish whether a statement is true or whether a citation actually supports the claim. The code validates ID membership, while judging support is part of the model’s task.

For **“Where exactly did the teacher explain ASTC?”**, the rewrite can expand the mnemonic and include spoken variants for matching. The answer instructions require evidence for the speaker attribution and discourage invented timestamps. The answer model receives no source time fields, so the citation cards are the reliable way to jump to the retrieved ranges. The current implementation preserves minute-part bounds and cannot reliably locate the exact second of a spoken phrase.

## State, costs, and retained MP4 helper

- **Browser session:** The selected lecture, displayed chat messages, and topic cache live in Streamlit’s server-side session state. Chat history is never written to Firestore. Reopening a lecture resets the chat messages. The server still sends the relevant text and bounded history to OpenAI for the current request.
- **Shared database:** Local and hosted apps share the saved library when configured for the same Firestore project. The app has no per-user library isolation or in-app authentication. Anyone who can access the deployment can use its shared library and trigger server-side API calls.
- **API usage:** A fresh import calls Supadata for existing captions, OpenAI for any missing excerpt embeddings, and Firestore for persistence. A chat turn uses the stored captions and index plus a query embedding, usually a query rewrite and an answer call, and an optional initial overview call. It makes no Supadata request. The entire lecture is never passed into the per-turn answer prompt.
- **Retained local MP4 path:** `ingest.ingest_lecture()` is a callable helper outside the current dashboard flow. It probes the first audio track and enforces a two-hour limit, saves the MP4 under `.data/videos/{sha256}/original.mp4` via `FirebaseLibrary.save_video()`, and runs FFmpeg to extract 60-second 16 kHz mono PCM WAV intervals. It reuses previously saved version-1 intervals and calls `client.audio.transcriptions.create()` with the transcription model supplied by its caller. After saving the transcript, it uses the same indexing and Firestore publication functions. This is the code path that performs speech-to-text.
