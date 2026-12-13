"""Local lecture dashboard and retrieval-augmented chat."""

from html import escape
import os
import textwrap
from pathlib import Path

import streamlit as st
from google.api_core.exceptions import GoogleAPIError
from openai import OpenAI, OpenAIError
from streamlit.errors import StreamlitSecretNotFoundError

from requests import RequestException
from youtube import import_lecture
import rag
from storage import FirebaseLibrary


PROJECT = Path(__file__).resolve().parent
ANSWER_MODEL = "gpt-6-luna"

st.set_page_config(page_title="Video Q&A", layout="centered")
st.html("""
<style>
[data-testid="stMainBlockContainer"] { max-width: 52rem; padding-top: 2.4rem; }
.lecture-bubble { border-radius: 1.15rem; margin: .2rem 0 .45rem;
    padding: .72rem 1rem; line-height: 1.55; white-space: pre-wrap; overflow-wrap: anywhere;
    color: var(--text-color); width: fit-content; max-width: 87%; }
.lecture-question { margin-left: auto; background: color-mix(in srgb, #23ae85 23%, var(--background-color)); }
.lecture-answer { background: var(--secondary-background-color); }
.source-preview { border-left: 2px solid #23ae85; padding-left: .65rem; margin: .35rem 0; }
@keyframes lecture-reveal { from { opacity: 0; transform: translateY(5px); } to { opacity: 1; transform: none; } }
.source-preview { animation: lecture-reveal .28s ease-out both; }
@media (prefers-reduced-motion: reduce) { .source-preview { animation: none; } }
</style>
""")


@st.cache_resource
def connect_firebase(credentials_file: str, service_account_json: str):
    return FirebaseLibrary(
        credentials_file, PROJECT / ".data" / "videos", service_account_json=service_account_json
    )


def setting(name: str):
    try:
        return st.secrets.get(name) or os.getenv(name)
    except StreamlitSecretNotFoundError:
        return os.getenv(name)


def openai_client():
    key = setting("OPENAI_API_KEY")
    if not key:
        raise ValueError("Set OPENAI_API_KEY in .streamlit/secrets.toml.")
    return OpenAI(api_key=key, timeout=75)


def open_chat(video_id, name):
    st.session_state["lecture"] = (video_id, name)
    st.session_state["messages"] = []


def timestamp(seconds):
    minutes, seconds = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:02d}:{seconds:02d}"


def source_title(source):
    return f"Excerpt {source['number']} · {timestamp(source['start_s'])}–{timestamp(source['end_s'])}"


def show_bubble(text, role):
    st.html(f'<div class="lecture-bubble lecture-{role}">{escape(text)}</div>')


def show_answer(message):
    show_bubble(message["answer"], "answer")
    if message.get("grounding") == "general_knowledge":
        st.caption("General background · No lecture citation")
    elif message.get("grounding") == "supplemented":
        st.caption("Lecture sources and general background")
    if message["sources"]:
        with st.expander("Excerpts Used"):
            st.caption("All excerpts sent to the model, in retrieval order. Similarity measures relevance to your question.")
            for number, source in enumerate(message["sources"], 1):
                citation = f"S{number}"
                cited = " · Cited in answer" if citation in message["source_ids"] else ""
                with st.container(border=True):
                    st.text(f"{citation} · {source_title(source)}")
                    similarity = source["similarity"]
                    score = f"Similarity {similarity:.3f}" if similarity is not None else "Carried from previous answer"
                    reason = source.get("reason")
                    st.caption(f"{reason + ' · ' if reason else ''}{score}{cited}")
                    st.write(source["text"])
                    if video := message.get("youtube_video_id"):
                        url = f"https://www.youtube.com/watch?v={video}&t={int(source['start_s'])}s"
                        st.link_button("Open at timestamp", url)


def dashboard(library):
    st.title("Lecture library")
    with st.form("youtube-import"):
        link = st.text_input("YouTube lecture link", placeholder="https://www.youtube.com/watch?v=…")
        name = st.text_input("Lecture name (optional)", max_chars=150)
        language = st.text_input("Caption language", value="en", max_chars=3)
        submitted = st.form_submit_button("Import lecture", type="primary")
    if submitted:
        with st.status("Preparing your lecture…", expanded=True) as status:
            try:
                video_id, name = import_lecture(
                    link, name, language, library, openai_client(),
                    lambda label: status.update(label=label),
                    api_key=setting("SUPADATA_API_KEY"),
                )
            except (GoogleAPIError, OpenAIError, RequestException) as error:
                status.update(label="Lecture import paused", state="error")
                st.error(f"{type(error).__name__}. Check the connection and try again.")
            except ValueError as error:
                status.update(label="Lecture could not be imported", state="error")
                st.error(str(error))
            else:
                status.update(label="Lecture ready", state="complete")
                open_chat(video_id, name)
                st.rerun()

    try:
        lectures = library.saved_lectures()
    except GoogleAPIError:
        st.error("Could not load the lecture library from Firestore. Refresh to try again.")
        return
    if not lectures:
        st.write("Paste a YouTube lecture link to start a chat.")
    for video_id, name in lectures.items():
        if st.button(name, key=f"lecture-{video_id}", icon=":material/play_circle:", width="stretch"):
            open_chat(video_id, name)
            st.rerun()


def chat(library, video_id, name):
    if st.button("‹ Lecture library"):
        st.session_state.pop("lecture", None)
        st.session_state.pop("messages", None)
        st.rerun()
    st.caption("Chat with Lecture")
    st.title(name)
    messages = st.session_state["messages"]
    for message in messages:
        show_bubble(message["question"], "question")
        show_answer(message)

    question = st.chat_input("Ask about this lecture", max_chars=1000)
    if not question or not question.strip():
        return
    question = question.strip()
    show_bubble(question, "question")
    sources = []
    with st.status("Searching the transcript…", expanded=True) as status:
        try:
            client = openai_client()
            lecture = library.lecture(video_id).get(timeout=15).to_dict() or {}
            parts = library.parts(video_id)
            count = lecture.get("part_count", 1)
            parts = [parts[key] for number in range(count) if (key := f"{number:04d}") in parts]
            if len(parts) != count:
                raise ValueError("Some transcript intervals are unavailable. The saved transcript is incomplete.")
            chunks = rag.ensure_index(library, client, video_id, parts)
            model = setting("RAG_ANSWER_MODEL") or ANSWER_MODEL
            language = next((part["language"] for part in parts if part.get("language")), "")
            topic_key = f"lecture-topic:{video_id}"
            if topic_key not in st.session_state:
                status.update(label="Identifying the lecture topics…")
                try:
                    st.session_state[topic_key] = rag.lecture_context(client, model, chunks)
                except OpenAIError:
                    # Search can still use the indexed captions if the optional overview fails.
                    st.session_state[topic_key] = ""
            topic = st.session_state[topic_key]
            status.update(label="Searching the transcript…")
            query = rag.prepare_query(client, model, question, messages, language, topic)
            sources = rag.search(chunks, rag.embed(client, [query])[0], broad=rag.is_broad_request(question))
            sources = rag.keep_restatement_sources(question, messages, sources)
            status.update(label=f"Found {len(sources)} sources · Writing answer")
            for position, source in enumerate(sources):
                preview = textwrap.shorten(source["text"], width=115, placeholder="…")
                st.html(
                    f'<div class="source-preview" style="animation-delay:{position * 85}ms">'
                    f'<b>{source_title(source)}</b> {escape(preview)}</div>'
                )
            reply = rag.answer_question(client, model, question, sources, messages, topic=topic)
            status.update(label=f"Found {len(sources)} sources", state="complete", expanded=False)
        except (GoogleAPIError, OpenAIError) as error:
            status.update(label="Could not complete the answer", state="error")
            st.error(f"{type(error).__name__}. Check your API access or try asking again.")
            return
        except ValueError as error:
            status.update(label="Could not complete the answer", state="error")
            st.error(str(error))
            return

    message = {"question": question, "sources": sources, "youtube_video_id": lecture.get("youtube_video_id"), **reply}
    messages.append(message)
    show_answer(message)


credentials_file = setting("FIREBASE_CREDENTIALS_FILE") or str(PROJECT / ".streamlit" / "firebase-service-account.json")
try:
    library = connect_firebase(credentials_file, setting("FIREBASE_SERVICE_ACCOUNT_JSON") or "")
except (OSError, ValueError, GoogleAPIError):
    st.error("Could not initialize Firestore. Check the service account file.")
    st.stop()

selected = st.session_state.get("lecture")
if selected:
    chat(library, *selected)
else:
    dashboard(library)
