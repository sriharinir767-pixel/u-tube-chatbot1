import os
import re
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from youtube_transcript_api import (
    YouTubeTranscriptApi,
    TranscriptsDisabled,
    NoTranscriptFound,
    VideoUnavailable,
)

# ---------- Setup ----------
load_dotenv()
st.set_page_config(page_title="YouTube Chatbot", page_icon="🎬", layout="wide")

api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    st.error("GROQ_API_KEY not found. Add it to your .env file and restart.")
    st.stop()

client = Groq(api_key=api_key)

for key, default in {
    "messages": [],
    "video_id": None,
    "chunks": [],
    "vectorizer": None,
    "matrix": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# ---------- Helpers ----------
def extract_video_id(url: str):
    m = re.search(r"(?:v=|youtu\.be/|embed/|shorts/|live/)([A-Za-z0-9_-]{11})", url)
    return m.group(1) if m else None


def fmt_time(seconds: float) -> str:
    s = int(seconds)
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


@st.cache_data(show_spinner=False)
def fetch_transcript(video_id: str):
    api = YouTubeTranscriptApi()
    try:
        fetched = api.fetch(video_id, languages=["en"])
    except NoTranscriptFound:
        # fall back to whichever language is available
        first = next(iter(api.list(video_id)))
        fetched = first.fetch()
    return fetched.to_raw_data()  # list of {"text", "start", "duration"}


def build_chunks(snippets, max_chars=1000):
    chunks, buf, start, size = [], [], None, 0
    for s in snippets:
        if start is None:
            start = s["start"]
        text = s["text"].replace("\n", " ")
        buf.append(text)
        size += len(text) + 1
        if size >= max_chars:
            chunks.append({"start": start, "text": " ".join(buf)})
            buf, start, size = [], None, 0
    if buf:
        chunks.append({"start": start, "text": " ".join(buf)})
    return chunks


def load_video(url: str):
    video_id = extract_video_id(url)
    if not video_id:
        st.sidebar.error("That doesn't look like a valid YouTube URL.")
        return
    try:
        with st.spinner("Fetching transcript..."):
            snippets = fetch_transcript(video_id)
    except TranscriptsDisabled:
        st.sidebar.error("Subtitles are disabled for this video.")
        return
    except VideoUnavailable:
        st.sidebar.error("This video is unavailable.")
        return
    except Exception as e:
        st.sidebar.error(f"Could not fetch transcript: {e}")
        return

    chunks = build_chunks(snippets)
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform([c["text"] for c in chunks])

    st.session_state.update(
        video_id=video_id,
        chunks=chunks,
        vectorizer=vectorizer,
        matrix=matrix,
        messages=[],
    )
    st.rerun()


def retrieve(question: str, k: int = 4):
    sims = cosine_similarity(
        st.session_state.vectorizer.transform([question]),
        st.session_state.matrix,
    ).ravel()
    top = sorted(sims.argsort()[::-1][:k])  # keep chronological order
    return [st.session_state.chunks[i] for i in top]


def ask_llm(messages, model, stream=False):
    return client.chat.completions.create(
        model=model, messages=messages, temperature=0.3, stream=stream
    )


def summarize(model: str) -> str:
    full = "\n".join(
        f"[{fmt_time(c['start'])}] {c['text']}" for c in st.session_state.chunks
    )
    sections = [full[i : i + 9000] for i in range(0, len(full), 9000)]

    partials = []
    for sec in sections:
        r = ask_llm(
            [
                {"role": "system", "content": "Summarize this part of a video transcript in concise bullet points. Keep key timestamps."},
                {"role": "user", "content": sec},
            ],
            model,
        )
        partials.append(r.choices[0].message.content)

    if len(partials) == 1:
        return partials[0]

    r = ask_llm(
        [
            {"role": "system", "content": "Combine these partial summaries into one clear summary with: a 2-sentence overview, key points as bullets (with timestamps), and a takeaway."},
            {"role": "user", "content": "\n\n".join(partials)},
        ],
        model,
    )
    return r.choices[0].message.content


# ---------- Sidebar ----------
with st.sidebar:
    st.header("⚙️ Settings")
    url = st.text_input("YouTube URL", placeholder="https://www.youtube.com/watch?v=...")
    if st.button("Load video", type="primary", use_container_width=True):
        load_video(url)

    model = st.selectbox("Model", ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"])

    if st.session_state.video_id:
        st.divider()
        if st.button("📝 Summarize video", use_container_width=True):
            with st.spinner("Summarizing..."):
                try:
                    summary = summarize(model)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": f"**Video summary**\n\n{summary}"}
                    )
                except Exception as e:
                    st.error(f"Error: {e}")
            st.rerun()
        if st.button("🗑️ Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

# ---------- Main ----------
st.title("🎬 Chat with a YouTube Video")

if not st.session_state.video_id:
    st.info("👈 Paste a YouTube URL in the sidebar and click **Load video**.")
    st.stop()

video_url = f"https://www.youtube.com/watch?v={st.session_state.video_id}"
col_video, col_chat = st.columns([1, 1.2])

with col_video:
    st.video(video_url)
    st.caption(f"Transcript loaded: {len(st.session_state.chunks)} chunks")

with col_chat:
    chat_box = st.container(height=520)
    with chat_box:
        for m in st.session_state.messages:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])

    if question := st.chat_input("Ask something about the video..."):
        st.session_state.messages.append({"role": "user", "content": question})
        with chat_box:
            with st.chat_message("user"):
                st.markdown(question)

            relevant = retrieve(question)
            context = "\n\n".join(
                f"[{fmt_time(c['start'])}] {c['text']}" for c in relevant
            )
            system = (
                "You answer questions about a YouTube video using ONLY the transcript "
                "excerpts below. Cite timestamps like [02:15] when helpful. If the "
                "answer is not in the excerpts, say you couldn't find it in the video.\n\n"
                f"TRANSCRIPT EXCERPTS:\n{context}"
            )
            history = st.session_state.messages[-7:-1]  # last few turns only
            msgs = [{"role": "system", "content": system}] + history + [
                {"role": "user", "content": question}
            ]

            with st.chat_message("assistant"):
                try:
                    stream = ask_llm(msgs, model, stream=True)
                    answer = st.write_stream(
                        c.choices[0].delta.content or "" for c in stream
                    )
                except Exception as e:
                    answer = "Sorry, something went wrong."
                    st.error(f"Error: {e}")

        st.session_state.messages.append({"role": "assistant", "content": answer})