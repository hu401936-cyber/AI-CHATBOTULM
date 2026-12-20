"""
PDF RAG Chatbot (styled UI)
---------------------------
Pipeline:  PDF -> text extraction -> token-based chunking -> embeddings -> FAISS
           -> retrieve top-k chunks -> Groq LLM (open-source model) -> answer

Stack: Streamlit (UI) | pypdf | tokenizers | fastembed (ONNX embeddings)
       | FAISS (vector DB) | Groq API
"""

import hashlib
import io
import os
from html import escape

import faiss
import groq
import numpy as np
import streamlit as st
from fastembed import TextEmbedding
from groq import Groq
from pypdf import PdfReader
from tokenizers import Tokenizer

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
EMBED_MODEL = "BAAI/bge-small-en-v1.5"  # open-source, small, fast on CPU

# Open-source models served by Groq. Availability changes over time, so check
# https://console.groq.com/docs/models and use "Custom model" for anything new.
PRESET_MODELS = [
    "llama-3.1-8b-instant",
    "llama-3.3-70b-versatile",
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
]
CUSTOM_OPTION = "Custom model name..."
AVATARS = {"user": "🙋", "assistant": "✨"}

st.set_page_config(page_title="PDF RAG Chatbot", page_icon="📄", layout="wide")

# --------------------------------------------------------------------------- #
# Custom CSS (works in both light and dark mode)
# --------------------------------------------------------------------------- #
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --accent: #6C63FF;
    --accent-2: #00C2A8;
    --border: rgba(128, 128, 128, 0.25);
    --card: rgba(128, 128, 128, 0.07);
}

/* Base ------------------------------------------------------------------ */
.stApp, .stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label,
.stApp li, .stApp input, .stApp textarea {
    font-family: 'Inter', -apple-system, 'Segoe UI', sans-serif;
}
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2rem; max-width: 980px; }

/* Hero ------------------------------------------------------------------ */
.hero {
    padding: 2rem 2.2rem;
    border-radius: 22px;
    border: 1px solid var(--border);
    background: linear-gradient(135deg, rgba(108,99,255,0.20), rgba(0,194,168,0.14));
    margin-bottom: 1.2rem;
}
.hero-badge {
    display: inline-block;
    font-size: 0.72rem; font-weight: 700; letter-spacing: 0.08em;
    text-transform: uppercase;
    padding: 0.25rem 0.7rem; border-radius: 999px;
    border: 1px solid var(--border);
    background: rgba(128,128,128,0.10);
}
.hero h1 {
    font-size: 2.5rem; font-weight: 800; line-height: 1.15;
    margin: 0.7rem 0 0.4rem 0; padding: 0;
}
.hero h1 span {
    background: linear-gradient(90deg, var(--accent), var(--accent-2));
    -webkit-background-clip: text; background-clip: text;
    -webkit-text-fill-color: transparent; color: transparent;
}
.hero p { font-size: 1.02rem; opacity: 0.8; margin: 0 0 1rem 0; max-width: 640px; }
.pills { display: flex; flex-wrap: wrap; gap: 0.45rem; }
.pill {
    font-size: 0.78rem; font-weight: 600;
    padding: 0.28rem 0.75rem; border-radius: 999px;
    border: 1px solid var(--border); background: rgba(128,128,128,0.10);
}

/* Step tracker ---------------------------------------------------------- */
.steps { display: flex; flex-wrap: wrap; gap: 0.6rem; margin: 0.2rem 0 1.1rem 0; }
.step {
    display: flex; align-items: center; gap: 0.55rem;
    padding: 0.5rem 1rem 0.5rem 0.55rem;
    border-radius: 999px; border: 1px solid var(--border);
    font-size: 0.86rem; font-weight: 600; opacity: 0.55;
}
.step .num {
    display: inline-flex; align-items: center; justify-content: center;
    width: 1.6rem; height: 1.6rem; border-radius: 50%;
    font-size: 0.78rem; font-weight: 700;
    background: rgba(128,128,128,0.2);
}
.step.active { opacity: 1; border-color: var(--accent); background: rgba(108,99,255,0.10); }
.step.active .num { background: linear-gradient(135deg, var(--accent), var(--accent-2)); color: #fff; }
.step.done { opacity: 1; border-color: var(--accent-2); }
.step.done .num { background: var(--accent-2); color: #fff; }

/* Stat cards ------------------------------------------------------------ */
.stats { display: grid; grid-template-columns: 2fr 1fr 1fr 1fr; gap: 0.8rem; margin: 0.8rem 0 1.3rem 0; }
.stat {
    padding: 0.9rem 1.1rem; border-radius: 16px;
    border: 1px solid var(--border); background: var(--card);
}
.stat-val {
    font-size: 1.35rem; font-weight: 800;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.stat-label {
    font-size: 0.72rem; font-weight: 600; opacity: 0.65;
    text-transform: uppercase; letter-spacing: 0.06em; margin-top: 0.15rem;
}
@media (max-width: 700px) { .stats { grid-template-columns: 1fr 1fr; } }

/* Feature cards (empty state) -------------------------------------------- */
.features { display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.9rem; margin-top: 1.2rem; }
.feature {
    padding: 1.2rem; border-radius: 18px;
    border: 1px solid var(--border); background: var(--card);
    transition: transform .15s ease, border-color .15s ease;
}
.feature:hover { transform: translateY(-3px); border-color: var(--accent); }
.feature .icon { font-size: 1.7rem; }
.feature h4 { margin: 0.5rem 0 0.25rem 0; font-size: 1rem; font-weight: 700; }
.feature p { margin: 0; font-size: 0.86rem; opacity: 0.75; }
@media (max-width: 700px) { .features { grid-template-columns: 1fr; } }

/* File uploader --------------------------------------------------------- */
[data-testid="stFileUploaderDropzone"], [data-testid="stFileUploadDropzone"] {
    border: 2px dashed rgba(108,99,255,0.55);
    border-radius: 18px;
    background: rgba(108,99,255,0.05);
    padding: 1.4rem;
}
[data-testid="stFileUploaderDropzone"]:hover { background: rgba(108,99,255,0.10); }

/* Buttons --------------------------------------------------------------- */
.stButton > button, [data-testid="stBaseButton-secondary"] {
    border-radius: 12px; font-weight: 600;
    border: 1px solid var(--border);
    transition: all .15s ease;
}
.stButton > button:hover { border-color: var(--accent); color: var(--accent); transform: translateY(-1px); }

/* Chat ------------------------------------------------------------------ */
[data-testid="stChatMessage"] {
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 1rem 1.2rem;
    background: var(--card);
    margin-bottom: 0.75rem;
}
[data-testid="stChatInput"] { border-radius: 16px; }

/* Source cards ---------------------------------------------------------- */
.source {
    padding: 0.8rem 1rem; border-radius: 14px; margin-bottom: 0.6rem;
    border: 1px solid var(--border); border-left: 4px solid var(--accent);
    background: rgba(128,128,128,0.05);
}
.source-head { display: flex; align-items: center; gap: 0.45rem; flex-wrap: wrap; margin-bottom: 0.45rem; }
.chip {
    font-size: 0.7rem; font-weight: 700; padding: 0.15rem 0.6rem;
    border-radius: 999px; background: rgba(108,99,255,0.18);
}
.chip.page { background: rgba(0,194,168,0.20); }
.score { margin-left: auto; font-size: 0.74rem; font-weight: 700; opacity: 0.8; }
.bar { height: 5px; border-radius: 99px; background: rgba(128,128,128,0.2); overflow: hidden; margin-bottom: 0.55rem; }
.bar > div { height: 100%; border-radius: 99px; background: linear-gradient(90deg, var(--accent), var(--accent-2)); }
.source p { margin: 0; font-size: 0.83rem; opacity: 0.8; line-height: 1.5; }

/* Accent colors (replaces the need for a config.toml theme) ------------- */
div[data-baseweb="slider"] [role="slider"] {
    background-color: var(--accent) !important;
    box-shadow: 0 0 0 4px rgba(108,99,255,0.25) !important;
}
[data-testid="stSliderThumbValue"] { color: var(--accent) !important; font-weight: 700; }
[data-testid="stChatInput"]:focus-within { border-color: var(--accent) !important; }
div[data-baseweb="select"] > div:focus-within,
div[data-baseweb="input"]:focus-within { border-color: var(--accent) !important; }

/* Sidebar --------------------------------------------------------------- */
section[data-testid="stSidebar"] { border-right: 1px solid var(--border); }
.brand { font-size: 1.35rem; font-weight: 800; margin-bottom: 0.2rem; }
.brand span {
    background: linear-gradient(90deg, var(--accent), var(--accent-2));
    -webkit-background-clip: text; background-clip: text;
    -webkit-text-fill-color: transparent; color: transparent;
}
.brand-sub { font-size: 0.8rem; opacity: 0.65; margin-bottom: 0.6rem; }
.side-label {
    font-size: 0.7rem; font-weight: 800; letter-spacing: 0.1em;
    text-transform: uppercase; color: var(--accent);
    margin: 1.2rem 0 0.3rem 0;
}
.badge {
    display: inline-block; font-size: 0.74rem; font-weight: 700;
    padding: 0.22rem 0.7rem; border-radius: 999px; margin-top: 0.2rem;
}
.badge.ok   { background: rgba(0,194,168,0.18); color: #00a58e; }
.badge.warn { background: rgba(255,170,0,0.18); color: #d98a00; }
.badge.bad  { background: rgba(255,80,80,0.18);  color: #e04545; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# UI helpers
# --------------------------------------------------------------------------- #
def render_steps(active: int) -> str:
    labels = ["Upload PDF", "Index document", "Ask questions"]
    html = '<div class="steps">'
    for i, label in enumerate(labels, start=1):
        cls = "done" if i < active else ("active" if i == active else "")
        num = "✓" if i < active else str(i)
        html += f'<div class="step {cls}"><span class="num">{num}</span>{label}</div>'
    return html + "</div>"


def render_stats(name: str, pages: int, chunks: int, avg_tokens: int) -> str:
    return (
        '<div class="stats">'
        f'<div class="stat"><div class="stat-val" title="{escape(name)}">{escape(name)}</div>'
        '<div class="stat-label">Document</div></div>'
        f'<div class="stat"><div class="stat-val">{pages}</div><div class="stat-label">Pages</div></div>'
        f'<div class="stat"><div class="stat-val">{chunks}</div><div class="stat-label">Chunks</div></div>'
        f'<div class="stat"><div class="stat-val">{avg_tokens}</div><div class="stat-label">Avg tokens</div></div>'
        "</div>"
    )


def render_sources(sources: list[dict]) -> None:
    html = ""
    for i, s in enumerate(sources, start=1):
        pct = max(0, min(100, int(round(s["score"] * 100))))
        preview = escape(s["text"][:600] + ("..." if len(s["text"]) > 600 else ""))
        html += (
            '<div class="source">'
            '<div class="source-head">'
            f'<span class="chip">Source {i}</span>'
            f'<span class="chip page">Page {s["page"]}</span>'
            f'<span class="score">{pct}% match</span>'
            "</div>"
            f'<div class="bar"><div style="width:{pct}%"></div></div>'
            f"<p>{preview}</p>"
            "</div>"
        )
    st.markdown(html, unsafe_allow_html=True)


EMPTY_STATE_HTML = (
    '<div class="features">'
    '<div class="feature"><div class="icon">📤</div><h4>1. Upload</h4>'
    "<p>Drop in any PDF with selectable text. It is processed in your session only.</p></div>"
    '<div class="feature"><div class="icon">🧠</div><h4>2. Index</h4>'
    "<p>The text is tokenized, chunked and embedded into a FAISS vector index.</p></div>"
    '<div class="feature"><div class="icon">💬</div><h4>3. Ask</h4>'
    "<p>Relevant passages are retrieved and an open-source LLM answers with sources.</p></div>"
    "</div>"
)


# --------------------------------------------------------------------------- #
# Cached resources (loaded once per server process)
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading embedding model...")
def load_embedder() -> TextEmbedding:
    return TextEmbedding(model_name=EMBED_MODEL)


@st.cache_resource(show_spinner="Loading tokenizer...")
def load_tokenizer() -> Tokenizer:
    tok = Tokenizer.from_pretrained(EMBED_MODEL)
    tok.no_truncation()
    tok.no_padding()
    return tok


# --------------------------------------------------------------------------- #
# RAG pipeline functions
# --------------------------------------------------------------------------- #
def extract_pages(file_bytes: bytes) -> list[dict]:
    """Extract text page by page from a PDF."""
    reader = PdfReader(io.BytesIO(file_bytes))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append({"page": i, "text": text})
    return pages


def chunk_pages(pages: list[dict], chunk_size: int, overlap: int) -> list[dict]:
    """
    Tokenize each page with the embedding model's tokenizer and split it into
    overlapping windows of `chunk_size` tokens. Token offsets map every window
    back to the exact original text.
    """
    tokenizer = load_tokenizer()
    step = max(chunk_size - overlap, 1)
    chunks = []

    for p in pages:
        text = p["text"]
        enc = tokenizer.encode(text, add_special_tokens=False)
        offsets = enc.offsets
        n_tokens = len(offsets)
        if n_tokens == 0:
            continue

        for start in range(0, n_tokens, step):
            end = min(start + chunk_size, n_tokens)
            char_start = offsets[start][0]
            char_end = offsets[end - 1][1]
            chunk_text = text[char_start:char_end].strip()
            if chunk_text:
                chunks.append(
                    {"text": chunk_text, "page": p["page"], "tokens": end - start}
                )
            if end == n_tokens:
                break
    return chunks


def build_faiss_index(chunks: list[dict]) -> faiss.Index:
    """Embed all chunks and store them in a FAISS inner-product index."""
    embedder = load_embedder()
    texts = [c["text"] for c in chunks]
    vectors = np.array(list(embedder.embed(texts, batch_size=32)), dtype="float32")
    faiss.normalize_L2(vectors)  # cosine similarity via inner product
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def retrieve(query: str, index: faiss.Index, chunks: list[dict], top_k: int):
    """Return the top-k most similar chunks for the query."""
    embedder = load_embedder()
    q = np.array(list(embedder.query_embed([query])), dtype="float32")
    faiss.normalize_L2(q)
    scores, ids = index.search(q, min(top_k, len(chunks)))
    return [(chunks[i], float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]


# --------------------------------------------------------------------------- #
# Groq helpers
# --------------------------------------------------------------------------- #
def get_default_api_key() -> str:
    """Developer's pre-configured key: Streamlit secrets first, then env var."""
    try:
        key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        key = ""
    return key or os.getenv("GROQ_API_KEY", "")


def stream_answer(client: Groq, model: str, messages: list[dict], temperature: float):
    stream = client.chat.completions.create(
        model=model, messages=messages, temperature=temperature, stream=True
    )
    for part in stream:
        if part.choices:
            delta = part.choices[0].delta.content
            if delta:
                yield delta


def build_messages(question: str, context_chunks, history: list[dict]) -> list[dict]:
    context = "\n\n".join(
        f"[Source {i} | page {c['page']}]\n{c['text']}"
        for i, (c, _) in enumerate(context_chunks, start=1)
    )
    system = (
        "You are a helpful assistant that answers questions about an uploaded "
        "PDF document. Use ONLY the context provided below. If the answer is "
        "not in the context, say you could not find it in the document. "
        "Mention page numbers when helpful.\n\n"
        f"CONTEXT:\n{context}"
    )
    messages = [{"role": "system", "content": system}]
    # Keep only role/content (the API rejects extra keys such as "sources")
    messages += [{"role": m["role"], "content": m["content"]} for m in history[-6:]]
    messages.append({"role": "user", "content": question})
    return messages


# --------------------------------------------------------------------------- #
# Session state
# --------------------------------------------------------------------------- #
for key, default in {
    "messages": [],
    "index": None,
    "chunks": [],
    "n_pages": 0,
    "doc_signature": None,
    "doc_name": None,
}.items():
    st.session_state.setdefault(key, default)


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
default_key = get_default_api_key()

with st.sidebar:
    st.markdown(
        '<div class="brand">📄 <span>PDF RAG</span></div>'
        '<div class="brand-sub">Chat with documents using open-source models</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="side-label">API key</div>', unsafe_allow_html=True)
    user_key = st.text_input(
        "Your own Groq API key (optional)",
        type="password",
        placeholder="gsk_...",
        help="Used instead of the app's default key. Get a free key at console.groq.com/keys",
    )
    api_key = user_key.strip() or default_key
    using_default_key = not user_key.strip()

    if user_key.strip():
        st.markdown('<span class="badge ok">● Using your key</span>', unsafe_allow_html=True)
    elif default_key:
        st.markdown('<span class="badge warn">● Using default key</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="badge bad">● No key. Enter one above</span>', unsafe_allow_html=True)

    st.markdown('<div class="side-label">Model</div>', unsafe_allow_html=True)
    choice = st.selectbox("Choose a model", PRESET_MODELS + [CUSTOM_OPTION])
    if choice == CUSTOM_OPTION:
        model_name = st.text_input(
            "Enter model name", placeholder="e.g. llama-3.3-70b-versatile"
        ).strip()
    else:
        model_name = choice
    temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05)

    st.markdown('<div class="side-label">Retrieval</div>', unsafe_allow_html=True)
    chunk_size = st.slider("Chunk size (tokens)", 100, 500, 300, 25)
    overlap = st.slider("Chunk overlap (tokens)", 0, 150, 50, 10)
    top_k = st.slider("Chunks to retrieve (top-k)", 1, 10, 4)

    st.markdown('<div class="side-label">Chat</div>', unsafe_allow_html=True)
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# --------------------------------------------------------------------------- #
# Main page
# --------------------------------------------------------------------------- #
st.markdown(
    '<div class="hero">'
    '<span class="hero-badge">Open-source RAG</span>'
    "<h1>Chat with your <span>PDF</span></h1>"
    "<p>Upload a document, and ask questions in plain language. "
    "Answers are grounded in your file and come with the exact sources used.</p>"
    '<div class="pills">'
    '<span class="pill">🔎 FAISS</span>'
    f'<span class="pill">🧬 {EMBED_MODEL}</span>'
    '<span class="pill">⚡ Groq</span>'
    '<span class="pill">🎈 Streamlit</span>'
    "</div></div>",
    unsafe_allow_html=True,
)

steps_slot = st.empty()
steps_slot.markdown(render_steps(1), unsafe_allow_html=True)

uploaded = st.file_uploader("Upload a PDF document", type=["pdf"], label_visibility="collapsed")

if uploaded is not None:
    file_bytes = uploaded.getvalue()
    # Re-process if the file or the chunking settings change
    signature = hashlib.md5(file_bytes + f"{chunk_size}-{overlap}".encode()).hexdigest()

    if st.session_state.doc_signature != signature:
        steps_slot.markdown(render_steps(2), unsafe_allow_html=True)
        with st.status("Processing document...", expanded=True) as status:
            st.write("📖 Extracting text...")
            pages = extract_pages(file_bytes)

            if not pages:
                status.update(label="No text found", state="error")
                st.error(
                    "Could not extract any text. This PDF may be scanned "
                    "(images only). Try a PDF with selectable text."
                )
                st.stop()

            st.write("✂️ Tokenizing and chunking...")
            chunks = chunk_pages(pages, chunk_size, overlap)

            st.write(f"🧮 Creating embeddings for {len(chunks)} chunks...")
            index = build_faiss_index(chunks)

            st.session_state.update(
                index=index,
                chunks=chunks,
                n_pages=len(pages),
                doc_signature=signature,
                doc_name=uploaded.name,
                messages=[],
            )
            status.update(label="Document ready!", state="complete", expanded=False)

    chunks_now = st.session_state.chunks
    avg_tokens = int(np.mean([c["tokens"] for c in chunks_now])) if chunks_now else 0
    steps_slot.markdown(render_steps(3), unsafe_allow_html=True)
    st.markdown(
        render_stats(
            st.session_state.doc_name,
            st.session_state.n_pages,
            len(chunks_now),
            avg_tokens,
        ),
        unsafe_allow_html=True,
    )
else:
    st.markdown(EMPTY_STATE_HTML, unsafe_allow_html=True)

# Chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar=AVATARS[msg["role"]]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📚 Sources used"):
                render_sources(msg["sources"])

# Chat input
question = st.chat_input(
    "Ask a question about your document..."
    if st.session_state.index is not None
    else "Upload a PDF first...",
    disabled=st.session_state.index is None,
)

if question:
    if not api_key:
        st.error("No API key available. Please enter your Groq API key in the sidebar.")
        st.stop()
    if not model_name:
        st.error("Please enter a model name in the sidebar.")
        st.stop()

    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(question)

    results = retrieve(question, st.session_state.index, st.session_state.chunks, top_k)
    messages = build_messages(question, results, st.session_state.messages)
    sources = [
        {"page": c["page"], "text": c["text"], "score": s} for c, s in results
    ]

    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        try:
            client = Groq(api_key=api_key)
            answer = st.write_stream(
                stream_answer(client, model_name, messages, temperature)
            )
        except (groq.AuthenticationError, groq.PermissionDeniedError):
            st.error(
                "🔑 The API key was rejected. "
                + (
                    "The app's default key isn't working, so please enter your own "
                    "Groq API key in the sidebar."
                    if using_default_key
                    else "Please double-check the key you entered in the sidebar."
                )
            )
            st.stop()
        except groq.RateLimitError:
            st.error(
                "⏳ Rate limit reached. "
                + (
                    "The shared default key is exhausted, so please enter your own "
                    "Groq API key in the sidebar."
                    if using_default_key
                    else "Wait a moment and try again, or pick a different model."
                )
            )
            st.stop()
        except groq.NotFoundError:
            st.error(
                f"Model `{model_name}` was not found. Check the name at "
                "https://console.groq.com/docs/models"
            )
            st.stop()
        except groq.APIError as e:
            st.error(f"Groq API error: {e}")
            st.stop()

        with st.expander("📚 Sources used"):
            render_sources(sources)

    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
