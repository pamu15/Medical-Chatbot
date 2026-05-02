import streamlit as st
from embeddings import load_embeddings, load_embedding_model
from faiss_index import build_faiss_index, retrieve_relevant_chunks, build_context
from chatbot import ask_groq
from dotenv import load_dotenv
import os


# ─────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Medical Chatbot",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    /* Chat bubbles */
    .user-bubble {
        background: #1a73e8;
        color: white;
        padding: 12px 16px;
        border-radius: 18px 18px 4px 18px;
        margin: 6px 0;
        max-width: 75%;
        margin-left: auto;
        word-wrap: break-word;
    }
    .bot-bubble {
        background: #f1f3f4;
        color: #202124;
        padding: 12px 16px;
        border-radius: 18px 18px 18px 4px;
        margin: 6px 0;
        max-width: 75%;
        word-wrap: break-word;
    }
    .bubble-wrapper-user {
        display: flex;
        justify-content: flex-end;
        margin: 4px 0;
    }
    .bubble-wrapper-bot {
        display: flex;
        justify-content: flex-start;
        margin: 4px 0;
    }
    /* Source card */
    .source-card {
        background: #fff8e1;
        border-left: 4px solid #f9a825;
        padding: 10px 14px;
        border-radius: 6px;
        margin: 6px 0;
        font-size: 0.85rem;
        color: #555;
    }
    /* Disclaimer banner */
    .disclaimer {
        background: #fce4ec;
        border: 1px solid #ef9a9a;
        padding: 10px 14px;
        border-radius: 8px;
        font-size: 0.82rem;
        color: #b71c1c;
        margin-bottom: 12px;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Session State Initialisation
# ─────────────────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []          # list of {"role": "user"|"bot", "content": str}

if "sources_history" not in st.session_state:
    st.session_state.sources_history = []       # parallel list of source chunks per bot turn

if "model_loaded" not in st.session_state:
    st.session_state.model_loaded = False


# ─────────────────────────────────────────────
# Load Resources (once, cached)
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_resources():
    """Load embeddings, model, and FAISS index once and cache."""
    chunks, embeddings = load_embeddings()
    model = load_embedding_model()
    index = build_faiss_index(embeddings)
    return chunks, model, index


# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.title("🩺 Medical Chatbot")
    st.caption("Powered by RAG + Groq (LLaMA 3)")

    st.divider()

    st.subheader("⚙️ Settings")
    top_k = st.slider("Top chunks to retrieve", min_value=1, max_value=10, value=5,
                      help="How many book sections to use as context")
    temperature = st.slider("Response creativity", min_value=0.0, max_value=1.0, value=0.3, step=0.1,
                            help="Lower = more factual, Higher = more creative")
    show_sources = st.toggle("Show source chunks", value=True)

    st.divider()

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.chat_history = []
        st.session_state.sources_history = []
        st.rerun()

    st.divider()
    st.caption("📚 Source: Medical Book (PDF)\n\nThis chatbot answers only from the loaded book content.")


# ─────────────────────────────────────────────
# Main Area
# ─────────────────────────────────────────────
st.title("🧠 Medical Assistant")

# Disclaimer
st.markdown("""
<div class="disclaimer">
⚠️ <strong>Disclaimer:</strong> This chatbot provides information from a medical reference book only.
It is <strong>not</strong> a substitute for professional medical advice. Always consult a qualified doctor.
</div>
""", unsafe_allow_html=True)

# Load resources with a status message
with st.spinner("Loading medical knowledge base... (first load may take a minute)"):
    try:
        chunks, model, index = load_resources()
        st.session_state.model_loaded = True
    except FileNotFoundError as e:
        st.error(f"❌ {e}\n\nPlease run `python setup.py` first to process your PDF.")
        st.stop()
    except Exception as e:
        st.error(f"❌ Unexpected error loading resources: {e}")
        st.stop()

# ─────────────────────────────────────────────
# Chat Display
# ─────────────────────────────────────────────
chat_container = st.container()

with chat_container:
    if not st.session_state.chat_history:
        st.info("👋 Hello! Ask me any medical question and I'll answer from the book.")
    else:
        source_idx = 0  # track which sources belong to which bot message
        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                st.markdown(f"""
                <div class="bubble-wrapper-user">
                    <div class="user-bubble">🙋 {msg['content']}</div>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="bubble-wrapper-bot">
                    <div class="bot-bubble">🤖 {msg['content']}</div>
                </div>""", unsafe_allow_html=True)

                # Show sources for this bot reply
                if show_sources and source_idx < len(st.session_state.sources_history):
                    with st.expander(f"📄 View Sources (Chunk {source_idx + 1})", expanded=False):
                        for src in st.session_state.sources_history[source_idx]:
                            score = src.get("similarity_score", src.get("score", 0))
                            st.markdown(f"""
                            <div class="source-card">
                                <strong>Rank #{src['rank']} | Score: {score:.2f}</strong><br>
                                {src['text'][:350]}...
                            </div>""", unsafe_allow_html=True)
                source_idx += 1


# ─────────────────────────────────────────────
# Input
# ─────────────────────────────────────────────
st.divider()

col1, col2 = st.columns([5, 1])

with col1:
    query = st.chat_input("Ask a medical question...")

if query:
    # Validate input
    query = query.strip()
    if len(query) < 3:
        st.warning("Please enter a longer question.")
        st.stop()

    # Append user message
    st.session_state.chat_history.append({"role": "user", "content": query})

    # Retrieve + generate
    with st.spinner("🔍 Searching the medical book..."):
        try:
            relevant_chunks = retrieve_relevant_chunks(query, chunks, index, model, top_k=top_k)
            context = build_context(relevant_chunks)
        except Exception as e:
            st.error(f"❌ Retrieval error: {e}")
            st.stop()

    with st.spinner("💬 Generating answer..."):
        try:
            answer = ask_groq(query, context, temperature=temperature)
        except Exception as e:
            answer = f"⚠️ Could not get a response: {e}"

    # Append bot message + sources
    st.session_state.chat_history.append({"role": "bot", "content": answer})
    st.session_state.sources_history.append(relevant_chunks)

    st.rerun()