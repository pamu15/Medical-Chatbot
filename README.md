# 🩺 Medical Chatbot —

A medical Q&A chatbot that answers questions **only from a provided medical PDF book** using Retrieval-Augmented Generation (RAG).

> Built with  Sentence Transformers · Groq (LLaMA 3) ·Python

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install streamlit sentence-transformers faiss-cpu pymupdf groq python-dotenv

# 2. Add your Groq API key to .env
GROQ_API_KEY=your_key_here

# 3. Place your PDF
data/medical_book.pdf

# 4. Run setup (once)
python setup.py

# 5. Launch
streamlit run app.py
```

---

## 🧠 How It Works

```
PDF → Extract & Chunk → Embed (MiniLM) → FAISS Index
                                                │
                          User Question → Retrieve Top Chunks → Groq LLM → Answer
```

---

## 🛠️ Tech Stack

| | |
|---|---|
| UI | Streamlit |
| Embeddings | `all-MiniLM-L6-v2` |
| Vector Search | FAISS |
| LLM | Groq `llama-3.3-70b-versatile` |

---

## ⚠️ Disclaimer

For educational purposes only. Not a substitute for professional medical advice.
