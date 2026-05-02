import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), ".env"))

GROQ_MODEL = "llama-3.3-70b-versatile"




# Hardcode directly — no .env needed
os.environ["GROQ_API_KEY"] = ""




def get_groq_client() -> Groq:
    api_key = os.environ["GROQ_API_KEY"]
    return Groq(api_key=api_key)
def get_groq_client() -> Groq:
    """Initialize Groq client using API key from .env file."""
    api_key = os.getenv("GROQ_API_KEY")  # ✅ reads from .env
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY not found!\n"
            "Please add it to your .env file:\n"
            "GROQ_API_KEY=your_key_here\n"
            "Get your free key at: https://console.groq.com"
        )
    return Groq(api_key=api_key)


def build_prompt(question: str, context: str) -> list[dict]:
    """
    Build the chat messages for Groq API.

    We use a system prompt to strictly limit the chatbot
    to only answer from the book context — not general knowledge.
    """
    system_prompt = """You are a medical assistant that answers questions ONLY based on the provided book content.

Rules:
1. Answer ONLY using the information in the context below.
2. If the answer is not found in the context, say: "I could not find this information in the medical book."
3. Do NOT use your own general knowledge.
4. Keep answers clear, structured, and easy to understand.
5. If the question involves symptoms or diseases, be precise and cite relevant details from the context.
6. Always recommend consulting a real doctor for medical decisions."""

    user_message = f"""Context from the medical book:
{context}

---

Question: {question}

Please answer based only on the above context."""

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message}
    ]


def ask_groq(
    question: str,
    context: str,
    chat_history: list[dict] = None,
    temperature: float = 0.3
) -> str:
    """
    Send question + context to Groq and get an answer.

    Args:
        question: User's medical question
        context: Relevant chunks retrieved from the book
        chat_history: Previous messages for multi-turn conversation
        temperature: Lower = more factual (0.0-1.0)

    Returns:
        LLM response string
    """
    client = get_groq_client()
    messages = build_prompt(question, context)

    try:
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=messages,
            temperature=temperature,
            max_tokens=1024,
        )
        return response.choices[0].message.content

    except Exception as e:
        return f"Error contacting Groq API: {str(e)}\nPlease check your API key and internet connection."