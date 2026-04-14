"""
Groq LLM wrapper.
Uses Llama 3.3 via Groq for fast inference (same as WEBGhosting Voice Agent).
"""

import time
from groq import Groq
from core.config import GROQ_API_KEY, GROQ_MODEL


def get_groq_client() -> Groq:
    """Initialize Groq client."""
    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY not set. Add it to your .env file.")
    return Groq(api_key=GROQ_API_KEY)


def generate_answer(prompt: str, client: Groq = None) -> dict:
    """
    Generate an answer using Groq LLM.
    Returns the answer text and response time.
    """
    if client is None:
        client = get_groq_client()

    start = time.time()

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": "You are a precise document assistant."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.1,
        max_tokens=1024,
    )

    elapsed = round(time.time() - start, 2)

    return {
        "answer": response.choices[0].message.content,
        "model": GROQ_MODEL,
        "response_time_seconds": elapsed,
    }
