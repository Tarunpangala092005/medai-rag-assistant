"""
The "standalone Gemini" comparison point from the paper (Sec. IV-B-1):
plain Gemini, no retrieval, no grounding, no chat-history summarization
-- just the raw model answering the question directly. This is the
baseline the paper's proposed RAG system was benchmarked against.
"""
import os
from google import genai

TEXT_MODEL = os.getenv("GEMINI_TEXT_MODEL", "gemini-2.5-flash")

BASELINE_PROMPT_TEMPLATE = """You are a medical assistant chatbot. Answer the user's question directly
based on your own knowledge.

USER'S MESSAGE:
{question}
"""


def ask_standalone_gemini(client: genai.Client, question: str):
    prompt = BASELINE_PROMPT_TEMPLATE.format(question=question)
    resp = client.models.generate_content(model=TEXT_MODEL, contents=prompt)
    return resp.text.strip()
