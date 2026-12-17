"""
Reproduces the paper's "average disease/condition predictions per
query" metric (Sec. IV-B-1): a LOWER number here is better, since it
means the system is giving specific, grounded suggestions instead of
listing many overly broad possibilities. The paper found standalone
Gemini averaged 5.7 conditions/query vs. their RAG system's 2.8.

Uses Gemini itself as a lightweight extractor -- ask it to list the
distinct named conditions/diagnoses mentioned in a given response text.
"""
import os
import re
from google import genai

TEXT_MODEL = os.getenv("GEMINI_TEXT_MODEL", "gemini-2.5-flash")

EXTRACT_PROMPT_TEMPLATE = """Below is a chatbot's response to a health question. List ONLY the
distinct named medical conditions/diseases it suggests as possible
explanations (not symptoms, not general advice). Return them as a
plain comma-separated list, nothing else. If none are named, return
"NONE".

RESPONSE:
{response_text}
"""


def count_named_conditions(client: genai.Client, response_text: str) -> tuple[int, list]:
    prompt = EXTRACT_PROMPT_TEMPLATE.format(response_text=response_text)
    try:
        resp = client.models.generate_content(model=TEXT_MODEL, contents=prompt)
        raw = resp.text.strip()
    except Exception:
        return 0, []

    if raw.upper().startswith("NONE"):
        return 0, []

    conditions = [c.strip() for c in re.split(r",|\n", raw) if c.strip()]
    return len(conditions), conditions
