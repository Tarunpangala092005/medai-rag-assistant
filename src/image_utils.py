"""
Section III-D of the paper: image-based retrieval system.
Rather than raw feature vectors, an uploaded medical image is converted
to a structured medical text description via Gemini, which is then used
to query FAISS (bridging the visual and textual domains) and merged
with the user's question.

Uses the current google-genai SDK (the older google-generativeai
package was fully sunset by Google on 2025-11-30 and no longer works
at all -- this previously caused every image analysis call to fail
silently and fall back to text-only).
"""
import os
from google import genai
from PIL import Image

# NOTE: gemini-2.5-flash was reported sunset for new API keys after the
# Gemini 3 rollout and previously caused calls to fail silently. Set
# GEMINI_VISION_MODEL to override if this model doesn't work for your key.
VISION_MODEL = os.getenv("GEMINI_VISION_MODEL", "gemini-2.5-flash")

IMAGE_PROMPT = """You are assisting a preliminary health-assessment tool. Describe this
medical image from a clinical observation standpoint: note visible
anatomical location, color, texture, pattern (e.g. localized vs
widespread, dermatomal, symmetric), and any visually apparent
abnormalities (rash, swelling, discoloration, lesion type, clouding,
redness, etc.).

Do NOT diagnose. Just give an objective, structured visual description
in 3-5 sentences that another system can use to search a medical
knowledge base. If the image is not medical in nature, say so plainly.
"""


def describe_image(api_key: str, image: Image.Image) -> str:
    client = genai.Client(api_key=api_key)
    resp = client.models.generate_content(
        model=VISION_MODEL,
        contents=[IMAGE_PROMPT, image],
    )
    return (resp.text or "").strip()