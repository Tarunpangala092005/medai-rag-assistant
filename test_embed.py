from dotenv import load_dotenv
import os
from google import genai

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
print("Key loaded:", bool(api_key), "| starts with:", api_key[:6] if api_key else None)

client = genai.Client(api_key=api_key)
result = client.models.embed_content(
    model="gemini-embedding-001",
    contents=["hello"]
)
print(result)