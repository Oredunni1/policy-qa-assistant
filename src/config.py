# src/config.py
import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]   
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
PORT = int(os.getenv("PORT", "8000"))
RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "5"))

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini").lower()  # "gemini" | "groq"
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")                # empty = not configured
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")