import os
from dotenv import load_dotenv

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
MODELS = ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CHUNK_SIZE, CHUNK_OVERLAP = 700, 100
FETCH_K, TOP_K, MIN_SCORE = 12, 4, 0.45
MAX_MB = 10
REFUSAL = "I could not find this information in the provided dataset."
