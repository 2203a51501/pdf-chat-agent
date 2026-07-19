import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Base directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
VECTOR_DB_DIR = BASE_DIR / "vector_db"

# Create directories if they don't exist
DATA_DIR.mkdir(exist_ok=True, parents=True)
VECTOR_DB_DIR.mkdir(exist_ok=True, parents=True)

# Application configs
EMBEDDINGS_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash")

# API Keys
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Choose active LLM provider based on available keys
if GOOGLE_API_KEY:
    DEFAULT_PROVIDER = "google"
elif OPENAI_API_KEY:
    DEFAULT_PROVIDER = "openai"
elif GROQ_API_KEY:
    DEFAULT_PROVIDER = "groq"
else:
    DEFAULT_PROVIDER = "google"  # Fallback to prompt user in UI
