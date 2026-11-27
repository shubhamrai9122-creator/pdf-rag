import os
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")

UPLOADS_DIR = PROJECT_ROOT / "data" / "uploads"
VECTORSTORE_DIR = Path(
    os.getenv("VECTORSTORE_DIR", str(PROJECT_ROOT / "vectorstore"))
).expanduser()
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "pdf_rag_documents")

DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200
DEFAULT_TOP_K = 5
DEFAULT_SIMILARITY_THRESHOLD = 0.15
DEFAULT_EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
EMBEDDING_MODEL_OPTIONS = [
    "sentence-transformers/all-MiniLM-L6-v2",
    "sentence-transformers/all-mpnet-base-v2",
]
DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
if DEFAULT_GEMINI_MODEL == "gemini-2.5-flash":
    DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
