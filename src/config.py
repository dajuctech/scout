"""Central settings for Scout: models, retrieval parameters, and paths."""
import os

from dotenv import load_dotenv

load_dotenv()  # read .env into the environment

# --- Models (LiteLLM naming is "provider/model") ---
PRIMARY_MODEL = os.getenv("PRIMARY_MODEL", "groq/llama-3.3-70b-versatile")
FALLBACK_MODELS = [m.strip() for m in os.getenv("FALLBACK_MODELS", "gpt-4o-mini").split(",") if m.strip()]
JUDGE_MODEL = os.getenv("JUDGE_MODEL", PRIMARY_MODEL)

# --- Retrieval settings (vector) ---
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # local, free, 384 numbers per chunk
CHUNK_SIZE = 1000       # characters per chunk
CHUNK_OVERLAP = 200     # characters shared between neighbours so meaning isn't cut
TOP_K = 4               # how many chunks to retrieve per question
MIN_SCORE = 0.25        # below this relevance, treat as "not found" (tune for your data)

# --- Vectorless retrieval (tree + LLM navigation, no embeddings) ---
TREE_FILE = os.getenv("TREE_FILE", "vectorless_index.json")  # where the section tree is stored
TREE_SECTION_SIZE = 1800   # characters per section node (for non-paged files)
TREE_TOP_K = 3             # how many sections the LLM may pick per question
TREE_MAX_NODES = 80        # cap the outline shown to the navigator (keeps the prompt small)

# --- Model-based input guardrail (an extra LLM safety classifier; off by default) ---
USE_LLM_GUARDRAIL = os.getenv("USE_LLM_GUARDRAIL", "false").lower() in ("1", "true", "yes")

# --- Evals: models to compare (comma-separated); empty => PRIMARY + FALLBACKS ---
COMPARE_MODELS = [m.strip() for m in os.getenv("COMPARE_MODELS", "").split(",") if m.strip()]

# --- MCP: optional server script(s) whose tools are added to the research agent ---
# Comma-separated paths to MCP server scripts run over stdio, e.g. "tools_server.py".
MCP_SERVERS = [s.strip() for s in os.getenv("MCP_SERVERS", "").split(",") if s.strip()]

# --- Paths ---
DATA_DIR = "data"
CHROMA_DIR = "chroma"
COLLECTION = "scout"


def require(*keys):
    """Fail early with a clear message if a required env var is missing."""
    missing = [k for k in keys if not os.getenv(k)]
    if missing:
        raise RuntimeError(f"Missing in .env: {', '.join(missing)}")
