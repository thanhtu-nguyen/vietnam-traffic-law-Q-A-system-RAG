from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
KNOWLEDGE_DIR = BASE_DIR / "base_knowledge"

CHROMA_DIR = BASE_DIR / "traffic_law_db"
COLLECTION_NAME = "traffic_laws"

EMBEDDING_MODEL = "bkai-foundation-models/vietnamese-bi-encoder"

TOP_K = 8