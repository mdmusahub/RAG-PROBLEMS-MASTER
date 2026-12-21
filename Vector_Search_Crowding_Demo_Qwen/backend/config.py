from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / "chroma_db"
MODELS_DIR = BASE_DIR / "models"
QWEN_CACHE_DIR = MODELS_DIR / "Qwen2.5-1.5B-Instruct"

CHROMA_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)
QWEN_CACHE_DIR.mkdir(parents=True, exist_ok=True)

COLLOQUIAL_PATH = DATA_DIR / "colloquial_bitext.csv"
TECHNICAL_PATH = DATA_DIR / "technical_tickets_only.csv"

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
CHROMA_COLLECTION_NAME = "support_knowledge"

QWEN_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
QWEN_MAX_NEW_TOKENS = 150



# # ==========================================
# # TERMINAL 1 — BACKEND (FastAPI)
# # ==========================================

# cd "D:\RAG_Qwen\backend"

# .\.venv\Scripts\python.exe -m uvicorn main:app --reload


# # ==========================================
# # TERMINAL 2 — FRONTEND (Streamlit)
# # ==========================================

# cd "D:\RAG_Qwen\backend"

# .\.venv\Scripts\python.exe -m streamlit run ..\frontend\streamlit_app.py



# Trap query candidates
# 1. My app keeps crashing and won't connect, is something wrong on your end?
# 2. My app says server connection timeout. What should I do?

# 2. The website keeps timing out, can you check if there's a server or network issue?

# 3. I got locked out after too many login attempts, can you check my security settings?

# 4. Everything feels really slow today, is there some kind of performance problem happening?