# Vector Search Crowding Demo + Qwen2.5-1.5B-Instruct

The existing retrieval demo is preserved. Qwen is added only as the downstream answer generator.

- Retriever: all-MiniLM-L6-v2
- Vector DB: Chroma PersistentClient
- Similarity: cosine
- UMAP/HDBSCAN: visualization/analysis only
- Generator: Qwen2.5-1.5B-Instruct
- Qwen decoding: `do_sample=False`, `max_new_tokens=150`

## Local Qwen storage
On first LLM generation, Qwen is downloaded automatically into this project:

`backend/models/Qwen2.5-1.5B-Instruct/`

It is not intentionally stored in `.venv`, and the code explicitly supplies this project-local cache directory to Transformers.

## Setup
See `SETUP_WINDOWS.md` for the complete PowerShell commands to create `.venv`, install all dependencies, verify imports, and run backend/frontend.
