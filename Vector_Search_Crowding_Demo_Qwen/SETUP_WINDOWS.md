# Windows setup (PowerShell)

## 1. Extract the ZIP
Open PowerShell and go to the backend folder:

```powershell
cd "D:\\RAG PROBLEM\\Vector_Search_Crowding_Demo_Qwen\\backend"
```

## 2. Create a separate virtual environment

```powershell
python -m venv .venv
```

Check it:

```powershell
.\\.venv\\Scripts\\python.exe --version
```

You do not have to activate it; the commands below explicitly use this environment.

## 3. Upgrade pip

```powershell
.\\.venv\\Scripts\\python.exe -m pip install --upgrade pip
```

## 4. Install backend dependencies

```powershell
.\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt
```

## 5. Install frontend dependencies into the same .venv

```powershell
.\\.venv\\Scripts\\python.exe -m pip install -r ..\\frontend\\requirements.txt
```

## 6. Verify the important imports

```powershell
.\\.venv\\Scripts\\python.exe -c "import numpy, pandas, sklearn, scipy, umap, hdbscan, chromadb, torch, transformers; from sentence_transformers import SentenceTransformer; print('All dependencies OK')"
```

## 7. Start the backend

```powershell
.\\.venv\\Scripts\\python.exe -m uvicorn main:app --reload
```

Keep that terminal open. Backend: `http://127.0.0.1:8000`

## 8. Start Streamlit in a second PowerShell terminal
From the project backend folder:

```powershell
.\\.venv\\Scripts\\python.exe -m streamlit run ..\\frontend\\streamlit_app.py
```

## Qwen download location
The first time an endpoint actually asks Qwen to generate an answer, Transformers downloads `Qwen/Qwen2.5-1.5B-Instruct` automatically into:

```text
backend\\models\\Qwen2.5-1.5B-Instruct\\
```

The Hugging Face cache structure inside that folder can contain `models--Qwen--Qwen2.5-1.5B-Instruct`, `blobs`, `refs`, and `snapshots`. This is normal. Later runs reuse those local files.

## Important for this PC
If Windows Application Control blocks a compiled DLL again, do not blindly upgrade every package. This project pins the versions that previously worked for scikit-learn/UMAP/HDBSCAN/SciPy.
