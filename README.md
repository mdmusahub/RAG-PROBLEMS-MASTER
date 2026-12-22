# Ethical Intelligence Research Hub

A Model Hub containing five AI research projects focused on RAG, embeddings, model drift, and vector search.

All five projects run through one Hub using a common Python environment. The Hub manages a shared MiniLM embedding service and a local Qwen worker.

## Projects

1. **NeuroLens AI** — AI monitoring, embeddings, and drift analysis.
2. **Problem Implementation (RAG)** — raw versus normalized embedding retrieval.
3. **RAG Research** — dense and hybrid retrieval with reranking.
4. **Systematic Drift** — comparison of two trained T5 checkpoints.
5. **Vector Search Crowding** — vector search, clustering, and local answer generation.

## Requirements

These instructions are for **Windows**.

Install the following before starting:

- **Python 3.12**, 64-bit. The project was tested with Python 3.12.10.
- **Git for Windows**
- **Git LFS**
- An internet connection for the first setup.
- A Groq API key if you want live answer generation in the Groq-based projects.

After installation, open **PowerShell** and check the tools:

```powershell
py -3.12 -V
git --version
git lfs version
```

Each command should display a version. If a command is not recognized, install the missing tool and reopen PowerShell.

## Step 1: Enable Git LFS

Git LFS is required to download the project's large model and research files.

```powershell
git lfs install
```

## Step 2: Clone the repository

Replace `<repository-clone-url>` with the actual GitHub repository URL:

```powershell
git clone "<repository-clone-url>" ModelHub
cd ModelHub
```

Use a Git clone with Git LFS. Downloading a ZIP from the browser may not provide the required large files.

## Step 3: Run setup

```powershell
.\setup.ps1
```

The setup script will:

1. Create a root `.venv` using Python 3.12 if one does not already exist.
2. Retrieve Git LFS artifacts and verify the research files using checksums.
3. Install Python dependencies from the root `requirements.txt`.
4. Run `pip check`.
5. Prepare the public models listed below.
6. Create missing Groq `.env` files from blank templates.
7. Check that the Hub can discover all five projects.

**The first setup can take time.** It downloads Python packages and model files. Keep the PowerShell window open until setup finishes.

If PowerShell blocks a script because of the local execution policy, and you have reviewed and trust the script, you can run it for that process using:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
```

### Models prepared during setup

| Model | Purpose | Approximate weight size |
|---|---|---:|
| MiniLM-L6-v2 | Shared embeddings | 87 MiB |
| Cross-Encoder MiniLM | RAG Research reranking | 87 MiB |
| Qwen2.5-1.5B-Instruct | Local answer generation | 2.88 GiB |

Setup prepares these files on disk. Models are loaded into memory when needed.

The two custom T5 checkpoints and existing research artifacts are expected through the repository's Git LFS files. The research snapshot is approximately **809 MiB**. Python packages and caches require additional space.

## Step 4: Configure API keys

Two projects use Groq for live answer generation. After setup, open these files in a text editor:

```text
PROBLEM IMPLEMENTATION (RAG)/.env
rag-research/.env
```

Add your own Groq API key to `GROQ_API_KEY` in each file. Keep the existing project-specific model names unless you intentionally want to change them.

**Do not upload `.env` files or API keys to GitHub.**

NeuroLens uses demo mode by default. Its optional live-provider configuration is described in `neurolens_ai/.env.example`.

## Step 5: Start the Model Hub

From the root project folder, run:

```powershell
.\start.ps1
```

Then open this address in your browser:

```text
http://127.0.0.1:8080
```

Select a project in the Hub to start it. Keep the PowerShell window open while using the Hub.

The first launch of a project may take several minutes while its models and data load. Vector Search Crowding may take longer while preparing its visualization.

### What does `run.py` do?

`run.py` is the main Hub launcher. The `start.ps1` helper starts it using the Python interpreter from the root `.venv`.

You can also start it directly:

```powershell
.\.venv\Scripts\python.exe run.py
```

## Step 6: Stop the Hub

Stop the projects using the Hub controls. To exit the Hub, return to its PowerShell window and press:

```text
Ctrl + C
```

## Verify an existing setup

To check an installation without reinstalling dependencies or downloading models, run:

```powershell
.\setup.ps1 -VerifyOnly
```

This checks artifact hashes, dependency consistency, public model cache entries, and project discovery. It does **not** run full model inference.

## Important research files

The project expects the following existing artifacts:

- **Problem Implementation:** saved SciFact metadata and raw/normalized embeddings.
- **RAG Research:** the matching MS MARCO corpus and FAISS index. Do not reorder the corpus or replace the index independently.
- **Systematic Drift:** complete T5 Model A and B folders, plus the matching `demo_data` files.
- **Vector Search Crowding:** the complete `chroma_db` directory and supporting datasets.

The setup does not retrain models, regenerate embeddings, or rebuild the vector indexes. If a required artifact is missing, obtain the matching file from an authorized project maintainer.

## Troubleshooting

### `py -3.12` is not recognized

Install 64-bit Python 3.12 with the Windows Python launcher, then reopen PowerShell.

### `git lfs` is not recognized

Install Git LFS, reopen PowerShell, and run:

```powershell
git lfs install
```

### Setup reports a missing artifact or checksum mismatch

Check that the repository's Git LFS files were downloaded completely. Obtain any missing artifact from the authorized project maintainer.

Do not rebuild or overwrite research indexes unless you intend to recreate the experiment.

### A Groq project does not generate an answer

Check that your API key is present in the correct local `.env` file and that your provider account has access and available quota.

### A project does not start

Check the local `hub/*.log` files. Make sure the required ports—`8080`, `8020`, `8010`, `8000`, and `9001–9005`—are free.

## Sharing and research use

Before publishing the complete research snapshot, verify the redistribution terms for the datasets, derived indexes, custom T5 checkpoints, and contributor-created materials. Some of these permissions were unconfirmed during project preparation.


