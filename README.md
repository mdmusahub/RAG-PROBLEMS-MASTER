# Ethical Intelligence Research Hub

Five research demos run through one Windows Python 3.12 environment. The launcher starts the shared MiniLM service when needed. Qwen runs in its own process using the same interpreter. Use these root instructions for the integrated Hub. Older per-project instructions describe standalone environments.

**Before publishing:** the ignore rules now allow research data and trained checkpoints into Git. Permission to redistribute all of them has **not** been established. Review [sharing requirements](#sharing-requirements) before staging. Do not publish the full snapshot until that review is complete.

## Windows quick start

Use a short local directory, 64-bit Python 3.12 with the Windows `py` launcher (tested with 3.12.10), Git for Windows and [Git LFS](https://git-lfs.com/). Install Python from [Python for Windows](https://www.python.org/downloads/windows/). Allow internet access for package and public model downloads. Check the repository and its artifacts are from a trusted source before running scripts.

After an authorized repository is available, replace the placeholder with its actual clone URL. Use Git with LFS, since a ZIP or browser upload may leave only pointers or omit the large files.

```powershell
py -3.12 -V
git --version
git lfs version
git lfs install
git clone "<repository-clone-url>" ModelHub
Set-Location ModelHub
.\setup.ps1
.\start.ps1
```

If local execution policy prevents launching a reviewed script, use a process-only invocation where allowed, e.g. `powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1`. Use the same form for `start.ps1`.

Open [the local Hub](http://127.0.0.1:8080). Keep the terminal open. Select one of the five demos to launch it. Initial downloads, model loading and Vector Search's UMAP visualization can take several minutes. The Hub waits up to eight minutes for Vector Search. Use Stop for a demo or Ctrl+C in the Hub terminal to exit. Use a trusted local machine and avoid exposing the demo ports to the internet.

### What setup does

- Creates a missing root `.venv` using `py -3.12 -m venv .venv`. An existing environment must use 64-bit Python 3.12. There is no activation step.
- Runs `git lfs pull` in a normal checkout and checks every file in `hub/research-sha256.json`. Missing files, unresolved pointers and changed content stop setup. No training, ingestion or index rebuild is performed.
- Installs `requirements.txt`, runs `pip check`, fetches the public model files and verifies that the launcher discovers five projects. Use only this root requirements file. Project-specific manifests contain conflicting pins.
- Creates missing Groq configuration files from blank templates. Existing credentials are preserved. Live cloud answers require the manual key step below.

For an existing installation, `.\setup.ps1 -VerifyOnly` skips downloads, installation and configuration creation. It checks artifact hashes, installed dependency consistency, public model cache entries and project discovery. It does not perform inference. `-Offline` skips LFS and package indexes and requires the research snapshot, public model caches and installed packages or an offline wheel source via `PIP_FIND_LINKS`.

### API keys

Open each local file in an editor and fill in `GROQ_API_KEY` with your own key for live answers. Leave the project-specific model names in the templates unless you intend to change the experiment.

| File created by setup | Default Groq model |
|---|---|
| `PROBLEM IMPLEMENTATION (RAG)/.env` | `qwen/qwen3.8-27b` |
| `rag-research/.env` | `openai/gpt-oss-120b` |

Avoid a global `GROQ_MODEL` override. RAG Research uses the local backend on 8010. NeuroLens defaults to demo mode. For optional live generation, copy `neurolens_ai/.env.example` to `neurolens_ai/.env` and configure `LLM_PROVIDER`, `LLM_API_KEY` and `LLM_MODEL_NAME`. Keep credentials out of Git, example files, notebooks and screenshots. Provider availability and quota depend on the account.

## Research snapshot

An authorized checkout needs about **809 MiB of research inputs**, including about **802.5 MiB across 14 LFS files** in the prepared snapshot. Allow additional disk space for the local LFS object store, Python packages, caches and model downloads. The manifest lists exact relative paths and SHA-256 digests. If an artifact is unavailable from LFS, obtain the matching original from its authorized maintainer. There is no alternate public bundle configured.

| Application | Included inputs and expected behavior |
|---|---|
| NeuroLens AI | `neurolens_ai/data/` contains the default reference/current CSVs and six text documents. Its private SQLite database is created locally. |
| Problem Implementation | `PROBLEM IMPLEMENTATION (RAG)/artifacts/` contains SciFact metadata, queries, evaluation summary and two 1,041 by 384 arrays (about 4.7 MiB total). Raw and normalized arrays are distinct. |
| RAG Research | `rag-research/msmarco_100k.jsonl` (33.3 MiB) and `msmarco_minilm_100k.index` (147.3 MiB) are one ordered pair. Never sort the JSONL or substitute another index. The active backend constructs BM25 from the corpus. |
| Systematic Drift | Both complete `systematic drift/models/chat_model_a/` and `chat_model_b/` folders (233 MiB each) and matching `demo_data/` bundle, bases and avatars. Stock T5-small cannot substitute for these trained models. |
| Vector Search Crowding | Under `Vector_Search_Crowding_Demo_Qwen/backend/`, keep the entire closed `chroma_db/` tree (134 MiB) with SQLite and all five HNSW files. The reference collection is `support_knowledge` with 27,721 vectors. The two CSVs in `data/` (23.4 MiB) support the ingestion feature. Do not use forced re-ingestion to verify the existing experiment. |

This package targets interactive use. The source SciFact archive, extra training data, historical checkpoints, saved notebook outputs, training snapshots and redundant BM25 export are excluded. Offline training and audit scripts may require separate inputs. Keep the five application directory names unchanged. The launcher also scans other top-level directories.

### Public models downloaded separately

| Upstream model | Approximate weight size | Cache behavior |
|---|---:|---|
| [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | 87 MiB | Hugging Face cache, revision from `hub/model_client.py` |
| [MS MARCO cross-encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2) | 87 MiB | Hugging Face cache, follows upstream main as in RAG Research |
| [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | 2.88 GiB | Pinned revision from `backend/llm.py`, under the Vector backend's ignored `models/` directory |

Setup prepares the files. Loading into memory still happens on demand. The cross-encoder is not revision-pinned, so future upstream changes may affect results.

## Check the setup

In another PowerShell terminal, run the following after launching both RAG demos and Vector Search.

```powershell
Invoke-RestMethod http://127.0.0.1:8080/api/models | Select-Object title,status
Invoke-RestMethod http://127.0.0.1:8020/health | Select-Object loads,revision
Invoke-RestMethod http://127.0.0.1:8010/health | Select-Object -ExpandProperty retrieval
Invoke-RestMethod http://127.0.0.1:8000/status | Select-Object ready,rows,vectors_in_chroma
```

Expect five demos, one MiniLM load after the first embedding, both RAG files present, and 27,721 Chroma vectors. Test NeuroLens token traces, raw versus normalized SciFact results, reranked RAG results, both live T5 replies and naive versus filtered search with Qwen generation. Approximate rankings and visualization cluster counts can vary. Keep ports 8080, 8020, 8010, 8000 and 9001?9005 free before starting. For startup problems inspect local `hub/*.log` files privately.

## Sharing requirements

- Microsoft describes [MS MARCO](https://microsoft.github.io/msmarco/) as intended for non-commercial research. Public redistribution of this subset and its derived index is **unconfirmed**. Obtain permission or withhold both.
- [SciFact terms](https://github.com/allenai/scifact/blob/master/LICENSE.md) identify CC BY 4.0 for claims and evidence annotations and ODC-By 1.0 for abstracts. Check provenance, attribution and obligations for this transformed subset and its embeddings.
- The [Bitext dataset card](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) lists CDLA-Sharing-1.0. Verify the exact local source, transformations, technical ticket rights and redistribution of the Chroma documents and vectors.
- The public model cards above and [T5-small](https://huggingface.co/google-t5/t5-small) list Apache 2.0. Check the checkpoint notices, training data rights, contributor and institution approvals for both fine-tunes, demo data, NeuroLens materials and project code. No blanket license is asserted here.

### Maintainer checks before upload

1. Clear the rights above first. If a required file must be withheld, arrange an authorized delivery method and document it before promising a complete clone.
2. Stop all applications and database writers. Run `.\setup.ps1 -VerifyOnly` against the intended original snapshot. Never stage a live database, a partial directory or an index with pending SQLite journal/WAL changes. Keep a clean distribution copy separate from working data. If verification fails, investigate before publishing.
3. Once you have created your own repository, install Git LFS **before** adding data. Keep `.gitattributes` with the project. Use Git with LFS rather than the browser file uploader. Check your hosting storage and bandwidth allowance. See [GitHub LFS configuration](https://docs.github.com/en/repositories/working-with-files/managing-large-files/configuring-git-large-file-storage).
4. Check `git check-attr filter -- "systematic drift/models/chat_model_a/model.safetensors" rag-research/msmarco_minilm_100k.index` for `lfs`. After staging, inspect `git lfs ls-files`, `git status --short` and the staged diff for all expected assets and absence of secrets, environments and backups.
5. Validate a new clone on another Windows machine. This local preparation does not establish a successful remote LFS upload, fresh clone or uncached model download.
