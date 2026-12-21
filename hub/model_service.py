"""Single-worker, loopback-only inference service for Model Hub."""
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Lock
from typing import Literal

import numpy as np
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel, Field

from model_client import MODEL, REVISION

ROOT = Path(__file__).resolve().parents[1]
VECTOR = ROOT / "Vector_Search_Crowding_Demo_Qwen"
app = FastAPI(docs_url=None, redoc_url=None)
embed_lock = Lock()
qwen_lock = Lock()
model = worker = None
loads = 0
auto_device = None


def minilm():
    # All access, including first load, happens under embed_lock.
    global model, loads, auto_device
    if model is None:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(MODEL, revision=REVISION)
        auto_device = model.device
        loads += 1
    return model


@app.get("/health")
def health():
    return dict(launch=os.getenv("HUB_MODEL_LAUNCH"), pid=os.getpid(), revision=REVISION, loads=loads,
                qwen_pid=worker.pid if worker and worker.poll() is None else None)


class Batch(BaseModel):
    device: Literal["cpu", "auto"]
    texts: list[str] = Field(min_length=1, max_length=512)
    mode: Literal["normalized", "default", "raw"]
    batch_size: int = Field(gt=0)


def raw_pool(m, texts, batch_size):
    import torch
    chunks = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            encoded = m.tokenizer(texts[i:i+batch_size], padding=True, truncation=True,
                                  max_length=m.max_seq_length, return_tensors="pt")
            # SciFact requires magnitude before module 2 (Normalize).
            pooled = m[1](m[0](encoded.to(m.device)))["sentence_embedding"]
            chunks.append(pooled.cpu().numpy())
    return np.vstack(chunks).astype(np.float32)


@app.post("/embed")
def embed(batch: Batch):
    with embed_lock:
        m = minilm()
        device = auto_device if batch.device == "auto" else "cpu"
        if str(m.device) != str(device):
            m.to(device)
        if batch.mode == "raw":
            vectors = raw_pool(m, batch.texts, batch.batch_size)
        else:
            options = {"normalize_embeddings": True} if batch.mode == "normalized" else {}
            vectors = m.encode(batch.texts, batch_size=batch.batch_size,
                               show_progress_bar=False, convert_to_numpy=True, **options)
        return dict(revision=REVISION, vectors=vectors.tolist())


@app.post("/architecture")
def architecture():
    with embed_lock:
        return [{"index": i, "name": type(module).__name__, "repr": str(module),
                 "config": json.loads(json.dumps(module.__dict__, default=str))}
                for i, module in enumerate(minilm())]


class Prompt(BaseModel):
    query: str
    context: str


@app.post("/generate")
def generate(prompt: Prompt):
    # Qwen stays in a separate process using the service's root interpreter.
    global worker
    with qwen_lock:
        if worker is None or worker.poll() is not None:
            worker = subprocess.Popen(
                [sys.executable, "-u", str(ROOT / "hub" / "qwen_worker.py")],
                cwd=VECTOR / "backend", stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                text=True, encoding="utf-8")
        worker.stdin.write(json.dumps([prompt.query, prompt.context]) + "\n")
        worker.stdin.flush()
        reply = json.loads(worker.stdout.readline())
        if "answer" not in reply:
            raise RuntimeError("Qwen generation failed")
        return reply


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("HUB_MODEL_PORT", "8020")),
                access_log=False, log_level="warning")
