"""Loopback client for the Hub's local inference worker."""
from http.client import HTTPConnection
import json
import os

import numpy as np

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def request(route, **payload):
    conn = HTTPConnection("127.0.0.1", int(os.getenv("HUB_MODEL_PORT", "8020")), timeout=600)
    try:
        conn.request("POST", route, json.dumps(payload), {"Content-Type": "application/json"})
        response = conn.getresponse()
        data = response.read()
        if response.status != 200:
            raise RuntimeError(f"Model Hub {route} failed (HTTP {response.status})")
        return json.loads(data)
    except ConnectionError as exc:
        raise RuntimeError("Start the Model Hub local service with python hub/model_service.py") from exc
    finally:
        conn.close()


class MiniLM:
    def __init__(self, model_name, device=None):
        self.device = device or 'auto'
        if model_name not in (MODEL, MODEL.split("/")[-1]):
            raise ValueError("Unexpected MiniLM checkpoint")
        self.model_name = model_name

    @property
    def tokenizer(self):
        if not hasattr(self, "_tokenizer"):
            from transformers import AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
            self._tokenizer.model_max_length = 256
        return self._tokenizer

    def encode(self, texts, *, normalize_embeddings=None, batch_size=32,
               show_progress_bar=False, convert_to_numpy=True):
        mode = "normalized" if normalize_embeddings else "default"
        return self._vectors(texts, mode, batch_size)

    def raw(self, texts, batch_size):
        return self._vectors(texts, "raw", batch_size)

    def _vectors(self, texts, mode, batch_size):
        chunks = []
        for i in range(0, len(texts), 512):
            result = request("/embed", texts=texts[i:i+512], mode=mode, batch_size=batch_size, device=self.device)
            if result["revision"] != REVISION:
                raise RuntimeError("Unexpected MiniLM revision")
            chunks.append(np.asarray(result["vectors"], dtype=np.float32))
        return np.vstack(chunks) if chunks else np.empty((0, 384), dtype=np.float32)


class QwenClient:
    def generate(self, query, context):
        return request("/generate", query=query, context=context)["answer"]
