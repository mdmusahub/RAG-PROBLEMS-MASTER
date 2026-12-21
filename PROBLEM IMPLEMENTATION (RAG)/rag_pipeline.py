"""
RAG Pipeline Module: Scientific Proof of Vector Magnitude Distortion and L2 Normalization
========================================================================================
This module implements a controlled RAG pipeline comparing:
1. Problem: Raw (unnormalized) pooled embeddings evaluated under Inner Product retrieval.
2. Solution: L2-normalized embeddings evaluated under Inner Product retrieval (Cosine Similarity).

Both pipelines share the identical dataset, corpus, chunking, model weights, and retrieval framework.
The only independent variable is the application of mathematically correct L2 normalization.
"""

import json
import csv
import os
import re
import time
import requests
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import sys
from pathlib import Path
_hub = str(Path(__file__).resolve().parents[1] / "hub")
if _hub not in sys.path:
    sys.path.insert(0, _hub)
import model_client

try:
    from dotenv import load_dotenv
    load_dotenv(override=True)
except ImportError:
    pass


class SciFactDataLoader:
    """Loads and manages the BEIR SciFact dataset."""

    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        self.corpus_path = os.path.join(data_dir, "corpus.jsonl")
        self.queries_path = os.path.join(data_dir, "queries.jsonl")
        self.qrels_test_path = os.path.join(data_dir, "qrels", "test.tsv")

    def load_corpus(self) -> List[Dict[str, Any]]:
        """Loads corpus documents with '_id', 'title', and 'text'."""
        corpus = []
        with open(self.corpus_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    corpus.append(json.loads(line))
        return corpus

    def load_queries(self) -> Dict[str, str]:
        """Loads queries mapping query_id -> text."""
        queries = {}
        with open(self.queries_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    queries[item["_id"]] = item["text"]
        return queries

    def load_qrels(self) -> Dict[str, Dict[str, int]]:
        """Loads ground truth relevance mappings query_id -> {corpus_id: score}."""
        qrels = {}
        with open(self.qrels_test_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f, delimiter="\t")
            header = next(reader)  # skip header: query-id, corpus-id, score
            for row in reader:
                if len(row) >= 3:
                    qid, cid, score = row[0], row[1], int(row[2])
                    if qid not in qrels:
                        qrels[qid] = {}
                    qrels[qid][cid] = score
        return qrels


class EmbeddingPipeline:
    """
    Manages embedding generation for 'sentence-transformers/all-MiniLM-L6-v2'.
    
    Independently inspects the SentenceTransformers module pipeline:
      [0] Transformer: BertModel
      [1] Pooling: Mean-pooling layer (word_embedding_dimension=384)
      [2] Normalize: L2 normalization layer
      
    To obtain the unnormalized pooled dense representation, inputs pass through
    module 0 and module 1 only.
    The normalized representation applies L2 normalization: v / ||v||_2.
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = model_client.MiniLM(model_name)
        self.tokenizer = self.model.tokenizer
        self.max_seq_length = self.tokenizer.model_max_length

    def inspect_architecture(self) -> List[Dict[str, Any]]:
        return model_client.request("/architecture")

    def encode_raw(self, texts: List[str], batch_size: int = 64) -> np.ndarray:
        return self.model.raw(texts, batch_size)

    @staticmethod
    def l2_normalize(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
        """Applies mathematical L2 normalization: v_norm = v / ||v||_2."""
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.maximum(norms, eps)
        return (vectors / norms).astype(np.float32)


class LocalVectorRetriever:
    """
    Implements local inner-product retrieval for raw and L2-normalized embeddings.
    Provides identical ranking logic so normalization is the sole experimental variable.
    """

    def __init__(
        self,
        corpus_ids: List[str],
        corpus_docs: List[Dict[str, Any]],
        raw_embeddings: np.ndarray,
        norm_embeddings: np.ndarray,
        tokenizer: Any = None
    ):
        self.corpus_ids = corpus_ids
        self.corpus_docs = corpus_docs
        self.raw_embeddings = raw_embeddings
        self.norm_embeddings = norm_embeddings
        self.doc_map = {doc["_id"]: doc for doc in corpus_docs}
        self.tokenizer = tokenizer

        # Precompute document vector norms and text lengths
        self.doc_raw_norms = np.linalg.norm(raw_embeddings, axis=1)
        self.doc_char_lengths = [
            len(d["title"] + " " + d["text"]) for d in corpus_docs
        ]
        if self.tokenizer:
            self.doc_token_lengths = [
                len(self.tokenizer.tokenize(d["title"] + " " + d["text"]))
                for d in corpus_docs
            ]
        else:
            self.doc_token_lengths = [len(d["title"].split()) + len(d["text"].split()) for d in corpus_docs]

    def search(
        self,
        query_raw: np.ndarray,
        query_norm: np.ndarray,
        top_k: int = 5,
        mode: str = "problem",  # 'problem' (raw IP) or 'solution' (L2 normalized IP)
        ground_truth_ids: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """
        Executes inner-product retrieval under the specified experimental condition.
        """
        gt_set = set(ground_truth_ids) if ground_truth_ids else set()

        if mode == "problem":
            # Problem: Raw embeddings with Inner Product
            scores = np.dot(self.raw_embeddings, query_raw)
        elif mode == "solution":
            # Solution: L2 Normalized embeddings with Inner Product (Cosine)
            scores = np.dot(self.norm_embeddings, query_norm)
        else:
            raise ValueError(f"Unknown mode '{mode}'. Must be 'problem' or 'solution'.")

        ranked_indices = np.argsort(-scores)[:top_k]

        results = []
        for rank, idx in enumerate(ranked_indices, start=1):
            cid = self.corpus_ids[idx]
            doc = self.doc_map[cid]

            # Calculate both raw dot product and cosine similarity for transparency
            raw_score = float(np.dot(self.raw_embeddings[idx], query_raw))
            cosine_score = float(np.dot(self.norm_embeddings[idx], query_norm))

            results.append({
                "rank": rank,
                "doc_id": cid,
                "title": doc["title"],
                "text": doc["text"],
                "full_text": doc["title"] + " " + doc["text"],
                "retrieval_score": float(scores[idx]),
                "raw_score": raw_score,
                "cosine_score": cosine_score,
                "vector_norm": float(self.doc_raw_norms[idx]),
                "normalized_norm": float(np.linalg.norm(self.norm_embeddings[idx])),
                "char_length": self.doc_char_lengths[idx],
                "token_length": self.doc_token_lengths[idx],
                "is_relevant": cid in gt_set
            })

        return results

    def get_full_ranking(
        self,
        query_raw: np.ndarray,
        query_norm: np.ndarray,
        mode: str = "problem"
    ) -> List[str]:
        """Returns all corpus document IDs sorted by retrieval score under the specified mode."""
        if mode == "problem":
            scores = np.dot(self.raw_embeddings, query_raw)
        elif mode == "solution":
            scores = np.dot(self.norm_embeddings, query_norm)
        else:
            raise ValueError(f"Unknown mode '{mode}'. Must be 'problem' or 'solution'.")
        ranked_indices = np.argsort(-scores)
        return [self.corpus_ids[idx] for idx in ranked_indices]


def compute_retrieval_metrics(
    retrieved_docs: List[Dict[str, Any]],
    ground_truth_ids: List[str],
    k: int = 5,
    full_ranking_cids: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Computes rigorous retrieval evaluation metrics for a query against benchmark ground truth:
    - Hit Rate@K (Success@K): 1.0 if at least 1 ground-truth document was retrieved in Top-K, else 0.0
    - Recall@K: Proportion of total benchmark ground-truth documents retrieved in Top-K (|Hits| / |GT|)
    - Precision@K: Proportion of retrieved Top-K candidates that are benchmark ground truth (|Hits| / K)
    - Reciprocal Rank (RR): 1 / rank of first ground-truth document in the ranked list (dataset mean is MRR)
    - First Relevant Rank: 1-based rank position of the first ground-truth document
    - Ground Truth Count: Total ground-truth documents annotated for this claim in benchmark qrels
    - Hits Count: Number of ground-truth documents retrieved in Top-K
    - Matched GT IDs: List of ground-truth document IDs found in Top-K
    """
    gt_set = set(ground_truth_ids) if ground_truth_ids else set()
    total_gt = len(gt_set)
    top_k_docs = retrieved_docs[:k]
    retrieved_ids = [d["doc_id"] for d in top_k_docs]

    hits = [cid for cid in retrieved_ids if cid in gt_set]
    hit_count = len(hits)

    hit_rate = 1.0 if hit_count > 0 else 0.0
    recall = (hit_count / total_gt) if total_gt > 0 else 0.0
    precision = (hit_count / k) if k > 0 else 0.0

    # Calculate reciprocal rank from Top-K or full ranking
    first_rel_rank = None
    if hit_count > 0:
        first_rel_rank = min(d["rank"] for d in top_k_docs if d["doc_id"] in gt_set)
    elif full_ranking_cids is not None:
        for r_idx, cid in enumerate(full_ranking_cids, start=1):
            if cid in gt_set:
                first_rel_rank = r_idx
                break

    reciprocal_rank = (1.0 / first_rel_rank) if first_rel_rank is not None else 0.0

    return {
        "k": k,
        "total_gt": total_gt,
        "hits_count": hit_count,
        "hit_rate": hit_rate,
        "recall": recall,
        "precision": precision,
        "first_rel_rank": first_rel_rank,
        "reciprocal_rank": reciprocal_rank,
        "matched_gt_ids": hits
    }


class RAGAnswerGenerator:
    """
    Generates RAG answers and assesses grounding based strictly on retrieved Top-K evidence.
    Uses Groq LLM (e.g. Llama-3.3-70B-Versatile or Llama-3.1-8B-Instant) as the dedicated generator.
    """

    @staticmethod
    def generate_answer(
        query: str,
        retrieved_docs: List[Dict[str, Any]],
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        allow_fallback: bool = True
    ) -> Dict[str, Any]:
        """
        Generates an answer from the retrieved evidence context using Groq.
        Fetches the model and API key from .env / environment automatically.
        """
        # Build context from retrieved documents
        context_blocks = []
        for doc in retrieved_docs:
            context_blocks.append(f"Document [{doc['doc_id']}] Title: {doc['title']}\nAbstract: {doc['text']}")
        full_context = "\n\n".join(context_blocks)

        has_gt_evidence = any(d.get("is_relevant", False) for d in retrieved_docs)
        
        # Dynamically reload .env to catch newly updated keys without restarting Python
        try:
            from dotenv import load_dotenv
            load_dotenv(override=True)
        except ImportError:
            pass

        # Automatically resolve API key and model from parameters or .env
        groq_key = (api_key or os.environ.get("GROQ_API_KEY", "")).strip().strip('"').strip("'")
        groq_model = (model or os.environ.get("GROQ_MODEL", "qwen/qwen3.8-27b")).strip().strip('"').strip("'")
        is_valid_key = bool(groq_key and groq_key != "your_groq_api_key_here" and len(groq_key) > 10)

        # 1. Primary: Groq API Execution
        if is_valid_key:
            system_prompt = (
                "You are an AI scientific assistant.\n"
                "Evaluate the scientific claim STRICTLY using the retrieved context.\n"
                "Be extremely clear, direct, and concise (under 3 sentences total). Avoid dense jargon.\n"
                "Do NOT include any 'Verdict' heading or labels like 'Verdict: REFUTED' or 'Verdict: SUPPORTED'.\n\n"
                "REQUIRED FORMAT (Keep it short and simple):\n"
                "**💬 Simple Explanation:**\n"
                "[1 to 2 simple, plain English sentences directly stating if the claim is true or false and why.]\n\n"
                "**📄 Evidence:**\n"
                "[1 short sentence citing the main Document ID (e.g. Doc [18340282]) and its key finding.]"
            )

            user_prompt = (
                f"Retrieved Scientific Context:\n"
                f"{full_context}\n\n"
                f"Claim to Evaluate: \"{query}\"\n\n"
                f"Simple Scientific Evaluation:"
            )

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]

            answer_text = None
            last_error = None

            # Attempt execution with automatic rate-limit retry (OTPM budget management) and REST fallback
            for attempt in range(3):
                # Try Groq SDK first
                try:
                    from groq import Groq
                    client = Groq(api_key=groq_key)
                    response = client.chat.completions.create(
                        model=groq_model,
                        messages=messages,
                        temperature=0.0,
                        max_tokens=180
                    )
                    answer_text = response.choices[0].message.content.strip()
                    break
                except Exception as sdk_err:
                    err_str = str(sdk_err)
                    if "429" in err_str or "rate_limit" in err_str.lower():
                        match = re.search(r"try again in ([\d\.]+)s", err_str)
                        wait_sec = float(match.group(1)) + 1.0 if match else 3.5
                        time.sleep(wait_sec)
                        continue

                    # Direct REST API fallback
                    try:
                        headers = {"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"}
                        payload = {
                            "model": groq_model,
                            "messages": messages,
                            "temperature": 0.0,
                            "max_tokens": 180
                        }
                        r = requests.post(
                            "https://api.groq.com/openai/v1/chat/completions",
                            headers=headers,
                            json=payload,
                            timeout=30
                        )
                        if r.status_code == 200:
                            answer_text = r.json()["choices"][0]["message"]["content"].strip()
                            break
                        elif r.status_code == 429:
                            err_msg = r.json().get("error", {}).get("message", "")
                            match = re.search(r"try again in ([\d\.]+)s", err_msg)
                            wait_sec = float(match.group(1)) + 1.0 if match else 3.5
                            time.sleep(wait_sec)
                            continue
                        else:
                            last_error = f"HTTP {r.status_code}: {r.text}"
                    except Exception as rest_err:
                        last_error = str(rest_err)

            if answer_text:
                return {
                    "answer": answer_text,
                    "context_used": full_context,
                    "provider": f"Groq ({groq_model})",
                    "model": groq_model,
                    "has_relevant_evidence": has_gt_evidence,
                    "status": "success"
                }
            else:
                return {
                    "answer": f"❌ **Groq Generation Notice:** Unable to complete response from Groq ({groq_model}): {last_error}\n\nPlease check your Groq API rate limits or network connection.",
                    "context_used": full_context,
                    "provider": f"Groq ({groq_model})",
                    "model": groq_model,
                    "has_relevant_evidence": has_gt_evidence,
                    "status": "error"
                }

        # 2. Fallback / Notice ONLY if key is not pasted in .env
        query_words = set(re.findall(r"\w+", query.lower())) - {
            "a", "an", "the", "in", "of", "and", "or", "is", "are", "with", "by", "to", "for", "that", "this", "on", "at"
        }
        matched_sentences = []
        for doc in retrieved_docs:
            sentences = re.split(r"(?<=[.!?])\s+", doc["text"])
            for s in sentences:
                s_words = set(re.findall(r"\w+", s.lower()))
                overlap = query_words.intersection(s_words)
                if len(overlap) >= 2:
                    matched_sentences.append((len(overlap), doc["doc_id"], doc["title"], s.strip()))
        matched_sentences.sort(key=lambda x: x[0], reverse=True)

        if has_gt_evidence:
            rel_doc = next(d for d in retrieved_docs if d.get("is_relevant", False))
            answer = (
                f"⚡ **Groq Generator ({groq_model}):**\n\n"
                f"🔑 **Awaiting API Key:** Paste your key into `.env` (`GROQ_API_KEY=gsk_...`) to activate real-time generation.\n\n"
                f"**Evidence Status in Context:** Ground-truth study *\"{rel_doc['title']}\"* (Doc [{rel_doc['doc_id']}]) is present in Top-{len(retrieved_docs)}.\n\n"
            )
            rel_sentences = re.split(r"(?<=[.!?])\s+", rel_doc["text"])
            if rel_sentences:
                answer += f"> *\"{rel_sentences[0]}\"*\n\n"
        else:
            top_title = retrieved_docs[0]["title"] if retrieved_docs else "Unknown"
            answer = (
                f"⚡ **Groq Generator ({groq_model}):**\n\n"
                f"🔑 **Awaiting API Key:** Paste your key into `.env` (`GROQ_API_KEY=gsk_...`) to activate real-time generation.\n\n"
                f"**Evidence Status in Context:** Definite ground-truth counter-evidence was **excluded** from Top-{len(retrieved_docs)}. "
                f"Retrieved context contains tangential papers (*\"{top_title}\"*).\n\n"
            )
            if matched_sentences:
                answer += f"Partial context snippet from Doc [{matched_sentences[0][1]}]:\n> *\"{matched_sentences[0][3]}\"*\n\n"

        return {
            "answer": answer,
            "context_used": full_context,
            "provider": f"Groq ({groq_model})",
            "model": groq_model,
            "has_relevant_evidence": has_gt_evidence,
            "status": "awaiting_key"
        }
