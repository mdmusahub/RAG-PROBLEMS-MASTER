import json
import numpy as np
import pandas as pd
from rag_pipeline import LocalVectorRetriever, EmbeddingPipeline

# Load artifacts
raw_embs = np.load("artifacts/doc_embeddings_raw.npy")
norm_embs = np.load("artifacts/doc_embeddings_norm.npy")
with open("artifacts/corpus_metadata.json", "r", encoding="utf-8") as f:
    corpus_meta = json.load(f)
with open("artifacts/queries.json", "r", encoding="utf-8") as f:
    queries_data = json.load(f)

corpus_ids = [d["doc_id"] for d in corpus_meta]
corpus_docs = [{"_id": d["doc_id"], "title": d["title"], "text": d["text"]} for d in corpus_meta]

pipe = EmbeddingPipeline()
retriever = LocalVectorRetriever(corpus_ids, corpus_docs, raw_embs, norm_embs)

# Let's inspect the exact mathematical decomposition for QID 185
q_item = next(q for q in queries_data if q["qid"] == "185")
q_text = q_item["query"]
gt_cid = q_item["gt_cids"][0]

q_raw = pipe.encode_raw([q_text])[0]
q_norm = pipe.l2_normalize(q_raw.reshape(1, -1))[0]
q_norm_val = np.linalg.norm(q_raw)

# Retrieve top 10 under raw and normalized
res_raw = retriever.search(q_raw, q_norm, top_k=10, mode="problem", ground_truth_ids=[gt_cid])
res_norm = retriever.search(q_raw, q_norm, top_k=10, mode="solution", ground_truth_ids=[gt_cid])

print(f"=== DEEP AUDIT: QID 185 ('{q_text}') ===")
print(f"Query Vector Norm ||q||: {q_norm_val:.4f}")
print(f"Ground Truth Document: {gt_cid}")

gt_raw_match = next((d for d in res_raw if d["doc_id"] == gt_cid), None)
gt_norm_match = next((d for d in res_norm if d["doc_id"] == gt_cid), None)

print(f"\nGround Truth Doc {gt_cid} Performance:")
print(f"   In Problem (Raw IP): Rank #{gt_raw_match['rank'] if gt_raw_match else '>10'}, Score: {gt_raw_match['raw_score'] if gt_raw_match else 'N/A'}")
print(f"   In Solution (Norm):  Rank #{gt_norm_match['rank']}, Cosine Score: {gt_norm_match['cosine_score']:.4f}")
print(f"   Vector Norm ||d||:   {gt_norm_match['vector_norm']:.4f}")
print(f"   Char Length:         {gt_norm_match['char_length']}")

# Look at the 5 documents that ranked ABOVE ground truth in Raw IP:
print("\n--- Why did 5 non-relevant documents rank above the Ground Truth in Raw IP? ---")
gt_norm_val = gt_norm_match['vector_norm']
gt_cos_val = gt_norm_match['cosine_score']

for d in res_raw:
    if d["doc_id"] == gt_cid:
        print(f"-> Rank #{d['rank']} [GROUND TRUTH {d['doc_id']}]: Cosine={d['cosine_score']:.4f}, Norm={d['vector_norm']:.4f}, RawScore={d['raw_score']:.4f}")
    else:
        norm_advantage = d['vector_norm'] - gt_norm_val
        cosine_deficit = d['cosine_score'] - gt_cos_val  # negative means worse directional similarity
        print(f"   Rank #{d['rank']} [Distractor {d['doc_id']}]: Cosine={d['cosine_score']:.4f} ({cosine_deficit:+.4f} vs GT) | Norm={d['vector_norm']:.4f} ({norm_advantage:+.4f} vs GT) | RawScore={d['raw_score']:.4f}")
        print(f"      Proof: {d['vector_norm']:.4f} * {d['cosine_score']:.4f} = {d['vector_norm']*d['cosine_score']:.4f} > {gt_norm_val:.4f} * {gt_cos_val:.4f} = {gt_norm_val*gt_cos_val:.4f}")
