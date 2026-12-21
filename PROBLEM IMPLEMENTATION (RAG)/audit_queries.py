import json
import numpy as np
import pandas as pd

# Load queries and evaluation summary
with open("artifacts/queries.json", "r", encoding="utf-8") as f:
    queries_data = json.load(f)

with open("artifacts/corpus_metadata.json", "r", encoding="utf-8") as f:
    corpus_meta = json.load(f)

with open("artifacts/eval_summary.json", "r", encoding="utf-8") as f:
    eval_summary = json.load(f)

raw_embs = np.load("artifacts/doc_embeddings_raw.npy")
norm_embs = np.load("artifacts/doc_embeddings_norm.npy")

print(f"Total evaluated queries: {len(queries_data)}")
df_q = pd.DataFrame(queries_data)
print("\nRank shift distribution (raw_rank - norm_rank):")
print(df_q["rank_shift"].describe())

improved = df_q[df_q["rank_shift"] > 0]
degraded = df_q[df_q["rank_shift"] < 0]
unchanged = df_q[df_q["rank_shift"] == 0]

print(f"\nQueries where L2 Normalization IMPROVED relevant doc rank: {len(improved)} ({len(improved)/len(df_q)*100:.1f}%)")
print(f"Queries where L2 Normalization DEGRADED relevant doc rank: {len(degraded)} ({len(degraded)/len(df_q)*100:.1f}%)")
print(f"Queries where rank remained UNCHANGED:                 {len(unchanged)} ({len(unchanged)/len(df_q)*100:.1f}%)")

if len(improved) > 0:
    print("\n--- Top Improvements (L2 Normalization Helped) ---")
    for _, r in improved.sort_values("rank_shift", ascending=False).head(5).iterrows():
        print(f"QID {r['qid']}: Raw Rank #{r['raw_rank']} -> Norm Rank #{r['norm_rank']} (Shift: +{r['rank_shift']}) | '{r['query'][:60]}...'")

if len(degraded) > 0:
    print("\n--- Degraded Queries (Raw was Higher Rank) ---")
    for _, r in degraded.sort_values("rank_shift", ascending=True).head(5).iterrows():
        print(f"QID {r['qid']}: Raw Rank #{r['raw_rank']} -> Norm Rank #{r['norm_rank']} (Shift: {r['rank_shift']}) | '{r['query'][:60]}...'")

# Inspect document lengths and norms
norms = np.array([d["vector_norm"] for d in corpus_meta])
lens = np.array([d["token_len"] for d in corpus_meta])
chars = np.array([d["char_len"] for d in corpus_meta])

print(f"\nCorpus Norms: min={norms.min():.4f}, max={norms.max():.4f}, mean={norms.mean():.4f}, std={norms.std():.4f}")
print(f"Corpus Token Lens: min={lens.min()}, max={lens.max()}, mean={lens.mean():.1f}, std={lens.std():.1f}")
print(f"Correlation (Token Len vs Norm): {np.corrcoef(lens, norms)[0,1]:.4f}")
print(f"Correlation (Char Len vs Norm):  {np.corrcoef(chars, norms)[0,1]:.4f}")
