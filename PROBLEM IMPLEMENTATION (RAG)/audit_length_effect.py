import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from rag_pipeline import SciFactDataLoader

loader = SciFactDataLoader("Data/scifact")
corpus = loader.load_corpus()
queries = loader.load_queries()
qrels = loader.load_qrels()

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Let's inspect text length distribution before and after truncation
sample_docs = corpus[:500]
raw_char_lens = [len(d["title"] + " " + d["text"]) for d in sample_docs]
raw_token_lens = [len(model.tokenizer.tokenize(d["title"] + " " + d["text"])) for d in sample_docs]

print(f"Token length stats for first 500 SciFact abstracts:")
print(f"  Min tokens: {min(raw_token_lens)}")
print(f"  Max tokens: {max(raw_token_lens)}")
print(f"  Mean tokens: {np.mean(raw_token_lens):.1f}")
print(f"  Median tokens: {np.median(raw_token_lens):.1f}")
print(f"  Fraction of documents > 256 tokens: {np.mean([t > 256 for t in raw_token_lens])*100:.1f}%")

# Now let's test chunking into natural passage sizes:
# In standard RAG, chunks are often:
# - Short chunks: ~30-50 tokens (e.g. single sentences, key claims, titles)
# - Medium chunks: ~100-128 tokens (e.g. paragraphs)
# - Long chunks: ~200-256 tokens (e.g. full sections or full abstracts up to model capacity)

chunk_sizes = [15, 30, 60, 120, 240]
norms_by_size = {sz: [] for sz in chunk_sizes}

for d in sample_docs[:100]:
    full_text = d["title"] + " " + d["text"]
    tokens = model.tokenizer.tokenize(full_text)
    for sz in chunk_sizes:
        if len(tokens) >= sz:
            sub_tokens = tokens[:sz]
            sub_text = model.tokenizer.convert_tokens_to_string(sub_tokens)
            enc = model.tokenizer([sub_text], padding=True, truncation=True, max_length=256, return_tensors="pt")
            with torch.no_grad():
                t_emb = model[0](enc)
                p_emb = model[1](t_emb)["sentence_embedding"].cpu().numpy()
                norm = np.linalg.norm(p_emb[0])
                norms_by_size[sz].append(norm)

print("\n--- Systematic Effect of Chunk Length on Vector Norm ---")
for sz in chunk_sizes:
    n_arr = np.array(norms_by_size[sz])
    print(f"Chunk size {sz:3d} tokens: Vector Norm Mean = {n_arr.mean():.4f} +/- {n_arr.std():.4f} (Min: {n_arr.min():.4f}, Max: {n_arr.max():.4f})")
