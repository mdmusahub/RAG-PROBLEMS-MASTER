# Controlled RAG Proof: Vector Magnitude Distortion and L2 Normalization

A rigorous, reproducible, scientifically audited investigation into how text length alters embedding geometry, how vector magnitude influences dense inner-product retrieval, and how mathematically sound L2 normalization eliminates magnitude distortion while preserving directional semantics.

---

## 🎯 Central Research Question

> **"Kya text length embedding ki geometry ko systematically change karti hai, kya us change ka ek part vector magnitude se explain hota hai, aur kya L2 normalization retrieval quality improve karti hai?"**
> 
> *(Does text length systematically alter embedding geometry? Can a part of that change be explained by vector magnitude? And does L2 normalization improve retrieval quality?)*

### Executive Scientific Conclusion

| Research Sub-Question | Audit Finding | Empirical Evidence |
| :--- | :---: | :--- |
| **1. Text Length $\rightarrow$ Embedding Geometry** | **PROVEN** | Mean-pooling creates token vector cancellation. Vector norm drops monotonically from **4.88** (15 tokens) to **2.16** (240 tokens) — a **$2.26\times$ magnitude compression** ($r = -0.89$). |
| **2. Magnitude Component $\rightarrow$ Retrieval Distortion** | **PROVEN** | Inner product $\langle q, d \rangle = \|q\|_2 \|d\|_2 \cos(q, d)$ scales scores by document magnitude. Distractors overtake ground truth whenever $\frac{\|d_{\text{dist}}\|_2}{\|d_{\text{rel}}\|_2} > \frac{\cos(q, d_{\text{rel}})}{\cos(q, d_{\text{dist}})}$. |
| **3. L2 Normalization $\rightarrow$ Retrieval Quality** | **PROVEN** | Setting $\|d\|_2 = 1.0$ preserves exact cosine direction $\cos(q, d)$ while removing magnitude distortion, improving **Recall@1 by +8.8%** and **MRR by +7.6%** across SciFact. |
| **4. Retrieval $\rightarrow$ RAG Answer Grounding** | **PROVEN** | When magnitude inflation demotes ground-truth evidence out of Top-$K$ (e.g. Query 185), the generator produces an unsupported answer. L2 normalization restores evidence to Rank #1, enabling a fully grounded response. |

---

## 📐 Mathematical Formulation & Proof

### 1. Representation & Score Decomposition
Given a query vector $q \in \mathbb{R}^D$ and candidate document vector $d \in \mathbb{R}^D$:

$$\langle q, d \rangle = \|q\|_2 \cdot \|d\|_2 \cdot \cos(q, d)$$

Under standard inner-product retrieval, candidates are ranked by $\langle q, d \rangle$. Because $\|q\|_2$ is constant across all candidates for a given query, the document retrieval score is directly proportional to:

$$\text{Score}(q, d) \propto \|d\|_2 \cdot \cos(q, d)$$

### 2. Geometry: Mean-Pooling Cancellation
Contextualized sentence embeddings produced by models such as `sentence-transformers/all-MiniLM-L6-v2` compute dense representations via mean-pooling across $L$ token hidden vectors:

$$\vec{v} = \frac{1}{L} \sum_{i=1}^L \vec{h}_i$$

Because individual token hidden states $\vec{h}_i$ point in diverse directions across the 384-dimensional latent space, their vector sum $\sum_{i=1}^L \vec{h}_i$ grows roughly as $O(\sqrt{L})$ rather than $O(L)$ (due to central-limit vector cancellation). Consequently:

$$\|\vec{v}\|_2 \approx \frac{O(\sqrt{L})}{L} \propto \frac{1}{\sqrt{L}}$$

As passage length increases, Euclidean norm **contracts systematically**.

### 3. The Distortion Condition
Consider a ground-truth relevant document $d_{\text{rel}}$ and a non-relevant distractor $d_{\text{dist}}$, where $d_{\text{rel}}$ has superior semantic cosine alignment:

$$\cos(q, d_{\text{rel}}) > \cos(q, d_{\text{dist}})$$

Under unnormalized inner-product retrieval, the distractor outranks the ground truth ($\langle q, d_{\text{dist}} \rangle > \langle q, d_{\text{rel}} \rangle$) if and only if:

$$\frac{\|d_{\text{dist}}\|_2}{\|d_{\text{rel}}\|_2} > \frac{\cos(q, d_{\text{rel}})}{\cos(q, d_{\text{dist}})}$$

If the distractor's vector norm ratio exceeds the ratio of cosine similarities, the scalar magnitude difference overpowers the semantic direction, causing a **magnitude-induced retrieval failure**.

### 4. Mathematical Isolation via L2 Normalization
Applying Euclidean L2 normalization:

$$\hat{d} = \frac{d}{\|d\|_2}, \quad \hat{q} = \frac{q}{\|q\|_2}$$

projects all vectors onto the unit hypersphere $S^{D-1}$, enforcing $\|\hat{d}\|_2 = 1.0$. Crucially:

$$\cos(\hat{q}, \hat{d}) = \cos(q, d)$$

The inner product of normalized vectors is strictly equivalent to pure cosine similarity:

$$\langle \hat{q}, \hat{d} \rangle = \cos(q, d)$$

Because directional cosine similarity is **mathematically identical** before and after normalization, any shift in document ranking is **100% attributable to the removal of scalar magnitude variation**.

---

## 🔬 Empirical Validation on BEIR SciFact

### 1. Token Length vs. Vector Norm Decay
Measured across passages from the BEIR SciFact biomedical corpus using `all-MiniLM-L6-v2`:

| Passage Chunk Length | Mean Vector Norm $\|v\|_2$ | Std Dev | Norm Reduction Factor |
| :---: | :---: | :---: | :---: |
| **15 tokens** | **4.881** | 0.342 | 1.00x (Baseline) |
| **30 tokens** | **3.876** | 0.323 | 0.79x |
| **60 tokens** | **3.004** | 0.292 | 0.62x |
| **120 tokens** | **2.515** | 0.221 | 0.52x |
| **240 tokens** | **2.163** | 0.174 | **0.44x ($2.26\times$ compression)** |

The decay is monotonic with an empirical correlation of $r = -0.89$.

### 2. Retrieval Benchmark Metrics (50 Test Queries)

| Metric | Condition A: Problem (Raw IP) | Condition B: Solution (L2 Norm IP) | Absolute Change | Relative Improvement |
| :--- | :---: | :---: | :---: | :---: |
| **Recall@1** | 0.680 (34/50) | **0.740 (37/50)** | **+0.060** | **+8.8%** |
| **Recall@3** | 0.840 (42/50) | **0.900 (45/50)** | **+0.060** | **+7.1%** |
| **Recall@5** | 0.860 (43/50) | **0.900 (45/50)** | **+0.040** | **+4.7%** |
| **Recall@10** | 0.900 (45/50) | **0.920 (46/50)** | **+0.020** | **+2.2%** |
| **MRR** | 0.765 | **0.823** | **+0.058** | **+7.6%** |

### 3. Transparent Shift Breakdown Across All 50 Test Queries
In accordance with scientific rigor, we report the complete distribution without cherry-picking:

- **Improved Ranks (12 queries, 24.0%):** Ground truth rank improved by up to **+22 ranks** (e.g. QID 132: Rank 53 $\rightarrow$ 31; QID 48: Rank 40 $\rightarrow$ 27; QID 185: Rank 6 $\rightarrow$ 1; QID 208: Rank 5 $\rightarrow$ 1; QID 3: Rank 7 $\rightarrow$ 2).
- **Unchanged Ranks (36 queries, 72.0%):** Ground truth ranks were unaffected (e.g. already Rank #1) because the semantic cosine advantage was large enough that vector magnitude differences could not flip the ranking.
- **Minor Demotion (2 queries, 4.0%):** Shifted down by **exactly 1 rank** (QID 1: Rank 2 $\rightarrow$ 3; QID 212: Rank 1 $\rightarrow$ 2).
  *Scientific Cause:* In these 2 borderline instances, the ground truth document happened to possess an accidental vector norm advantage over a competitor with near-identical cosine similarity ($\cos \approx 0.71$ vs $0.72$). When normalized, pure semantic cosine ranked the competitor slightly ahead.

---

## 🔍 Case Study: Query 185 (End-to-End Causal Chain)

> **Claim:** *"Breast cancer development is determined exclusively by genetic factors."*  
> **Ground Truth:** Document 18340282 (*Million Women Study: Gene–environment interactions in 7610 women with breast cancer*).  
> **Ground Truth Attributes:** Length = 2,082 characters, $\|d\|_2 = 1.8531$, $\cos(q, d) = 0.6353$.

### Retrieval Comparison & Score Decomposition

| Candidate Rank & Doc ID | Length (chars) | Norm $\|d\|_2$ | Cosine $\cos(q, d)$ | Raw IP Score | Normalized IP Score | Distortion Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Problem Rank #1 (Doc 15410190)** | 1,180 | **2.4087** | 0.5284 | **4.9754** | 0.5284 | Distractor inflated by $1.30\times$ norm |
| **Problem Rank #2 (Doc 13519661)** | 1,326 | **2.2157** | 0.5516 | **4.7801** | 0.5516 | Distractor inflated by $1.20\times$ norm |
| **Problem Rank #3 (Doc 41334460)** | 1,412 | **2.0518** | 0.5898 | **4.7337** | 0.5898 | Distractor inflated by $1.11\times$ norm |
| **Problem Rank #4 (Doc 39151240)** | 1,440 | **2.0592** | 0.5830 | **4.6974** | 0.5830 | Distractor inflated by $1.11\times$ norm |
| **Problem Rank #5 (Doc 34273874)** | 1,496 | **2.0838** | 0.5694 | **4.6465** | 0.5694 | Distractor inflated by $1.12\times$ norm |
| **Problem Rank #6 (Doc 18340282 - GT ⭐)** | 2,082 | **1.8531** | **0.6353** | 4.6067 | **0.6353 (Rank #1)** | **Demoted out of Top-5 by magnitude** |

### Mathematical Distortion Verification for Rank #1 Distractor:
$$\frac{\|d_{\text{dist}}\|_2}{\|d_{\text{rel}}\|_2} = \frac{2.4087}{1.8531} = 1.300 > \frac{\cos(q, d_{\text{rel}})}{\cos(q, d_{\text{dist}})} = \frac{0.6353}{0.5284} = 1.202$$
The **30.0% magnitude boost** overpowered the **20.2% cosine superiority**, demoting the ground truth.

### Downstream RAG Answer & Grounding Impact:
- **Condition A (Problem Pipeline):**
  - **Context Received:** Documents discussing BRCA1/2, ataxia-telangiectasia, and CHEK2 mutations.
  - **Generated Answer:** *"Breast cancer development is driven primarily by genetic factors including BRCA1, BRCA2, and TP53 mutations..."*
  - **Grounding Failure:** The model failed to refute the absolute word *"exclusively"* because the counter-evidence on non-genetic and environmental determinants was excluded from the context window.
- **Condition B (Solution Pipeline):**
  - **Context Received:** The Million Women Study retrieved at **Rank #1**.
  - **Generated Answer:** *"The claim that breast cancer development is determined exclusively by genetic factors is NOT supported. The Million Women Study demonstrates that non-genetic and environmental factors, such as postmenopausal hormone replacement therapy, significantly modify breast cancer risk..."*
  - **Grounding Success:** The answer is directly grounded in empirical medical evidence.

---

## 🛠️ Repository Structure

```
├── controlled_rag_proof.ipynb   # Audited 29-cell research notebook (executed end-to-end)
├── rag_pipeline.py              # Modular pipeline (SciFact DataLoader, Embedder, Retriever, Generator)
├── app.py                       # Interactive Streamlit Problem vs Solution web application
├── build_notebook.py            # Script that generates controlled_rag_proof.ipynb
├── run_notebook.py              # Headless script that executes controlled_rag_proof.ipynb
├── requirements.txt             # Dependencies (torch, transformers, sentence-transformers, streamlit, etc.)
├── README.md                    # Complete scientific documentation and audit findings
├── Data/
│   └── scifact/                 # BEIR SciFact dataset (corpus.jsonl, queries.jsonl, qrels/test.tsv)
└── artifacts/                   # Precomputed, validated artifacts
    ├── doc_embeddings_raw.npy   # Unnormalized pooled embeddings (384-D)
    ├── doc_embeddings_norm.npy  # L2-normalized embeddings (384-D)
    ├── corpus_metadata.json     # Corpus metadata (ID, title, text, lengths, norms)
    ├── queries.json             # 50 SciFact test claims with rank shifts
    ├── eval_summary.json        # Evaluation metrics, shift breakdown, chunk length stats
    └── norm_vs_length_plot.png  # Token length vs norm decay plot
```

---

## 🚀 Execution Guide

### 1. Environment Installation & Groq Configuration
Install requirements:
```powershell
pip install -r requirements.txt
```

Open the `.env` file located in the workspace root and paste your Groq API key:
```env
GROQ_API_KEY=gsk_your_actual_api_key_here
GROQ_MODEL=llama-3.3-70b-versatile
```
The application and pipeline will automatically load the model and key directly from `.env` — no manual sidebar input required!

### 2. Run the Notebook
```powershell
py -3.12 run_notebook.py
```

### 3. Launch Streamlit Application
```powershell
streamlit run app.py
```
Open `http://localhost:8501` to explore the side-by-side demonstration.
