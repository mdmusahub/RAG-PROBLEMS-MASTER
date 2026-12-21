"""
Streamlit Application: RAG Problem vs Solution Proof
===================================================
A clean, minimal, side-by-side demonstration comparing:
  🔴 Problem RAG (Unnormalized Vectors + Raw Inner Product)
  vs.
  🟢 Solution RAG (L2-Normalized Vectors + Cosine Similarity)
Powered by Groq LLM on the SciFact benchmark.
"""

import os
import json
import html
import numpy as np
import pandas as pd
import streamlit as st

try:
    from dotenv import load_dotenv
    load_dotenv(override=True)
except ImportError:
    pass

# Import core RAG pipeline components and evaluation logic
from rag_pipeline import (
    EmbeddingPipeline,
    LocalVectorRetriever,
    RAGAnswerGenerator,
    compute_retrieval_metrics
)

# -----------------------------------------------------------------------------
# PAGE CONFIGURATION & MINIMAL HIGH-CONTRAST STYLING
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="RAG Problem vs Solution Proof",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    /* Force crisp dark text across the application */
    html, body, [data-testid="stAppViewContainer"], .main {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
    }
    
    .app-title {
        font-size: 2.0rem;
        font-weight: 700;
        color: #0F172A !important;
        margin-bottom: 0.2rem;
    }
    .app-subtitle {
        font-size: 1.0rem;
        color: #475569 !important;
        margin-bottom: 1.3rem;
    }
    
    .claim-box {
        background-color: #F8FAFC;
        border-left: 5px solid #2563EB;
        border-top: 1px solid #E2E8F0;
        border-right: 1px solid #E2E8F0;
        border-bottom: 1px solid #E2E8F0;
        padding: 14px 18px;
        border-radius: 0 8px 8px 0;
        font-size: 1.05rem;
        color: #0F172A !important;
        margin-bottom: 12px;
    }
    .claim-box * {
        color: #0F172A !important;
    }

    /* Ground-Truth Reference Card */
    .gt-reference-card {
        background-color: #F8FAFC;
        border: 1px solid #CBD5E1;
        border-left: 5px solid #0EA5E9;
        border-radius: 0 8px 8px 0;
        padding: 12px 16px;
        margin-bottom: 20px;
    }
    .gt-reference-card * {
        color: #0F172A !important;
    }

    /* Metrics Legend / One-Liner Guide Card */
    .metrics-legend-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-left: 5px solid #6366F1;
        border-radius: 0 8px 8px 0;
        padding: 12px 16px;
        margin-bottom: 18px;
    }
    .metrics-legend-card * {
        color: #0F172A !important;
    }

    /* Column Headers */
    .col-header-problem {
        font-size: 1.25rem;
        font-weight: 700;
        color: #991B1B !important;
        padding-bottom: 8px;
        border-bottom: 2px solid #FCA5A5;
        margin-bottom: 14px;
    }
    .col-header-solution {
        font-size: 1.25rem;
        font-weight: 700;
        color: #166534 !important;
        padding-bottom: 8px;
        border-bottom: 2px solid #86EFAC;
        margin-bottom: 14px;
    }

    /* Groq Answer Cards */
    .answer-card-problem {
        background-color: #FFF1F2;
        border-left: 5px solid #E11D48;
        border-top: 1px solid #FECDD3;
        border-right: 1px solid #FECDD3;
        border-bottom: 1px solid #FECDD3;
        padding: 18px 20px;
        border-radius: 0 8px 8px 0;
        color: #4C0519 !important;
        font-size: 0.96rem;
        line-height: 1.6;
        margin-bottom: 16px;
    }
    .answer-card-problem * {
        color: #4C0519 !important;
    }

    .answer-card-solution {
        background-color: #F0FDF4;
        border-left: 5px solid #16A34A;
        border-top: 1px solid #BBF7D0;
        border-right: 1px solid #BBF7D0;
        border-bottom: 1px solid #BBF7D0;
        padding: 18px 20px;
        border-radius: 0 8px 8px 0;
        color: #064E3B !important;
        font-size: 0.96rem;
        line-height: 1.6;
        margin-bottom: 16px;
    }
    .answer-card-solution * {
        color: #064E3B !important;
    }

    .answer-card-problem h3, .answer-card-solution h3 {
        font-size: 1.15rem;
        font-weight: 700;
        margin-top: 0px;
        margin-bottom: 8px;
    }
    .answer-card-problem h4, .answer-card-solution h4 {
        font-size: 1.02rem;
        font-weight: 700;
        margin-top: 10px;
        margin-bottom: 6px;
    }
    .answer-card-problem p, .answer-card-solution p {
        margin-bottom: 8px;
    }
    .answer-card-problem ul, .answer-card-solution ul {
        margin-top: 4px;
        margin-bottom: 8px;
        padding-left: 20px;
    }
    .answer-card-problem li, .answer-card-solution li {
        margin-bottom: 5px;
    }

    /* Metric Cards */
    .eval-container-problem {
        background-color: #FFF5F5;
        border: 1px solid #FED7D7;
        border-radius: 8px;
        padding: 12px 14px;
        margin-bottom: 16px;
    }
    .eval-container-solution {
        background-color: #F0FDF4;
        border: 1px solid #BBF7D0;
        border-radius: 8px;
        padding: 12px 14px;
        margin-bottom: 16px;
    }

    /* Relevance Badges */
    .badge-gt {
        background-color: #16A34A;
        color: #FFFFFF !important;
        padding: 3px 8px;
        border-radius: 4px;
        font-size: 0.75rem;
        font-weight: 700;
    }
    .badge-distractor {
        background-color: #64748B;
        color: #FFFFFF !important;
        padding: 3px 8px;
        border-radius: 4px;
        font-size: 0.75rem;
        font-weight: 600;
    }

    /* Document Cards */
    .doc-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 6px;
        padding: 12px 14px;
        margin-bottom: 10px;
    }
    .doc-card * {
        color: #1E293B !important;
    }
    .doc-card-gt {
        background-color: #F0FDF4;
        border: 1px solid #86EFAC;
        border-radius: 6px;
        padding: 12px 14px;
        margin-bottom: 10px;
    }
    .doc-card-gt * {
        color: #064E3B !important;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# RESOURCE LOADING
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading embeddings and model...")
def load_resources():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    artifacts_dir = os.path.join(base_dir, "artifacts")

    raw_embs = np.load(os.path.join(artifacts_dir, "doc_embeddings_raw.npy"))
    norm_embs = np.load(os.path.join(artifacts_dir, "doc_embeddings_norm.npy"))

    with open(os.path.join(artifacts_dir, "corpus_metadata.json"), "r", encoding="utf-8") as f:
        corpus_meta = json.load(f)

    with open(os.path.join(artifacts_dir, "queries.json"), "r", encoding="utf-8") as f:
        queries_data = json.load(f)

    eval_summary = None
    eval_summary_path = os.path.join(artifacts_dir, "eval_summary.json")
    if os.path.exists(eval_summary_path):
        with open(eval_summary_path, "r", encoding="utf-8") as f:
            eval_summary = json.load(f)

    embed_pipeline = EmbeddingPipeline()

    corpus_ids = [doc["doc_id"] for doc in corpus_meta]
    corpus_docs = [{"_id": d["doc_id"], "title": d["title"], "text": d["text"]} for d in corpus_meta]
    retriever = LocalVectorRetriever(
        corpus_ids=corpus_ids,
        corpus_docs=corpus_docs,
        raw_embeddings=raw_embs,
        norm_embeddings=norm_embs,
        tokenizer=embed_pipeline.tokenizer
    )

    return embed_pipeline, retriever, queries_data, eval_summary

embed_pipeline, retriever, queries_data, eval_summary = load_resources()

# Automatically fetch Groq config from .env
groq_model = os.environ.get("GROQ_MODEL", "qwen/qwen3.8-27b").strip().strip('"').strip("'")
groq_key = os.environ.get("GROQ_API_KEY", "").strip().strip('"').strip("'")

# -----------------------------------------------------------------------------
# APPLICATION HEADER
# -----------------------------------------------------------------------------
st.markdown('<div class="app-title">🔬 RAG Problem vs. Solution Proof</div>', unsafe_allow_html=True)
st.markdown(
    f'<div class="app-subtitle">'
    f'Demonstration comparing unnormalized retrieval against L2-normalized retrieval on SciFact. '
    f'Answers generated in real-time by <b>Groq (<code>{groq_model}</code>)</b>.'
    f'</div>',
    unsafe_allow_html=True
)

# -----------------------------------------------------------------------------
# QUERY SELECTION & BENCHMARK GROUND TRUTH REFERENCE
# -----------------------------------------------------------------------------
def format_claim_dropdown(q):
    shift = q.get("rank_shift", 0)
    raw_r = q.get("raw_rank", 1)
    norm_r = q.get("norm_rank", 1)
    if shift > 0:
        tag = f"⭐ [L2 Rescued: #{raw_r} ➔ #{norm_r}]"
    elif shift < 0:
        tag = f"⚠️ [Shift: #{raw_r} ➔ #{norm_r}]"
    else:
        tag = f"[Both Rank #{raw_r}]"
    return f"{tag} {q['query']}"

filter_col1, filter_col2 = st.columns([1, 2])
with filter_col1:
    claim_filter = st.selectbox(
        "Filter Benchmark Claims:",
        ["All Claims (50)", "⭐ Normalization Rescued / Improved (12)", "Identical Retrieval (36)", "Minor Shifts (2)"],
        index=0,
        help="Filter SciFact claims by benchmark behavior to inspect both rescued cases and identical cases."
    )

if "Improved" in claim_filter:
    filtered_queries = [q for q in queries_data if q.get("rank_shift", 0) > 0]
elif "Identical" in claim_filter:
    filtered_queries = [q for q in queries_data if q.get("rank_shift", 0) == 0]
elif "Minor" in claim_filter:
    filtered_queries = [q for q in queries_data if q.get("rank_shift", 0) < 0]
else:
    filtered_queries = queries_data

default_idx = 0
for i, q in enumerate(filtered_queries):
    if q["qid"] == "185":
        default_idx = i
        break

with filter_col2:
    selected_query_obj = st.selectbox(
        "Select a SciFact Test Claim to evaluate:",
        filtered_queries,
        index=default_idx,
        format_func=format_claim_dropdown,
        help="Select a scientific claim. The badge indicates whether L2 normalization altered the rank of ground-truth evidence."
    )

selected_query = selected_query_obj["query"]
target_gt_cids = selected_query_obj["gt_cids"]

st.markdown(f'<div class="claim-box"><b>Active Scientific Claim:</b><br>"{html.escape(selected_query)}"</div>', unsafe_allow_html=True)

# Build Ground-Truth Evidence reference display
gt_items_html = []
for cid in target_gt_cids:
    if cid in retriever.doc_map:
        doc_title = html.escape(retriever.doc_map[cid]["title"])
        gt_items_html.append(f"• <b>Doc [{cid}]</b>: <i>\"{doc_title}\"</i>")
    else:
        gt_items_html.append(f"• <b>Doc [{cid}]</b>")
gt_list_formatted = "<br>".join(gt_items_html)

st.markdown(
    f'<div class="gt-reference-card">'
    f'<div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">'
    f'<span style="font-weight: 700; font-size: 0.95rem;">🎯 Benchmark Ground-Truth Evidence (BEIR SciFact <code>qrels</code>)</span>'
    f'<span class="badge-gt">{len(target_gt_cids)} Ground-Truth Evidence Paper{"s" if len(target_gt_cids) > 1 else ""}</span>'
    f'</div>'
    f'<div style="font-size: 0.9rem; margin-bottom: 8px;">{gt_list_formatted}</div>'
    f'<div style="font-size: 0.82rem; color: #475569; border-top: 1px dashed #CBD5E1; padding-top: 6px; line-height: 1.45;">'
    f'<b>💡 Correctness vs. Ranking Signal:</b> Inner-product similarity scores (Raw IP or Cosine) are purely '
    f'<i>ranking signals</i> used to sort candidate documents. A higher numerical score does <b>not</b> prove a document '
    f'is correct or relevant. In this benchmark, correctness is established strictly by comparison against '
    f'<b>SciFact Ground-Truth Evidence</b> (peer-reviewed scientific literature annotated by biomedical domain experts). '
    f'Retrieval evaluation metrics (Recall, Precision, MRR, Hit Rate) measure whether the ranking successfully retrieved '
    f'these ground-truth documents.'
    f'</div>'
    f'</div>',
    unsafe_allow_html=True
)

# -----------------------------------------------------------------------------
# DUAL RAG PIPELINE EXECUTION
# -----------------------------------------------------------------------------
with st.spinner(f"Running both RAG pipelines and generating Groq answers ({groq_model})..."):
    # 1. Encode query
    q_raw = embed_pipeline.encode_raw([selected_query])[0]
    q_norm = embed_pipeline.l2_normalize(q_raw.reshape(1, -1))[0]

    # 2. Retrieve Top-5 for Problem (Raw IP)
    results_problem = retriever.search(
        query_raw=q_raw,
        query_norm=q_norm,
        top_k=5,
        mode="problem",
        ground_truth_ids=target_gt_cids
    )

    # 3. Retrieve Top-5 for Solution (L2-Normalized IP)
    results_solution = retriever.search(
        query_raw=q_raw,
        query_norm=q_norm,
        top_k=5,
        mode="solution",
        ground_truth_ids=target_gt_cids
    )

    # 4. Compute full corpus rankings to determine exact ground-truth rank (even if demoted beyond Top-5)
    prob_full_rank = retriever.get_full_ranking(q_raw, q_norm, mode="problem")
    sol_full_rank = retriever.get_full_ranking(q_raw, q_norm, mode="solution")

    # 5. Compute dynamic retrieval evaluation metrics for both pipelines
    metrics_problem = compute_retrieval_metrics(
        retrieved_docs=results_problem,
        ground_truth_ids=target_gt_cids,
        k=5,
        full_ranking_cids=prob_full_rank
    )
    metrics_solution = compute_retrieval_metrics(
        retrieved_docs=results_solution,
        ground_truth_ids=target_gt_cids,
        k=5,
        full_ranking_cids=sol_full_rank
    )

    # 6. Generate Groq answers for both contexts
    rag_gen = RAGAnswerGenerator()
    answer_problem = rag_gen.generate_answer(
        query=selected_query,
        retrieved_docs=results_problem
    )
    answer_solution = rag_gen.generate_answer(
        query=selected_query,
        retrieved_docs=results_solution
    )

# -----------------------------------------------------------------------------
# RETRIEVAL METRICS QUICK EXPLAINER (ONE-LINERS)
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="metrics-legend-card">
        <div style="font-weight: 700; color: #1E293B; font-size: 0.95rem; margin-bottom: 8px;">
            📖 Retrieval Metrics: Simple Definitions
        </div>
        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 10px; font-size: 0.84rem; line-height: 1.45;">
            <div style="background: #FFFFFF; border: 1px solid #E2E8F0; padding: 8px 12px; border-radius: 6px;">
                <b style="color: #2563EB;">🎯 Hit Rate@5 (Success Rate):</b><br>
                <b>Definition:</b> Checks if at least <b>one</b> correct document was retrieved in Top-5.<br>
                <b>Values:</b> <b>100%</b> (Success — evidence was found) or <b>0%</b> (Failure — completely missed).
            </div>
            <div style="background: #FFFFFF; border: 1px solid #E2E8F0; padding: 8px 12px; border-radius: 6px;">
                <b style="color: #2563EB;">📦 Recall@5:</b><br>
                <b>Definition:</b> The percentage of all existing correct documents that were found.<br>
                <b>Formula:</b> <i>(Correct Documents Found) / (Total Correct Documents in Benchmark)</i>.
            </div>
            <div style="background: #FFFFFF; border: 1px solid #E2E8F0; padding: 8px 12px; border-radius: 6px;">
                <b style="color: #2563EB;">🔬 Precision@5:</b><br>
                <b>Definition:</b> The percentage of the 5 retrieved documents that are actually correct.<br>
                <b>Formula:</b> <i>(Correct Documents Found) / 5 (Total Retrieved)</i>.
            </div>
            <div style="background: #FFFFFF; border: 1px solid #E2E8F0; padding: 8px 12px; border-radius: 6px;">
                <b style="color: #2563EB;">⚡ Reciprocal Rank (RR):</b><br>
                <b>Definition:</b> Measures how close the first correct document is to the very top.<br>
                <b>Formula:</b> <i>1 / Rank</i> (Rank #1 = <b>1.000</b>, Rank #2 = <b>0.500</b>, Rank #6 = <b>0.167</b>).
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

# -----------------------------------------------------------------------------
# SIDE-BY-SIDE PROBLEM VS SOLUTION PRESENTATION
# -----------------------------------------------------------------------------
col_prob, col_sol = st.columns(2)

# --- LEFT COLUMN: PROBLEM ---
with col_prob:
    st.markdown('<div class="col-header-problem">🔴 Problem Pipeline (Unnormalized Vectors + Raw IP)</div>', unsafe_allow_html=True)
    
    # 1. Groq Answer (Problem)
    st.markdown("#### 🤖 Groq LLM Response")
    prob_has_gt = any(d["is_relevant"] for d in results_problem)
    
    if prob_has_gt:
        gt_doc = next(d for d in results_problem if d["is_relevant"])
        st.success(f"Ground-truth evidence was retrieved at Rank #{gt_doc['rank']}.")
    else:
        st.error("❌ Ground-truth evidence was missed from Top-5 (pushed out by higher-norm distractors).")
    
    st.markdown(
        f'<div class="answer-card-problem">\n\n{answer_problem["answer"]}\n\n</div>',
        unsafe_allow_html=True
    )

    # 2. Retrieval Evaluation Metrics (Problem)
    st.markdown("#### 📊 Retrieval Evaluation Metrics (Top-5 vs. Ground Truth)")
    st.caption("Measures how accurately unnormalized Raw IP ranked the verified ground-truth evidence.")
    pm1, pm2, pm3, pm4 = st.columns(4)
    pm1.metric(
        label="Hit Rate@5",
        value=f"{metrics_problem['hit_rate']*100:.0f}%",
        help="Success@5: 100% if at least 1 ground-truth document was retrieved in Top-5, else 0%."
    )
    pm2.metric(
        label="Recall@5",
        value=f"{metrics_problem['recall']*100:.0f}%",
        help=f"Fraction of query's {metrics_problem['total_gt']} ground-truth paper(s) retrieved in Top-5 ({metrics_problem['hits_count']}/{metrics_problem['total_gt']})."
    )
    pm3.metric(
        label="Precision@5",
        value=f"{metrics_problem['precision']*100:.0f}%",
        help=f"Proportion of retrieved Top-5 documents that are ground truth ({metrics_problem['hits_count']}/5)."
    )
    p_rank_display = f"Rank #{metrics_problem['first_rel_rank']}" if metrics_problem['first_rel_rank'] else "N/A"
    pm4.metric(
        label="Reciprocal Rank",
        value=f"{metrics_problem['reciprocal_rank']:.3f}",
        delta=p_rank_display,
        delta_color="off",
        help="1 / (Rank of first ground-truth document). 1.000 = Rank #1."
    )

    if metrics_problem["hits_count"] == 0:
        st.caption(
            f"⚠️ **Retrieval Failure:** None of the {metrics_problem['total_gt']} ground-truth document(s) were captured in Top-5. "
            f"First relevant evidence was demoted to **Rank #{metrics_problem['first_rel_rank']}** by high-magnitude distractors."
        )
    else:
        st.caption(
            f"ℹ️ Retrieved {metrics_problem['hits_count']} of {metrics_problem['total_gt']} ground-truth document(s) in Top-5 "
            f"(First evidence at **Rank #{metrics_problem['first_rel_rank']}**)."
        )

    # 3. Retrieved Documents (Problem)
    st.markdown("#### 📄 Retrieved Evidence (Top-5)")
    for doc in results_problem:
        is_gt = doc["is_relevant"]
        card_class = "doc-card-gt" if is_gt else "doc-card"
        badge = '<span class="badge-gt">⭐ GROUND TRUTH EVIDENCE</span> <small style="color: #166534; font-weight: 600;">(Matches SciFact qrels)</small>' if is_gt else '<span class="badge-distractor">Distractor</span> <small style="color: #64748B;">(Non-evidence paper)</small>'
        
        doc_title_esc = html.escape(doc["title"])
        doc_text_esc = html.escape(doc["text"])
        
        st.markdown(
            f'<div class="{card_class}">'
            f'<b>Rank #{doc["rank"]}</b> &nbsp; {badge}<br>'
            f'<b>Title:</b> {doc_title_esc}<br>'
            f'<small style="color: #64748B;">Doc ID: {doc["doc_id"]} | Raw IP Score: {doc["retrieval_score"]:.3f} <i>(Ranking signal only; not a correctness label)</i></small><br>'
            f'<div style="margin-top: 8px; font-size: 0.88rem; line-height: 1.55;">'
            f'<b>Full Document Text:</b><br>{doc_text_esc}'
            f'</div>'
            f'</div>',
            unsafe_allow_html=True
        )

    if not prob_has_gt and target_gt_cids:
        raw_all_scores = np.dot(retriever.raw_embeddings, q_raw)
        ranked_all_indices = np.argsort(-raw_all_scores)
        id_to_rank = {retriever.corpus_ids[idx]: r for r, idx in enumerate(ranked_all_indices, 1)}
        for gt_cid in target_gt_cids:
            if gt_cid in retriever.doc_map:
                gt_rank = id_to_rank.get(gt_cid, "N/A")
                gt_item = retriever.doc_map[gt_cid]
                with st.expander(f"🔍 View Missed Ground-Truth Document (Demoted to Rank #{gt_rank})", expanded=True):
                    st.markdown(
                        f'<div class="doc-card-gt">'
                        f'<b>Rank #{gt_rank}</b> &nbsp; <span class="badge-gt">⭐ GROUND TRUTH EVIDENCE (MISSED FROM TOP-5)</span><br>'
                        f'<b>Title:</b> {html.escape(gt_item["title"])}<br>'
                        f'<small style="color: #64748B;">Doc ID: {gt_cid} | Demoted by magnitude inflation</small><br>'
                        f'<div style="margin-top: 8px; font-size: 0.88rem; line-height: 1.55;">'
                        f'<b>Full Document Text:</b><br>{html.escape(gt_item["text"])}'
                        f'</div>'
                        f'</div>',
                        unsafe_allow_html=True
                    )

# --- RIGHT COLUMN: SOLUTION ---
with col_sol:
    st.markdown('<div class="col-header-solution">🟢 Solution Pipeline (L2-Normalized Vectors + Cosine)</div>', unsafe_allow_html=True)
    
    # 1. Groq Answer (Solution)
    st.markdown("#### 🤖 Groq LLM Response")
    sol_has_gt = any(d["is_relevant"] for d in results_solution)
    
    if sol_has_gt:
        gt_doc = next(d for d in results_solution if d["is_relevant"])
        st.success(f"✅ Ground-truth evidence retrieved at Rank #{gt_doc['rank']}! Model is grounded.")
    else:
        st.warning("Ground-truth evidence not in Top-5.")
    
    st.markdown(
        f'<div class="answer-card-solution">\n\n{answer_solution["answer"]}\n\n</div>',
        unsafe_allow_html=True
    )

    # 2. Retrieval Evaluation Metrics (Solution)
    st.markdown("#### 📊 Retrieval Evaluation Metrics (Top-5 vs. Ground Truth)")
    st.caption("Measures how accurately L2-normalized Cosine ranked the verified ground-truth evidence.")
    sm1, sm2, sm3, sm4 = st.columns(4)

    hr_diff = (metrics_solution["hit_rate"] - metrics_problem["hit_rate"]) * 100
    hr_delta = f"{hr_diff:+.0f}%" if hr_diff != 0 else None

    rec_diff = (metrics_solution["recall"] - metrics_problem["recall"]) * 100
    rec_delta = f"{rec_diff:+.0f}%" if rec_diff != 0 else None

    prec_diff = (metrics_solution["precision"] - metrics_problem["precision"]) * 100
    prec_delta = f"{prec_diff:+.0f}%" if prec_diff != 0 else None

    rr_diff = metrics_solution["reciprocal_rank"] - metrics_problem["reciprocal_rank"]
    s_rank_display = f"Rank #{metrics_solution['first_rel_rank']}" if metrics_solution["first_rel_rank"] else "N/A"
    rr_delta = f"{s_rank_display} ({rr_diff:+.3f})" if abs(rr_diff) > 1e-4 else s_rank_display

    sm1.metric(
        label="Hit Rate@5",
        value=f"{metrics_solution['hit_rate']*100:.0f}%",
        delta=hr_delta,
        help="Success@5: 100% if at least 1 ground-truth document was retrieved in Top-5, else 0%."
    )
    sm2.metric(
        label="Recall@5",
        value=f"{metrics_solution['recall']*100:.0f}%",
        delta=rec_delta,
        help=f"Fraction of query's {metrics_solution['total_gt']} ground-truth paper(s) retrieved in Top-5 ({metrics_solution['hits_count']}/{metrics_solution['total_gt']})."
    )
    sm3.metric(
        label="Precision@5",
        value=f"{metrics_solution['precision']*100:.0f}%",
        delta=prec_delta,
        help=f"Proportion of retrieved Top-5 documents that are ground truth ({metrics_solution['hits_count']}/5)."
    )
    sm4.metric(
        label="Reciprocal Rank",
        value=f"{metrics_solution['reciprocal_rank']:.3f}",
        delta=rr_delta,
        help="1 / (Rank of first ground-truth document). 1.000 = Rank #1."
    )

    if metrics_solution["first_rel_rank"] and metrics_problem["first_rel_rank"]:
        if metrics_solution["first_rel_rank"] < metrics_problem["first_rel_rank"]:
            st.caption(
                f"✅ **Retrieval Quality Improved:** First ground-truth document promoted from **Rank #{metrics_problem['first_rel_rank']}** "
                f"to **Rank #{metrics_solution['first_rel_rank']}** by removing vector magnitude distortion."
            )
        elif metrics_solution["first_rel_rank"] == metrics_problem["first_rel_rank"]:
            st.caption(
                f"ℹ️ **Identical Rank:** Ground-truth evidence ranked at **Rank #{metrics_solution['first_rel_rank']}** under both pipelines."
            )
        else:
            st.caption(
                f"ℹ️ Ground-truth evidence ranked at **Rank #{metrics_solution['first_rel_rank']}** (vs Rank #{metrics_problem['first_rel_rank']} in unnormalized)."
            )
    else:
        st.caption("ℹ️ Retrieval metrics evaluated against benchmark ground truth.")

    # 3. Retrieved Documents (Solution)
    st.markdown("#### 📄 Retrieved Evidence (Top-5)")
    for doc in results_solution:
        is_gt = doc["is_relevant"]
        card_class = "doc-card-gt" if is_gt else "doc-card"
        badge = '<span class="badge-gt">⭐ GROUND TRUTH EVIDENCE</span> <small style="color: #166534; font-weight: 600;">(Matches SciFact qrels)</small>' if is_gt else '<span class="badge-distractor">Distractor</span> <small style="color: #64748B;">(Non-evidence paper)</small>'
        
        doc_title_esc = html.escape(doc["title"])
        doc_text_esc = html.escape(doc["text"])
        
        st.markdown(
            f'<div class="{card_class}">'
            f'<b>Rank #{doc["rank"]}</b> &nbsp; {badge}<br>'
            f'<b>Title:</b> {doc_title_esc}<br>'
            f'<small style="color: #64748B;">Doc ID: {doc["doc_id"]} | Cosine Score: {doc["retrieval_score"]:.3f} <i>(Ranking signal only; not a correctness label)</i></small><br>'
            f'<div style="margin-top: 8px; font-size: 0.88rem; line-height: 1.55;">'
            f'<b>Full Document Text:</b><br>{doc_text_esc}'
            f'</div>'
            f'</div>',
            unsafe_allow_html=True
        )

# -----------------------------------------------------------------------------
# BENCHMARK-WIDE EVALUATION SUMMARY (50 SCIFACT TEST CLAIMS)
# -----------------------------------------------------------------------------
if eval_summary:
    st.markdown("---")
    with st.expander("📈 View Benchmark-Wide Retrieval Evaluation (All 50 SciFact Claims)", expanded=False):
        st.markdown(
            f"To ensure findings are scientifically general and not dependent on an isolated query, "
            f"both pipelines were evaluated across **{eval_summary.get('total_queries', 50)} test claims** from the "
            f"BEIR SciFact benchmark using the identical corpus and evaluation protocol:"
        )
        eval_metrics = eval_summary.get("metrics", [])
        if eval_metrics:
            rows = []
            total_q = eval_summary.get("total_queries", 50)
            for m in eval_metrics:
                m_name = m["Metric"]
                prob_v = m["Problem (Raw IP)"]
                sol_v = m["Solution (L2 Norm IP)"]
                abs_c = m["Absolute Change"]
                rel_c = m["Relative Change"]

                if "Recall" in m_name:
                    prob_str = f"{prob_v * 100:.1f}% ({int(round(prob_v * total_q))}/{total_q})"
                    sol_str = f"{sol_v * 100:.1f}% ({int(round(sol_v * total_q))}/{total_q})"
                    abs_str = f"{abs_c * 100:+.1f}%"
                else:  # MRR
                    prob_str = f"{prob_v:.3f}"
                    sol_str = f"{sol_v:.3f}"
                    abs_str = f"{abs_c:+.3f}"

                rows.append({
                    "Evaluation Metric": m_name,
                    "Problem Accuracy (Raw IP)": prob_str,
                    "Solution Accuracy (L2 Norm)": sol_str,
                    "Absolute Gain": abs_str,
                    "Relative Improvement": f"{rel_c:+.2f}%"
                })

            df_display = pd.DataFrame(rows)
            st.dataframe(df_display, use_container_width=True, hide_index=True)
            st.caption("💡 **Note:** Values above are **retrieval accuracy metrics** (% of queries where ground-truth evidence was found, or MRR), **not** individual document similarity scores.")

        shifts = eval_summary.get("shift_breakdown", {})
        if shifts:
            st.markdown(
                f"**Rank Shift Distribution:** L2 normalization improved ground-truth evidence ranking in **{shifts.get('improved_count')} claims ({shifts.get('improved_pct')}%)**, "
                f"remained unchanged in **{shifts.get('unchanged_count')} claims ({shifts.get('unchanged_pct')}%)**, "
                f"and shifted negatively in only **{shifts.get('degraded_count')} claims ({shifts.get('degraded_pct')}%)**."
            )
