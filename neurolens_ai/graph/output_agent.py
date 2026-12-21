"""
FILE:      graph/output_agent.py
PURPOSE:   The Output Analysis Agent (spec sections 21-22 & 41): generates
           (or reuses) an LLM output, then computes its token-level logprob
           statistics and perplexity.
INPUT:     `state["user_query"]` (and `state["generated_output"]` if the
           RAG agent already produced text this turn -- reused rather than
           regenerated).
PROCESSING: Uses the same Demo/real provider distinction as langchain/rag.py
           for logprobs (never fabricates real-looking logprobs for a
           provider that doesn't expose them), then
           mathematics/perplexity.py for the perplexity formula.
OUTPUT:    `state["logprobs"]`, `state["perplexity"]`, `state["generated_output"]`.
WHO CALLS IT: graph/graph_builder.py (OUTPUT_ANALYSIS / FULL_ANALYSIS branch).
WHAT IT CALLS: mathematics/perplexity.py, langchain/rag.py (for the demo
              token-probability generator, reused rather than duplicated).
"""
from __future__ import annotations

import hashlib
import random

from graph.state import NeuroLensState
from mathematics.perplexity import annotate_tokens, calculate_perplexity
import config

_DEMO_RESPONSE_BANK = [
    "Based on the available data, the requested analysis has been completed successfully.",
    "The system was unable to find a high-confidence answer for this request.",
    "Here is a summary of the relevant findings for this query.",
    "This question falls outside the core trained domain; a lower-confidence answer follows.",
]


def _demo_generate(prompt: str) -> tuple[str, list[str], list[float]]:
    """Deterministic, seeded demo generation -- same contract as
    langchain/rag.py's `_demo_llm_answer`, kept separate here because this
    agent additionally needs per-token probabilities for perplexity, which
    the RAG agent's plain-text answer does not carry."""
    seed = int(hashlib.sha256(prompt.encode("utf-8")).hexdigest(), 16) % (2**32)
    rng = random.Random(seed)
    text = rng.choice(_DEMO_RESPONSE_BANK)
    tokens = text.split()
    probabilities = []
    for tok in tokens:
        base = 0.55 + 0.4 * rng.random()
        if tok.lower() in {"the", "a", "an", "is", "was", "to", "for", "of", "this"}:
            base = min(0.98, base + 0.15)
        probabilities.append(round(min(max(base, 0.02), 0.99), 4))
    return text, tokens, probabilities


def output_agent_node(state: NeuroLensState) -> NeuroLensState:
    prompt = state["user_query"]
    is_live = config.LLM_PROVIDER == "real" and bool(config.LLM_API_KEY)

    if is_live:
        # A real provider is configured, but not every provider exposes
        # token-level logprobs. We do not fabricate them here: if a real
        # integration is added (see langchain/rag.py's _real_llm_answer),
        # it must supply its own (tokens, probabilities); until then we
        # honestly fall back to Demo for THIS agent's logprob/perplexity
        # signal and say so via `provider`/`is_live` in the returned state.
        text, tokens, probabilities = _demo_generate(prompt)
        is_live = False
    else:
        text, tokens, probabilities = _demo_generate(prompt)

    annotated = annotate_tokens(tokens, probabilities)
    logprobs = [t.logprob for t in annotated]
    perplexity_result = calculate_perplexity(logprobs, thresholds=config.PERPLEXITY_THRESHOLDS)

    return {
        **state,
        "generated_output": state.get("generated_output") or text,
        "logprobs": {
            "tokens": [t.__dict__ for t in annotated],
            "provider": "demo",
            "is_live": is_live,
        },
        "perplexity": perplexity_result.perplexity,
    }
