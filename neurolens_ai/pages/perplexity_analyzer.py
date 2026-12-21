"""
FILE:      pages/perplexity_analyzer.py
PURPOSE:   Perplexity Analyzer (spec section 22): perplexity =
           exp(-average(logprob)), with an explicit reminder that this
           measures predictability, not correctness.
INPUT:     A demo-generated response for a query, or manually entered
           probabilities.
PROCESSING: mathematics/perplexity.calculate_perplexity /
           calculate_perplexity_from_probabilities.
OUTPUT:    Streamlit UI: gauge, predictability label, and history.
WHO CALLS IT: app.py.
WHAT IT CALLS: mathematics/perplexity.py, graph/output_agent.py
              (_demo_generate, reused), database/repository.py,
              visualization/charts.py.
"""
from __future__ import annotations

import math

import numpy as np
import streamlit as st

import config
from graph.output_agent import _demo_generate
from mathematics.perplexity import annotate_tokens, calculate_perplexity, calculate_perplexity_from_probabilities
from visualization.charts import animated_gauge, formula_result_card, function_curve_chart, status_badge


def render() -> None:
    st.markdown('<h1 class="nl-title-gradient">🌀 Perplexity Analyzer</h1>', unsafe_allow_html=True)
    st.caption("perplexity = exp(-average(logprob)) — a predictability measure, NOT a correctness or truthfulness score.")
    st.info(
        "📚 **Perplexity is always computed second.** It does not measure anything new by itself — it takes the "
        "per-token logprobs from the **Logprob Analyzer**, averages them, negates the average, then exponentiates. "
        "See that page's *\"Start here — what is probability, and why do we add logs?\"* panel for the full "
        "probability-types and log-addition derivation behind this."
    )

    with st.expander("📖 Formula & thresholds", expanded=False):
        st.latex(r"\boxed{\text{perplexity} = \exp\left(-\frac{1}{n}\sum_{i=1}^{n} \text{logprob}_i\right)}")
        st.markdown(
            "**Symbol guide:** `n` = number of tokens; `logprob_i` = the log probability of token `i`; "
            "`exp` = exponential function; the average of the token log-probabilities is negated and then exponentiated. "
            "Lower perplexity means the model sees its own output as more predictable. It is a predictability metric, not a truth score."
        )
        st.json(config.PERPLEXITY_THRESHOLDS)

        st.markdown("**Formula breakdown**")
        st.latex(
            r"\text{perplexity} = \exp\Bigg(-\frac{1}{\underbrace{n}_{\text{token count}}}"
            r"\underbrace{\sum_{i=1}^{n} \text{logprob}_i}_{\text{sum of every token's logprob}}\Bigg)"
        )
        st.markdown(
            "`n` is just a count, and the sum adds up logprobs computed on the Logprob Analyzer page — there is no "
            "extra bias or scale term. The `exp` at the end is what converts the summed log-space number back into "
            "an ordinary, positive perplexity value."
        )
        st.markdown("**Worked example**")
        st.latex(r"\text{logprob}_i = [-0.1,\ -0.2,\ -0.3],\quad n = 3")
        st.latex(r"\text{perplexity} = \exp\left(-\frac{-0.1-0.2-0.3}{3}\right) = \exp(0.2) \approx 1.2214")
        st.info(
            "⚠️ **Common misconception:** a low perplexity does **not** mean the output is more truthful or correct — "
            "it only means the model found its *own* output predictable, given what it had already generated. A "
            "fluent, confident hallucination can have a very low perplexity."
        )

        curve_x = np.linspace(0, 5, 200)
        curve_y = np.exp(-curve_x)
        st.plotly_chart(
            function_curve_chart(
                curve_x.tolist(), curve_y.tolist(), "Shape of perplexity = exp(-avg logprob)",
                "-avg logprob (how negative the average logprob was)", "perplexity",
            ),
            width="stretch",
        )
        st.caption("As `-avg logprob` grows (the model was more surprised, on average), perplexity rises fast — this is `exp`, not a straight line.")

    with st.expander("🧠 Math intuition: why we *sum* logprobs, not multiply probabilities", expanded=False):
        st.markdown("**Step 1 — a sentence's probability is a product, not a sum.**")
        st.latex(r"P(w_1, w_2, \ldots, w_n) = P(w_1) \cdot P(w_2) \cdots P(w_n) = \prod_{i=1}^{n} P(w_i)")
        st.markdown(
            "Each token's probability is conditioned on the ones before it, and the model's confidence in the *whole* "
            "sequence is the product of its per-token confidences. This is the chain rule — nothing gets added here."
        )

        st.markdown("**Step 2 — multiplying probabilities is numerically dangerous.**")
        st.markdown(
            "Every `P(w_i)` is `<= 1`, so the product shrinks fast. For `n = 50` tokens at `P ≈ 0.3` each: "
            "`0.3^50 ≈ 7 × 10⁻²⁷` — a number so small that floating-point math starts losing precision or underflowing to `0`. "
            "Multiplying probabilities directly does not scale to real sequences."
        )

        st.markdown("**Step 3 — the log identity turns that product into a sum.**")
        st.latex(r"\log(a \cdot b) = \log(a) + \log(b) \quad\Rightarrow\quad \log \prod_{i=1}^{n} P(w_i) = \sum_{i=1}^{n} \log P(w_i) = \sum_{i=1}^{n} \text{logprob}_i")
        st.markdown(
            "This is the whole trick: **we never multiply logprobs together, and we never multiply probabilities together in practice.** "
            "We take `logprob_i = ln(P_i)` for each token *first* (see the Logprob Analyzer), then **add** those logprobs up. "
            "That sum is mathematically identical to the log of the big product from Step 1, but it stays numerically stable "
            "because we're adding small negative numbers instead of multiplying tiny fractions."
        )

        st.markdown("**Step 4 — average, negate, then exponentiate once at the end.**")
        st.latex(r"\text{avg logprob} = \frac{1}{n}\sum_{i=1}^{n} \text{logprob}_i \qquad \text{perplexity} = \exp(-\,\text{avg logprob})")
        st.markdown(
            "`avg logprob` is always `<= 0` (since every `logprob_i <= 0`), so `-avg logprob` flips it positive, and `exp(...)` "
            "converts it back out of log-space into a plain number `>= 1`. The `exp` is applied **once**, to the final average — "
            "not once per token."
        )

        st.markdown("**Step 5 — so is perplexity secretly a product after all? Yes — a geometric mean.**")
        st.latex(
            r"\text{perplexity} = \exp\left(\frac{1}{n}\sum_{i=1}^{n} \log\frac{1}{P_i}\right) "
            r"= \left(\prod_{i=1}^{n} \frac{1}{P_i}\right)^{1/n}"
        )
        st.markdown(
            "Undo the log/exp round-trip and perplexity is exactly the **geometric mean of `1/P_i`** — how many equally-likely "
            "choices the model was, on average, choosing between at each step. `perplexity = 1` means every token had `P = 1` "
            "(total certainty); `perplexity = 20` means the model was, on average, as unsure as picking uniformly among 20 options. "
            "We just never compute that raw product directly — the sum-of-logs path in Steps 3–4 gets the same number without the underflow."
        )

    tab_generate, tab_manual = st.tabs(["🤖 Generate from a query (Demo Mode)", "✍️ Enter probabilities manually"])

    with tab_generate:
        query = st.text_input("Query", "Explain how the output gate makes its decision.")
        if st.button("Generate & analyze", key="ppl_generate_btn"):
            text, tokens, probabilities = _demo_generate(query)
            st.markdown(f"**Generated text** {status_badge('DEMO / SIMULATED', 'demo')}", unsafe_allow_html=True)
            st.write(text)
            try:
                annotated = annotate_tokens(tokens, probabilities)
                result = calculate_perplexity([t.logprob for t in annotated], thresholds=config.PERPLEXITY_THRESHOLDS)
            except ValueError as exc:
                st.error(f"Could not compute perplexity: {exc}")
            else:
                _show_result(result, [t.logprob for t in annotated], probabilities)

    with tab_manual:
        st.caption("Comma-separated probabilities, each in (0, 1], e.g. `0.9, 0.4, 0.85, 0.2`")
        raw = st.text_input("Probabilities", "0.92, 0.55, 0.81, 0.33, 0.70")
        if st.button("Compute perplexity", key="ppl_manual_btn"):
            try:
                probs = [float(p.strip()) for p in raw.split(",") if p.strip()]
                result = calculate_perplexity_from_probabilities(probs, thresholds=config.PERPLEXITY_THRESHOLDS)
            except ValueError as exc:
                st.error(f"Could not compute perplexity: {exc}. Every value must be a number in (0, 1].")
            else:
                _show_result(result, [math.log(probability) for probability in probs], probs)

    st.markdown("---")
    st.info("⚠️ A low perplexity means the model found its own output predictable — it does **not** mean the output is factually correct.")


def _show_result(result, logprobs: list[float] | None = None, probabilities: list[float] | None = None) -> None:
    col1, col2 = st.columns([1, 2])
    with col1:
        st.plotly_chart(animated_gauge(result.perplexity, "Perplexity", config.PERPLEXITY_THRESHOLDS["low_max"], config.PERPLEXITY_THRESHOLDS["medium_max"]), width="stretch")
    with col2:
        st.markdown(f"""
        - **Perplexity:** `{result.perplexity:.4f}`
        - **Average logprob:** `{result.avg_logprob:.4f}`
        - **Tokens analyzed:** {result.n_tokens}
        - **Predictability:** **{result.predictability.upper()}**
        """)
    if logprobs:
        curve_x = np.linspace(0, 5, 200)
        curve_y = np.exp(-curve_x)
        st.plotly_chart(
            function_curve_chart(
                curve_x.tolist(), curve_y.tolist(), "Where this run falls on perplexity = exp(-avg logprob)",
                "-avg logprob", "perplexity",
                point_x=[-result.avg_logprob], point_y=[result.perplexity],
                point_text=["this run"], point_label="this run",
            ),
            width="stretch",
        )
        values = " + ".join(f"{value:.4f}" for value in logprobs)
        st.markdown("### 🧮 Live perplexity calculation")
        if probabilities:
            st.dataframe(
                {
                    "Token probability": [f"{value:.6f}" for value in probabilities],
                    "Log probability ln(p)": [f"{value:.6f}" for value in logprobs],
                },
                width="stretch",
            )
        formula_result_card(
            "Perplexity — sum the logprobs, average, negate, exponentiate once",
            "perplexity = exp(-average(logprob))",
            f"exp(-(({values}) / {len(logprobs)})) = exp(-{result.avg_logprob:.4f}) = {result.perplexity:.4f}",
        )
        if probabilities:
            inv_probs = " × ".join(f"(1/{p:.4f})" for p in probabilities)
            product_check = math.prod(1.0 / p for p in probabilities) ** (1.0 / len(probabilities))
            formula_result_card(
                "Same answer, seen as a product (why the log/exp route avoids underflow)",
                "perplexity = (product of 1/P_i) ^ (1/n)  — a geometric mean",
                f"({inv_probs}) ^ (1/{len(probabilities)}) = {product_check:.4f}  ≈ {result.perplexity:.4f} (matches, modulo float rounding)",
            )
