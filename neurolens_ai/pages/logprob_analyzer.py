"""
FILE:      pages/logprob_analyzer.py
PURPOSE:   Logprob Analyzer (spec section 21): turns per-token
           probabilities into log-probabilities and shows the conversion
           step by step, either from a generated demo response or from
           probabilities the user types in themselves.
INPUT:     User-typed per-token probabilities, or a query run through the
           output agent's demo generator.
PROCESSING: mathematics/perplexity.probability_to_logprob /
           annotate_tokens.
OUTPUT:    Streamlit UI: a per-token table (probability -> logprob) and a bar chart.
WHO CALLS IT: app.py.
WHAT IT CALLS: mathematics/perplexity.py, graph/output_agent.py
              (_demo_generate, reused rather than duplicated),
              visualization/charts.py.
"""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from graph.output_agent import _demo_generate
from mathematics.perplexity import annotate_tokens, probability_to_logprob
from visualization.charts import COLOR_GRID, COLOR_PRIMARY, _LAYOUT_DEFAULTS, formula_result_card, function_curve_chart, status_badge


def render() -> None:
    st.markdown('<h1 class="nl-title-gradient">🔤 Logprob Analyzer</h1>', unsafe_allow_html=True)
    st.caption("logprob = ln(probability). Never a correctness score — just how confident the model was in each token.")

    with st.expander("📚 Start here — what is probability, and why do we add logs?", expanded=False):
        st.markdown("### 1. Which comes first: Logprob or Perplexity?")
        st.code(
            "Model's next-token probabilities\n"
            "        |\n"
            "        v\n"
            "   LOGPROB  (per token, one number for each token)      <- computed FIRST, on this page\n"
            "        |\n"
            "        v\n"
            "  average logprob  (one number for the whole sequence)\n"
            "        |\n"
            "        v\n"
            "  PERPLEXITY = exp(-average logprob)                    <- computed SECOND, on the next page",
            language="text",
        )
        st.markdown(
            "**Logprob always comes first.** Perplexity is not an independent measurement — it is *built from* "
            "the logprobs this page computes: sum them, average them, negate, then `exp()`. You cannot get "
            "perplexity without logprobs, but you can get logprobs without ever computing perplexity."
        )
        st.markdown(
            "**What are they computed on?** Neither is computed on the `category` column, the raw `value` numbers, "
            "or directly on a query's embedding. Both are computed on **the model's own predicted probability for "
            "each output token** — logprob per token, perplexity per whole sequence of tokens."
        )

        st.markdown("### 2. What is probability?")
        st.latex(r"\boxed{P(E) = \frac{\text{number of favorable outcomes}}{\text{total number of possible outcomes}}}")
        st.markdown("Probability is always a number between `0` (impossible) and `1` (certain) — never negative, never above `1`.")

        st.markdown("### 3. The types of probability (and which one an LLM uses)")
        st.dataframe(
            [
                {"type": "Classical / Theoretical", "formula": "P(E) = favorable outcomes / total outcomes", "example": "Rolling a die: P(4) = 1/6", "used by LLMs?": "No"},
                {"type": "Empirical / Experimental", "formula": "P(E) = times event occurred / total trials", "example": "Flipped a coin 100x, 47 heads → P(heads) ≈ 0.47", "used by LLMs?": "No"},
                {"type": "Subjective", "formula": "no formula — a personal judgment", "example": "\"I think there's a 70% chance it rains\"", "used by LLMs?": "No"},
                {"type": "Joint", "formula": "P(A and B) = P(A) × P(B|A)", "example": "P(rain AND traffic jam)", "used by LLMs?": "Yes — whole-sequence probability"},
                {"type": "Conditional", "formula": "P(A|B) = P(A and B) / P(B)", "example": "P(token | all previous tokens)", "used by LLMs?": "Yes — this is next-token prediction"},
            ],
            width="stretch", hide_index=True,
        )
        st.markdown(
            "A language model predicts **conditional probability**: given everything generated so far, what is "
            "`P(next token | previous tokens)`? Chaining these conditionals together across a whole sentence gives "
            "the **joint probability** of that entire sequence:"
        )
        st.latex(r"P(w_1, w_2, \ldots, w_n) = P(w_1) \cdot P(w_2 \mid w_1) \cdot P(w_3 \mid w_1, w_2) \cdots P(w_n \mid w_1, \ldots, w_{n-1})")
        st.caption("This chain rule is why generating text token-by-token, each conditioned on what came before, is mathematically the same as computing one big joint probability for the whole sentence.")

        st.markdown("### 4. Why log at all? The core identity")
        st.markdown(
            "**A quick note on notation:** `e ≈ 2.71828` is a fixed constant (like `π`), never a function. "
            "`ln(x)` means *natural log* — \"log base `e`\" — and is a function whose output changes with `x`. "
            "Plain `log` (no base written) is ambiguous across fields; **everywhere in this app, `log` always "
            "means `ln` (base `e`), never `log₁₀`** — and the base matters, because `ln(0.5) ≈ -0.693` while "
            "`log₁₀(0.5) ≈ -0.301` are genuinely different numbers for the same input."
        )
        st.latex(r"\boxed{\ln(a) + \ln(b) = \ln(a \times b)}")
        st.markdown("**Adding two logs gives you the log of the product** — not the log of the sum. Proof with real numbers:")
        st.latex(r"\ln(2) \approx 0.6931, \quad \ln(3) \approx 1.0986")
        st.latex(r"\ln(2) + \ln(3) = 0.6931 + 1.0986 = 1.7918")
        st.latex(r"\ln(2 \times 3) = \ln(6) = 1.7918 \quad \checkmark \text{ matches exactly}")
        st.info(
            "🧠 **The intuition:** when you add `ln(n) + ln(m)`, the answer you get is **the natural log of `n × m`** — "
            "the sum in log-space corresponds exactly to a multiplication in normal-space. That is the entire "
            "reason this trick exists: it turns a *multiplication* problem into an *addition* problem, which is "
            "numerically much safer to compute (Section 5 below)."
        )

        st.markdown("### 5. Extending this to many tokens — your own numbers, worked out")
        st.markdown("With three tokens `I`, `love`, `AI` at probabilities `0.8`, `0.7`, `0.9`:")
        st.latex(r"\ln(0.8) \approx -0.2231, \quad \ln(0.7) \approx -0.3567, \quad \ln(0.9) \approx -0.1054")
        st.latex(r"\ln(0.8) + \ln(0.7) + \ln(0.9) = -0.2231 -0.3567 -0.1054 = -0.6852")
        st.markdown("Check it against the identity — multiply the raw probabilities together first, then take one log:")
        st.latex(r"0.8 \times 0.7 \times 0.9 = 0.504 \quad\Rightarrow\quad \ln(0.504) \approx -0.6852 \quad \checkmark \text{ same answer}")
        st.markdown(
            "**This is the whole point of logprob.** Summing `logP1 + logP2 + ... + logPn` for every generated "
            "token gives you *exactly* the log of the sequence's true joint probability — computed safely, one "
            "small addition at a time, never by multiplying tiny fractions together directly."
        )

        st.markdown("### 6. From the summed log all the way to Perplexity")
        st.latex(r"\text{avg logprob} = \frac{\log P_1 + \log P_2 + \cdots + \log P_n}{n} \quad\Rightarrow\quad \text{Perplexity} = e^{-\text{avg logprob}}")
        st.markdown(
            "Average that sum, flip its sign (since every logprob is `≤ 0`), and exponentiate — that one final "
            "step is the entire job of the **Perplexity Analyzer** page. It exists only because logprobs were "
            "computed here first."
        )

    with st.expander("📖 Formula", expanded=False):
        st.latex(r"\boxed{\text{logprob} = \ln(P)}")
        st.markdown("A probability close to 1 gives a logprob close to 0 (confident). A probability close to 0 gives a very negative logprob (unsure).")
        st.markdown(
            "**Symbol guide:** `P` = probability of a token; `ln` = natural logarithm; `logprob` = the log of that probability. "
            "Since it is a log, values become negative when the probability is below 1. A logprob near `0` means the model was highly confident."
        )

        st.markdown("**Formula breakdown**")
        st.latex(r"\text{logprob} = \ln(\underbrace{P}_{\text{the token's probability, }0<P\le 1})")
        st.markdown(
            "There is only one moving part here: `P`, the probability the model assigned to the token it actually "
            "produced. `ln` is just the natural-log function applied to it — there is no separate bias, scale, or "
            "direction term to worry about."
        )
        st.markdown("**Worked example**")
        st.latex(r"P = 0.5 \quad\Rightarrow\quad \text{logprob} = \ln(0.5) = -0.6931")
        st.info(
            "⚠️ **Common misconception:** logprob is **not** a percentage, a confidence score out of 100, or a "
            "correctness signal. `ln(0.5) = -0.693` simply encodes \"the model gave this exact token a 50% chance\" "
            "— a fluent, factually wrong token can still get a high (near-zero) logprob if the model was confident "
            "about it, and a correct but unusual phrasing can get a very negative one."
        )

        curve_x = np.linspace(0.01, 1.0, 200)
        curve_y = np.log(curve_x)
        st.plotly_chart(
            function_curve_chart(curve_x.tolist(), curve_y.tolist(), "Shape of logprob = ln(P)", "P (probability)", "logprob = ln(P)"),
            width="stretch",
        )
        st.caption("The curve is steep near `P = 0` (small confidence changes there swing logprob a lot) and flattens near `P = 1`.")

    with st.expander("🧠 Why convert to logprob at all?", expanded=False):
        st.markdown(
            "A whole sentence's probability is the **product** of its token probabilities (`P(w1)·P(w2)·...·P(wn)`), and "
            "multiplying many numbers `< 1` underflows to `0` almost immediately. The log identity `log(a·b) = log(a) + log(b)` "
            "turns that product into a **sum**: convert each token's probability to `logprob = ln(P)` first, then just **add** "
            "the logprobs together — no multiplication of probabilities, and no multiplication of logprobs either, ever happens. "
            "That running sum (averaged and exponentiated) is exactly what the Perplexity Analyzer computes next — "
            "see its 🧠 *Math intuition* panel for the full derivation."
        )

    tab_generate, tab_manual = st.tabs(["🤖 Generate from a query (Demo Mode)", "✍️ Enter probabilities manually"])

    with tab_generate:
        query = st.text_input("Query", "What is the current status of my account?")
        if st.button("Generate & analyze", key="logprob_generate_btn"):
            text, tokens, probabilities = _demo_generate(query)
            st.markdown(f"**Generated text** {status_badge('DEMO / SIMULATED', 'demo')}", unsafe_allow_html=True)
            st.write(text)
            try:
                annotated = annotate_tokens(tokens, probabilities)
            except ValueError as exc:
                st.error(f"Could not compute logprobs: {exc}")
            else:
                _show_table(annotated)

    with tab_manual:
        st.caption("One `token:probability` pair per line, e.g. `the:0.92`")
        raw = st.text_area("Tokens and probabilities", "The:0.95\nsystem:0.61\nis:0.88\noperating:0.42\nnormally:0.77")
        if st.button("Compute logprobs", key="logprob_manual_btn"):
            tokens, probabilities = [], []
            parse_error = None
            for line in raw.splitlines():
                if not line.strip():
                    continue
                if ":" not in line:
                    parse_error = f"Line '{line}' is missing a ':' separator."
                    break
                tok, _, prob_str = line.partition(":")
                try:
                    probabilities.append(float(prob_str.strip()))
                except ValueError:
                    parse_error = f"'{prob_str.strip()}' on line '{line}' is not a valid number."
                    break
                tokens.append(tok.strip())

            if parse_error:
                st.error(f"Could not parse input: {parse_error}")
            else:
                try:
                    annotated = annotate_tokens(tokens, probabilities)
                except ValueError as exc:
                    st.error(f"Could not compute logprobs: {exc}. Every probability must be in (0, 1].")
                else:
                    _show_table(annotated)


def _show_table(annotated) -> None:
    st.dataframe([{"token": t.token, "probability": t.probability, "logprob": round(t.logprob, 4)} for t in annotated], width="stretch")

    fig = go.Figure(go.Bar(
        x=[t.token for t in annotated], y=[t.logprob for t in annotated],
        marker_color=COLOR_PRIMARY, text=[f"{t.logprob:.3f}" for t in annotated], textposition="outside",
    ))
    fig.update_layout(title="Per-token log-probability", height=360, yaxis=dict(gridcolor=COLOR_GRID, title="logprob"),
                       xaxis=dict(gridcolor=COLOR_GRID), **_LAYOUT_DEFAULTS)
    st.plotly_chart(fig, width="stretch")

    curve_x = np.linspace(0.01, 1.0, 200)
    curve_y = np.log(curve_x)
    st.plotly_chart(
        function_curve_chart(
            curve_x.tolist(), curve_y.tolist(), "Where these tokens fall on logprob = ln(P)",
            "P (probability)", "logprob = ln(P)",
            point_x=[t.probability for t in annotated], point_y=[t.logprob for t in annotated],
            point_text=[t.token for t in annotated], point_label="this run's tokens",
        ),
        width="stretch",
    )

    avg = sum(t.logprob for t in annotated) / len(annotated)
    logprob_sum = " + ".join(f"{t.logprob:.4f}" for t in annotated)
    st.markdown("### 🧮 Live logprob calculation")
    for item in annotated:
        formula_result_card(item.token, "logprob = ln(probability)", f"ln({item.probability:.4f}) = {item.logprob:.4f}")
    st.markdown(
        f"**Average logprob**  \n`({logprob_sum}) / {len(annotated)} = {avg:.4f}`"
    )
    st.caption("This average feeds directly into the Perplexity Analyzer.")
