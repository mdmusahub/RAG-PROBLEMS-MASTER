"""
FILE:      pages/mmd_analyzer.py
PURPOSE:   A dedicated deep-dive into MMD (spec section 17): explains the
           kernel two-sample test, shows the bandwidth/gamma actually
           used, and computes a live MMD between two sets of texts.
INPUT:     The bundled `query` columns, or user-typed text lists.
PROCESSING: services/embedding_service.EmbeddingService for embeddings,
           mathematics/mmd.calculate_mmd for the statistic.
OUTPUT:    Streamlit UI with formula, gauge, and MMD history.
WHO CALLS IT: app.py.
WHAT IT CALLS: services/embedding_service.py, mathematics/mmd.py,
              database/repository.py, visualization/charts.py.
"""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

import config
from database import repository
from mathematics.euclidean import euclidean_distance_matrix
from mathematics.mmd import calculate_mmd
from services import monitoring
from services.embedding_service import EmbeddingService
from visualization.charts import COLOR_GRID, COLOR_PRIMARY, COLOR_WARNING, _LAYOUT_DEFAULTS
from visualization.charts import animated_gauge, animated_metric_history, formula_result_card, function_curve_chart
from visualization.charts import animated_gauge, animated_metric_history, formula_result_card, threshold_band_cards


def render() -> None:
    st.markdown('<h1 class="nl-title-gradient">🧮 MMD Analyzer</h1>', unsafe_allow_html=True)
    st.caption("Maximum Mean Discrepancy — how different are two sets of texts in embedding space?")

    with st.expander("📘 MMD — Complete Beginner Notes (Norm, Modulus, RBF, γ, and where the graphs get their numbers)", expanded=False):
        st.markdown("**1. What MMD actually compares**")
        st.markdown(
            "MMD needs **two whole sets of points** — a Reference distribution `P` and a Current distribution `Q` — "
            "never a single query. A lone sentence like *\"My account has a connection error\"* has exactly one "
            "embedding, and one point has nothing to be compared *within* a distribution, so MMD on a single query "
            "is not meaningful. This page always works on the full `query` column of both uploaded files, never on "
            "one row."
        )
        st.code(
            "Dataset P (Reference)        Dataset Q (Current)\n"
            "  x1, x2, x3, ...              y1, y2, y3, ...\n"
            "          \\                    /\n"
            "           \\                  /\n"
            "               MMD(P, Q)\n"
            "    ~0  ->  distributions look the same\n"
            "    >0  ->  distributions differ",
            language="text",
        )

        st.markdown("**2. The full pipeline, end to end**")
        st.code(
            "Text\n"
            "  -> Embedding Model            (no gamma involved here)\n"
            "  -> 384-D vector                (for all-MiniLM-L6-v2)\n"
            "  -> Euclidean distance between vectors\n"
            "  -> RBF Kernel, using gamma\n"
            "  -> similarity score k(x, y)\n"
            "  -> averaged into MMD^2",
            language="text",
        )
        st.caption("γ never touches the embedding step — it only appears once distances turn into similarities.")

        st.markdown("**3. MMD vs. MMD² — why the square?**")
        st.latex(r"\boxed{MMD(P,Q) = \|\mu_P - \mu_Q\|_{\mathcal H}} \qquad \boxed{MMD^2(P,Q) = \|\mu_P - \mu_Q\|_{\mathcal H}^2}")
        st.latex(r"\mu_P = 5,\ \mu_Q = 2 \;\Rightarrow\; MMD = |5-2| = 3 \;\Rightarrow\; MMD^2 = 3^2 = 9")
        st.caption("This app reports MMD (the square root) — it's in the same units as the original distance, not squared units.")

        st.markdown("**4. What is `H` — the RKHS / Hilbert Space?**")
        st.markdown(
            "In `‖μ_P - μ_Q‖_H`, the `H` is **not a number or a value** — it names *which space* the distance is "
            "measured in."
        )
        st.latex(r"\boxed{H = \text{a mathematical feature space}}")
        st.code(
            "Original data\n"
            "     |\n"
            "   psi(x)              <- a transformation into feature space\n"
            "     |\n"
            "  Feature Space H\n"
            "     |\n"
            "  Distance\n"
            "     |\n"
            "   MMD",
            language="text",
        )
        st.markdown(
            "`H` stands for **RKHS**:"
        )
        st.latex(r"\boxed{\text{RKHS} = \text{Reproducing Kernel Hilbert Space}}")
        st.markdown(
            "Just like an ordinary 2D graph lets you compute the distance between two points `A = (2,3)` and "
            "`B = (5,7)`, `H` is a (possibly very high-dimensional) space in which distances and inner products "
            "between *transformed* representations `ψ(x)` can be computed. The RBF kernel is exactly the tool that "
            "lets MMD work in this space without ever computing `ψ(x)` explicitly."
        )

        st.markdown("**5. What the norm `‖·‖` (and `‖·‖_H`) means**")
        st.markdown("A **norm** is a vector's length — how far a point sits from the origin — and it is never negative.")
        st.latex(r"x = (3, 4) \quad\Rightarrow\quad \|x\| = \sqrt{3^2+4^2} = \sqrt{25} = 5")
        st.latex(r"\boxed{\|x\| \ge 0 \text{ always}}")
        st.caption("Even x = (-3, 4) gives ‖x‖ = 5 — the minus sign disappears once it's squared.")
        st.markdown("The same idea, but explicitly *inside* `H`:")
        st.latex(r"\mu_P = (3, 4),\quad \mu_Q = (0, 0) \;\Rightarrow\; \mu_P - \mu_Q = (3, 4)")
        st.latex(r"\|\mu_P - \mu_Q\|_H = \sqrt{3^2 + 4^2} = 5")
        st.info(
            "⚠️ **Common confusion:** `H` itself is never `5` — `H` is the *space*; `‖μ_P - μ_Q‖_H = 5` is the "
            "*distance measured inside that space*. Saying \"H = 5\" mixes up the space with a number computed "
            "inside it."
        )

        st.markdown("**6. Norm vs. modulus — related but not identical**")
        st.markdown(
            "**Modulus / absolute value** `|·|` is the same idea but for a **single number** — its distance from "
            "zero on the number line: `|-3| = 3`. **Norm** `‖·‖` is the same idea generalized to a **vector**: "
            "`‖(3,4)‖ = 5`. For a single number the two agree (`|3| = ‖3‖ = 3`), but a vector only has a norm, not "
            "a \"modulus\"."
        )

        st.markdown("**7. RBF = Radial Basis Function**")
        st.latex(r"\boxed{k(x,y) = \exp(-\gamma\|x-y\|^2)}")
        st.markdown(
            "**RBF** stands for **Radial Basis Function** — a family of kernels whose value depends only on the "
            "*distance* between two points, never on their direction or absolute position. `e ≈ 2.71828` (Euler's "
            "number) is a fixed constant; `γ` is a tunable parameter — the two are unrelated to each other."
        )
        st.markdown("**Numerical example — a full distance-to-similarity table (`γ = 0.1`, `x = 2`)**")
        st.latex(r"x=2,\ y=2 \;\Rightarrow\; \|x-y\|=0 \;\Rightarrow\; k(x,y)=e^{0}=1 \quad(\text{identical points, max similarity})")
        st.latex(r"x=2,\ y=3 \;\Rightarrow\; \|x-y\|=1 \;\Rightarrow\; k(x,y)=e^{-0.1\times1}\approx0.905")
        st.latex(r"x=2,\ y=5,\ \gamma=0.1 \;\Rightarrow\; \|x-y\|^2=9 \;\Rightarrow\; k(x,y)=e^{-0.1\times9}=e^{-0.9}\approx0.407")
        st.dataframe(
            [
                {"distance ‖x−y‖": d, "RBF similarity k(x,y)": round(float(np.exp(-0.1 * d ** 2)), 3)}
                for d in range(6)
            ],
            width="stretch", hide_index=True,
        )
        st.caption("As distance climbs from 0 to 5, similarity falls from 1.000 all the way down to 0.082 — close points → similarity near 1, far points → similarity drops toward 0.")

        st.markdown("**8. What γ (gamma) is — and is *not***")
        st.markdown(
            "- `γ` is **not** Euler's number — `e ≈ 2.71828` is fixed forever; `γ` is a parameter you (or the "
            "median-heuristic below) choose, and it can be `0.001`, `0.1`, `1`, `10`, `1000` — anything positive.\n"
            "- `γ` is **not** derived from how many rows are in your dataset — `20` rows does **not** mean "
            "`γ = 20` or `γ = 1/20`. This app derives it from the **median pairwise distance** between all pooled "
            "embeddings (`γ = 1 / (2 × median_distance²)`), which depends on how spread out the embeddings are, "
            "not on the row count.\n"
            "- `γ` only appears at the **RBF/MMD stage** — never while turning text into embeddings. The same "
            "384-D vectors are produced whether `γ` is `0.01` or `100`; only the *similarity score computed from "
            "those vectors* changes."
        )

        st.markdown("**9. Small vs. large γ — a direct comparison**")
        compare_d = np.linspace(0, 5, 200)
        gamma_fig = go.Figure()
        gamma_fig.add_trace(go.Scatter(x=compare_d.tolist(), y=np.exp(-0.1 * compare_d ** 2).tolist(),
                                        mode="lines", name="γ = 0.1 (wide, slow decay)", line=dict(color=COLOR_PRIMARY, width=3)))
        gamma_fig.add_trace(go.Scatter(x=compare_d.tolist(), y=np.exp(-10 * compare_d ** 2).tolist(),
                                        mode="lines", name="γ = 10 (narrow, fast decay)", line=dict(color=COLOR_WARNING, width=3)))
        gamma_fig.update_layout(
            title="Same distances, two different γ values", height=320,
            xaxis=dict(title="‖x−y‖", gridcolor=COLOR_GRID), yaxis=dict(title="k(x,y)", gridcolor=COLOR_GRID),
            legend=dict(orientation="h", y=1.1), **{k: v for k, v in _LAYOUT_DEFAULTS.items() if k != "margin"},
        )
        st.plotly_chart(gamma_fig, width="stretch")
        st.markdown(
            "**Effect of γ:** small `γ` (e.g. `0.1`) → distance matters less → similarity decays *slowly* → wide "
            "kernel. Large `γ` (e.g. `10`) → distance matters more → similarity decays *quickly* → narrow, spiky kernel."
        )

        st.markdown("**10. A real-life analogy**")
        st.markdown(
            "Picture two support queries as points in embedding space. If their *meanings* are nearly the same "
            "(e.g. two phrasings of \"reset my password\"), their embeddings sit close together:"
        )
        st.latex(r"\|x-y\| \approx 0 \;\Rightarrow\; k(x,y) \approx 1 \quad(\text{high similarity})")
        st.markdown("If their meanings are unrelated (e.g. \"reset my password\" vs. \"cancel my subscription\"), the embeddings sit far apart:")
        st.latex(r"\|x-y\| \gg 0 \;\Rightarrow\; k(x,y) \approx 0 \quad(\text{low similarity})")

        st.markdown("**11. The kernel-expectation form of MMD²**")
        st.latex(
            r"\boxed{MMD_k^2(P,Q) = \underbrace{E[k(x,x')]}_{\text{within }P} + \underbrace{E[k(y,y')]}_{\text{within }Q} "
            r"- 2\underbrace{E[k(x,y)]}_{\text{between }P,Q}}"
        )
        st.markdown(
            "This is exactly the `within_reference + within_current - 2 × between_samples` formula used later on "
            "this page (see Step 3 below) — `x, x'` are two *different* Reference samples, `y, y'` are two "
            "different Current samples, and `E[·]` just means \"average over all such pairs\"."
        )

        st.markdown("**Worked numeric example** (where each value in the formula above comes from)")
        st.markdown(
            "Take 2 toy Reference points `x1=0, x2=1` and 2 toy Current points `y1=3, y2=4` (1-D, so `‖a-b‖` is just "
            "subtraction), with bandwidth `γ=0.5`:"
        )
        st.latex(r"E[k(x,x')] = k(x_1,x_2) = \exp(-0.5\times(0-1)^2) = \exp(-0.5) \approx 0.6065")
        st.latex(r"E[k(y,y')] = k(y_1,y_2) = \exp(-0.5\times(3-4)^2) = \exp(-0.5) \approx 0.6065")

        with st.expander("↳ How exactly do these two 0.6065 values come out? (step-by-step)", expanded=False):
            st.markdown(
                "**Step 1 — squared distance within Reference:** `x1=0, x2=1` "
                "→ `‖x1-x2‖² = (0-1)² = 1`"
            )
            st.markdown(
                "**Step 2 — plug into the kernel:** `k(x1,x2) = exp(-γ × 1) = exp(-0.5) ≈ 0.6065`"
            )
            st.markdown(
                "**Step 3 — build the full kernel matrix and drop the diagonal.** "
                "With only 2 points the matrix `k_xx` looks like this:"
            )
            st.dataframe(
                [
                    {"": "x1", "x1": "k(x1,x1) = 1", "x2": "k(x1,x2) = 0.6065"},
                    {"": "x2", "x1": "k(x2,x1) = 0.6065", "x2": "k(x2,x2) = 1"},
                ],
                width="stretch", hide_index=True,
            )
            st.markdown(
                "The diagonal (`k(x1,x1)=1`, `k(x2,x2)=1`) is **excluded** — a point compared with itself always "
                "gives `k=1`, which would artificially inflate the within-group similarity. Only the two "
                "off-diagonal entries count:"
            )
            st.latex(r"E[k(x,x')] = \frac{k(x_1,x_2)+k(x_2,x_1)}{m(m-1)} = \frac{0.6065+0.6065}{2\times1} = 0.6065")
            st.markdown(
                "`E[k(y,y')]` for `y1=3, y2=4` is computed the **exact same way** on the Current points: "
                "`‖y1-y2‖² = (3-4)² = 1`, so `k(y1,y2) = exp(-0.5) ≈ 0.6065` again, and after dropping the "
                "diagonal, `E[k(y,y')] = 0.6065` too. The two values match here purely because this toy example "
                "put the same 1-unit gap inside both groups — with real data they'd normally differ."
            )
            st.code(
                "k_xx = _rbf_kernel(x, x, gamma)                        # full matrix\n"
                "term_xx = (k_xx.sum() - np.trace(k_xx)) / (m*(m-1))    # diagonal dropped -> E[k(x,x')]\n"
                "k_yy = _rbf_kernel(y, y, gamma)\n"
                "term_yy = (k_yy.sum() - np.trace(k_yy)) / (n*(n-1))    # -> E[k(y,y')]",
                language="python",
            )
            st.caption("This is exactly mathematics/mmd.py lines 93-98 — `term_xx`/`term_yy` there are `E[k(x,x')]`/`E[k(y,y')]` here.")

        st.markdown("The *between* term averages **all 4** Reference×Current pairs:")
        st.latex(
            r"k(x_1,y_1){=}\exp(-0.5\cdot3^2){\approx}0.0111 \quad "
            r"k(x_1,y_2){=}\exp(-0.5\cdot4^2){\approx}0.0003 \quad "
            r"k(x_2,y_1){=}\exp(-0.5\cdot2^2){\approx}0.1353 \quad "
            r"k(x_2,y_2){=}\exp(-0.5\cdot3^2){\approx}0.0111"
        )
        st.latex(
            r"E[k(x,y)] = \tfrac{1}{4}(0.0111+0.0003+0.1353+0.0111) \approx 0.0395"
        )
        st.latex(
            r"MMD^2 = \underbrace{0.6065}_{\text{within }P} + \underbrace{0.6065}_{\text{within }Q} "
            r"- 2\times\underbrace{0.0395}_{\text{between}} \approx 1.1341 "
            r"\;\Rightarrow\; MMD = \sqrt{1.1341} \approx 1.0650"
        )
        st.caption(
            "Exactly the same arithmetic as `mathematics/mmd.py`: `term_xx`, `term_yy`, `term_xy` there ARE "
            "`E[k(x,x')]`, `E[k(y,y')]`, `E[k(x,y)]` here — the within-group terms exclude the diagonal "
            "(a point compared with itself always gives `k=1`, which would fake a boost in similarity)."
        )

        st.markdown("**12. Don't confuse `H`, `‖·‖_H`, and `k(x,y)`**")
        st.dataframe(
            [
                {"symbol": "H", "what it is": "a feature space (RKHS)", "typical values": "not a number — it's the space itself", "example above": "—"},
                {"symbol": "‖·‖_H", "what it is": "distance / length measured inside H", "typical values": "0, 1, 2, 3, 5, … — never negative", "example above": "MMD ≈ 1.0650"},
                {"symbol": "k(x,y)", "what it is": "RBF kernel similarity between two points", "typical values": "0 < k(x,y) ≤ 1, and k(x,x) = 1", "example above": "k(x2,y1) ≈ 0.1353"},
            ],
            width="stretch", hide_index=True,
        )

        st.markdown("**13. Where do the graphs' numbers actually come from?**")
        st.markdown(
            "Every kernel-shape chart on this page plots `k(x,y) = exp(-γ‖x-y‖²)` as a **line** across a *swept "
            "range* of possible distances (the x-axis) — that axis is not read row-by-row from your data, it's "
            "`0` up to a bit beyond the largest distance seen. What **is** real data: the `γ` used to draw the "
            "curve (the live median-heuristic value shown below), and the **marked points** on it, which are the "
            "RBF similarity computed from actual Euclidean distances between sampled Reference×Current embedding "
            "pairs from your uploaded queries — not illustrative numbers."
        )

    with st.expander("📖 Formula & how it's computed", expanded=False):
        st.latex(r"MMD^2(P,Q) = \|\mu_P - \mu_Q\|^2_{\mathcal{H}}")
        st.latex(r"\boxed{k(x,y) = \exp(-\gamma \|x-y\|^2)}")
        st.markdown(
            "Estimated with an unbiased U-statistic over an RBF (Gaussian) kernel: "
            "`k(x,y) = exp(-gamma * ||x-y||^2)`, with `gamma` chosen by the median-heuristic "
            "(the median pairwise distance across the pooled sample). MMD always runs on the "
            "**original** embedding vectors — never a 3D PCA projection used only for display."
        )
        st.markdown(
            "**Simple explanation:** `P` and `Q` are the two text distributions; `μ_P` and `μ_Q` are their average embedding vectors; "
            "`x` and `y` are individual embedding points; `γ` (gamma) controls how quickly similarity falls with distance; "
            "`||·||` means Euclidean distance. If the two distributions are similar, the gap between their mean embeddings is small and MMD stays low."
        )

        st.markdown("**Formula breakdown**")
        st.latex(
            r"k(x,y) = \exp\Big(-\underbrace{\gamma}_{\text{bandwidth (a positive scale constant)}}"
            r"\ \underbrace{\|x-y\|^2}_{\text{squared Euclidean distance between the two embeddings}}\Big)"
        )
        st.markdown(
            "`γ` (gamma) is **not** a direction — it is a single positive number that only controls how fast the "
            "kernel decays as points move apart (a bigger `γ` makes the kernel more sensitive to small distances). "
            "`x` and `y` are the actual embedding vectors, and `‖x-y‖²` is the ordinary squared straight-line "
            "distance between them — direction never enters this formula at all; that concept belongs to **cosine "
            "similarity** instead (see the Embedding Explorer page)."
        )
        st.markdown("**Worked example**")
        st.latex(r"\|x-y\|^2 = 4,\quad \gamma = 0.5")
        st.latex(r"k(x,y) = \exp(-0.5 \times 4) = \exp(-2) \approx 0.1353")
        st.info(
            "⚠️ **Common misconception:** `γ` is often mistaken for something like a \"direction\" or \"bias\" term "
            "(the way a constant added inside a polynomial kernel, e.g. `(⟨x,z⟩+v)^d`, is sometimes misread as a "
            "direction). Here `γ` is purely a **bandwidth** — it reshapes how quickly similarity falls off with "
            "distance, nothing more."
        )

        st.json(config.MMD_THRESHOLDS)
        st.markdown(
            "**How this chart is built:**\n"
            "1. Pick 200 evenly-spaced distance values `d` between 0 and 3 (`np.linspace(0, 3, 200)`) — this becomes the x-axis.\n"
            "2. For every one of those 200 `d` values, plug it into the kernel formula with `γ` fixed at 1.0 "
            "(illustrative only): `k = exp(-1.0 × d²)`.\n"
            "3. Plot `d` on the x-axis and the matching `k` on the y-axis, then connect the 200 points into a smooth line.\n\n"
            "So every point on the curve is just one `(d, k)` pair from that same formula — nothing is measured, "
            "it's a pure function plot. The table below shows 7 of those 200 pairs so you can see the numbers directly."
        )
        curve_d = np.linspace(0, 3, 200)
        curve_k = np.exp(-1.0 * curve_d ** 2)
        st.plotly_chart(
            function_curve_chart(
                curve_d.tolist(), curve_k.tolist(), "Shape of k(x,y) = exp(-γ‖x-y‖²)  (illustrative γ = 1.0)",
                "‖x-y‖ (Euclidean distance between two embeddings)", "kernel similarity k(x,y)",
            ),
            width="stretch",
        )
        st.caption("k = 1 when two points are identical (distance 0) and decays toward 0 as they move apart — the actual γ is computed per run below from your data's median pairwise distance.")
        sample_d = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
        sample_k = np.exp(-1.0 * sample_d ** 2)
        st.dataframe(
            {
                "‖x-y‖ (distance)": sample_d,
                "k(x,y) = exp(-‖x-y‖²)": np.round(sample_k, 5),
            },
            width="stretch",
            hide_index=True,
        )

    _render_active_dataset_calculation()

    tab_sample, tab_custom = st.tabs(["📁 Uploaded Reference/Current data", "✍️ Try your own texts"])

    with tab_sample:
        reference_df, current_df = monitoring.get_uploaded_reference_and_current(st.session_state)
        if reference_df is None or current_df is None:
            st.info("📤 Upload a Reference CSV and a Current CSV in the Input Drift Monitor section to compute MMD here.")
        elif st.button("Compute MMD on active data", key="mmd_sample_btn"):
            try:
                engine = EmbeddingService()
                ref_vectors = engine.embed(reference_df["query"].tolist()).vectors
                cur_vectors = engine.embed(current_df["query"].tolist()).vectors
                result = calculate_mmd(ref_vectors, cur_vectors, thresholds=config.MMD_THRESHOLDS)
            except ValueError as exc:
                st.error(f"Could not compute MMD: {exc}")
            else:
                if engine.backend == "lexical_fallback":
                    st.info("ℹ️ Using the lexical-fallback embedder (sentence-transformers not installed) — still a real, deterministic vector transform.")
                repository.save_mmd_result(result.mmd_squared, result.mmd, result.gamma, result.m, result.n, result.drift_status)
                _show_result(result)

    with tab_custom:
        st.caption("One line per text. Needs at least 2 lines in each box.")
        ref_text = st.text_area("Reference texts", "How do I reset my password?\nWhat plans do you offer?\nWhere is your documentation?")
        cur_text = st.text_area("Current texts", "I was charged twice this month.\nMy API integration keeps failing.\nRefund request for last invoice.")
        if st.button("Compute MMD", key="mmd_custom_btn"):
            ref_list = [t.strip() for t in ref_text.splitlines() if t.strip()]
            cur_list = [t.strip() for t in cur_text.splitlines() if t.strip()]
            try:
                engine = EmbeddingService()
                ref_vectors = engine.embed(ref_list).vectors
                cur_vectors = engine.embed(cur_list).vectors
                result = calculate_mmd(ref_vectors, cur_vectors, thresholds=config.MMD_THRESHOLDS)
            except ValueError as exc:
                st.error(f"Could not compute MMD: {exc}. Each box needs at least 2 non-empty lines.")
            else:
                repository.save_mmd_result(result.mmd_squared, result.mmd, result.gamma, result.m, result.n, result.drift_status)
                _show_result(result)

    st.markdown("---")
    st.subheader("🕒 MMD history")
    try:
        history = repository.mmd_history(limit=30)
    except Exception as exc:
        st.error(f"Could not load MMD history: {exc}")
        history = []
    if history:
        st.plotly_chart(
            animated_metric_history([h["mmd"] for h in history], [str(i + 1) for i in range(len(history))],
                                     "MMD over time (recent runs)", threshold=config.MMD_THRESHOLDS["warning_max"]),
            width="stretch",
        )
    else:
        st.info("No MMD runs recorded yet — compute one above to start building history.")


def _show_result(result) -> None:
    col1, col2 = st.columns([1, 1])
    with col1:
        st.plotly_chart(animated_gauge(result.mmd, "MMD", config.MMD_THRESHOLDS["normal_max"], config.MMD_THRESHOLDS["warning_max"]), width="stretch")
    with col2:
        st.markdown(f"""
        - **MMD² (squared):** `{result.mmd_squared:.6f}`
        - **MMD (sqrt):** `{result.mmd:.6f}`
        - **Kernel bandwidth (gamma):** `{result.gamma:.6f}` (median-heuristic)
        - **Sample sizes:** reference = {result.m}, current = {result.n}
        - **Drift status:** **{result.drift_status}**
        """)
        threshold_band_cards("MMD drift statuses", [
            ("< 0.05 · NORMAL", "No meaningful drift", result.drift_status == "NORMAL"),
            ("0.05–< 0.15 · WARNING", "Watch the change", result.drift_status == "WARNING"),
            (">= 0.15 · CRITICAL", "Critical drift", result.drift_status == "CRITICAL"),
        ])

    st.markdown("### 🧮 Live MMD calculation")
    st.markdown(
        "The values below are calculated from the active reference/current query embeddings. "
        "They update whenever the uploaded or bundled datasets change."
    )
    formula_result_card(
        "RBF kernel terms",
        "MMD² = within-reference + within-current - 2 × between-samples",
        f"{result.within_reference:.6f} + {result.within_current:.6f} - "
        f"2 × {result.between_samples:.6f} = {result.mmd_squared:.6f}",
    )
    formula_result_card(
        "MMD",
        "MMD = sqrt(MMD²)",
        f"sqrt({result.mmd_squared:.6f}) = {result.mmd:.6f} | gamma = {result.gamma:.6f} | "
        f"reference n = {result.m}, current n = {result.n} | Status: {result.drift_status}",
    )


def _render_active_dataset_calculation() -> None:
    """Explain MMD from the active Reference/Current query columns."""
    st.markdown("### 📊 Active dataset MMD calculation")
    st.caption(
        "MMD uses only the `query` column: each query becomes an embedding vector. "
        "`category` is used by PSI and `value` is used by descriptive statistics, not by MMD."
    )
    reference_df, current_df = monitoring.get_uploaded_reference_and_current(st.session_state)
    if reference_df is None or current_df is None:
        st.info("📤 Upload a Reference CSV and a Current CSV in the Input Drift Monitor section to see this calculation. No sample data is shown until you upload your own.")
        return

    try:
        reference_texts = reference_df["query"].astype(str).tolist()
        current_texts = current_df["query"].astype(str).tolist()
        result, reference_vectors, current_vectors, backend = _calculate_active_mmd(
            tuple(reference_texts), tuple(current_texts)
        )
    except Exception as exc:
        st.warning(f"Active MMD calculation is unavailable: {exc}")
        return

    st.caption(
        f"Source: uploaded in Input Drift Monitor · Reference queries: {result.m} · Current queries: {result.n} · "
        f"Embedding dimensions: {reference_vectors.shape[1]} · Backend: {backend}"
    )
    st.dataframe(
        [
            {"dataset": "Reference", "column used": "query", "rows used": result.m, "vector shape": str(reference_vectors.shape)},
            {"dataset": "Current", "column used": "query", "rows used": result.n, "vector shape": str(current_vectors.shape)},
        ],
        width="stretch",
        hide_index=True,
    )
    with st.expander("Show actual query inputs used for embeddings", expanded=False):
        st.dataframe(
            [{"dataset": "Reference", "query": query} for query in reference_texts]
            + [{"dataset": "Current", "query": query} for query in current_texts],
            width="stretch",
            hide_index=True,
        )

    st.markdown("**Step 1 — Convert queries to vectors**")
    st.markdown("`reference query -> reference embedding xᵢ`; `current query -> current embedding yⱼ`")
    st.markdown("**Step 2 — Calculate each RBF similarity**")
    st.latex(r"k(x,y) = exp(-\gamma \times ||x-y||^2)")
    st.markdown(
        f"Gamma is calculated from the median pairwise distance of all pooled Reference + Current embeddings: "
        f"`gamma = {result.gamma:.6f}`."
    )
    sample_ref = reference_vectors[: min(15, len(reference_vectors))]
    sample_cur = current_vectors[: min(15, len(current_vectors))]
    pairwise_d = euclidean_distance_matrix(sample_ref, sample_cur).flatten()
    curve_d = np.linspace(0, max(float(pairwise_d.max()), 0.01) * 1.2, 200)
    curve_k = np.exp(-result.gamma * curve_d ** 2)
    st.plotly_chart(
        function_curve_chart(
            curve_d.tolist(), curve_k.tolist(), "This run's kernel k(x,y) = exp(-γ‖x-y‖²), with live γ",
            "‖x-y‖ (Euclidean distance)", "kernel similarity k(x,y)",
            point_x=pairwise_d.tolist(), point_y=np.exp(-result.gamma * pairwise_d ** 2).tolist(),
            point_text=[f"pair {i + 1}" for i in range(len(pairwise_d))],
            point_label=f"sampled Reference×Current pairs ({len(sample_ref)}×{len(sample_cur)})",
        ),
        width="stretch",
    )
    st.markdown("**Step 3 — Average the three kernel groups**")
    st.latex(
        r"\boxed{MMD^2 = \underbrace{within\_reference}_{\text{ref vs ref}} + "
        r"\underbrace{within\_current}_{\text{cur vs cur}} - 2 \times "
        r"\underbrace{between\_samples}_{\text{ref vs cur}}}"
    )
    st.markdown(
        "Each of the three numbers below is an **average kernel similarity** `k(x,y) = exp(-γ‖x-y‖²)` over a "
        "different set of pairs — not a raw distance, but a similarity score in `(0, 1]` where `1` means identical:"
    )
    st.markdown(
        "- **`within_reference`** — average similarity between every pair of Reference queries with *each other* "
        "(self-pairs excluded). High when Reference queries all sound alike.\n"
        "- **`within_current`** — the same thing, but for Current queries with *each other*.\n"
        "- **`between_samples`** — average similarity between *every* Reference query and *every* Current query "
        "(all cross-group pairs). This is the one that actually compares the two datasets."
    )
    st.markdown(
        "**The logic:** if Reference and Current came from the same distribution, a random Reference-Current pair "
        "should look just as similar as a random pair from within either group — so `between_samples` would be "
        "about as high as `within_reference`/`within_current`, making `MMD² ≈ 0`. If the two datasets are genuinely "
        "different, cross-group pairs are **less similar** than within-group pairs, so `between_samples` drops "
        "below the other two, and `MMD²` grows."
    )
    st.markdown(
        f"`within-reference = {result.within_reference:.6f}`  "+
        f"`within-current = {result.within_current:.6f}`  "+
        f"`between-samples = {result.between_samples:.6f}`"
    )
    st.markdown(
        f"`{result.within_reference:.6f} + {result.within_current:.6f} - "
        f"2 * {result.between_samples:.6f} = {result.mmd_squared:.6f}`"
    )

    with st.expander("↳ How exactly are these 3 live numbers computed? (full breakdown)", expanded=False):
        st.markdown(f"**`within_reference` — built from all {result.m} Reference embeddings:**")
        st.markdown(
            f"1. Compute the full {result.m}×{result.m} RBF kernel matrix `k_xx` between every Reference "
            f"embedding and every other Reference embedding, using this run's live `γ = {result.gamma:.6f}`.\n"
            f"2. Drop the diagonal ({result.m} entries, always `k(xᵢ,xᵢ)=1`) — a point compared with itself isn't "
            "a real similarity signal, it would just fake a boost.\n"
            f"3. Sum the remaining off-diagonal entries and divide by how many there are "
            f"(`{result.m}×{result.m - 1} = {result.m * (result.m - 1)}`):"
        )
        st.latex(
            r"within\_reference = \frac{\sum_{i \ne j} k(x_i,x_j)}{m(m-1)} = "
            f"{result.within_reference:.6f}"
        )
        st.markdown(f"**`within_current` — the exact same recipe, over all {result.n} Current embeddings:**")
        st.latex(
            r"within\_current = \frac{\sum_{i \ne j} k(y_i,y_j)}{n(n-1)} = "
            f"{result.within_current:.6f}"
        )
        st.markdown(
            f"**`between_samples` — every Reference embedding compared against every Current embedding:** "
            f"a full {result.m}×{result.n} kernel matrix `k_xy`. There is **no diagonal to drop** here — Reference "
            f"and Current are two different groups, so there's no such thing as a self-pair — it's just a plain "
            f"mean over all {result.m * result.n} entries:"
        )
        st.latex(
            r"between\_samples = \frac{1}{mn}\sum_{i,j} k(x_i,y_j) = "
            f"{result.between_samples:.6f}"
        )
        st.markdown(
            f"Plugging the three into the boxed formula from Step 3: "
            f"`{result.within_reference:.6f} + {result.within_current:.6f} - 2 × {result.between_samples:.6f} "
            f"= {result.mmd_squared:.6f}`. All three numbers on this run sit close together, which is why "
            f"`between_samples` isn't much lower than the within-group terms, and the drift status came out "
            f"**{result.drift_status}**."
        )
        st.code(
            "k_xx = _rbf_kernel(x, x, gamma)\n"
            "term_xx = (k_xx.sum() - np.trace(k_xx)) / (m * (m - 1))   # -> within_reference\n"
            "k_yy = _rbf_kernel(y, y, gamma)\n"
            "term_yy = (k_yy.sum() - np.trace(k_yy)) / (n * (n - 1))   # -> within_current\n"
            "k_xy = _rbf_kernel(x, y, gamma)\n"
            "term_xy = k_xy.mean()                                     # -> between_samples",
            language="python",
        )
        st.caption(
            "mathematics/mmd.py lines 93-99 — the exact code that produced the three numbers above from this "
            "run's real embeddings (not a toy example)."
        )

    st.markdown("**Step 4 — Take the square root**")
    st.latex(r"MMD = sqrt(MMD^2)")
    st.markdown(
        f"`sqrt({result.mmd_squared:.6f}) = {result.mmd:.6f}` · Status: **{result.drift_status}**"
    )


@st.cache_data(show_spinner=False, max_entries=4)
def _calculate_active_mmd(reference_texts: tuple[str, ...], current_texts: tuple[str, ...]):
    """Cache expensive active embeddings until either query dataset changes."""
    engine = EmbeddingService()
    reference_vectors = engine.embed(list(reference_texts)).vectors
    current_vectors = engine.embed(list(current_texts)).vectors
    result = calculate_mmd(reference_vectors, current_vectors, thresholds=config.MMD_THRESHOLDS)
    return result, reference_vectors, current_vectors, engine.backend
