"""
FILE:      graph/output_gate.py
PURPOSE:   The Output Gate rule engine (spec section 23): the final node in
           every workflow. Computes a composite `quality_score` from
           whatever signals the upstream agents produced, then applies a
           deterministic, configurable set of IF/ELSE rules to decide
           PASS | FLAG | BLOCK -- never a black box, every reason is
           returned as a human-readable string.
INPUT:     Whatever subset of `state["psi_score"]`, `state["mmd_score"]`,
           `state["perplexity"]`, `state["logprobs"]` the upstream agents
           populated (a pure-RAG turn may have none of the drift signals;
           a pure-input-analysis turn may have no perplexity signal).
PROCESSING: 1) `calculate_quality_score()` combines the available signals
           into one 0-1 number (documented formula below -- never a
           hard-coded constant).
           2) `evaluate_gate()` applies the exact rule list from the spec,
           in BLOCK-before-FLAG order, against `config.OUTPUT_GATE_THRESHOLDS`.
OUTPUT:    `state["quality_score"]`, `state["gate_decision"]`,
           `state["gate_reasons"]`, `state["final_response"]`, plus any
           newly raised alert IDs appended to `state["alerts"]`.
WHO CALLS IT: graph/graph_builder.py (final node in every workflow, spec
              section 9's convergence point).
WHAT IT CALLS: services/alert_service.py, database/repository.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import config
from database import repository
from graph.state import NeuroLensState
from services import alert_service


@dataclass
class GateResult:
    quality_score: float
    decision: str  # PASS | FLAG | BLOCK
    reasons: list[str] = field(default_factory=list)
    signals_used: dict = field(default_factory=dict)


def calculate_quality_score(state: NeuroLensState) -> tuple[float, dict]:
    """Composite quality score in [0, 1], built only from signals that are
    actually present in `state` -- never fabricated for a workflow that
    didn't produce them (e.g. a pure RAG turn has no PSI/MMD).

    Components (each already normalized to [0, 1], weight in parentheses):
      - token_confidence (0.5): mean per-token probability from the output
        agent's logprobs, i.e. how "sure" the model was of its own tokens.
      - perplexity_fit (0.3): 1 - min(perplexity / (2 * medium_max), 1),
        so a perplexity at or below the "medium" threshold scores >= 0.5
        and one at 2x the medium threshold (or above) scores 0.
      - drift_fit (0.2): 1 - min(max(psi / psi_block, mmd / mmd_block), 1),
        so distribution drift at or above the BLOCK threshold drags this
        component to 0.

    Present components are re-weighted proportionally so the score always
    lands in [0, 1] regardless of which subset is available. If nothing at
    all is available (should not normally happen -- every workflow produces
    at least one signal), the score defaults to 1.0 (nothing to penalize).
    """
    components: dict[str, tuple[float, float]] = {}  # name -> (value, weight)

    logprobs = state.get("logprobs")
    if logprobs and logprobs.get("tokens"):
        probs = [t["probability"] for t in logprobs["tokens"]]
        token_confidence = sum(probs) / len(probs)
        components["token_confidence"] = (token_confidence, 0.5)

    perplexity = state.get("perplexity")
    if perplexity is not None:
        medium_max = config.PERPLEXITY_THRESHOLDS["medium_max"]
        perplexity_fit = 1.0 - min(perplexity / (2.0 * medium_max), 1.0)
        components["perplexity_fit"] = (perplexity_fit, 0.3)

    psi_score = state.get("psi_score")
    mmd_score = state.get("mmd_score")
    if psi_score is not None or mmd_score is not None:
        t = config.OUTPUT_GATE_THRESHOLDS
        psi_ratio = (psi_score / t["psi_block"]) if psi_score is not None else 0.0
        mmd_ratio = (mmd_score / t["mmd_block"]) if mmd_score is not None else 0.0
        drift_fit = 1.0 - min(max(psi_ratio, mmd_ratio), 1.0)
        components["drift_fit"] = (drift_fit, 0.2)

    if not components:
        return 1.0, {}

    total_weight = sum(w for _, w in components.values())
    score = sum(v * w for v, w in components.values()) / total_weight
    return max(0.0, min(1.0, score)), {k: round(v, 4) for k, (v, _) in components.items()}


def evaluate_gate(state: NeuroLensState, quality_score: float) -> GateResult:
    """The rule engine, per spec section 23 -- checked in this exact order
    so a BLOCK-level breach always wins over a FLAG-level one, and every
    triggered rule is recorded (not just the first)."""
    t = config.OUTPUT_GATE_THRESHOLDS
    reasons: list[str] = []
    worst = "PASS"

    def escalate(level: str) -> None:
        nonlocal worst
        order = {"PASS": 0, "FLAG": 1, "BLOCK": 2}
        if order[level] > order[worst]:
            worst = level

    psi_score = state.get("psi_score")
    if psi_score is not None:
        if psi_score > t["psi_block"]:
            reasons.append(f"PSI={psi_score:.4f} exceeds BLOCK threshold {t['psi_block']} -> INPUT_DRIFT_ALERT")
            escalate("BLOCK")
        elif psi_score > t["psi_flag"]:
            reasons.append(f"PSI={psi_score:.4f} exceeds FLAG threshold {t['psi_flag']} -> INPUT_DRIFT_ALERT")
            escalate("FLAG")

    mmd_score = state.get("mmd_score")
    if mmd_score is not None:
        if mmd_score > t["mmd_block"]:
            reasons.append(f"MMD={mmd_score:.4f} exceeds BLOCK threshold {t['mmd_block']} -> DISTRIBUTION_SHIFT_ALERT")
            escalate("BLOCK")
        elif mmd_score > t["mmd_flag"]:
            reasons.append(f"MMD={mmd_score:.4f} exceeds FLAG threshold {t['mmd_flag']} -> DISTRIBUTION_SHIFT_ALERT")
            escalate("FLAG")

    perplexity = state.get("perplexity")
    if perplexity is not None:
        if perplexity > t["perplexity_block"]:
            reasons.append(f"Perplexity={perplexity:.2f} exceeds BLOCK threshold {t['perplexity_block']} -> LOW_PREDICTABILITY_WARNING")
            escalate("BLOCK")
        elif perplexity > t["perplexity_flag"]:
            reasons.append(f"Perplexity={perplexity:.2f} exceeds FLAG threshold {t['perplexity_flag']} -> LOW_PREDICTABILITY_WARNING")
            escalate("FLAG")

    if quality_score < t["quality_score_block"]:
        reasons.append(f"quality_score={quality_score:.4f} below BLOCK threshold {t['quality_score_block']}")
        escalate("BLOCK")
    elif quality_score < t["quality_score_flag"]:
        reasons.append(f"quality_score={quality_score:.4f} below FLAG threshold {t['quality_score_flag']}")
        escalate("FLAG")

    if not reasons:
        reasons.append("All signals within configured thresholds -> PASS")

    return GateResult(quality_score=quality_score, decision=worst, reasons=reasons)


def output_gate_node(state: NeuroLensState) -> NeuroLensState:
    quality_score, signals_used = calculate_quality_score(state)
    result = evaluate_gate(state, quality_score)

    new_alerts = list(state.get("alerts", []))

    t = config.OUTPUT_GATE_THRESHOLDS
    psi_score, mmd_score, perplexity = state.get("psi_score"), state.get("mmd_score"), state.get("perplexity")
    if psi_score is not None:
        alert_id = alert_service.raise_input_drift_alert(psi_score, t["psi_flag"])
        if alert_id:
            new_alerts.append(alert_id)
    if mmd_score is not None:
        alert_id = alert_service.raise_distribution_shift_alert(mmd_score, t["mmd_flag"])
        if alert_id:
            new_alerts.append(alert_id)
    if perplexity is not None:
        alert_id = alert_service.raise_low_predictability_warning(perplexity, t["perplexity_flag"])
        if alert_id:
            new_alerts.append(alert_id)
    gate_alert_id = alert_service.raise_output_blocked_alert(result.decision, result.reasons, state.get("request_id"))
    if gate_alert_id:
        new_alerts.append(gate_alert_id)

    request_id = state.get("request_id")
    if request_id:
        try:
            repository.save_output_gate_result(
                request_id=request_id, decision=result.decision,
                triggered_rules=result.reasons, signals=signals_used,
            )
            repository.update_request(
                request_id, psi_score=psi_score, mmd_score=mmd_score, perplexity=perplexity,
                quality_score=quality_score, gate_decision=result.decision, final_status="completed",
            )
        except Exception as exc:  # pragma: no cover - defensive, DB errors must never crash the UI
            new_alerts_id = alert_service.raise_system_error_alert(f"Failed to persist output-gate result: {exc}")
            new_alerts.append(new_alerts_id)

    base_text = state.get("generated_output", "")
    if result.decision == "BLOCK":
        final_response = (
            "⛔ This output was BLOCKED by the Output Gate before being shown.\n\n"
            "Reasons:\n- " + "\n- ".join(result.reasons)
        )
    elif result.decision == "FLAG":
        final_response = (
            f"{base_text}\n\n⚠️ Flagged by the Output Gate for review:\n- " + "\n- ".join(result.reasons)
        )
    else:
        final_response = base_text

    return {
        **state,
        "quality_score": quality_score,
        "gate_decision": result.decision,
        "gate_reasons": result.reasons,
        "alerts": new_alerts,
        "final_response": final_response,
    }
