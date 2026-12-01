"""
Rule-based Learning Style Classifier.

Classifies a student's learning style based on their recent interaction logs.
No ML needed — uses weighted heuristic rules.
"""

from typing import List, Dict, Any, Tuple
from app.models.schemas import LearningStyle


def classify_learning_style(interactions: List[Dict[str, Any]]) -> Tuple[LearningStyle, float, str]:
    """
    Classify learning style from interaction logs.

    Args:
        interactions: List of interaction log dicts (last 20 events).

    Returns:
        Tuple of (predicted_style, confidence_score, reasoning).
    """
    if not interactions:
        return (
            LearningStyle.TEXTUAL,
            0.25,
            "No interaction data available. Defaulting to textual style."
        )

    total = len(interactions)

    # ── Count event types ────────────────────────────────
    event_counts = {
        "quiz_attempt": 0,
        "skip": 0,
        "retry": 0,
        "explanation_viewed": 0,
    }
    total_time_spent = 0

    for log in interactions:
        event = log.get("event_type", "")
        if event in event_counts:
            event_counts[event] += 1
        total_time_spent += log.get("time_spent_seconds", 0)

    # ── Derived metrics ──────────────────────────────────
    avg_time = total_time_spent / total if total > 0 else 0
    skip_rate = event_counts["skip"] / total if total > 0 else 0
    retry_rate = event_counts["retry"] / total if total > 0 else 0
    explanation_rate = event_counts["explanation_viewed"] / total if total > 0 else 0

    # Check for example-based questions in metadata
    example_based_count = 0
    example_based_correct = 0
    for log in interactions:
        meta = log.get("metadata", {}) or {}
        if meta.get("question_type") == "example_based":
            example_based_count += 1
            if meta.get("correct", False):
                example_based_correct += 1

    example_score = (
        example_based_correct / example_based_count
        if example_based_count > 0 else 0
    )

    # ── Scoring each style ───────────────────────────────
    scores: Dict[LearningStyle, float] = {
        LearningStyle.VISUAL: 0.0,
        LearningStyle.TEXTUAL: 0.0,
        LearningStyle.EXAMPLE_BASED: 0.0,
        LearningStyle.STEP_BY_STEP: 0.0,
    }
    reasons: Dict[LearningStyle, List[str]] = {s: [] for s in LearningStyle}

    # Rule 1: High time_spent + explanation_viewed → textual
    if avg_time > 60 and explanation_rate > 0.3:
        scores[LearningStyle.TEXTUAL] += 3.0
        reasons[LearningStyle.TEXTUAL].append(
            f"High avg time ({avg_time:.0f}s) with {explanation_rate:.0%} explanation views"
        )
    elif explanation_rate > 0.2:
        scores[LearningStyle.TEXTUAL] += 1.5
        reasons[LearningStyle.TEXTUAL].append(
            f"Moderate explanation view rate ({explanation_rate:.0%})"
        )

    # Rule 2: Many retries + low skip rate → step_by_step
    if retry_rate > 0.3 and skip_rate < 0.15:
        scores[LearningStyle.STEP_BY_STEP] += 3.0
        reasons[LearningStyle.STEP_BY_STEP].append(
            f"High retry rate ({retry_rate:.0%}) with low skip rate ({skip_rate:.0%})"
        )
    elif retry_rate > 0.2:
        scores[LearningStyle.STEP_BY_STEP] += 1.5
        reasons[LearningStyle.STEP_BY_STEP].append(
            f"Moderate retry rate ({retry_rate:.0%})"
        )

    # Rule 3: Fast answers + high skip rate → visual
    if avg_time < 30 and skip_rate > 0.3:
        scores[LearningStyle.VISUAL] += 3.0
        reasons[LearningStyle.VISUAL].append(
            f"Fast answers ({avg_time:.0f}s avg) with high skip rate ({skip_rate:.0%})"
        )
    elif avg_time < 45:
        scores[LearningStyle.VISUAL] += 1.0
        reasons[LearningStyle.VISUAL].append(
            f"Relatively fast answer time ({avg_time:.0f}s avg)"
        )

    # Rule 4: High score on example-based questions → example_based
    if example_based_count >= 3 and example_score > 0.7:
        scores[LearningStyle.EXAMPLE_BASED] += 3.0
        reasons[LearningStyle.EXAMPLE_BASED].append(
            f"High example-based score ({example_score:.0%} on {example_based_count} questions)"
        )
    elif example_based_count >= 1 and example_score > 0.5:
        scores[LearningStyle.EXAMPLE_BASED] += 1.5
        reasons[LearningStyle.EXAMPLE_BASED].append(
            f"Decent example-based score ({example_score:.0%})"
        )

    # ── Determine winner ─────────────────────────────────
    max_score = max(scores.values())

    if max_score == 0:
        return (
            LearningStyle.TEXTUAL,
            0.3,
            "Interaction patterns inconclusive. Defaulting to textual."
        )

    predicted = max(scores, key=lambda s: scores[s])
    total_score = sum(scores.values())
    confidence = round(scores[predicted] / total_score, 2) if total_score > 0 else 0.25

    reasoning_parts = reasons[predicted]
    reasoning = f"Predicted {predicted.value}: " + "; ".join(reasoning_parts)

    return (predicted, confidence, reasoning)
