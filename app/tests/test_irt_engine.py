"""
Unit Tests for IRTEngine — Item Response Theory (3PL Model)

Run from backend directory:
    pytest app/tests/test_irt_engine.py -v

Coverage:
- 3PL probability formula
- Theta update (MLE gradient ascent)
- Theta clamping at boundaries
- theta_to_difficulty mapping
- difficulty_to_b mapping
- Edge cases (extreme theta, borderline values)
"""

import math
import pytest
import sys
from pathlib import Path

# Allow running from any directory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from app.services.irt_engine import IRTEngine
from app.models.schemas import DifficultyLevel


@pytest.fixture
def engine():
    return IRTEngine()


# ─────────────────────────────────────────────
# 1. Internal sigmoid / probability tests
# ─────────────────────────────────────────────

class TestProbability:
    def test_sigmoid_midpoint(self, engine):
        """Sigmoid of 0 should be exactly 0.5."""
        assert engine._sigmoid(0.0) == pytest.approx(0.5)

    def test_sigmoid_large_positive(self, engine):
        """Sigmoid of large positive number should approach 1.0."""
        assert engine._sigmoid(100.0) == pytest.approx(1.0, abs=1e-6)

    def test_sigmoid_large_negative(self, engine):
        """Sigmoid of large negative number should approach 0.0."""
        assert engine._sigmoid(-100.0) == pytest.approx(0.0, abs=1e-6)

    def test_sigmoid_overflow_guard_positive(self, engine):
        """Values > 20 should return exactly 1.0 (overflow guard)."""
        assert engine._sigmoid(21.0) == 1.0

    def test_sigmoid_overflow_guard_negative(self, engine):
        """Values < -20 should return exactly 0.0 (overflow guard)."""
        assert engine._sigmoid(-21.0) == 0.0

    def test_probability_at_equal_theta_b(self, engine):
        """When theta == b, P(correct) = c + (1-c)*0.5 = 0.625 for c=0.25."""
        p = engine._probability(theta=0.0, b=0.0, a=1.0, c=0.25)
        expected = 0.25 + 0.75 * 0.5
        assert p == pytest.approx(expected, rel=1e-4)

    def test_probability_high_ability(self, engine):
        """High theta should give probability close to 1.0."""
        p = engine._probability(theta=4.0, b=0.0, a=1.0, c=0.25)
        assert p > 0.95

    def test_probability_low_ability(self, engine):
        """Very low theta should give probability close to c (guessing floor)."""
        p = engine._probability(theta=-4.0, b=0.0, a=1.0, c=0.25)
        assert p < 0.30  # Should be near c=0.25

    def test_probability_always_above_c(self, engine):
        """P(correct) should never fall below guessing parameter c."""
        for theta in [-4.0, -2.0, 0.0, 2.0, 4.0]:
            p = engine._probability(theta=theta, b=0.0, a=1.0, c=0.25)
            assert p >= 0.25, f"P={p} fell below c=0.25 at theta={theta}"

    def test_probability_always_at_most_1(self, engine):
        """P(correct) should never exceed 1.0."""
        for theta in [-4.0, 0.0, 4.0]:
            p = engine._probability(theta=theta, b=0.0, a=1.0, c=0.25)
            assert p <= 1.0

    def test_probability_increases_with_theta(self, engine):
        """Higher theta → higher probability of correct response."""
        p_low = engine._probability(theta=-2.0, b=0.0, a=1.0, c=0.25)
        p_mid = engine._probability(theta=0.0, b=0.0, a=1.0, c=0.25)
        p_high = engine._probability(theta=2.0, b=0.0, a=1.0, c=0.25)
        assert p_low < p_mid < p_high


# ─────────────────────────────────────────────
# 2. Theta update tests
# ─────────────────────────────────────────────

class TestUpdateTheta:
    def test_correct_answer_increases_theta(self, engine):
        """Correct answer should increase theta (student got harder question right)."""
        new_theta = engine.update_theta(
            current_theta=0.0, is_correct=True,
            question_b=0.0, question_a=1.0, question_c=0.25
        )
        assert new_theta > 0.0

    def test_wrong_answer_decreases_theta(self, engine):
        """Wrong answer should decrease theta."""
        new_theta = engine.update_theta(
            current_theta=0.0, is_correct=False,
            question_b=0.0, question_a=1.0, question_c=0.25
        )
        assert new_theta < 0.0

    def test_correct_easy_question_small_increase(self, engine):
        """Getting an easy question right (high ability) = small theta increase."""
        # High theta student answers easy question correctly — not very informative
        delta_easy = engine.update_theta(2.0, True, question_b=-1.0) - 2.0
        # High theta student answers hard question correctly — more informative
        delta_hard = engine.update_theta(2.0, True, question_b=2.0) - 2.0
        # Hard correct should move theta more than easy correct
        assert delta_hard >= delta_easy

    def test_wrong_hard_question_small_decrease(self, engine):
        """Getting a hard question wrong (low ability) = small decrease (expected)."""
        # Low theta gets hard question wrong — expected, so small change
        delta = engine.update_theta(-2.0, False, question_b=2.0) - (-2.0)
        # Should be a small negative or near zero change
        assert delta > -0.5, f"Unexpected large decrease: {delta}"

    def test_theta_clamped_at_positive_4(self, engine):
        """Theta should never exceed +4.0."""
        new_theta = engine.update_theta(
            current_theta=3.9, is_correct=True,
            question_b=-3.0, question_a=2.0, question_c=0.0
        )
        assert new_theta <= 4.0

    def test_theta_clamped_at_negative_4(self, engine):
        """Theta should never go below -4.0."""
        new_theta = engine.update_theta(
            current_theta=-3.9, is_correct=False,
            question_b=3.0, question_a=2.0, question_c=0.0
        )
        assert new_theta >= -4.0

    def test_theta_already_at_max_stays_clamped(self, engine):
        """Theta at +4.0 with correct answer stays at +4.0."""
        new_theta = engine.update_theta(4.0, True, question_b=0.0)
        assert new_theta == 4.0

    def test_theta_already_at_min_stays_clamped(self, engine):
        """Theta at -4.0 with wrong answer stays at -4.0."""
        new_theta = engine.update_theta(-4.0, False, question_b=0.0)
        assert new_theta == -4.0

    def test_theta_returns_float(self, engine):
        """update_theta should always return a float."""
        result = engine.update_theta(0.0, True, question_b=0.0)
        assert isinstance(result, float)

    def test_multiple_correct_answers_increase_theta(self, engine):
        """Repeated correct answers should push theta upward over time."""
        theta = 0.0
        for _ in range(10):
            theta = engine.update_theta(theta, True, question_b=0.0)
        assert theta > 0.0

    def test_multiple_wrong_answers_decrease_theta(self, engine):
        """Repeated wrong answers should push theta downward over time."""
        theta = 0.0
        for _ in range(10):
            theta = engine.update_theta(theta, False, question_b=0.0)
        assert theta < 0.0

    def test_alternating_answers_converge(self, engine):
        """Alternating correct/wrong on same difficulty should roughly converge."""
        theta = 0.0
        for i in range(20):
            theta = engine.update_theta(theta, i % 2 == 0, question_b=0.0)
        # After alternating, theta should be near the b parameter (0.0)
        assert -1.5 < theta < 1.5, f"Theta did not converge: {theta}"

    def test_default_params_used(self, engine):
        """Calling with only required args should use a=1.0, c=0.25 defaults."""
        # Should not raise
        result = engine.update_theta(0.0, True, question_b=0.0)
        assert isinstance(result, float)


# ─────────────────────────────────────────────
# 3. theta_to_difficulty tests
# ─────────────────────────────────────────────

class TestThetaToDifficulty:
    def test_very_low_theta_is_easy(self, engine):
        assert engine.theta_to_difficulty(-3.0) == DifficultyLevel.EASY

    def test_just_below_minus_1_is_easy(self, engine):
        assert engine.theta_to_difficulty(-1.01) == DifficultyLevel.EASY

    def test_at_minus_1_is_medium(self, engine):
        """Boundary: -1.0 is MEDIUM (>= -1.0)."""
        assert engine.theta_to_difficulty(-1.0) == DifficultyLevel.MEDIUM

    def test_zero_is_medium(self, engine):
        assert engine.theta_to_difficulty(0.0) == DifficultyLevel.MEDIUM

    def test_just_below_0_5_is_medium(self, engine):
        assert engine.theta_to_difficulty(0.49) == DifficultyLevel.MEDIUM

    def test_at_0_5_is_hard(self, engine):
        """Boundary: 0.5 is HARD (>= 0.5)."""
        assert engine.theta_to_difficulty(0.5) == DifficultyLevel.HARD

    def test_between_0_5_and_1_5_is_hard(self, engine):
        assert engine.theta_to_difficulty(1.0) == DifficultyLevel.HARD

    def test_just_below_1_5_is_hard(self, engine):
        assert engine.theta_to_difficulty(1.49) == DifficultyLevel.HARD

    def test_at_1_5_is_very_hard(self, engine):
        """Boundary: 1.5 is VERY_HARD (>= 1.5)."""
        assert engine.theta_to_difficulty(1.5) == DifficultyLevel.VERY_HARD

    def test_high_theta_is_very_hard(self, engine):
        assert engine.theta_to_difficulty(4.0) == DifficultyLevel.VERY_HARD

    def test_returns_difficulty_level_enum(self, engine):
        """Should return a DifficultyLevel enum, not a string."""
        result = engine.theta_to_difficulty(0.0)
        assert isinstance(result, DifficultyLevel)


# ─────────────────────────────────────────────
# 4. difficulty_to_b tests
# ─────────────────────────────────────────────

class TestDifficultyToB:
    def test_easy_maps_to_minus_1(self, engine):
        assert engine.difficulty_to_b(DifficultyLevel.EASY) == -1.0

    def test_medium_maps_to_0(self, engine):
        assert engine.difficulty_to_b(DifficultyLevel.MEDIUM) == 0.0

    def test_hard_maps_to_1_5(self, engine):
        assert engine.difficulty_to_b(DifficultyLevel.HARD) == 1.5

    def test_very_hard_maps_to_2_5(self, engine):
        assert engine.difficulty_to_b(DifficultyLevel.VERY_HARD) == 2.5

    def test_returns_float(self, engine):
        result = engine.difficulty_to_b(DifficultyLevel.MEDIUM)
        assert isinstance(result, float)


# ─────────────────────────────────────────────
# 5. Round-trip consistency tests
# ─────────────────────────────────────────────

class TestRoundTrip:
    def test_difficulty_b_theta_roundtrip(self, engine):
        """
        A student whose theta equals a question's b parameter should have
        probability of (c + (1-c)*0.5) = 0.625 — the IRT 'match point'.
        """
        for difficulty in [DifficultyLevel.EASY, DifficultyLevel.MEDIUM,
                           DifficultyLevel.HARD, DifficultyLevel.VERY_HARD]:
            b = engine.difficulty_to_b(difficulty)
            p = engine._probability(theta=b, b=b, a=1.0, c=0.25)
            assert p == pytest.approx(0.625, rel=1e-3), \
                f"Match-point probability wrong for {difficulty}: got {p}"

    def test_theta_to_difficulty_covers_all_levels(self, engine):
        """All four difficulty levels should be reachable via theta_to_difficulty."""
        results = set()
        for theta in [-3.0, -0.5, 1.0, 2.0]:
            results.add(engine.theta_to_difficulty(theta))
        assert results == {
            DifficultyLevel.EASY,
            DifficultyLevel.MEDIUM,
            DifficultyLevel.HARD,
            DifficultyLevel.VERY_HARD,
        }

    def test_correct_answer_at_matching_difficulty_gives_expected_direction(self, engine):
        """
        A correct answer on a question matching the student's current difficulty
        should always push theta upward (student is better than expected).
        """
        pairs = [
            (0.0, DifficultyLevel.MEDIUM),    # theta=0 gets medium question right
            (-0.5, DifficultyLevel.EASY),      # theta=-0.5 gets easy question right
            (1.0, DifficultyLevel.HARD),       # theta=1.0 gets hard question right
        ]
        for theta, diff in pairs:
            b = engine.difficulty_to_b(diff)
            new_theta = engine.update_theta(theta, True, question_b=b)
            assert new_theta > theta, \
                f"Expected theta increase for correct {diff.value} at theta={theta}"