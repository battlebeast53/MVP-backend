"""
Pydantic models — core data models used throughout the application.
"""

from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional, Any
from pydantic import BaseModel, EmailStr, Field


# ── Enums ────────────────────────────────────────────────

class LearningStyle(str, Enum):
    VISUAL = "visual"
    TEXTUAL = "textual"
    EXAMPLE_BASED = "example_based"
    STEP_BY_STEP = "step_by_step"


class ProficiencyLevel(str, Enum):
    BEGINNER = "beginner"
    INTERMEDIATE = "intermediate"
    ADVANCED = "advanced"


class DifficultyLevel(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"
    VERY_HARD = "very_hard"


class EventType(str, Enum):
    QUIZ_ATTEMPT = "quiz_attempt"
    SKIP = "skip"
    RETRY = "retry"
    EXPLANATION_VIEWED = "explanation_viewed"


# ── Core Models ──────────────────────────────────────────

class SubjectProfile(BaseModel):
    """Profile for a single subject."""
    id: Optional[str] = None
    student_id: Optional[str] = None
    subject: str
    level: ProficiencyLevel = ProficiencyLevel.BEGINNER
    weak_topics: List[str] = Field(default_factory=list)
    strong_topics: List[str] = Field(default_factory=list)
    last_updated: Optional[datetime] = None


class StudentProfile(BaseModel):
    """Complete student profile — the core data model used everywhere."""
    student_id: str
    name: str
    email: str
    learning_style: LearningStyle = LearningStyle.TEXTUAL
    overall_level: ProficiencyLevel = ProficiencyLevel.BEGINNER
    subjects: List[SubjectProfile] = Field(default_factory=list)
    onboarding_completed: bool = False
    created_at: Optional[datetime] = None


# ── Request Models ───────────────────────────────────────

class RegisterRequest(BaseModel):
    """Request body for student registration."""
    name: str = Field(..., min_length=1, max_length=100)
    email: EmailStr
    password: str = Field(..., min_length=6, max_length=128)


class OnboardingRequest(BaseModel):
    """Request body for completing onboarding."""
    student_id: str
    learning_style: LearningStyle
    subjects: List[str] = Field(..., min_length=1)
    self_rated_levels: Dict[str, ProficiencyLevel]


class LogEventRequest(BaseModel):
    """Request body for logging an interaction event."""
    event_type: EventType
    subject: Optional[str] = None
    topic: Optional[str] = None
    time_spent_seconds: int = 0
    metadata: Optional[Dict[str, Any]] = Field(default_factory=dict)


# ── Response Models ──────────────────────────────────────

class RegisterResponse(BaseModel):
    student_id: str
    token: str
    message: str = "Registration successful"


class ClassifyStyleResponse(BaseModel):
    predicted_style: LearningStyle
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    reasoning: str
