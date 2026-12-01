"""
Pydantic models for Week 2 — RAG content and generated content schemas.
"""

from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional
from pydantic import BaseModel, Field
import uuid

from app.models.schemas import DifficultyLevel, LearningStyle


# ── Enums ────────────────────────────────────────────────

class ContentType(str, Enum):
    QUIZ = "quiz"
    EXPLANATION = "explanation"
    ANALOGY = "analogy"
    WORKED_EXAMPLE = "worked_example"


# ── RAG / Retrieval Models ───────────────────────────────

class ContentChunk(BaseModel):
    """A single educational content chunk (for ingestion into Pinecone)."""
    subject: str
    topic: str
    difficulty: DifficultyLevel
    style: LearningStyle
    content: str
    source: str = "seed_data"


class RetrieveRequest(BaseModel):
    """Request body for /api/content/retrieve."""
    subject: str
    topic: str
    difficulty: DifficultyLevel = DifficultyLevel.MEDIUM
    learning_style: LearningStyle = LearningStyle.TEXTUAL
    top_k: int = Field(default=3, ge=1, le=10)


class RetrievedChunk(BaseModel):
    """A chunk returned from RAG retrieval."""
    content: str
    score: float
    metadata: Dict = Field(default_factory=dict)


# ── Generated Content Models ─────────────────────────────

class QuizQuestion(BaseModel):
    """A single generated quiz question."""
    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str
    options: Dict[str, str]  # {A: ..., B: ..., C: ..., D: ...}
    correct_answer: str
    explanation: str
    difficulty: DifficultyLevel
    subject: str
    topic: str
    style: LearningStyle
    generated_at: datetime = Field(default_factory=datetime.utcnow)


class GeneratedExplanation(BaseModel):
    """A generated explanation adapted to student style."""
    explanation_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    content: str
    style: LearningStyle
    topic: str
    subject: str
    sources: List[str] = Field(default_factory=list)  # chunk references from RAG
    generated_at: datetime = Field(default_factory=datetime.utcnow)


class GeneratedExample(BaseModel):
    """A generated real-world example."""
    example_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    content: str
    style: LearningStyle
    topic: str
    subject: str
    sources: List[str] = Field(default_factory=list)
    generated_at: datetime = Field(default_factory=datetime.utcnow)


# ── Request Models ───────────────────────────────────────

class GenerateQuizRequest(BaseModel):
    """Request body for /api/content/generate/quiz."""
    student_id: str
    subject: str
    topic: str


class GenerateExplanationRequest(BaseModel):
    """Request body for /api/content/generate/explanation."""
    student_id: str
    subject: str
    topic: str
    question_context: Optional[str] = None


class GenerateExampleRequest(BaseModel):
    """Request body for /api/content/generate/example."""
    student_id: str
    subject: str
    topic: str


class GenerateBatchRequest(BaseModel):
    """Request body for /api/content/generate/batch."""
    student_id: str
    subject: str
    topic: str
    count: int = Field(default=5, ge=1, le=10)


# ── Response Models ──────────────────────────────────────

class QuizResponse(BaseModel):
    """Response for single quiz generation."""
    quiz: QuizQuestion
    message: str = "Quiz question generated successfully"


class BatchQuizResponse(BaseModel):
    """Response for batch quiz generation."""
    questions: List[QuizQuestion]
    count: int
    message: str = "Batch quiz generated successfully"


class ExplanationResponse(BaseModel):
    """Response for explanation generation."""
    explanation: GeneratedExplanation
    message: str = "Explanation generated successfully"


class ExampleResponse(BaseModel):
    """Response for example generation."""
    example: GeneratedExample
    message: str = "Example generated successfully"
