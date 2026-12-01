"""
Content Generation Service — orchestrates RAG retrieval + LLM generation.

Handles the full pipeline:
1. Fetch StudentProfile from Supabase
2. Determine difficulty from subject_profile
3. RAG retrieve relevant chunks
4. Build prompt via PromptBuilder
5. Call LLM via LLMClient
6. Parse response into typed Pydantic models
7. Save generated content to Supabase
"""

import json
import logging
import uuid
from datetime import datetime, timezone
from typing import List, Optional

from app.models.schemas import (
    StudentProfile,
    SubjectProfile,
    DifficultyLevel,
    LearningStyle,
)
from app.models.content_schemas import (
    ContentType,
    QuizQuestion,
    GeneratedExplanation,
    GeneratedExample,
)
from app.services.llm_client import get_llm_client
from app.services.rag_service import retrieve_content
from app.services.prompt_builder import PromptBuilder, BatchQuizPromptBuilder
from app.services.supabase_client import get_supabase_client

logger = logging.getLogger(__name__)


# ── Helper: Fetch StudentProfile ─────────────────────────

async def fetch_student_profile(student_id: str) -> StudentProfile:
    """Fetch full StudentProfile from Supabase."""
    supabase = get_supabase_client()

    # Get student record
    student_result = (
        supabase.table("students")
        .select("*")
        .eq("id", student_id)
        .execute()
    )

    if not student_result.data:
        raise ValueError(f"Student {student_id} not found")

    student = student_result.data[0]

    # Get subject profiles
    profiles_result = (
        supabase.table("subject_profiles")
        .select("*")
        .eq("student_id", student_id)
        .execute()
    )

    subject_profiles = []
    for sp in (profiles_result.data or []):
        subject_profiles.append(SubjectProfile(
            id=sp.get("id"),
            student_id=sp.get("student_id"),
            subject=sp.get("subject"),
            level=sp.get("level", "beginner"),
            weak_topics=sp.get("weak_topics", []),
            strong_topics=sp.get("strong_topics", []),
            last_updated=sp.get("last_updated"),
        ))

    return StudentProfile(
        student_id=student.get("id"),
        name=student.get("name", ""),
        email=student.get("email", ""),
        learning_style=student.get("learning_style", "textual"),
        overall_level=student.get("overall_level", "beginner"),
        subjects=subject_profiles,
        onboarding_completed=student.get("onboarding_completed", False),
        created_at=student.get("created_at"),
    )


# ── Helper: Save Generated Content ──────────────────────

async def save_generated_content(
    student_id: str,
    content_type: str,
    subject: str,
    topic: str,
    content_json: dict,
):
    """Save generated content to Supabase for future fine-tuning."""
    try:
        supabase = get_supabase_client()
        supabase.table("generated_content").insert({
            "student_id": student_id,
            "content_type": content_type,
            "subject": subject,
            "topic": topic,
            "content_json": content_json,
        }).execute()
        logger.info(f"Saved generated {content_type} for student {student_id}")
    except Exception as e:
        logger.warning(f"Failed to save generated content: {e}")


# ── Helper: Get difficulty for a subject ─────────────────

def get_difficulty_for_subject(profile: StudentProfile, subject: str) -> DifficultyLevel:
    """Determine difficulty from student's subject profile level."""
    for sp in profile.subjects:
        if sp.subject.lower() == subject.lower():
            level_map = {
                "beginner": DifficultyLevel.EASY,
                "intermediate": DifficultyLevel.MEDIUM,
                "advanced": DifficultyLevel.HARD,
            }
            return level_map.get(sp.level.value, DifficultyLevel.MEDIUM)
    return DifficultyLevel.MEDIUM


# ── Quiz Generation ──────────────────────────────────────

async def generate_quiz(
    student_id: str,
    subject: str,
    topic: str,
) -> QuizQuestion:
    """
    Generate a single personalized quiz question.

    Pipeline: Profile → Difficulty → RAG → Prompt → LLM → Parse → Save
    """
    # 1. Fetch profile
    profile = await fetch_student_profile(student_id)

    # 2. Determine difficulty
    difficulty = get_difficulty_for_subject(profile, subject)

    # 3. RAG retrieve
    chunks = await retrieve_content(
        subject=subject,
        topic=topic,
        difficulty=difficulty,
        learning_style=profile.learning_style,
        top_k=3,
    )
    chunk_texts = [c.content for c in chunks]

    # 4. Build prompt
    builder = PromptBuilder(
        profile=profile,
        content_type=ContentType.QUIZ,
        subject=subject,
        topic=topic,
        retrieved_chunks=chunk_texts,
        difficulty=difficulty,
    )
    system_prompt, user_prompt = builder.build()

    # 5. Call LLM
    llm = get_llm_client()
    result = await llm.generate_json(system_prompt, user_prompt)

    # 6. Parse into QuizQuestion
    quiz = QuizQuestion(
        question_id=str(uuid.uuid4()),
        question=result.get("question", ""),
        options=result.get("options", {}),
        correct_answer=result.get("correct_answer", "A"),
        explanation=result.get("explanation", ""),
        difficulty=difficulty,
        subject=subject,
        topic=topic,
        style=profile.learning_style,
        generated_at=datetime.now(timezone.utc),
    )

    # 7. Save to Supabase
    await save_generated_content(
        student_id=student_id,
        content_type="quiz",
        subject=subject,
        topic=topic,
        content_json=quiz.model_dump(mode="json"),
    )

    return quiz


# ── Batch Quiz Generation ────────────────────────────────

async def generate_batch_quiz(
    student_id: str,
    subject: str,
    topic: str,
    count: int = 5,
) -> List[QuizQuestion]:
    """
    Generate multiple personalized quiz questions with varying difficulty.
    """
    # 1. Fetch profile
    profile = await fetch_student_profile(student_id)

    # 2. Determine base difficulty
    difficulty = get_difficulty_for_subject(profile, subject)

    # 3. RAG retrieve
    chunks = await retrieve_content(
        subject=subject,
        topic=topic,
        difficulty=difficulty,
        learning_style=profile.learning_style,
        top_k=5,
    )
    chunk_texts = [c.content for c in chunks]

    # 4. Build batch prompt
    builder = BatchQuizPromptBuilder(
        count=count,
        profile=profile,
        content_type=ContentType.QUIZ,
        subject=subject,
        topic=topic,
        retrieved_chunks=chunk_texts,
        difficulty=difficulty,
    )
    system_prompt, user_prompt = builder.build()

    # 5. Call LLM
    llm = get_llm_client()
    result = await llm.generate_json(system_prompt, user_prompt, max_tokens=4000)

    # 6. Parse into list of QuizQuestion
    difficulties_cycle = [DifficultyLevel.EASY, DifficultyLevel.MEDIUM, DifficultyLevel.HARD]
    questions = []

    items = result if isinstance(result, list) else result.get("questions", [])

    for i, item in enumerate(items[:count]):
        q_difficulty = difficulties_cycle[i % 3]
        # Try to use the difficulty from the LLM response if valid
        if item.get("difficulty") in ["easy", "medium", "hard"]:
            q_difficulty = DifficultyLevel(item["difficulty"])

        quiz = QuizQuestion(
            question_id=str(uuid.uuid4()),
            question=item.get("question", ""),
            options=item.get("options", {}),
            correct_answer=item.get("correct_answer", "A"),
            explanation=item.get("explanation", ""),
            difficulty=q_difficulty,
            subject=subject,
            topic=topic,
            style=profile.learning_style,
            generated_at=datetime.now(timezone.utc),
        )
        questions.append(quiz)

    # 7. Save all to Supabase
    for q in questions:
        await save_generated_content(
            student_id=student_id,
            content_type="quiz",
            subject=subject,
            topic=topic,
            content_json=q.model_dump(mode="json"),
        )

    return questions


# ── Explanation Generation ───────────────────────────────

async def generate_explanation(
    student_id: str,
    subject: str,
    topic: str,
    question_context: Optional[str] = None,
) -> GeneratedExplanation:
    """
    Generate a personalized explanation adapted to student's style & level.
    """
    # 1. Fetch profile
    profile = await fetch_student_profile(student_id)

    # 2. Determine difficulty
    difficulty = get_difficulty_for_subject(profile, subject)

    # 3. RAG retrieve
    chunks = await retrieve_content(
        subject=subject,
        topic=topic,
        difficulty=difficulty,
        learning_style=profile.learning_style,
        top_k=3,
    )
    chunk_texts = [c.content for c in chunks]
    chunk_sources = [
        c.metadata.get("source", "unknown") for c in chunks
    ]

    # 4. Build prompt
    builder = PromptBuilder(
        profile=profile,
        content_type=ContentType.EXPLANATION,
        subject=subject,
        topic=topic,
        retrieved_chunks=chunk_texts,
        difficulty=difficulty,
        question_context=question_context,
    )
    system_prompt, user_prompt = builder.build()

    # 5. Call LLM
    llm = get_llm_client()
    result = await llm.generate_json(system_prompt, user_prompt)

    # 6. Parse
    explanation = GeneratedExplanation(
        explanation_id=str(uuid.uuid4()),
        content=result.get("content", ""),
        style=profile.learning_style,
        topic=topic,
        subject=subject,
        sources=chunk_sources,
        generated_at=datetime.now(timezone.utc),
    )

    # 7. Save
    await save_generated_content(
        student_id=student_id,
        content_type="explanation",
        subject=subject,
        topic=topic,
        content_json=explanation.model_dump(mode="json"),
    )

    return explanation


# ── Example Generation ───────────────────────────────────

async def generate_example(
    student_id: str,
    subject: str,
    topic: str,
) -> GeneratedExample:
    """
    Generate a real-world example grounded in retrieved content.
    """
    # 1. Fetch profile
    profile = await fetch_student_profile(student_id)

    # 2. Determine difficulty
    difficulty = get_difficulty_for_subject(profile, subject)

    # 3. RAG retrieve
    chunks = await retrieve_content(
        subject=subject,
        topic=topic,
        difficulty=difficulty,
        learning_style=profile.learning_style,
        top_k=3,
    )
    chunk_texts = [c.content for c in chunks]
    chunk_sources = [
        c.metadata.get("source", "unknown") for c in chunks
    ]

    # 4. Build prompt
    builder = PromptBuilder(
        profile=profile,
        content_type=ContentType.WORKED_EXAMPLE,
        subject=subject,
        topic=topic,
        retrieved_chunks=chunk_texts,
        difficulty=difficulty,
    )
    system_prompt, user_prompt = builder.build()

    # 5. Call LLM
    llm = get_llm_client()
    result = await llm.generate_json(system_prompt, user_prompt)

    # 6. Parse
    example = GeneratedExample(
        example_id=str(uuid.uuid4()),
        content=result.get("content", ""),
        style=profile.learning_style,
        topic=topic,
        subject=subject,
        sources=chunk_sources,
        generated_at=datetime.now(timezone.utc),
    )

    # 7. Save
    await save_generated_content(
        student_id=student_id,
        content_type="worked_example",
        subject=subject,
        topic=topic,
        content_json=example.model_dump(mode="json"),
    )

    return example
