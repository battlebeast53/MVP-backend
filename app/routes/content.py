"""
Content API routes — RAG retrieval and content generation endpoints.
"""

import logging
from fastapi import APIRouter, HTTPException, status

from app.models.content_schemas import (
    RetrieveRequest,
    RetrievedChunk,
    GenerateQuizRequest,
    GenerateExplanationRequest,
    GenerateExampleRequest,
    GenerateBatchRequest,
    QuizResponse,
    BatchQuizResponse,
    ExplanationResponse,
    ExampleResponse,
)
from app.services.rag_service import retrieve_content
from app.services.content_generator import (
    generate_quiz,
    generate_batch_quiz,
    generate_explanation,
    generate_example,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/content", tags=["Content"])


# ── POST /api/content/retrieve ───────────────────────────

@router.post("/retrieve", response_model=list[RetrievedChunk])
async def retrieve_content_endpoint(req: RetrieveRequest):
    """
    Retrieve relevant content chunks from the vector database.

    Uses RAG with metadata filtering (difficulty + learning_style).
    Returns top_k most relevant chunks.
    """
    try:
        chunks = await retrieve_content(
            subject=req.subject,
            topic=req.topic,
            difficulty=req.difficulty,
            learning_style=req.learning_style,
            top_k=req.top_k,
        )
        return chunks

    except Exception as e:
        logger.error(f"RAG retrieval failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Content retrieval failed: {str(e)}"
        )


# ── POST /api/content/generate/quiz ─────────────────────

@router.post("/generate/quiz", response_model=QuizResponse)
async def generate_quiz_endpoint(req: GenerateQuizRequest):
    """
    Generate a single personalized quiz question.

    Pipeline: StudentProfile → Difficulty → RAG → PromptBuilder → LLM → QuizQuestion
    """
    try:
        quiz = await generate_quiz(
            student_id=req.student_id,
            subject=req.subject,
            topic=req.topic,
        )
        return QuizResponse(quiz=quiz)

    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(e)
        )
    except Exception as e:
        logger.error(f"Quiz generation failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Quiz generation failed: {str(e)}"
        )


# ── POST /api/content/generate/explanation ───────────────

@router.post("/generate/explanation", response_model=ExplanationResponse)
async def generate_explanation_endpoint(req: GenerateExplanationRequest):
    """
    Generate a personalized explanation adapted to student's style & level.
    """
    try:
        explanation = await generate_explanation(
            student_id=req.student_id,
            subject=req.subject,
            topic=req.topic,
            question_context=req.question_context,
        )
        return ExplanationResponse(explanation=explanation)

    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(e)
        )
    except Exception as e:
        logger.error(f"Explanation generation failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Explanation generation failed: {str(e)}"
        )


# ── POST /api/content/generate/example ──────────────────

@router.post("/generate/example", response_model=ExampleResponse)
async def generate_example_endpoint(req: GenerateExampleRequest):
    """
    Generate a real-world example grounded in retrieved content.
    """
    try:
        example = await generate_example(
            student_id=req.student_id,
            subject=req.subject,
            topic=req.topic,
        )
        return ExampleResponse(example=example)

    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(e)
        )
    except Exception as e:
        logger.error(f"Example generation failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Example generation failed: {str(e)}"
        )


# ── POST /api/content/generate/batch ────────────────────

@router.post("/generate/batch", response_model=BatchQuizResponse)
async def generate_batch_endpoint(req: GenerateBatchRequest):
    """
    Generate multiple quiz questions with varying difficulty.

    Default: 5 questions covering easy, medium, and hard levels.
    """
    try:
        questions = await generate_batch_quiz(
            student_id=req.student_id,
            subject=req.subject,
            topic=req.topic,
            count=req.count,
        )
        return BatchQuizResponse(
            questions=questions,
            count=len(questions),
        )

    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(e)
        )
    except Exception as e:
        logger.error(f"Batch quiz generation failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch generation failed: {str(e)}"
        )
