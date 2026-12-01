"""
Student API routes — all endpoints for student management, onboarding, and profiling.
"""

from datetime import datetime, timezone
from typing import List
from fastapi import APIRouter, HTTPException, status

from app.models.schemas import (
    RegisterRequest,
    RegisterResponse,
    OnboardingRequest,
    LogEventRequest,
    StudentProfile,
    SubjectProfile,
    ClassifyStyleResponse,
    ProficiencyLevel,
)
from app.services.supabase_client import get_supabase_client, get_supabase_anon_client
from app.services.classifier import classify_learning_style

router = APIRouter(prefix="/api/students", tags=["Students"])


# ── POST /api/students/register ─────────────────────────

@router.post("/register", response_model=RegisterResponse, status_code=status.HTTP_201_CREATED)
async def register_student(req: RegisterRequest):
    """
    Register a new student.
    Creates user in Supabase Auth + inserts into students table.
    """
    try:
        supabase = get_supabase_client()

        # 1. Create auth user
        auth_response = supabase.auth.admin.create_user({
            "email": req.email,
            "password": req.password,
            "email_confirm": True,
        })

        if not auth_response or not auth_response.user:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Failed to create auth user."
            )

        user_id = str(auth_response.user.id)

        # 2. Insert into students table
        student_data = {
            "id": user_id,
            "email": req.email,
            "name": req.name,
            "onboarding_completed": False,
        }

        db_response = supabase.table("students").insert(student_data).execute()

        if not db_response.data:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to create student record."
            )

        # 3. Sign in to get a token
        anon_client = get_supabase_anon_client()
        sign_in = anon_client.auth.sign_in_with_password({
            "email": req.email,
            "password": req.password,
        })

        token = sign_in.session.access_token if sign_in.session else "token_unavailable"

        return RegisterResponse(
            student_id=user_id,
            token=token,
            message="Registration successful"
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Registration failed: {str(e)}"
        )


# ── POST /api/students/onboarding ───────────────────────

@router.post("/onboarding", response_model=StudentProfile)
async def complete_onboarding(req: OnboardingRequest):
    """
    Complete the onboarding process.
    Saves learning style to students table and creates subject profiles.
    """
    try:
        supabase = get_supabase_client()

        # 1. Determine overall level (mode of self_rated_levels)
        levels = list(req.self_rated_levels.values())
        overall = max(set(levels), key=levels.count) if levels else ProficiencyLevel.BEGINNER

        # 2. Update student record
        update_data = {
            "learning_style": req.learning_style.value,
            "overall_level": overall.value,
            "onboarding_completed": True,
        }

        student_result = (
            supabase.table("students")
            .update(update_data)
            .eq("id", req.student_id)
            .execute()
        )

        if not student_result.data:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Student {req.student_id} not found."
            )

        student = student_result.data[0]

        # 3. Upsert subject profiles
        subject_profiles = []
        for subject in req.subjects:
            level = req.self_rated_levels.get(subject, ProficiencyLevel.BEGINNER)
            profile_data = {
                "student_id": req.student_id,
                "subject": subject,
                "level": level.value if isinstance(level, ProficiencyLevel) else level,
                "weak_topics": [],
                "strong_topics": [],
                "last_updated": datetime.now(timezone.utc).isoformat(),
            }

            result = (
                supabase.table("subject_profiles")
                .upsert(profile_data, on_conflict="student_id,subject")
                .execute()
            )

            if result.data:
                sp = result.data[0]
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
            student_id=req.student_id,
            name=student.get("name", ""),
            email=student.get("email", ""),
            learning_style=req.learning_style,
            overall_level=overall,
            subjects=subject_profiles,
            onboarding_completed=True,
            created_at=student.get("created_at"),
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Onboarding failed: {str(e)}"
        )


# ── GET /api/students/{student_id}/profile ───────────────

@router.get("/{student_id}/profile", response_model=StudentProfile)
async def get_student_profile(student_id: str):
    """
    Returns the full StudentProfile including all subject profiles.
    """
    try:
        supabase = get_supabase_client()

        # 1. Get student
        student_result = (
            supabase.table("students")
            .select("*")
            .eq("id", student_id)
            .execute()
        )

        if not student_result.data:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Student {student_id} not found."
            )

        student = student_result.data[0]

        # 2. Get subject profiles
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

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to fetch profile: {str(e)}"
        )


# ── POST /api/students/{student_id}/log ──────────────────

@router.post("/{student_id}/log", status_code=status.HTTP_201_CREATED)
async def log_interaction(student_id: str, req: LogEventRequest):
    """
    Log an interaction event (quiz attempt, skip, retry, etc.).
    """
    try:
        supabase = get_supabase_client()

        log_data = {
            "student_id": student_id,
            "event_type": req.event_type.value,
            "subject": req.subject,
            "topic": req.topic,
            "time_spent_seconds": req.time_spent_seconds,
            "metadata": req.metadata or {},
        }

        result = supabase.table("interaction_logs").insert(log_data).execute()

        if not result.data:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to log interaction."
            )

        return {"message": "Event logged successfully", "log_id": result.data[0].get("id")}

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to log event: {str(e)}"
        )


# ── GET /api/students/{student_id}/subjects ──────────────

@router.get("/{student_id}/subjects", response_model=List[SubjectProfile])
async def get_student_subjects(student_id: str):
    """
    Returns all subject profiles for a given student.
    """
    try:
        supabase = get_supabase_client()

        result = (
            supabase.table("subject_profiles")
            .select("*")
            .eq("student_id", student_id)
            .order("subject")
            .execute()
        )

        return [
            SubjectProfile(
                id=sp.get("id"),
                student_id=sp.get("student_id"),
                subject=sp.get("subject"),
                level=sp.get("level", "beginner"),
                weak_topics=sp.get("weak_topics", []),
                strong_topics=sp.get("strong_topics", []),
                last_updated=sp.get("last_updated"),
            )
            for sp in (result.data or [])
        ]

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to fetch subjects: {str(e)}"
        )


# ── POST /api/students/{student_id}/classify-style ──────

@router.post("/{student_id}/classify-style", response_model=ClassifyStyleResponse)
async def classify_student_style(student_id: str):
    """
    Classify learning style from the last 20 interaction logs.
    Uses a rule-based heuristic classifier.
    """
    try:
        supabase = get_supabase_client()

        # Fetch last 20 interactions
        result = (
            supabase.table("interaction_logs")
            .select("*")
            .eq("student_id", student_id)
            .order("created_at", desc=True)
            .limit(20)
            .execute()
        )

        interactions = result.data or []

        # Run classifier
        predicted_style, confidence, reasoning = classify_learning_style(interactions)

        # Optionally update the student's learning style
        if confidence >= 0.5:
            supabase.table("students").update({
                "learning_style": predicted_style.value
            }).eq("id", student_id).execute()

        return ClassifyStyleResponse(
            predicted_style=predicted_style,
            confidence_score=confidence,
            reasoning=reasoning,
        )

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Classification failed: {str(e)}"
        )
