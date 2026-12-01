import os
import json
import uuid
from typing import Optional

import redis.asyncio as redis
from app.models.adaptive_schemas import SessionState, StudentResponse, AnswerResult, SessionSummary
from app.models.content_schemas import QuizQuestion
from app.services.irt_engine import IRTEngine
from app.services.supabase_client import get_supabase_client
from app.models.schemas import LearningStyle

# Initialize redis connection
redis_url = os.getenv("REDIS_URL", "redis://localhost:6379")
redis_client = redis.from_url(redis_url, decode_responses=True)

class AdaptiveSession:
    def __init__(self):
        self.irt_engine = IRTEngine()
        self.ttl = 1800 # 30 minutes

    async def _get_state(self, session_id: str) -> Optional[SessionState]:
        data = await redis_client.get(f"session:{session_id}")
        if data:
            return SessionState.model_validate_json(data)
        return None

    async def _save_state(self, state: SessionState):
        await redis_client.setex(
            f"session:{state.session_id}", 
            self.ttl, 
            state.model_dump_json()
        )

    async def start_session(self, student_id: str, subject: str, topic: str) -> SessionState:
        # Load current theta from DB
        supabase = get_supabase_client()
        response = supabase.table("theta_scores").select("theta").eq("student_id", student_id).eq("subject", subject).eq("topic", topic).execute()
        current_theta = response.data[0]["theta"] if response.data and len(response.data) > 0 else 0.0

        state = SessionState(
            session_id=str(uuid.uuid4()),
            student_id=student_id,
            subject=subject,
            topic=topic,
            current_theta=current_theta,
            theta_history=[current_theta]
        )
        await self._save_state(state)
        return state

    async def get_next_question(self, session_id: str) -> Optional[QuizQuestion]:
        from app.services.content_generator import generate_quiz
        from app.services.rag_service import retrieve_content
        from app.services.llm_client import get_llm_client
        from app.services.prompt_builder import PromptBuilder
        from app.models.content_schemas import ContentType
        import uuid
        from datetime import datetime, timezone

        state = await self._get_state(session_id)
        if not state or state.session_complete:
            return None

        difficulty = self.irt_engine.theta_to_difficulty(state.current_theta)

        # RAG retrieve
        chunks = await retrieve_content(
            subject=state.subject,
            topic=state.topic,
            difficulty=difficulty,
            learning_style=LearningStyle.EXAMPLE_BASED,  # default
            top_k=3,
        )
        chunk_texts = [c.content for c in chunks]

        # Build a minimal fake profile for PromptBuilder
        from app.models.schemas import StudentProfile
        profile = StudentProfile(
            student_id=state.student_id,
            name="", email="",
            learning_style="example_based",
            overall_level="intermediate",
            subjects=[],
        )

        builder = PromptBuilder(
            profile=profile,
            content_type=ContentType.QUIZ,
            subject=state.subject,
            topic=state.topic,
            retrieved_chunks=chunk_texts,
            difficulty=difficulty,
        )
        system_prompt, user_prompt = builder.build()

        llm = get_llm_client()
        result = await llm.generate_json(system_prompt, user_prompt)

        question = QuizQuestion(
            question_id=str(uuid.uuid4()),
            question=result.get("question", ""),
            options=result.get("options", {}),
            correct_answer=result.get("correct_answer", "A"),
            explanation=result.get("explanation", ""),
            difficulty=difficulty,
            subject=state.subject,
            topic=state.topic,
            style="example_based",
            generated_at=datetime.now(timezone.utc),
        )

        state.questions_asked.append(question)
        await self._save_state(state)
        return question


    async def submit_answer(self, session_id: str, question_id: str, answer: str, time_taken: int = 0) -> Optional[AnswerResult]:
        state = await self._get_state(session_id)
        if not state or state.session_complete:
            return None

        # Find the question
        question = next((q for q in state.questions_asked if q.question_id == question_id), None)
        if not question:
            raise ValueError("Question not found in session")

        # already_answered = any(r.question_id == question_id for r in state.responses)
        # if already_answered:
        #     raise ValueError("Question already answered")

        is_correct = (answer == question.correct_answer)
        
        # Get IRT params
        b = self.irt_engine.difficulty_to_b(question.difficulty)
        a = 1.0  # default
        c = 0.25 # 4 options

        # Update theta
        old_theta = state.current_theta
        new_theta = self.irt_engine.update_theta(old_theta, is_correct, b, a, c)
        
        state.current_theta = new_theta
        state.theta_history.append(new_theta)
        
        # Save response
        response_model = StudentResponse(
            question_id=question_id,
            selected_answer=answer,
            is_correct=is_correct,
            time_taken_seconds=time_taken
        )
        state.responses.append(response_model)

        # Log interaction event (Async) - I'll need to send it to the logging endpoint or service
        # We will mock it here or use Supabase directly. Prompt says update existing log endpoint,
        # so I will add a direct db insert here or call the log service.
        supabase = get_supabase_client()
        try:
            supabase.table("interaction_logs").insert({
                "student_id": state.student_id,
                "event_type": "quiz_attempt",
                "subject": state.subject,
                "topic": state.topic,
                "time_spent_seconds": time_taken,
                "metadata": {
                    "question_id": question_id,
                    "is_correct": is_correct,
                    "theta_before": old_theta,
                    "theta_after": new_theta,
                    "session_id": session_id,
                    "irt_b_parameter": b
                }
            }).execute()
        except Exception:
            pass # ignore logging failure

        # Check session completion
        if len(state.questions_asked) >= 10:
            state.session_complete = True
        elif len(state.theta_history) >= 4:
            # Check convergence over last 3 updates (4 points)
            changes = [abs(state.theta_history[-i] - state.theta_history[-i-1]) for i in range(1, 4)]
            if all(change < 0.1 for change in changes):
                state.session_complete = True

        await self._save_state(state)
        
        return AnswerResult(
            is_correct=is_correct,
            explanation=question.explanation,
            updated_theta=new_theta,
            theta_delta=new_theta - old_theta,
            session_complete=state.session_complete
        )

    async def end_session(self, session_id: str) -> Optional[SessionSummary]:
        state = await self._get_state(session_id)
        if not state:
            return None

        # Calculate summary
        total_q = len(state.questions_asked)
        correct_q = sum(1 for r in state.responses if r.is_correct)
        
        supabase = get_supabase_client()
        
        # Upsert theta_scores
        # Assuming table `theta_scores` exists
        # We first select to see if it exists
        resp = supabase.table("theta_scores").select("id, total_attempts, correct_attempts").eq("student_id", state.student_id).eq("subject", state.subject).eq("topic", state.topic).execute()
        
        if resp.data and len(resp.data) > 0:
            existing = resp.data[0]
            new_total = existing.get("total_attempts", 0) + total_q
            new_correct = existing.get("correct_attempts", 0) + correct_q
            supabase.table("theta_scores").update({
                "theta": state.current_theta,
                "total_attempts": new_total,
                "correct_attempts": new_correct,
                "last_updated": "now()"
            }).eq("id", existing["id"]).execute()
        else:
            supabase.table("theta_scores").insert({
                "student_id": state.student_id,
                "subject": state.subject,
                "topic": state.topic,
                "theta": state.current_theta,
                "total_attempts": total_q,
                "correct_attempts": correct_q
            }).execute()
            
        # Update subject_profiles
        sp_resp = supabase.table("subject_profiles").select("id, total_questions_attempted").eq("student_id", state.student_id).eq("subject", state.subject).execute()
        if sp_resp.data and len(sp_resp.data) > 0:
            sp = sp_resp.data[0]
            supabase.table("subject_profiles").update({
                "current_theta": state.current_theta, 
                "total_questions_attempted": sp.get("total_questions_attempted", 0) + total_q
            }).eq("id", sp["id"]).execute()
            
        # Very basic strong/weak topic calculation
        weak_topics = []
        strong_topics = []
        if state.current_theta > 1.0:
            strong_topics.append(state.topic)
        elif state.current_theta < -0.5:
            weak_topics.append(state.topic)
            
        summary = SessionSummary(
            session_id=session_id,
            student_id=state.student_id,
            subject=state.subject,
            topic=state.topic,
            final_theta=state.current_theta,
            total_questions=total_q,
            correct_answers=correct_q,
            theta_history=state.theta_history,
            weak_topics_identified=weak_topics,
            strong_topics_identified=strong_topics
        )
        
        await redis_client.delete(f"session:{session_id}")
        return summary
