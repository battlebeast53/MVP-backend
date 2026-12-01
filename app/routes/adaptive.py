from fastapi import APIRouter, Depends, HTTPException
from typing import List
from pydantic import BaseModel

from app.services.adaptive_session import AdaptiveSession
from app.services.graph_service import GraphService
from app.models.adaptive_schemas import SessionState, AnswerResult, SessionSummary, TopicNode
from app.models.content_schemas import QuizQuestion

router = APIRouter(prefix="/api/adaptive", tags=["Adaptive Learning"])

# Request/Response models

class StartSessionRequest(BaseModel):
    student_id: str
    subject: str
    topic: str

class StartSessionResponse(BaseModel):
    session_id: str
    first_question: QuizQuestion
    current_theta: float

class AnswerRequest(BaseModel):
    session_id: str
    question_id: str
    selected_answer: str
    time_taken_seconds: int = 0

class AnswerResponse(BaseModel):
    is_correct: bool
    explanation: str
    theta_delta: float
    next_question: QuizQuestion = None
    session_summary: SessionSummary = None


session_engine = AdaptiveSession()
graph_service = GraphService()

@router.post("/session/start", response_model=StartSessionResponse)
async def start_session(req: StartSessionRequest):
    state = await session_engine.start_session(req.student_id, req.subject, req.topic)
    first_q = await session_engine.get_next_question(state.session_id)
    if not first_q:
        raise HTTPException(status_code=500, detail="Failed to get first question")
        
    return StartSessionResponse(
        session_id=state.session_id,
        first_question=first_q,
        current_theta=state.current_theta
    )

@router.post("/session/answer", response_model=AnswerResponse)
async def submit_answer(req: AnswerRequest):
    result = await session_engine.submit_answer(
        req.session_id, req.question_id, req.selected_answer, req.time_taken_seconds
    )
    if not result:
        raise HTTPException(status_code=404, detail="Session not found or completed")
        
    response = AnswerResponse(
        is_correct=result.is_correct,
        explanation=result.explanation,
        theta_delta=result.theta_delta
    )
    
    if result.session_complete:
        summary = await session_engine.end_session(req.session_id)
        response.session_summary = summary
    else:
        next_q = await session_engine.get_next_question(req.session_id)
        response.next_question = next_q
        
    return response

@router.get("/session/{session_id}/status", response_model=SessionState)
async def get_session_status(session_id: str):
    state = await session_engine._get_state(session_id)
    if not state:
        raise HTTPException(status_code=404, detail="Session not found")
    return state

@router.post("/session/{session_id}/end", response_model=SessionSummary)
async def end_session(session_id: str):
    summary = await session_engine.end_session(session_id)
    if not summary:
        raise HTTPException(status_code=404, detail="Session not found")
    return summary

@router.get("/gaps/{student_id}/{subject}", response_model=List[TopicNode])
async def get_knowledge_gaps(student_id: str, subject: str):
    gaps = graph_service.find_knowledge_gaps(student_id, subject)
    return gaps

@router.get("/path/{student_id}/{subject}/{target_topic}", response_model=List[TopicNode])
async def get_learning_path(student_id: str, subject: str, target_topic: str):
    path = graph_service.get_learning_path(student_id, subject, target_topic)
    return path

@router.get("/next-topics/{student_id}/{subject}/{current_topic}", response_model=List[TopicNode])
async def get_next_topics(student_id: str, subject: str, current_topic: str):
    next_topics = graph_service.get_next_topics(current_topic, subject, student_id)
    return next_topics

@router.post("/graph/seed")
async def seed_graph():
    graph_service.seed_graph()
    return {"message": "Graph seeded"}
