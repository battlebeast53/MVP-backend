from pydantic import BaseModel, Field
from typing import List, Optional
from app.models.content_schemas import QuizQuestion

class StudentResponse(BaseModel):
    question_id: str
    selected_answer: str
    is_correct: bool
    time_taken_seconds: int

class SessionState(BaseModel):
    session_id: str
    student_id: str
    subject: str
    topic: str
    questions_asked: List[QuizQuestion] = Field(default_factory=list)
    responses: List[StudentResponse] = Field(default_factory=list)
    theta_history: List[float] = Field(default_factory=list)
    current_theta: float = 0.0
    session_complete: bool = False

class AnswerResult(BaseModel):
    is_correct: bool
    explanation: str
    updated_theta: float
    theta_delta: float
    next_question: Optional[QuizQuestion] = None
    session_complete: bool = False

class SessionSummary(BaseModel):
    session_id: str
    student_id: str
    subject: str
    topic: str
    final_theta: float
    total_questions: int
    correct_answers: int
    theta_history: List[float] = Field(default_factory=list)
    weak_topics_identified: List[str] = Field(default_factory=list)
    strong_topics_identified: List[str] = Field(default_factory=list)

class TopicNode(BaseModel):
    name: str
    subject: str
    difficulty_level: Optional[str] = None
    status: Optional[str] = "not_started"
