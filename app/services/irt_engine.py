import math
from typing import Dict
from app.models.schemas import DifficultyLevel

class IRTEngine:
    """
    Item Response Theory (IRT) Engine using 3-Parameter Logistic (3PL) Model.
    """
    
    @staticmethod
    def _sigmoid(x: float) -> float:
        # Prevent overflow
        if x > 20: return 1.0
        if x < -20: return 0.0
        return 1.0 / (1.0 + math.exp(-x))

    @staticmethod
    def _probability(theta: float, b: float, a: float, c: float) -> float:
        """
        P(correct) = c + (1 - c) * (1 / (1 + exp(-a * (theta - b))))
        """
        return c + (1 - c) * IRTEngine._sigmoid(a * (theta - b))

    def update_theta(self, current_theta: float, is_correct: bool, 
                     question_b: float, question_a: float = 1.0, 
                     question_c: float = 0.25) -> float:
        """
        Updates student theta using Maximum Likelihood Estimation approximation (gradient ascent step).
        """
        prob = self._probability(current_theta, question_b, question_a, question_c)
        
        # MLE gradient for 3PL: 
        # dL/d(theta) = a * (response - prob) * (prob - c) / (prob * (1 - c))
        # Note: If c=0, this simplifies to a * (response - prob)
        # Using learning rate based update
        
        lr = 0.4 # Learning rate for update
        grad = question_a * (float(is_correct) - prob) * (prob - question_c) / (prob * (1 - question_c) + 1e-9)
        
        new_theta = current_theta + lr * grad
        
        # Clamp between -4.0 and +4.0
        return max(-4.0, min(4.0, new_theta))

    def theta_to_difficulty(self, theta: float) -> DifficultyLevel:
        """
        Maps theta to DifficultyLevel.
        """
        if theta < -1.0:
            return DifficultyLevel.EASY
        elif -1.0 <= theta < 0.5:
            return DifficultyLevel.MEDIUM
        elif 0.5 <= theta < 1.5:
            return DifficultyLevel.HARD
        else:
            return DifficultyLevel.VERY_HARD

    def difficulty_to_b(self, difficulty: DifficultyLevel) -> float:
        """
        Maps difficulty enum to b parameter.
        """
        mapping = {
            DifficultyLevel.EASY: -1.0,
            DifficultyLevel.MEDIUM: 0.0,
            DifficultyLevel.HARD: 1.5,
            DifficultyLevel.VERY_HARD: 2.5
        }
        return mapping.get(difficulty, 0.0)

    async def get_next_difficulty(self, student_id: str, subject: str, topic: str) -> DifficultyLevel:
        """
        Fetches current theta from DB and returns appropriate next difficulty.
        We will leave the DB fetch part abstract or pass theta to it, but the prompt
        asks for get_next_difficulty(student_id, subject, topic).
        Since we need DB access, we'll need Supabase client here.
        """
        from app.services.supabase_client import get_supabase_client
        supabase = get_supabase_client()
        
        response = supabase.table("theta_scores").select("theta").eq("student_id", student_id).eq("subject", subject).eq("topic", topic).execute()
        
        if response.data and len(response.data) > 0:
            current_theta = response.data[0]["theta"]
        else:
            current_theta = 0.0
            
        return self.theta_to_difficulty(current_theta)
