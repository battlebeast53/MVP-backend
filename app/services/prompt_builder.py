"""
PromptBuilder — Constructs dynamic, personalized prompts for the LLM.

Takes a StudentProfile, content type, subject/topic, and retrieved RAG chunks
to build system + user prompts that produce style-adapted educational content.
"""

from typing import List, Optional

from app.models.schemas import StudentProfile, DifficultyLevel, LearningStyle
from app.models.content_schemas import ContentType


# ── Style Guidelines ─────────────────────────────────────

STYLE_GUIDELINES = {
    LearningStyle.VISUAL: (
        "- Use vivid analogies, spatial descriptions, and mental imagery\n"
        "- Describe diagrams or visual representations the student can imagine\n"
        "- Use metaphors relating to shapes, colors, and spatial relationships\n"
        "- Structure information in a way that can be visualized as a mind map"
    ),
    LearningStyle.TEXTUAL: (
        "- Provide detailed, well-structured written explanations\n"
        "- Use clear paragraphs with logical flow\n"
        "- Include definitions, context, and background information\n"
        "- Use formal academic language appropriate to the level"
    ),
    LearningStyle.EXAMPLE_BASED: (
        "- Lead with a concrete, real-world example FIRST\n"
        "- Connect abstract concepts to everyday situations\n"
        "- Use stories or scenarios to illustrate the idea\n"
        "- Only explain theory AFTER giving the example"
    ),
    LearningStyle.STEP_BY_STEP: (
        "- Use numbered steps — do NOT skip any steps\n"
        "- Break complex processes into small, manageable pieces\n"
        "- Include a brief explanation for each step\n"
        "- End with a summary that ties all steps together"
    ),
}


class PromptBuilder:
    """
    Builds dynamic, personalized prompts for the LLM based on
    student profile, content type, and retrieved RAG chunks.
    """

    def __init__(
        self,
        profile: StudentProfile,
        content_type: ContentType,
        subject: str,
        topic: str,
        retrieved_chunks: List[str],
        difficulty: Optional[DifficultyLevel] = None,
        question_context: Optional[str] = None,
    ):
        self.profile = profile
        self.content_type = content_type
        self.subject = subject
        self.topic = topic
        self.retrieved_chunks = retrieved_chunks
        self.question_context = question_context

        # Determine difficulty from subject profile if not provided
        if difficulty:
            self.difficulty = difficulty
        else:
            self.difficulty = self._determine_difficulty()

    def _determine_difficulty(self) -> DifficultyLevel:
        """Infer difficulty from the student's subject profile."""
        for sp in self.profile.subjects:
            if sp.subject.lower() == self.subject.lower():
                level_map = {
                    "beginner": DifficultyLevel.EASY,
                    "intermediate": DifficultyLevel.MEDIUM,
                    "advanced": DifficultyLevel.HARD,
                }
                return level_map.get(sp.level.value, DifficultyLevel.MEDIUM)
        return DifficultyLevel.MEDIUM

    def _get_weak_topics(self) -> List[str]:
        """Get weak topics for the given subject."""
        for sp in self.profile.subjects:
            if sp.subject.lower() == self.subject.lower():
                return sp.weak_topics
        return []

    def _get_style_guidelines(self) -> str:
        """Get style-specific instructions."""
        return STYLE_GUIDELINES.get(
            self.profile.learning_style,
            STYLE_GUIDELINES[LearningStyle.TEXTUAL]
        )

    def build_system_prompt(self) -> str:
        """Build the system prompt with student context."""
        weak_topics = self._get_weak_topics()
        weak_str = ", ".join(weak_topics) if weak_topics else "None identified yet"

        return f"""You are a personalized AI tutor. Adapt ALL content to the student profile below.

=== Student Profile ===
Student Level: {self.profile.overall_level.value}
Learning Style: {self.profile.learning_style.value}
Weak Topics: {weak_str}

=== Context (use this to ground your response) ===
{self._format_chunks()}

=== Style Guidelines ===
{self._get_style_guidelines()}

=== Rules ===
- Always match content to the specified difficulty level
- Be encouraging and supportive in tone
- Use the retrieved context to ground factual content
- If the student has weak topics related to the current topic, spend extra time on those areas
- NEVER generate incorrect information"""

    def _format_chunks(self) -> str:
        """Format retrieved chunks into a numbered context section."""
        if not self.retrieved_chunks:
            return "No additional context available. Use your knowledge."

        formatted = []
        for i, chunk in enumerate(self.retrieved_chunks, 1):
            formatted.append(f"[Source {i}] {chunk}")
        return "\n\n".join(formatted)

    def build_user_prompt(self) -> str:
        """Build the user prompt based on content type."""
        builders = {
            ContentType.QUIZ: self._build_quiz_prompt,
            ContentType.EXPLANATION: self._build_explanation_prompt,
            ContentType.ANALOGY: self._build_analogy_prompt,
            ContentType.WORKED_EXAMPLE: self._build_example_prompt,
        }
        builder = builders.get(self.content_type, self._build_explanation_prompt)
        return builder()

    def _build_quiz_prompt(self) -> str:
        """Build a quiz generation prompt."""
        return f"""Generate a multiple-choice quiz question on "{self.topic}" in {self.subject}.

Difficulty: {self.difficulty.value}

Return ONLY valid JSON in this exact format (no markdown, no extra text):
{{
    "question": "The question text here?",
    "options": {{
        "A": "First option",
        "B": "Second option",
        "C": "Third option",
        "D": "Fourth option"
    }},
    "correct_answer": "B",
    "explanation": "Detailed explanation of why B is correct and why others are wrong."
}}

Requirements:
- Question must be clear and unambiguous
- All 4 options must be plausible
- Explanation must be thorough and educational
- Difficulty: {self.difficulty.value} — adjust complexity accordingly
- The correct option should not always be in the same position"""

    def _build_explanation_prompt(self) -> str:
        """Build an explanation generation prompt."""
        context_note = ""
        if self.question_context:
            context_note = f"\nThe student asked about or is confused by: \"{self.question_context}\"\nAddress this specific confusion in your explanation.\n"

        return f"""Generate a clear, comprehensive explanation of "{self.topic}" in {self.subject}.

Difficulty Level: {self.difficulty.value}
{context_note}
Return ONLY valid JSON:
{{
    "content": "Your full explanation text here. Use proper formatting with line breaks."
}}

Requirements:
- Adapt the explanation to the student's learning style ({self.profile.learning_style.value})
- Match the difficulty level ({self.difficulty.value})
- Ground the explanation in the provided context
- Make it engaging and easy to understand
- Length: 200-500 words depending on complexity"""

    def _build_analogy_prompt(self) -> str:
        """Build an analogy generation prompt."""
        return f"""Create a creative, memorable analogy to explain "{self.topic}" in {self.subject}.

Difficulty Level: {self.difficulty.value}

Return ONLY valid JSON:
{{
    "content": "Your analogy and explanation here."
}}

Requirements:
- Use a relatable, everyday scenario as the analogy
- Clearly map each part of the analogy to the concept
- Explain how the analogy breaks down (its limitations)
- Make it memorable and fun"""

    def _build_example_prompt(self) -> str:
        """Build a worked example prompt."""
        return f"""Generate a real-world worked example for "{self.topic}" in {self.subject}.

Difficulty Level: {self.difficulty.value}

Return ONLY valid JSON:
{{
    "content": "Your complete worked example here with step-by-step solution."
}}

Requirements:
- Start with a realistic scenario or problem
- Show the complete solution process
- Explain each step clearly
- Relate back to the underlying concept
- Adapt to {self.profile.learning_style.value} learning style"""

    def build(self) -> tuple[str, str]:
        """
        Build both system and user prompts.

        Returns:
            Tuple of (system_prompt, user_prompt)
        """
        return self.build_system_prompt(), self.build_user_prompt()


class BatchQuizPromptBuilder(PromptBuilder):
    """Extended PromptBuilder for generating multiple quiz questions at once."""

    def __init__(self, count: int = 5, **kwargs):
        super().__init__(**kwargs)
        self.count = count

    def build_user_prompt(self) -> str:
        """Build a batch quiz generation prompt with varying difficulty."""
        difficulties = ["easy", "medium", "hard"]
        diff_distribution = []
        for i in range(self.count):
            # Vary difficulty across the batch
            diff_distribution.append(difficulties[i % 3])

        return f"""Generate exactly {self.count} multiple-choice quiz questions on "{self.topic}" in {self.subject}.

Vary the difficulty across these levels: {', '.join(diff_distribution)}

Return ONLY valid JSON as an array:
[
    {{
        "question": "Question text?",
        "options": {{"A": "...", "B": "...", "C": "...", "D": "..."}},
        "correct_answer": "B",
        "explanation": "Why B is correct...",
        "difficulty": "easy"
    }},
    ... ({self.count} total questions)
]

Requirements:
- Exactly {self.count} questions
- Each question must be unique and test a different aspect
- Mix difficulty levels as specified
- All options must be plausible for each question
- Include thorough explanations
- Correct answers should vary in position (not always the same letter)"""
