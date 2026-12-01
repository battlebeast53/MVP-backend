"""
Seed script — inserts 2-3 dummy students with subject profiles for testing.

Usage:
    cd backend
    python -m app.seed
"""

from datetime import datetime, timezone
from app.services.supabase_client import get_supabase_client


def seed_data():
    """Insert dummy students and subject profiles for testing."""
    supabase = get_supabase_client()

    print("🌱 Seeding database...")

    # ── Dummy Students ────────────────────────────────────
    students = [
        {
            "email": "alice@example.com",
            "name": "Alice Johnson",
            "learning_style": "visual",
            "overall_level": "intermediate",
            "onboarding_completed": True,
        },
        {
            "email": "bob@example.com",
            "name": "Bob Smith",
            "learning_style": "step_by_step",
            "overall_level": "beginner",
            "onboarding_completed": True,
        },
        {
            "email": "carol@example.com",
            "name": "Carol Williams",
            "learning_style": "example_based",
            "overall_level": "advanced",
            "onboarding_completed": False,
        },
    ]

    inserted_students = []
    for student in students:
        try:
            result = supabase.table("students").insert(student).execute()
            if result.data:
                s = result.data[0]
                inserted_students.append(s)
                print(f"  ✅ Student: {s['name']} (id: {s['id']})")
            else:
                print(f"  ⚠️  Failed to insert {student['name']}")
        except Exception as e:
            print(f"  ⚠️  Skipping {student['email']} (may already exist): {e}")

    if not inserted_students:
        print("  ⚠️  No students inserted. They may already exist.")
        # Try to fetch existing ones
        result = supabase.table("students").select("*").limit(3).execute()
        inserted_students = result.data or []

    # ── Subject Profiles ──────────────────────────────────
    subject_data = {
        0: [  # Alice
            {"subject": "Math", "level": "intermediate", "weak_topics": ["calculus", "trigonometry"], "strong_topics": ["algebra", "geometry"]},
            {"subject": "Physics", "level": "beginner", "weak_topics": ["thermodynamics"], "strong_topics": ["mechanics"]},
        ],
        1: [  # Bob
            {"subject": "Chemistry", "level": "beginner", "weak_topics": ["organic chemistry"], "strong_topics": ["periodic table"]},
            {"subject": "Biology", "level": "intermediate", "weak_topics": ["genetics"], "strong_topics": ["ecology", "anatomy"]},
            {"subject": "Math", "level": "beginner", "weak_topics": ["fractions", "algebra"], "strong_topics": ["arithmetic"]},
        ],
        2: [  # Carol
            {"subject": "CS", "level": "advanced", "weak_topics": ["machine learning"], "strong_topics": ["algorithms", "data structures", "python"]},
            {"subject": "Math", "level": "advanced", "weak_topics": [], "strong_topics": ["linear algebra", "calculus", "statistics"]},
        ],
    }

    for idx, student in enumerate(inserted_students):
        if idx not in subject_data:
            continue
        for sp in subject_data[idx]:
            try:
                profile = {
                    "student_id": student["id"],
                    "subject": sp["subject"],
                    "level": sp["level"],
                    "weak_topics": sp["weak_topics"],
                    "strong_topics": sp["strong_topics"],
                    "last_updated": datetime.now(timezone.utc).isoformat(),
                }
                result = supabase.table("subject_profiles").upsert(
                    profile, on_conflict="student_id,subject"
                ).execute()
                if result.data:
                    print(f"    📘 {student['name']} → {sp['subject']} ({sp['level']})")
            except Exception as e:
                print(f"    ⚠️  Error: {e}")

    # ── Sample Interaction Logs ───────────────────────────
    if inserted_students:
        student_id = inserted_students[0]["id"]
        logs = [
            {"student_id": student_id, "event_type": "quiz_attempt", "subject": "Math", "topic": "algebra", "time_spent_seconds": 120, "metadata": {"score": 85, "correct": True}},
            {"student_id": student_id, "event_type": "explanation_viewed", "subject": "Math", "topic": "calculus", "time_spent_seconds": 180, "metadata": {}},
            {"student_id": student_id, "event_type": "retry", "subject": "Physics", "topic": "mechanics", "time_spent_seconds": 90, "metadata": {"attempt": 2}},
            {"student_id": student_id, "event_type": "skip", "subject": "Physics", "topic": "thermodynamics", "time_spent_seconds": 5, "metadata": {}},
            {"student_id": student_id, "event_type": "quiz_attempt", "subject": "Math", "topic": "geometry", "time_spent_seconds": 60, "metadata": {"score": 92, "correct": True, "question_type": "example_based"}},
        ]

        for log in logs:
            try:
                supabase.table("interaction_logs").insert(log).execute()
            except Exception as e:
                print(f"    ⚠️  Log error: {e}")

        print(f"    📝 Inserted {len(logs)} interaction logs for {inserted_students[0]['name']}")

    print("\n✅ Seeding complete!")


if __name__ == "__main__":
    seed_data()
