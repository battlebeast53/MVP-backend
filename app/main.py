"""
FastAPI application entry point.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import HOST, PORT
from app.routes.students import router as students_router
from app.routes.content import router as content_router
from app.routes.adaptive import router as adaptive_router

# ── App Setup ─────────────────────────────────────────────

app = FastAPI(
    title="Personalized Learning Platform",
    description="Week 2 — RAG pipeline, content generation engine, and personalized quiz/explanation.",
    version="0.2.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── CORS ──────────────────────────────────────────────────

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routes ────────────────────────────────────────────────

app.include_router(students_router)
app.include_router(content_router)
app.include_router(adaptive_router)


# ── Health check ──────────────────────────────────────────

@app.get("/", tags=["Health"])
async def root():
    return {
        "status": "healthy",
        "service": "Personalized Learning Platform API",
        "version": "0.2.0",
        "features": [
            "Student profiling & onboarding (Week 1)",
            "RAG content retrieval (Week 2)",
            "Personalized content generation (Week 2)",
        ],
    }


@app.get("/health", tags=["Health"])
async def health_check():
    return {"status": "ok"}


# ── Run ───────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host=HOST, port=PORT, reload=True)
