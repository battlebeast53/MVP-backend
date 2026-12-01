"""
Application configuration — loads environment variables.
"""

import os
import sys
from dotenv import load_dotenv

load_dotenv()

# ── Supabase ──────────────────────────────────────────────
SUPABASE_URL: str = os.getenv("SUPABASE_URL", "")
SUPABASE_ANON_KEY: str = os.getenv("SUPABASE_ANON_KEY", "")
SUPABASE_SERVICE_ROLE_KEY: str = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "")

# ── Server ────────────────────────────────────────────────
HOST: str = os.getenv("HOST", "0.0.0.0")
PORT: int = int(os.getenv("PORT", "8000"))

# ── Pinecone (Vector DB) ─────────────────────────────────
PINECONE_API_KEY: str = os.getenv("PINECONE_API_KEY", "")
PINECONE_ENV: str = os.getenv("PINECONE_ENV", "us-east-1")
PINECONE_INDEX_NAME: str = os.getenv("PINECONE_INDEX_NAME", "learning-content")

# ── LLM / Embeddings ─────────────────────────────────────
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2023-05-15")
AZURE_OPENAI_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT", "text-embedding-ada-002")

OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "openai")  # "openai" or "anthropic"

AZURE_CHAT_ENDPOINT = os.getenv("AZURE_CHAT_ENDPOINT")
AZURE_CHAT_API_KEY = os.getenv("AZURE_CHAT_API_KEY")
AZURE_CHAT_DEPLOYMENT = os.getenv("AZURE_CHAT_DEPLOYMENT", "Phi-4")

# ── Redis (optional caching) ─────────────────────────────
REDIS_URL: str = os.getenv("REDIS_URL", "redis://localhost:6379")

# ── Startup Validation ────────────────────────────────────
_placeholders = ["your-project", "your-anon-key", "your-service-role-key"]

def _is_placeholder(val: str) -> bool:
    return not val or any(p in val for p in _placeholders)

_errors = []
if _is_placeholder(SUPABASE_URL):
    _errors.append("  ✗ SUPABASE_URL is missing or still a placeholder")
if _is_placeholder(SUPABASE_ANON_KEY):
    _errors.append("  ✗ SUPABASE_ANON_KEY is missing or still a placeholder")
if _is_placeholder(SUPABASE_SERVICE_ROLE_KEY):
    _errors.append("  ✗ SUPABASE_SERVICE_ROLE_KEY is missing or still a placeholder")

if _errors:
    print("\n" + "=" * 60)
    print("❌ SUPABASE CONFIGURATION ERROR")
    print("=" * 60)
    print("\n".join(_errors))
    print("\n📝 How to fix:")
    print("  1. Go to https://supabase.com → your project → Settings → API")
    print("  2. Copy your Project URL, anon key, and service_role key")
    print("  3. Paste them into backend/.env (NOT .env.example)")
    print("  4. Restart the server")
    print("=" * 60 + "\n")

# ── Week 2 Warnings ──────────────────────────────────────
_w2_warnings = []
if not PINECONE_API_KEY or "your-" in PINECONE_API_KEY:
    _w2_warnings.append("  ⚠ PINECONE_API_KEY not set — RAG features will not work")
if not os.getenv("AZURE_OPENAI_API_KEY"):
    print("  ⚠ AZURE_OPENAI_API_KEY not set — embeddings/generation will not work")
    
if _w2_warnings:
    print("\n" + "─" * 60)
    print("⚠️  WEEK 2 CONFIG WARNINGS (RAG + Content Generation)")
    print("─" * 60)
    print("\n".join(_w2_warnings))
    print("─" * 60 + "\n")
