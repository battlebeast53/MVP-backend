"""
RAG Service — Pinecone vector search with embedding generation.

Handles:
- Generating embeddings via OpenAI text-embedding-ada-002
- Querying Pinecone with metadata filters
- Optional Redis caching to avoid redundant Pinecone calls
"""

import hashlib
import json
import logging
from typing import Dict, List, Optional

from app.config import (
    PINECONE_API_KEY,
    PINECONE_ENV,
    PINECONE_INDEX_NAME,
    AZURE_OPENAI_API_KEY,
    AZURE_OPENAI_ENDPOINT,
    AZURE_OPENAI_API_VERSION,
    AZURE_OPENAI_DEPLOYMENT,
    REDIS_URL,
)

from app.models.schemas import DifficultyLevel, LearningStyle
from app.models.content_schemas import RetrievedChunk

logger = logging.getLogger(__name__)

# ── Lazy-initialized clients ─────────────────────────────
_pinecone_index = None
_openai_client = None
_redis_client = None


def _get_openai_client():
    """Lazy-load Azure OpenAI client."""
    global _openai_client
    if _openai_client is None:
        from openai import AzureOpenAI
        _openai_client = AzureOpenAI(
            api_key=AZURE_OPENAI_API_KEY,
            azure_endpoint=AZURE_OPENAI_ENDPOINT,
            api_version=AZURE_OPENAI_API_VERSION,
        )
    return _openai_client


def _get_pinecone_index():
    """Lazy-load Pinecone index."""
    global _pinecone_index
    if _pinecone_index is None:
        from pinecone import Pinecone
        pc = Pinecone(api_key=PINECONE_API_KEY)
        _pinecone_index = pc.Index(PINECONE_INDEX_NAME)
    return _pinecone_index


def _get_redis_client():
    """Lazy-load Redis client (optional caching)."""
    global _redis_client
    if _redis_client is None:
        try:
            import redis
            _redis_client = redis.from_url(REDIS_URL, decode_responses=True)
            _redis_client.ping()
            logger.info("Redis connected for RAG caching")
        except Exception as e:
            logger.warning(f"Redis not available, caching disabled: {e}")
            _redis_client = False  # Sentinel: tried but failed
    return _redis_client if _redis_client is not False else None


# ── Embedding Generation ─────────────────────────────────

def generate_embedding(text: str) -> List[float]:
    client = _get_openai_client()
    response = client.embeddings.create(
        model=AZURE_OPENAI_DEPLOYMENT,   # ← deployment name, not "text-embedding-ada-002"
        input=text,
    )
    return response.data[0].embedding


def generate_embeddings_batch(texts: List[str]) -> List[List[float]]:
    client = _get_openai_client()
    response = client.embeddings.create(
        model=AZURE_OPENAI_DEPLOYMENT,   # ← same here
        input=texts,
    )
    return [item.embedding for item in response.data]

# ── Cache Helpers ─────────────────────────────────────────

def _cache_key(subject: str, topic: str, difficulty: str, style: str, top_k: int) -> str:
    """Generate a deterministic cache key for a RAG query."""
    raw = f"rag:{subject}:{topic}:{difficulty}:{style}:{top_k}"
    return f"rag_cache:{hashlib.md5(raw.encode()).hexdigest()}"


def _get_cached(key: str) -> Optional[List[dict]]:
    """Retrieve cached RAG results from Redis."""
    redis = _get_redis_client()
    if redis is None:
        return None
    try:
        data = redis.get(key)
        if data:
            logger.info(f"RAG cache HIT: {key}")
            return json.loads(data)
    except Exception as e:
        logger.warning(f"Redis get failed: {e}")
    return None


def _set_cache(key: str, data: List[dict], ttl: int = 3600):
    """Store RAG results in Redis with TTL."""
    redis = _get_redis_client()
    if redis is None:
        return
    try:
        redis.setex(key, ttl, json.dumps(data))
        logger.info(f"RAG cache SET: {key} (TTL={ttl}s)")
    except Exception as e:
        logger.warning(f"Redis set failed: {e}")


# ── Core RAG Retrieval ───────────────────────────────────

async def retrieve_content(
    subject: str,
    topic: str,
    difficulty: DifficultyLevel,
    learning_style: LearningStyle,
    top_k: int = 3,
) -> List[RetrievedChunk]:
    """
    Retrieve relevant content chunks from Pinecone using RAG.

    Steps:
    1. Check Redis cache
    2. Build query string from inputs
    3. Generate embedding for query
    4. Query Pinecone with metadata filters (difficulty + style)
    5. Return top_k most relevant chunks

    Args:
        subject: Subject area (e.g., "Math", "Physics", "CS")
        topic: Specific topic (e.g., "quadratic equations")
        difficulty: easy/medium/hard
        learning_style: visual/textual/example_based/step_by_step
        top_k: Number of results to return

    Returns:
        List of RetrievedChunk with content, score, and metadata.
    """
    import asyncio

    # 1. Check cache
    cache_k = _cache_key(subject, topic, difficulty.value, learning_style.value, top_k)
    cached = _get_cached(cache_k)
    if cached:
        return [RetrievedChunk(**c) for c in cached]

    # 2. Build query string
    query_text = f"{subject} {topic} {difficulty.value} level {learning_style.value} style"
    logger.info(f"RAG query: '{query_text}' (top_k={top_k})")

    # 3. Generate embedding
    loop = asyncio.get_event_loop()
    embedding = await loop.run_in_executor(None, generate_embedding, query_text)

    # 4. Build metadata filter
    metadata_filter = {
        "$and": [
            {"difficulty": {"$eq": difficulty.value}},
            {"style": {"$eq": learning_style.value}},
        ]
    }

    # 5. Query Pinecone
    def _query():
        index = _get_pinecone_index()
        return index.query(
            vector=embedding,
            top_k=top_k,
            include_metadata=True,
            filter=metadata_filter,
        )

    results = await loop.run_in_executor(None, _query)

    # 6. Parse results
    chunks = []
    for match in results.get("matches", []):
        metadata = match.get("metadata", {})
        chunks.append(RetrievedChunk(
            content=metadata.get("content", ""),
            score=match.get("score", 0.0),
            metadata={
                "subject": metadata.get("subject", ""),
                "topic": metadata.get("topic", ""),
                "difficulty": metadata.get("difficulty", ""),
                "style": metadata.get("style", ""),
                "source": metadata.get("source", ""),
            },
        ))

    # 7. If no exact match, retry without filters (broader search)
    if not chunks:
        logger.info("No filtered results, retrying without metadata filters...")

        def _query_broad():
            index = _get_pinecone_index()
            return index.query(
                vector=embedding,
                top_k=top_k,
                include_metadata=True,
            )

        results = await loop.run_in_executor(None, _query_broad)

        for match in results.get("matches", []):
            metadata = match.get("metadata", {})
            chunks.append(RetrievedChunk(
                content=metadata.get("content", ""),
                score=match.get("score", 0.0),
                metadata={
                    "subject": metadata.get("subject", ""),
                    "topic": metadata.get("topic", ""),
                    "difficulty": metadata.get("difficulty", ""),
                    "style": metadata.get("style", ""),
                    "source": metadata.get("source", ""),
                },
            ))

    # 8. Cache results
    if chunks:
        _set_cache(cache_k, [c.model_dump() for c in chunks])

    return chunks
