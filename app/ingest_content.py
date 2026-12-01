"""
Content Ingestion Script — reads sample content JSON, generates embeddings,
and upserts into Pinecone with metadata.

Usage:
    cd backend
    python -m app.ingest_content
"""

import json
import os
import sys
import time
from pathlib import Path

# Add parent to path for module resolution
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import (
    PINECONE_API_KEY, PINECONE_INDEX_NAME,
    AZURE_OPENAI_API_KEY, AZURE_OPENAI_ENDPOINT,
    AZURE_OPENAI_API_VERSION, AZURE_OPENAI_DEPLOYMENT
)


def load_content_chunks(filepath: str = None) -> list:
    """Load content chunks from JSON file."""
    if filepath is None:
        filepath = os.path.join(os.path.dirname(__file__), "data", "sample_content.json")

    with open(filepath, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    print(f"📄 Loaded {len(chunks)} content chunks from {filepath}")
    return chunks


def create_pinecone_index():
    """Create the Pinecone index if it doesn't exist."""
    from pinecone import Pinecone, ServerlessSpec

    pc = Pinecone(api_key=PINECONE_API_KEY)

    existing_indexes = [idx.name for idx in pc.list_indexes()]

    if PINECONE_INDEX_NAME in existing_indexes:
        print(f"✅ Pinecone index '{PINECONE_INDEX_NAME}' already exists")
        return pc.Index(PINECONE_INDEX_NAME)

    print(f"🔧 Creating Pinecone index '{PINECONE_INDEX_NAME}'...")
    pc.create_index(
        name=PINECONE_INDEX_NAME,
        dimension=1536,  # OpenAI text-embedding-ada-002 dimensions
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1",
        ),
    )

    # Wait for index to be ready
    print("⏳ Waiting for index to be ready...")
    while not pc.describe_index(PINECONE_INDEX_NAME).status.ready:
        time.sleep(2)

    print(f"✅ Index '{PINECONE_INDEX_NAME}' created and ready!")
    return pc.Index(PINECONE_INDEX_NAME)


def generate_embeddings_batch(texts: list, batch_size: int = 50) -> list:
    """Generate embeddings using Azure OpenAI text-embedding-ada-002."""
    from openai import AzureOpenAI                        # ← AzureOpenAI, not OpenAI

    client = AzureOpenAI(
        api_key=AZURE_OPENAI_API_KEY,
        azure_endpoint=AZURE_OPENAI_ENDPOINT,             # ← endpoint instead of nothing
        api_version=AZURE_OPENAI_API_VERSION,             # ← api_version required
    )
    all_embeddings = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        print(f"  🔄 Generating embeddings for batch {i // batch_size + 1}...")

        response = client.embeddings.create(
            model=AZURE_OPENAI_DEPLOYMENT,                # ← deployment name, not model name
            input=batch,
        )

        batch_embeddings = [item.embedding for item in response.data]
        all_embeddings.extend(batch_embeddings)

    return all_embeddings


def upsert_to_pinecone(index, chunks: list, embeddings: list, batch_size: int = 50):
    """Upsert content chunks with embeddings and metadata into Pinecone."""
    vectors = []

    for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
        vector_id = f"content_{i:04d}"
        metadata = {
            "subject": chunk["subject"],
            "topic": chunk["topic"],
            "difficulty": chunk["difficulty"],
            "style": chunk["style"],
            "content": chunk["content"],
            "source": chunk.get("source", "seed_data"),
        }
        vectors.append({
            "id": vector_id,
            "values": embedding,
            "metadata": metadata,
        })

    # Upsert in batches
    for i in range(0, len(vectors), batch_size):
        batch = vectors[i:i + batch_size]
        index.upsert(vectors=batch)
        print(f"  📌 Upserted batch {i // batch_size + 1} ({len(batch)} vectors)")

    print(f"\n✅ Total vectors upserted: {len(vectors)}")


def verify_index(index):
    """Verify the index has data by running a test query."""
    stats = index.describe_index_stats()
    print(f"\n📊 Index Stats:")
    print(f"  Total vectors: {stats.total_vector_count}")
    print(f"  Dimensions: {stats.dimension}")

    if stats.namespaces:
        for ns, ns_stats in stats.namespaces.items():
            print(f"  Namespace '{ns}': {ns_stats.vector_count} vectors")


def main():
    """Main ingestion pipeline."""
    print("\n" + "=" * 60)
    print("🚀 Content Ingestion Pipeline")
    print("=" * 60)

    # Validate API keys
    if not PINECONE_API_KEY or "your-" in PINECONE_API_KEY:
        print("❌ PINECONE_API_KEY not set. Please update backend/.env")
        sys.exit(1)

    if not AZURE_OPENAI_API_KEY or "your-" in AZURE_OPENAI_API_KEY:
        print("❌ AZURE_OPENAI_API_KEY not set. Please update backend/.env")
        sys.exit(1) 

    # Step 1: Load content
    print("\n📖 Step 1: Loading content chunks...")
    chunks = load_content_chunks()

    # Step 2: Create/connect to Pinecone index
    print("\n🔧 Step 2: Setting up Pinecone index...")
    index = create_pinecone_index()

    # Step 3: Generate embeddings
    print("\n🧠 Step 3: Generating embeddings...")
    texts = [chunk["content"] for chunk in chunks]
    embeddings = generate_embeddings_batch(texts)
    print(f"  ✅ Generated {len(embeddings)} embeddings")

    # Step 4: Upsert to Pinecone
    print("\n📌 Step 4: Upserting to Pinecone...")
    upsert_to_pinecone(index, chunks, embeddings)

    # Step 5: Verify
    print("\n🔍 Step 5: Verifying...")
    time.sleep(3)  # Wait for indexing
    verify_index(index)

    # Print summary
    subjects = set(c["subject"] for c in chunks)
    difficulties = set(c["difficulty"] for c in chunks)
    styles = set(c["style"] for c in chunks)
    topics = set(c["topic"] for c in chunks)

    print("\n" + "=" * 60)
    print("✅ INGESTION COMPLETE")
    print("=" * 60)
    print(f"  Chunks ingested: {len(chunks)}")
    print(f"  Subjects: {', '.join(sorted(subjects))}")
    print(f"  Topics: {', '.join(sorted(topics))}")
    print(f"  Difficulties: {', '.join(sorted(difficulties))}")
    print(f"  Styles: {', '.join(sorted(styles))}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
