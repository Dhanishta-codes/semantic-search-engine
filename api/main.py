"""
main.py — Part 4: FastAPI Service
===================================

WHAT THIS MODULE DOES:
    Exposes the semantic search system as a live HTTP API with three endpoints:

    POST   /query         — semantic search with cache layer
    GET    /cache/stats   — current cache state
    DELETE /cache         — flush cache and reset stats

DESIGN PHILOSOPHY:
    State management is the core challenge here. The embedding model,
    cluster centroids, membership matrix, ChromaDB collection, and cache
    are all expensive to initialise. They must be loaded ONCE at startup
    and shared across all requests — not re-initialised per request.

    FastAPI's lifespan context manager is the correct pattern for this.
    It replaces the deprecated @app.on_event("startup") approach and
    guarantees clean initialisation and teardown.

    All shared state lives in a single `app_state` dict that is populated
    during lifespan startup and cleared on shutdown. Request handlers
    read from this dict — they never initialise resources themselves.
"""

import os
import sys
import json
import numpy as np
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import chromadb
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
import pathlib
# Add project root to path so src.cache is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.cache import SemanticCache

# ==============================================================================
# CONFIGURATION
# ==============================================================================
#
# All tunables are read from environment variables with sensible defaults.
# This means behaviour can be changed without code edits — just set the
# env var before starting uvicorn. Useful for threshold exploration (Part 3).

EMBED_MODEL_NAME     = os.getenv("EMBED_MODEL",          "all-MiniLM-L6-v2")
CHROMA_PATH          = os.getenv("CHROMA_PATH",          "./chroma_db")
COLLECTION_NAME      = os.getenv("COLLECTION_NAME",      "newsgroups")
SIMILARITY_THRESHOLD = float(os.getenv("SIM_THRESHOLD",  "0.90"))
N_CLUSTERS           = int(os.getenv("N_CLUSTERS",       "15"))
N_RESULTS            = int(os.getenv("N_RESULTS",        "5"))

# ==============================================================================
# SECTION 1: WHY LIFESPAN FOR STATE MANAGEMENT?
# ==============================================================================
#
# The embedding model is ~90MB and takes ~3 seconds to load.
# ChromaDB needs to open its persistent store and build its HNSW index.
# The cluster centroids require loading a 16,958 × 384 numpy array.
#
# If we initialised these inside request handlers:
#   - Every request would take 3+ seconds just for setup
#   - Multiple concurrent requests would each load their own model copy
#   - Memory usage would be unpredictable
#
# The lifespan pattern solves all three:
#   - Resources load once before the first request is served
#   - All requests share the same in-memory objects
#   - Resources are released cleanly on shutdown
#
# app_state is a plain dict — no global variables, no class-level state.
# This makes the dependency flow explicit and testable.

app_state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Initialise all resources at startup, release at shutdown.
    Runs before the first request and after the last.
    """
    print("=" * 55)
    print("Starting up Semantic Search API...")
    print("=" * 55)

    # ── Step 1: Load embedding model ──────────────────────────────────────────
    # Same model used in ingest.py — consistency is critical.
    # If ingest used MiniLM-L6-v2 but the API used mpnet, query embeddings
    # would live in a different vector space than corpus embeddings,
    # making similarity scores meaningless.
    print(f"Loading embedding model: {EMBED_MODEL_NAME}")
    model = SentenceTransformer(EMBED_MODEL_NAME)
    app_state["model"] = model
    print("Model loaded.")

    # ── Step 2: Load clustering outputs from Part 2 ───────────────────────────
    try:
        membership_matrix = np.load("./clustering/membership_matrix.npy")
        corpus_embeddings = np.load("./embeddings/corpus_embeddings.npy")
        print(f"Membership matrix loaded: {membership_matrix.shape}")
        print(f"Corpus embeddings loaded: {corpus_embeddings.shape}")
    except FileNotFoundError as e:
        print(f"WARNING: {e}")
        print("Run src/ingest.py and src/cluster.py first.")
        # Use dummy arrays so the API starts — cache will work but
        # cluster routing will be random until real data is loaded
        membership_matrix = np.ones((1, N_CLUSTERS)) / N_CLUSTERS
        corpus_embeddings = np.zeros((1, 384))

    # ── Step 3: Initialise semantic cache ─────────────────────────────────────
    # threshold is read from env var — allows exploration without code changes.
    # e.g. `SIM_THRESHOLD=0.85 uvicorn api.main:app` to test lower threshold.
    cache = SemanticCache(
        model=model,
        membership_matrix=membership_matrix,
        corpus_embeddings=corpus_embeddings,
        similarity_threshold=SIMILARITY_THRESHOLD,
        n_clusters=N_CLUSTERS
    )
    app_state["cache"] = cache
    print(f"Semantic cache ready | threshold τ={SIMILARITY_THRESHOLD}")

    # ── Step 4: Connect to ChromaDB ───────────────────────────────────────────
    try:
        chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
        collection    = chroma_client.get_collection(COLLECTION_NAME)
        app_state["collection"] = collection
        print(f"ChromaDB connected | {collection.count()} documents indexed")
    except Exception as e:
        print(f"WARNING: ChromaDB unavailable ({e})")
        print("Run src/ingest.py to build the vector store.")
        app_state["collection"] = None

    print("=" * 55)
    print("API ready. Docs at http://localhost:8000/docs")
    print("=" * 55)

    yield  # API is live and serving requests here

    # ── Shutdown ───────────────────────────────────────────────────────────────
    print("Shutting down — releasing resources...")
    app_state.clear()


# ==============================================================================
# APP INITIALISATION
# ==============================================================================

app = FastAPI(
    title="Semantic Search API",
    description=(
        "Semantic search over the 20 Newsgroups corpus.\n\n"
        "Features:\n"
        "- Dense vector search via ChromaDB (all-MiniLM-L6-v2 embeddings)\n"
        "- Fuzzy C-Means clustering (k=15) for semantic topic structure\n"
        "- Cluster-aware semantic cache with tunable similarity threshold\n\n"
        "Built for the Trademarkia AI/ML Engineer task."
    ),
    version="1.0.0",
    lifespan=lifespan
)

# ==============================================================================
# REQUEST / RESPONSE MODELS
# ==============================================================================
#
# Pydantic models serve two purposes:
# 1. Input validation — FastAPI auto-rejects malformed requests with 422
# 2. Documentation — Swagger UI (at /docs) shows example schemas automatically

class QueryRequest(BaseModel):
    query: str

    model_config = {
        "json_schema_extra": {
            "example": {
                "query": "What are the latest developments in space exploration?"
            }
        }
    }


class QueryResponse(BaseModel):
    query:            str
    cache_hit:        bool
    matched_query:    str | None
    similarity_score: float | None
    result:           dict | None
    dominant_cluster: int


class CacheStatsResponse(BaseModel):
    total_entries: int
    hit_count:     int
    miss_count:    int
    hit_rate:      float


# ==============================================================================
# HELPER: VECTOR SEARCH
# ==============================================================================

def vector_search(query_embedding: np.ndarray, n_results: int = N_RESULTS) -> dict:
    """
    Query ChromaDB for the top-k semantically similar documents.

    WHY CHROMADB HERE AND NOT A CUSTOM SEARCH?
    ChromaDB's HNSW index provides approximate nearest neighbour search
    in O(log N) time. A linear scan would be O(N) = O(16,958) per query.
    For a search endpoint that may receive many requests, this matters.

    The collection uses cosine distance (set during ingest.py) which
    matches how we compute similarity everywhere else in the system.
    Consistency in the distance metric across all components is critical —
    mixing Euclidean and cosine would produce incoherent results.
    """
    collection = app_state.get("collection")

    if collection is None:
        return {
            "documents": [],
            "note": "Vector store unavailable. Run src/ingest.py first."
        }

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=n_results,
        include=["documents", "metadatas", "distances"]
    )

    documents = []
    for i, (doc, meta, dist) in enumerate(zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    )):
        # ChromaDB returns cosine DISTANCE (0=identical, 2=opposite)
        # Convert to similarity score (1=identical, -1=opposite) for clarity
        similarity = round(1.0 - dist, 4)
        documents.append({
            "rank":       i + 1,
            "text":       doc[:400] + "..." if len(doc) > 400 else doc,
            "category":   meta.get("category", "unknown"),
            "similarity": similarity
        })

    return {
        "documents":   documents,
        "total_found": len(documents)
    }


# ==============================================================================
# ENDPOINTS
# ==============================================================================

@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """
    Accepts a natural language query and returns semantically relevant documents.

    Flow:
      1. Check semantic cache
         → HIT:  return cached result immediately (no ChromaDB call)
         → MISS: embed query → search ChromaDB → store in cache → return

    The cache check and ChromaDB search both use the same query embedding,
    computed once. On a miss, the embedding is passed through from the
    cache lookup result to avoid computing it twice.

    dominant_cluster in the response tells the caller which semantic topic
    bucket the query was routed to. Useful for debugging and monitoring.
    """
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    cache: SemanticCache = app_state["cache"]

    # ── Cache lookup ───────────────────────────────────────────────────────────
    cache_result = cache.lookup(request.query)

    if cache_result["cache_hit"]:
        # Return cached result — no ChromaDB call needed
        return QueryResponse(
            query            = request.query,
            cache_hit        = True,
            matched_query    = cache_result["matched_query"],
            similarity_score = cache_result["similarity_score"],
            result           = cache_result["result"],
            dominant_cluster = cache_result["dominant_cluster"]
        )

    # ── Cache miss: compute result ─────────────────────────────────────────────
    # Reuse the embedding computed during lookup — don't re-embed
    query_embedding  = cache_result["query_embedding"]
    dominant_cluster = cache_result["dominant_cluster"]

    result = vector_search(query_embedding)

    # Store in cache for future similar queries
    cache.store(
        query            = request.query,
        result           = result,
        query_embedding  = query_embedding,
        dominant_cluster = dominant_cluster
    )

    return QueryResponse(
        query            = request.query,
        cache_hit        = False,
        matched_query    = None,
        similarity_score = None,
        result           = result,
        dominant_cluster = dominant_cluster
    )


@app.get("/cache/stats", response_model=CacheStatsResponse)
async def cache_stats():
    """
    Returns current cache state: total entries, hit/miss counts, hit rate.

    Hit rate = hit_count / (hit_count + miss_count)
    A fresh cache has hit_rate=0.0. As similar queries accumulate,
    hit rate rises. Useful for monitoring cache effectiveness over time.
    """
    cache: SemanticCache = app_state["cache"]
    stats = cache.stats()
    return CacheStatsResponse(
        total_entries = stats["total_entries"],
        hit_count     = stats["hit_count"],
        miss_count    = stats["miss_count"],
        hit_rate      = stats["hit_rate"]
    )


@app.delete("/cache")
async def flush_cache():
    """
    Flush all cache entries and reset hit/miss counters to zero.
    Useful for testing threshold behaviour with a clean slate.
    """
    cache: SemanticCache = app_state["cache"]
    cache.flush()
    return {
        "message": "Cache flushed successfully.",
        "status":  "ok"
    }


@app.get("/health")
async def health():
    """Health check — confirms service is running and components are loaded."""
    collection = app_state.get("collection")
    cache      = app_state.get("cache")
    return {
        "status":            "ok",
        "model":             EMBED_MODEL_NAME,
        "vector_store":      "connected" if collection else "unavailable",
        "cache_threshold":   SIMILARITY_THRESHOLD,
        "cache_entries":     cache.stats()["total_entries"] if cache else 0
    }

@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the search UI."""
    html_path = pathlib.Path(__file__).parent.parent / "index.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))

@app.get("/")
async def root():
    """Root endpoint — redirects to API docs."""
    return {
        "service": "Trademarkia Semantic Search API",
        "docs":    "http://localhost:8000/docs",
        "health":  "http://localhost:8000/health"
    }