"""
cache.py — Part 3: Semantic Cache
===================================

WHAT THIS MODULE DOES:
    Implements a semantic cache that recognises when a new query is
    semantically equivalent to a previously seen query — even if phrased
    differently — and returns the cached result without recomputation.

    Example:
        Query 1: "What are the health risks of smoking?"  → cache MISS → compute
        Query 2: "How dangerous are cigarettes?"          → cache HIT  → return cached

DESIGN PHILOSOPHY:
    A traditional exact-match cache (like a Python dict keyed on query string)
    breaks the moment two users ask the same question in different words.
    This cache uses vector similarity to detect semantic equivalence.

    Three core design decisions drive this implementation:
    1. What data structure holds the cache?
    2. How do we decide if two queries are "close enough"?
    3. How does the cluster structure from Part 2 make lookup efficient?

    Each decision is justified in the sections below.
"""

import time
import hashlib
import numpy as np
from sentence_transformers import SentenceTransformer
from typing import Optional

# ==============================================================================
# SECTION 1: DATA STRUCTURE — WHY CLUSTER-BUCKETED DICT?
# ==============================================================================
#
# The simplest cache is a flat list of (embedding, result) pairs.
# On every new query, scan the list, compute similarity to each entry,
# return the best match above threshold. This works but scales poorly:
#
#   Lookup cost = O(N) where N = number of cached queries
#
# At N=10,000 cached queries, every single request requires 10,000
# cosine similarity computations. This defeats the purpose of caching.
#
# CHOSEN: Cluster-bucketed dict
#
#   Structure:
#     {
#       cluster_id (int): {
#         query_hash (str): {
#           "query":      str,
#           "embedding":  np.ndarray (384,),
#           "result":     dict,
#           "hits":       int,
#           "stored_at":  float (unix timestamp)
#         }
#       }
#     }
#
#   How it works:
#     - Every cached query is assigned to its dominant cluster (argmax of
#       its fuzzy membership vector)
#     - On lookup, the new query is also assigned to a cluster
#     - We only scan the entries in THAT cluster's bucket
#
#   Lookup cost = O(N/K) where K = number of clusters
#
#   With N=10,000 cached queries and K=15 clusters:
#     Naive scan   : 10,000 comparisons per lookup
#     Cluster-aware:    ~667 comparisons per lookup  (15x faster)
#
#   This is where the cluster structure from Part 2 does REAL WORK —
#   it's not just an analytical output, it actively accelerates the cache.
#
# NO REDIS, NO MEMCACHED — pure Python dicts and numpy. As required.

# ==============================================================================
# SECTION 2: SIMILARITY METRIC — WHY COSINE SIMILARITY?
# ==============================================================================
#
# Two options for measuring query similarity:
#
#   (a) Euclidean distance: ||a - b||
#   (b) Cosine similarity: (a · b) / (||a|| ||b||)
#
# CHOSEN: Cosine similarity
#
# Reason: Our embeddings are L2-normalised (unit vectors). For unit vectors,
# cosine similarity = dot product = a · b. This is a single vectorised
# operation — extremely fast at runtime.
#
# More importantly, cosine similarity measures DIRECTION not MAGNITUDE.
# Two queries that use different words but express the same intent will
# point in the same direction in embedding space, even if their raw
# vectors have different magnitudes. This is exactly what we want.
#
# After normalisation: cosine_similarity(a, b) = np.dot(a, b)
# Range: [-1, 1], where 1 = identical direction, 0 = orthogonal, -1 = opposite

# ==============================================================================
# SECTION 3: THRESHOLD τ — THE KEY TUNABLE PARAMETER
# ==============================================================================
#
# The threshold τ is the single number that determines cache behaviour.
# It is not a hyperparameter to optimise — it is a DESIGN LEVER.
#
# τ = minimum cosine similarity required to count as a cache hit.
#
# What each value reveals about system behaviour:
#
#   τ = 0.99  →  Near-exact duplicates only. "What is AI?" vs "What is AI?"
#                Very high precision, near-zero hit rate. Cache is almost useless.
#
#   τ = 0.95  →  Very close paraphrases. "What is AI?" vs "Define AI"
#                High precision, low hit rate.
#
#   τ = 0.90  →  Clear paraphrases. "Health risks of smoking" vs "Dangers of cigarettes"
#                Good balance. RECOMMENDED DEFAULT for semantic search cache.
#
#   τ = 0.85  →  Related queries. Some false positives begin appearing.
#                "Health risks of smoking" might match "Effects of alcohol"
#
#   τ = 0.80  →  Loosely related. Significant false positive risk.
#                The cache starts returning wrong results.
#
#   τ = 0.70  →  Too aggressive. Semantically different queries collide.
#                Cache is actively harmful — returns wrong cached results.
#
# The interesting insight:
#   High τ = cache is a PRECISION instrument (only return when certain)
#   Low τ  = cache is a THROUGHPUT instrument (maximise hit rate, accept errors)
#
# For a semantic SEARCH cache (not a generation cache), τ=0.90 is right
# because similar queries genuinely want similar search results.
# The cost of a false positive (wrong cached result) outweighs the cost
# of a false negative (redundant computation).
#
# τ is exposed as a constructor parameter so it can be tuned at runtime
# without code changes (e.g. via environment variable in the API).


class SemanticCache:
    """
    Cluster-aware semantic cache for natural language queries.

    Core invariant:
        Given query q, return cached result r if:
            cosine_similarity(embed(q), embed(cached_q)) >= τ
        AND lookup is accelerated by scanning only the dominant cluster bucket.

    No Redis, no Memcached, no caching libraries.
    Pure Python dicts + numpy — built from first principles.
    """

    def __init__(
        self,
        model: SentenceTransformer,
        membership_matrix: np.ndarray,    # (n_docs, n_clusters) from Part 2
        corpus_embeddings: np.ndarray,    # (n_docs, 384) from Part 1
        similarity_threshold: float = 0.90,
        n_clusters: int = 15,
    ):
        self.model      = model
        self.threshold  = similarity_threshold
        self.n_clusters = n_clusters

        # ── Cluster-bucketed cache ─────────────────────────────────────────────
        # Pure Python dict of dicts — no external dependencies
        self._cache: dict[int, dict[str, dict]] = {
            c: {} for c in range(n_clusters)
        }

        # ── Stats counters ─────────────────────────────────────────────────────
        self._hit_count  = 0
        self._miss_count = 0

        # ── Build cluster centroids for query routing ──────────────────────────
        # We need to assign new queries to clusters at runtime.
        # We do this by computing cosine similarity between the query embedding
        # and each cluster centroid, then taking the argmax.
        #
        # Centroid computation: membership-weighted average of corpus embeddings
        # C_k = Σ_i (U[i,k]^2 * x_i) / Σ_i (U[i,k]^2)
        # We square memberships (m=2 in FCM) to upweight high-confidence members.
        self._cluster_centroids = self._build_centroids(
            corpus_embeddings, membership_matrix
        )

        print(f"SemanticCache ready | τ={self.threshold} | buckets={n_clusters}")

    # ── Centroid builder ───────────────────────────────────────────────────────

    def _build_centroids(
        self,
        embeddings: np.ndarray,
        U: np.ndarray
    ) -> np.ndarray:
        """
        Compute L2-normalised cluster centroids from membership matrix.
        Used to route new queries to the correct cluster bucket.

        Shape: (n_clusters, 384)
        """
        weights   = U ** 2                        # (n_docs, n_clusters)
        centroids = weights.T @ embeddings         # (n_clusters, 384)
        norms     = np.linalg.norm(centroids, axis=1, keepdims=True)
        centroids = centroids / (norms + 1e-10)   # L2 normalise
        return centroids.astype(np.float32)

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _embed(self, query: str) -> np.ndarray:
        """
        Embed a single query string.
        normalize_embeddings=True → L2 normalised → cosine sim = dot product.
        """
        return self.model.encode(
            [query],
            normalize_embeddings=True,
            show_progress_bar=False
        )[0].astype(np.float32)

    def _hash(self, query: str) -> str:
        """
        SHA-256 hash of the lowercased, stripped query.
        Used as dict key and for the exact-match fast path.
        Truncated to 16 chars — collision probability negligible at cache scale.
        """
        return hashlib.sha256(
            query.strip().lower().encode("utf-8")
        ).hexdigest()[:16]

    def _assign_cluster(self, query_embedding: np.ndarray) -> int:
        """
        Assign a query to its dominant cluster via centroid similarity.

        We compute cosine similarity between the query embedding and each
        cluster centroid (dot product since both are L2-normalised),
        then return the argmax — the cluster the query is closest to.

        This is an approximation (the query hasn't gone through FCM), but
        it's fast (K dot products, not full FCM) and accurate enough for
        routing purposes — similar queries will land in the same cluster.

        Time complexity: O(K × D) where K=clusters, D=embedding dim
        """
        sims = self._cluster_centroids @ query_embedding  # (K,)
        return int(np.argmax(sims))

    def _cosine_sim(self, a: np.ndarray, b: np.ndarray) -> float:
        """
        Cosine similarity between two L2-normalised vectors = dot product.
        This is the core similarity computation used for cache hit detection.
        """
        return float(np.dot(a, b))

    # ── Public API ─────────────────────────────────────────────────────────────

    def lookup(self, query: str) -> dict:
        """
        Check if a semantically equivalent query exists in the cache.

        Algorithm:
          1. Embed the query                          O(1) model forward pass
          2. Assign to dominant cluster               O(K) dot products
          3. Exact-match fast path via hash           O(1) dict lookup
          4. Semantic scan within cluster bucket      O(N/K) dot products
          5. Return best match above τ, or miss

        Returns a dict with cache_hit=True/False and relevant metadata.
        """
        query_emb  = self._embed(query)
        cluster_id = self._assign_cluster(query_emb)
        bucket     = self._cache[cluster_id]

        # ── Fast path: exact string match ──────────────────────────────────────
        # Two identical queries (same words, same case) will always hit here.
        # Avoids similarity computation entirely for repeated exact queries.
        qhash = self._hash(query)
        if qhash in bucket:
            entry = bucket[qhash]
            entry["hits"] += 1
            self._hit_count += 1
            return {
                "cache_hit":        True,
                "matched_query":    entry["query"],
                "similarity_score": 1.0,
                "result":           entry["result"],
                "dominant_cluster": cluster_id,
                "query_embedding":  query_emb
            }

        # ── Semantic scan within cluster bucket ────────────────────────────────
        # Compare query against all cached entries in this cluster only.
        # This is where cluster-bucketing pays off — we skip K-1/K of the cache.
        best_sim   = -1.0
        best_entry = None
        best_key   = None

        for key, entry in bucket.items():
            sim = self._cosine_sim(query_emb, entry["embedding"])
            if sim > best_sim:
                best_sim   = sim
                best_entry = entry
                best_key   = key

        if best_entry is not None and best_sim >= self.threshold:
            best_entry["hits"] += 1
            self._hit_count += 1
            return {
                "cache_hit":        True,
                "matched_query":    best_entry["query"],
                "similarity_score": round(best_sim, 4),
                "result":           best_entry["result"],
                "dominant_cluster": cluster_id,
                "query_embedding":  query_emb
            }

        # ── Cache miss ─────────────────────────────────────────────────────────
        self._miss_count += 1
        return {
            "cache_hit":        False,
            "matched_query":    None,
            "similarity_score": None,
            "result":           None,
            "dominant_cluster": cluster_id,
            "query_embedding":  query_emb   # pass-through so API avoids re-embedding
        }

    def store(
        self,
        query:            str,
        result:           dict,
        query_embedding:  Optional[np.ndarray] = None,
        dominant_cluster: Optional[int]        = None
    ) -> None:
        """
        Store a query-result pair in the appropriate cluster bucket.

        Accepts pre-computed embedding and cluster assignment to avoid
        redundant computation — the API computes these during lookup and
        passes them through on a miss.
        """
        if query_embedding is None:
            query_embedding = self._embed(query)
        if dominant_cluster is None:
            dominant_cluster = self._assign_cluster(query_embedding)

        qhash = self._hash(query)
        self._cache[dominant_cluster][qhash] = {
            "query":     query,
            "embedding": query_embedding,
            "result":    result,
            "hits":      0,
            "stored_at": time.time()
        }

    def flush(self) -> None:
        """
        Clear all cache entries and reset statistics.
        Used by the DELETE /cache endpoint.
        """
        self._cache      = {c: {} for c in range(self.n_clusters)}
        self._hit_count  = 0
        self._miss_count = 0

    def stats(self) -> dict:
        """
        Return current cache statistics.
        Used by the GET /cache/stats endpoint.
        """
        total    = sum(len(b) for b in self._cache.values())
        requests = self._hit_count + self._miss_count
        return {
            "total_entries": total,
            "hit_count":     self._hit_count,
            "miss_count":    self._miss_count,
            "hit_rate":      round(self._hit_count / requests, 4)
                             if requests > 0 else 0.0,
            "bucket_sizes":  {c: len(b) for c, b in self._cache.items()}
        }

    # ── Threshold exploration ──────────────────────────────────────────────────

    def explore_threshold(
        self,
        query_pairs: list[tuple[str, str]],
        thresholds: list[float] = None
    ) -> dict:
        """
        Explore the impact of different τ values on cache behaviour.

        The brief explicitly asks: "The interesting question is not which
        value performs best, it is what each value reveals about the
        system's behaviour."

        Args:
            query_pairs: List of (query_a, query_b) pairs.
                         Each pair should be a paraphrase — semantically
                         equivalent but worded differently.
            thresholds:  List of τ values to test.

        Returns:
            Dict mapping τ → {hit_rate, hits, misses, behaviour_label}

        Example pairs to test:
            ("health risks of smoking", "dangers of cigarette smoking"),
            ("best programming language", "which coding language should I learn"),
            ("gun control laws", "firearms legislation"),
            ("space exploration missions", "NASA space programs"),
        """
        if thresholds is None:
            thresholds = [0.70, 0.75, 0.80, 0.85, 0.90, 0.92, 0.95, 0.99]

        print(f"\nThreshold exploration over {len(query_pairs)} query pairs:")
        print(f"{'τ':>6} | {'hit_rate':>10} | {'hits':>6} | {'misses':>7} | behaviour")
        print("-" * 65)

        results = {}
        for τ in thresholds:
            hits = 0
            for q_a, q_b in query_pairs:
                emb_a = self._embed(q_a)
                emb_b = self._embed(q_b)
                sim   = self._cosine_sim(emb_a, emb_b)
                if sim >= τ:
                    hits += 1

            n        = len(query_pairs)
            hit_rate = hits / n if n > 0 else 0.0
            label    = self._behaviour_label(τ)

            results[τ] = {
                "hit_rate":  round(hit_rate, 3),
                "hits":      hits,
                "misses":    n - hits,
                "behaviour": label
            }

            print(f"{τ:>6.2f} | {hit_rate:>10.1%} | {hits:>6} | "
                  f"{n - hits:>7} | {label}")

        return results

    @staticmethod
    def _behaviour_label(τ: float) -> str:
        """Human-readable description of what τ value means for system behaviour."""
        if τ >= 0.97: return "near-exact duplicates only — almost no hits"
        if τ >= 0.92: return "very close paraphrases — strict"
        if τ >= 0.88: return "clear paraphrases — recommended"
        if τ >= 0.82: return "related queries — false positives begin"
        if τ >= 0.76: return "loosely related — significant false positive risk"
        return "too aggressive — wrong results likely"