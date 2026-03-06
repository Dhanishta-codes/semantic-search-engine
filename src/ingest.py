"""
ingest.py — Part 1: Corpus Preparation, Embedding & Vector Store
=================================================================

WHAT THIS MODULE DOES:
    1. Loads the 20 Newsgroups dataset
    2. Cleans it deliberately (not aggressively — explained below)
    3. Embeds each document into a dense vector
    4. Persists vectors + metadata into ChromaDB

DESIGN PHILOSOPHY:
    Every cleaning and modelling decision here is made with the downstream
    system in mind. This isn't a standalone preprocessing job — it feeds
    directly into fuzzy clustering (Part 2) and a semantic cache (Part 3).
    Choices that seem fine in isolation can break those layers silently.
    Each decision below reflects that awareness.
"""

import re
import os
import json
import numpy as np
from tqdm import tqdm
from sklearn.datasets import fetch_20newsgroups
from sentence_transformers import SentenceTransformer
import chromadb

# ==============================================================================
# CONFIGURATION
# ==============================================================================

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
CHROMA_PATH      = "./chroma_db"
COLLECTION_NAME  = "newsgroups"
BATCH_SIZE       = 128
MIN_DOC_CHARS    = 100

# ==============================================================================
# SECTION 1: WHY THIS EMBEDDING MODEL?
# ==============================================================================
#
# Three realistic options were considered:
#
#   (a) all-MiniLM-L6-v2   — 384-dim, fast CPU inference (~1500 docs/min)
#   (b) all-mpnet-base-v2  — 768-dim, 3x slower, marginally better quality
#   (c) OpenAI embeddings  — 1536-dim, best quality, but requires API key + cost
#
# CHOSEN: all-MiniLM-L6-v2
#
# Reason 1 — Downstream clustering (Part 2):
#   Fuzzy C-Means on 768-dim or 1536-dim vectors suffers severely from the
#   "curse of dimensionality" — in high-dimensional spaces, distances between
#   points converge, making cluster boundaries meaningless. 384-dim is already
#   high enough that we'll need PCA before clustering. 768-dim makes this worse.
#
# Reason 2 — Downstream cache (Part 3):
#   The cache computes cosine similarity at query time. 384-dim dot products
#   are ~4x faster than 1536-dim. At scale, this matters per request.
#
# Reason 3 — No GPU, no API key required.
#   This system must run on a standard laptop. MiniLM was specifically
#   distilled for fast CPU inference without sacrificing semantic quality
#   for the type of short-to-medium texts found in this corpus.
#
# Why not mpnet? The quality difference (~1-2% on SBERT benchmarks) does not
# justify 3x slower embedding time when processing ~18,000 documents locally.

# ==============================================================================
# SECTION 2: WHY CHROMADB AS THE VECTOR STORE?
# ==============================================================================
#
# Alternatives considered:
#
#   (a) FAISS     — extremely fast ANN search, but no metadata filtering,
#                   no persistence without manual serialisation, no Python-native
#                   document store. Ruled out because Part 3 needs cluster-filtered
#                   lookup — FAISS can't filter on metadata natively.
#
#   (b) Pinecone  — fully managed, excellent filtering. Ruled out because it
#                   requires a cloud account, has a free tier limit, and adds
#                   network latency to every query. Wrong fit for a local system.
#
#   (c) Weaviate  — powerful but requires a running Docker container as a
#                   separate service. Overkill for a single-machine setup.
#
# CHOSEN: ChromaDB
#
# Reason 1 — Metadata filtering:
#   When a query comes in (Part 3), we want to search only within a specific
#   cluster's documents rather than the entire corpus. ChromaDB supports
#   `where={"cluster": 3}` style filtering natively. This is the key feature
#   that makes the cluster-aware cache efficient.
#
# Reason 2 — Local persistence:
#   PersistentClient writes to disk. On restart, all embeddings are available
#   immediately — no re-embedding required. Important for development iteration.
#
# Reason 3 — Zero infrastructure:
#   No separate server process, no Docker dependency. `pip install chromadb`
#   and it works. Correct fit for a self-contained local system.

# ==============================================================================
# SECTION 3: CLEANING STRATEGY — WHAT TO KEEP, WHAT TO DISCARD
# ==============================================================================
#
# The 20 Newsgroups dataset has three well-known categories of noise:
#
# [A] HEADERS — Lines like "From: user@domain.com", "Subject: Re: guns",
#     "Organization: MIT", "Lines: 42", etc.
#
#     WHY REMOVE: Headers directly encode the category label. A post in
#     talk.politics.guns will have "Newsgroups: talk.politics.guns" in its
#     header. If embeddings see this, the entire downstream system is cheating
#     — the clusters and search results would be driven by metadata, not actual
#     semantic content. sklearn's `remove=('headers',)` handles most of this,
#     but residual lines still slip through. The regex below catches those.
#
# [B] QUOTED REPLIES — Lines starting with ">" (email-style quoting)
#
#     WHY REMOVE: A quoted reply is someone else's words embedded in this post.
#     It dilutes the semantic fingerprint of the actual author's content.
#     Two posts replying to the same thread would embed more similarly to each
#     other than their actual content warrants — purely because of shared quotes.
#     This would corrupt both the clustering output and the cache similarity scores.
#
# [C] FOOTERS — Signatures, disclaimers, "-- \nJohn Smith, MIT"
#
#     WHY REMOVE: Pure noise. A signature appearing in 50 different posts in
#     different categories would create a spurious similarity between them.
#
# [D] VERY SHORT DOCUMENTS — Under MIN_DOC_CHARS characters after cleaning
#
#     WHY REMOVE: After stripping headers/quotes/footers, some posts collapse
#     to almost nothing — "Thanks!" or "I agree." etc. These are not semantically
#     meaningful units. Embedding them produces near-zero-information vectors
#     that pollute cluster centroids and create false cache hits.
#
# WHAT WE DELIBERATELY KEEP:
#   - All substantive body text, even if it contains mild formatting artefacts
#   - Posts with technical jargon — this is signal, not noise
#   - Posts with numbers, dates, proper nouns — all semantically meaningful
#   - We do NOT stem, lemmatize, or lowercase — sentence-transformers handles
#     subword tokenisation internally; aggressive text normalisation at this
#     stage would destroy nuance that the model can use.


def clean_document(text: str) -> str:
    """
    Apply the cleaning strategy described above.

    Conservative by design: we remove only what we can justify hurts downstream
    quality. We do not lowercase, stem, or aggressively strip punctuation —
    the embedding model handles linguistic variation internally. Over-cleaning
    can destroy semantic signal just as surely as leaving noise in.
    """

    # Remove email addresses — no semantic value, just noise
    # e.g. "user123@mit.edu" tells us nothing about the post's topic
    text = re.sub(r'\S+@\S+\.\S+', '', text)

    # Remove URLs — same reasoning as emails
    text = re.sub(r'http\S+|www\.\S+|ftp\.\S+', '', text)

    # Remove residual header-style lines that sklearn's `remove` may have missed
    # Pattern: line starts with a known header keyword followed by a colon
    # We deliberately match only known headers — not all "word: value" patterns,
    # which could accidentally remove legitimate content like "Note: this is..."
    header_pattern = (
        r'^(From|Subject|Lines|Organization|Nntp-Posting-Host|Reply-To|'
        r'Distribution|Keywords|Summary|Expires|Followup-To|Message-ID|'
        r'Xref|Path|Date|Newsgroups|X-Newsreader|In-Reply-To|References|'
        r'Mime-Version|Content-Type|Content-Transfer-Encoding):.*$'
    )
    text = re.sub(header_pattern, '', text, flags=re.MULTILINE | re.IGNORECASE)

    # Remove quoted reply lines (lines starting with one or more ">" characters)
    # Rationale explained in Section 3[B] above
    text = re.sub(r'^>+.*$', '', text, flags=re.MULTILINE)

    # Remove signature blocks — commonly delimited by "-- " on its own line
    # Everything after a standalone "-- " is almost certainly a signature
    text = re.sub(r'\n--\s*\n.*', '', text, flags=re.DOTALL)

    # Collapse multiple blank lines into one — cosmetic, prevents padding issues
    text = re.sub(r'\n{3,}', '\n\n', text)

    # Collapse multiple spaces into one
    text = re.sub(r'[ \t]+', ' ', text)

    return text.strip()


def load_corpus() -> list[dict]:
    """
    Load the 20 Newsgroups dataset and apply the cleaning pipeline.

    We use sklearn's built-in loader rather than the raw UCI download because:
    - It provides the `remove` parameter which handles the bulk of header/footer
      stripping at the source level, before we even see the text
    - It gives us clean category labels as integers + name strings
    - It's reproducible — same shuffle seed = same order every run
    - The UCI raw files require manual parsing of MIME-style headers

    subset='all' — we use the full dataset (train + test combined) because
    we're building an unsupervised search index, not a classifier. The
    train/test split is irrelevant here. More data = better cluster coverage.
    """
    print("Loading 20 Newsgroups corpus via sklearn...")

    # remove=('headers','footers','quotes') is sklearn's built-in cleaner.
    # This handles the most obvious noise. Our clean_document() function
    # then catches what slips through.
    raw = fetch_20newsgroups(
        subset='all',
        remove=('headers', 'footers', 'quotes'),
        shuffle=True,
        random_state=42
    )

    print(f"Raw corpus: {len(raw.data)} documents across {len(raw.target_names)} categories")

    docs = []
    dropped_short = 0
    dropped_empty = 0

    for idx, (text, label_int) in enumerate(zip(raw.data, raw.target)):
        cleaned = clean_document(text)

        # Drop empty documents (nothing survived cleaning)
        if not cleaned:
            dropped_empty += 1
            continue

        # Drop documents too short to embed meaningfully
        # MIN_DOC_CHARS=100: at this length, the model has enough context to
        # produce a vector that reflects actual semantic content. Below this,
        # vectors cluster more by structural similarity (short text patterns)
        # than by topic — which corrupts both FCM and the cache.
        if len(cleaned) < MIN_DOC_CHARS:
            dropped_short += 1
            continue

        docs.append({
            "doc_id":   f"doc_{idx:05d}",   # zero-padded for consistent sorting
            "text":     cleaned,
            "category": raw.target_names[label_int],
            "label":    int(label_int),
            "orig_idx": idx
        })

    print(f"After cleaning:")
    print(f"  Retained : {len(docs)} documents")
    print(f"  Dropped  : {dropped_short} too short, {dropped_empty} empty")

    return docs


# ==============================================================================
# EMBEDDING
# ==============================================================================

def embed_corpus(docs: list[dict]) -> np.ndarray:
    """
    Embed all documents using all-MiniLM-L6-v2.

    normalize_embeddings=True:
        L2-normalises every vector so that cosine similarity = dot product.
        This is critical for two downstream uses:
        1. ChromaDB uses cosine distance — normalised vectors make this exact
        2. The semantic cache computes cosine similarity via dot product at
           query time — this is only valid if vectors are pre-normalised.
           Without normalisation, we'd need to divide by magnitudes on every
           cache lookup, adding latency.

    batch_size=128:
        Chosen for ~8GB RAM laptops. Larger batches are faster but risk OOM.
        128 gives a good throughput/memory balance on CPU-only hardware.
    """
    print(f"\nLoading embedding model: {EMBED_MODEL_NAME}")
    print("(First run will download ~90MB model weights — subsequent runs use cache)")
    model = SentenceTransformer(EMBED_MODEL_NAME)

    texts = [d["text"] for d in docs]
    print(f"Embedding {len(texts)} documents...")

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True
    )

    print(f"Embedding complete. Shape: {embeddings.shape}")  # (N, 384)
    return embeddings, model


# ==============================================================================
# VECTOR STORE
# ==============================================================================

def build_vector_store(docs: list[dict], embeddings: np.ndarray):
    """
    Persist embeddings and metadata into ChromaDB.

    hnsw:space = "cosine":
        Tells ChromaDB to use cosine distance for its HNSW index.
        This must match how we normalised the embeddings — if we used
        dot product normalisation but cosine distance, results would be
        inconsistent. Both using cosine = consistent nearest-neighbour results.

    Metadata stored per document:
        - category: the newsgroup label (e.g. "sci.med")
        - label: integer version of category (0-19)
        - orig_idx: position in the original raw dataset

        We do NOT store cluster assignments here yet — those are computed
        in Part 2 and will be upserted back into this collection so that
        Part 3 can do cluster-filtered cache lookups.

    Batch insertion (500/call):
        ChromaDB has an internal batch size limit. Inserting in chunks of 500
        avoids hitting it while keeping memory usage flat.
    """
    print(f"\nInitialising ChromaDB at: {CHROMA_PATH}")
    os.makedirs(CHROMA_PATH, exist_ok=True)

    client = chromadb.PersistentClient(path=CHROMA_PATH)

    # Drop existing collection to ensure a clean, reproducible run
    # In production you'd version collections instead of dropping them
    try:
        client.delete_collection(COLLECTION_NAME)
        print(f"Dropped existing collection '{COLLECTION_NAME}'")
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    print(f"Inserting {len(docs)} documents into ChromaDB...")
    insert_batch_size = 500

    for i in tqdm(range(0, len(docs), insert_batch_size), desc="Indexing"):
        batch_docs = docs[i : i + insert_batch_size]
        batch_embs = embeddings[i : i + insert_batch_size].tolist()

        collection.add(
            ids        = [d["doc_id"]   for d in batch_docs],
            embeddings = batch_embs,
            documents  = [d["text"]     for d in batch_docs],
            metadatas  = [{
                "category": d["category"],
                "label":    d["label"],
                "orig_idx": d["orig_idx"]
            } for d in batch_docs]
        )

    print(f"Vector store ready. Total indexed: {collection.count()} documents")
    return collection


# ==============================================================================
# PERSISTENCE — save embeddings for Part 2
# ==============================================================================

def save_embeddings(docs: list[dict], embeddings: np.ndarray):
    """
    Save embeddings and metadata to disk for the clustering step (Part 2).

    Why save separately if ChromaDB already has them?
    ChromaDB's retrieval API isn't designed for bulk matrix extraction —
    getting all 18k embeddings out at once via .get() is slow and memory-
    inefficient. For FCM clustering we need the full matrix in RAM as a
    numpy array. Saving it once here avoids re-extracting from ChromaDB.
    """
    os.makedirs("./embeddings", exist_ok=True)

    np.save("./embeddings/corpus_embeddings.npy", embeddings)
    np.save("./embeddings/corpus_labels.npy",
            np.array([d["label"] for d in docs]))

    # Save metadata without text (keep file size manageable)
    metadata_slim = [{k: v for k, v in d.items() if k != "text"} for d in docs]
    with open("./embeddings/corpus_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata_slim, f, indent=2)

    # Save texts separately — needed for cluster analysis in Part 2
    with open("./embeddings/corpus_texts.json", "w", encoding="utf-8") as f:
        json.dump([d["text"] for d in docs], f, ensure_ascii=False)

    print(f"\nSaved to ./embeddings/:")
    print(f"  corpus_embeddings.npy  — shape {embeddings.shape}")
    print(f"  corpus_labels.npy      — shape ({len(docs)},)")
    print(f"  corpus_metadata.json   — {len(metadata_slim)} entries")
    print(f"  corpus_texts.json      — {len(docs)} texts")


# ==============================================================================
# PIPELINE ENTRY POINT
# ==============================================================================

def run():
    print("=" * 60)
    print("PART 1: Embedding & Vector Database Setup")
    print("=" * 60)

    docs = load_corpus()
    embeddings, model = embed_corpus(docs)
    save_embeddings(docs, embeddings)
    build_vector_store(docs, embeddings)

    print("\n" + "=" * 60)
    print("Part 1 complete.")
    print("Next: run  src/cluster.py  for Part 2")
    print("=" * 60)

    return docs, embeddings, model


if __name__ == "__main__":
    run()