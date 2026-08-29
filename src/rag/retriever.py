"""
src/rag/retriever.py

Hybrid retriever combining BM25 lexical search and semantic vector search
using Reciprocal Rank Fusion (RRF).

Retrieval pipeline:
  1. BM25 scoring on tokenized query → ranked list
  2. Cosine similarity (via dot product on normalised vectors) → ranked list
  3. RRF fusion: score(d) = Σ 1/(k + rank(d)) across both lists (k=60)
  4. Post-fusion metadata filtering (service, env, doc_type)
  5. Return top-K RetrievedDoc objects with all individual scores

RRF (k=60) is used because:
  - It is rank-based, not score-based, so BM25 and cosine scales don't need normalisation
  - k=60 is the standard value from the original RRF paper (Cormack et al., 2009)
  - Small k (e.g. 10) over-weights top-ranked docs; k=60 gives a smoother blend
  - Consistently outperforms linear score combination on retrieval benchmarks
"""

from __future__ import annotations

from typing import Any

import numpy as np
import structlog
from numpy.typing import NDArray
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

from src.rag.embedder import LocalEmbedder
from src.rag.indexer import Document, _tokenize

logger = structlog.get_logger(__name__)

# RRF constant from Cormack et al. (2009)
RRF_K: int = 60


# ---------------------------------------------------------------------------
# Output model
# ---------------------------------------------------------------------------


class RetrievedDoc(BaseModel):
    """A single retrieved document chunk with all retrieval scores.

    All three scores are always populated so callers can analyse why a
    document was ranked where it was. rank is 1-indexed (1 = best).
    """

    document: Document = Field(description="The retrieved document chunk.")
    bm25_score: float = Field(
        description="Raw BM25 score. Higher = better BM25 lexical match.",
    )
    semantic_score: float = Field(
        description="Cosine similarity score [0, 1]. Higher = better semantic match.",
    )
    rrf_score: float = Field(
        description="Reciprocal Rank Fusion score. Higher = better combined rank.",
    )
    rank: int = Field(description="Final rank after RRF fusion (1 = best match).")


# ---------------------------------------------------------------------------
# HybridRetriever
# ---------------------------------------------------------------------------


class HybridRetriever:
    """Hybrid BM25 + semantic retriever with RRF fusion.

    Usage::

        retriever = HybridRetriever(bm25, chroma_collection, docs, embedder, top_k=5)
        results = retriever.retrieve("database connection pool exhaustion")
        for r in results:
            print(r.rank, r.rrf_score, r.document.source_file)
    """

    def __init__(
        self,
        bm25: BM25Okapi,
        chroma_collection: Any,
        documents: list[Document],
        embedder: LocalEmbedder,
        top_k: int = 5,
    ) -> None:
        """Initialise the retriever.

        Args:
            bm25:             Pre-built BM25Okapi index.
            chroma_collection: ChromaDB collection.
            documents:        Parallel list of Document objects (len == N).
            embedder:         LocalEmbedder for encoding queries at retrieval time.
            top_k:            Number of documents to return.
        """
        self._bm25 = bm25
        self._chroma_collection = chroma_collection
        self._documents = documents
        self._embedder = embedder
        self._top_k = top_k
        self._n = len(documents)
        self._log = logger.bind(top_k=top_k, n_docs=self._n)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        metadata_filters: dict[str, Any] | None = None,
    ) -> list[RetrievedDoc]:
        """Run hybrid retrieval and return the top-K most relevant documents.

        Pipeline:
          1. BM25 → ranked list (all N documents)
          2. Semantic → ranked list (all N documents)
          3. RRF fusion → fused score for all documents in both lists
          4. Sort by RRF score descending
          5. Apply metadata filters
          6. Return top_k results with all scores populated

        Args:
            query:            Search query string.
            metadata_filters: Optional dict of metadata key→value pairs for
                              post-fusion filtering. Supported keys:
                              'service' (checks services list), 'env', 'doc_type'.

        Returns:
            List of RetrievedDoc, ranked by RRF score. May be shorter than top_k
            if filters eliminate results.
        """
        # ── BM25 ranking ──────────────────────────────────────────────
        tokenized_query = _tokenize(query)
        bm25_scores: NDArray[np.float32] = self._bm25.get_scores(tokenized_query)
        bm25_ranked = _score_array_to_ranks(bm25_scores)  # dict: idx → rank

        # ── Semantic ranking ──────────────────────────────────────────
        query_vec: NDArray[np.float32] = self._embedder.encode_query(query)
        
        results = self._chroma_collection.query(
            query_embeddings=[query_vec.tolist()],
            n_results=self._n,
            include=["distances"]
        )
        
        ids = results["ids"][0]
        distances = results["distances"][0]
        id_to_idx = {doc.chunk_id: idx for idx, doc in enumerate(self._documents)}
        
        semantic_ranked = {}
        semantic_scores = np.zeros(self._n, dtype=np.float32)
        
        for rank, (chunk_id, dist) in enumerate(zip(ids, distances), start=1):
            if chunk_id in id_to_idx:
                idx = id_to_idx[chunk_id]
                semantic_ranked[idx] = rank
                # L2 distance squared on L2-normalized vectors is 2 - 2*cos
                # So cosine = 1 - dist/2
                semantic_scores[idx] = 1.0 - (dist / 2.0)

        # ── RRF fusion ────────────────────────────────────────────────
        all_indices = set(range(self._n))
        rrf_scores: dict[int, float] = _rrf_fusion(
            bm25_ranked, semantic_ranked, all_indices, k=RRF_K
        )

        # Sort by RRF score descending
        sorted_indices = sorted(rrf_scores, key=lambda i: rrf_scores[i], reverse=True)

        # Build RetrievedDoc objects
        retrieved: list[RetrievedDoc] = []
        for rank, idx in enumerate(sorted_indices, start=1):
            doc = self._documents[idx]
            retrieved.append(
                RetrievedDoc(
                    document=doc,
                    bm25_score=float(bm25_scores[idx]),
                    semantic_score=float(semantic_scores[idx]),
                    rrf_score=rrf_scores[idx],
                    rank=rank,
                )
            )

        # ── Metadata filtering (post-fusion) ─────────────────────────
        if metadata_filters:
            retrieved = _apply_metadata_filter(retrieved, metadata_filters)
            # Re-number ranks after filtering
            for new_rank, item in enumerate(retrieved, start=1):
                item.rank = new_rank

        top_results = retrieved[: self._top_k]

        self._log.debug(
            "retrieval_complete",
            query_preview=query[:80],
            n_before_filter=len(retrieved),
            n_returned=len(top_results),
        )

        return top_results


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _score_array_to_ranks(scores: NDArray[np.float32]) -> dict[int, int]:
    """Convert a score array to a rank dict (1-indexed, 1 = best).

    Only assigns ranks to documents with score > 0 to avoid giving
    unmatched BM25 documents an artificially high rank in fusion.

    Args:
        scores: Score array of length N.

    Returns:
        Dict mapping document index → rank (1 = best).
    """
    # Sort indices by score descending
    sorted_idx = np.argsort(scores)[::-1]
    ranks: dict[int, int] = {}
    rank = 1
    for idx in sorted_idx:
        if scores[idx] > 0:
            ranks[int(idx)] = rank
            rank += 1
    return ranks


def _rrf_fusion(
    bm25_ranks: dict[int, int],
    semantic_ranks: dict[int, int],
    all_indices: set[int],
    k: int = RRF_K,
) -> dict[int, float]:
    """Compute Reciprocal Rank Fusion score for all candidate documents.

    RRF formula: score(d) = Σ 1 / (k + rank(d, list_i)) for each list i.
    Documents not ranked in a list contribute 0 for that list.

    Args:
        bm25_ranks:     Dict of doc_idx → BM25 rank.
        semantic_ranks: Dict of doc_idx → semantic rank.
        all_indices:    Set of all candidate document indices.
        k:              RRF constant (typically 60).

    Returns:
        Dict of doc_idx → RRF score (higher is better).
    """
    scores: dict[int, float] = {}
    candidates = set(bm25_ranks.keys()) | set(semantic_ranks.keys())

    for idx in candidates:
        score = 0.0
        if idx in bm25_ranks:
            score += 1.0 / (k + bm25_ranks[idx])
        if idx in semantic_ranks:
            score += 1.0 / (k + semantic_ranks[idx])
        scores[idx] = score

    return scores


def _apply_metadata_filter(
    docs: list[RetrievedDoc],
    filters: dict[str, Any],
) -> list[RetrievedDoc]:
    """Post-fusion metadata filter.

    Supported filter keys:
      'service'  — checks if value is in doc.metadata['services'] (list)
      'env'      — exact match on doc.metadata['env']
      'doc_type' — exact match on doc.metadata['doc_type']

    Args:
        docs:    Ranked list of RetrievedDoc objects.
        filters: Key→value filter dict.

    Returns:
        Filtered list, preserving original relative order.
    """
    result: list[RetrievedDoc] = []
    for item in docs:
        meta = item.document.metadata
        match = True
        for key, val in filters.items():
            if key == "service":
                # meta['services'] in ChromaDB is a comma-separated string
                svc_list = meta.get("services", "")
                if isinstance(svc_list, str):
                    svc_list = [s.strip() for s in svc_list.split(",") if s.strip()]
                if val not in svc_list:
                    match = False
                    break
            else:
                if meta.get(key) != val:
                    match = False
                    break
        if match:
            result.append(item)
    return result
