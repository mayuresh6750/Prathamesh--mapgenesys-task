"""
src/rag/embedder.py

Local embedding generation using BAAI/bge-small-en-v1.5.

MODEL CHOICE RATIONALE:
  BAAI/bge-small-en-v1.5 is chosen because:
  - Open-source, Apache 2.0 licensed (HuggingFace: BAAI/bge-small-en-v1.5)
  - ~130MB download, runs on CPU with no GPU required
  - Outperforms all-MiniLM-L6-v2 on MTEB retrieval benchmarks
  - Designed specifically for retrieval tasks (not just similarity)
  - BGE models require a query prefix for retrieval:
      For queries:   prepend "Represent this sentence for searching relevant passages: "
      For documents: no prefix needed
  This prefix is handled automatically inside encode_query() vs encode_documents().
  normalize_embeddings=True is used so cosine similarity reduces to a dot product,
  enabling efficient matrix multiplication for batch scoring.
"""

from __future__ import annotations

import numpy as np
import structlog
from numpy.typing import NDArray

logger = structlog.get_logger(__name__)

# BGE retrieval prefix — must be prepended to queries (not documents)
BGE_QUERY_PREFIX: str = "Represent this sentence for searching relevant passages: "

# Embedding dimension for bge-small-en-v1.5
EMBEDDING_DIM: int = 384

DEFAULT_MODEL: str = "BAAI/bge-small-en-v1.5"
DEFAULT_CACHE_DIR: str = "./.cache/embeddings"


class LocalEmbedder:
    """Fully local embedding generator using BAAI/bge-small-en-v1.5.

    Implements the Singleton pattern — only one model is loaded per process.
    Model is lazy-loaded on first encode call (not at construction time),
    so importing this module is cheap even if embeddings are never needed.

    Usage::

        embedder = LocalEmbedder()                   # returns singleton
        doc_vecs = embedder.encode_documents(texts)  # shape (N, 384)
        query_vec = embedder.encode_query(query)     # shape (384,)
    """

    # Singleton — only one model instance per process
    _instance: LocalEmbedder | None = None

    def __new__(
        cls,
        model_name: str = DEFAULT_MODEL,
        cache_dir: str = DEFAULT_CACHE_DIR,
    ) -> LocalEmbedder:
        """Return the existing singleton or create a new one."""
        if cls._instance is None:
            obj = super().__new__(cls)
            obj._initialized = False
            cls._instance = obj
        return cls._instance

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        cache_dir: str = DEFAULT_CACHE_DIR,
    ) -> None:
        """Initialise embedder config (model not loaded yet).

        Args:
            model_name: HuggingFace model identifier.
            cache_dir:  Local directory to cache the downloaded model weights.
        """
        if self._initialized:
            return  # Singleton: skip re-init
        self.model_name = model_name
        self.cache_dir = cache_dir
        self._model = None  # Lazy-loaded on first encode call
        self._initialized = True

    # ------------------------------------------------------------------
    # Lazy model loader
    # ------------------------------------------------------------------

    def _ensure_model(self) -> None:
        """Load the sentence-transformer model if not already loaded."""
        if self._model is not None:
            return
        from sentence_transformers import SentenceTransformer

        logger.info(
            "loading_embedding_model",
            model=self.model_name,
            note="First run: ~130MB download. Subsequent runs use disk cache.",
        )
        self._model = SentenceTransformer(
            self.model_name,
            cache_folder=self.cache_dir,
        )
        logger.info("embedding_model_loaded", model=self.model_name)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def encode_documents(self, texts: list[str]) -> NDArray[np.float32]:
        """Encode a batch of document chunks.

        No BGE prefix for documents — the model is trained to work without one
        for passages/documents.

        Args:
            texts: List of document chunk strings to encode.

        Returns:
            Float32 array of shape (N, 384) with L2-normalised embeddings.
        """
        self._ensure_model()
        if not texts:
            return np.zeros((0, EMBEDDING_DIM), dtype=np.float32)

        embeddings: NDArray[np.float32] = self._model.encode(
            texts,
            normalize_embeddings=True,  # L2-normalise → cosine = dot product
            show_progress_bar=len(texts) > 50,
            batch_size=32,
        )
        return embeddings.astype(np.float32)

    def encode_query(self, query: str) -> NDArray[np.float32]:
        """Encode a single search query with the BGE retrieval prefix.

        BGE models are fine-tuned with this specific prefix for queries, which
        significantly improves retrieval quality on MTEB benchmarks.

        Args:
            query: The search query string.

        Returns:
            Float32 array of shape (384,) with L2-normalised embedding.
        """
        self._ensure_model()
        prefixed = f"{BGE_QUERY_PREFIX}{query}"
        embedding: NDArray[np.float32] = self._model.encode(
            [prefixed],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embedding[0].astype(np.float32)

    def encode_single(self, text: str) -> NDArray[np.float32]:
        """Alias for encode_query — encodes a single text with the BGE prefix.

        Provided for backwards compatibility. Prefer encode_query() or
        encode_documents() depending on the semantic role of the text.

        Args:
            text: Single text string to encode.

        Returns:
            Float32 array of shape (384,).
        """
        return self.encode_query(text)

    @classmethod
    def reset_singleton(cls) -> None:
        """Reset the singleton — used ONLY in tests to force re-initialisation."""
        cls._instance = None
