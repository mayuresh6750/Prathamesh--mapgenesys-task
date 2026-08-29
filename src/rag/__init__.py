"""
src/rag/__init__.py

RAG (Retrieval-Augmented Generation) sub-package.

Exports:
  LocalEmbedder       — BGE-small local embedding model (lazy-loaded)
  KnowledgeIndexer    — Chunks documents and builds BM25 + embedding indexes
  Document            — Pydantic model for an indexed chunk
  HybridRetriever     — BM25 + semantic + RRF fusion retriever
  RetrievedDoc        — Pydantic model for a retrieval result
  ServiceKnowledgeGraph — NetworkX-based service dependency graph
  BlastRadiusReport   — Pydantic model for blast radius analysis
  build_rag_pipeline  — Factory: index + retriever in one call
"""

from src.rag.embedder import LocalEmbedder
from src.rag.indexer import Document, KnowledgeIndexer
from src.rag.knowledge_graph import BlastRadiusReport, ServiceKnowledgeGraph
from src.rag.retriever import HybridRetriever, RetrievedDoc


def build_rag_pipeline(
    data_dir: str,
    top_k: int = 5,
    embedder: LocalEmbedder | None = None,
) -> tuple[HybridRetriever, ServiceKnowledgeGraph]:
    """Build the complete RAG pipeline in one call.

    Constructs the knowledge index (BM25 + embeddings) and the knowledge
    graph from the data directory, then wires them into a HybridRetriever.

    Args:
        data_dir: Path to the project data/ directory.
        top_k:    Number of results to return per retrieve() call.
        embedder: Optional pre-constructed LocalEmbedder (uses singleton if None).

    Returns:
        (retriever, knowledge_graph) — both fully initialised.
    """
    if embedder is None:
        embedder = LocalEmbedder()

    indexer = KnowledgeIndexer(data_dir=data_dir, embedder=embedder)
    bm25, emb_matrix, documents = indexer.build()

    retriever = HybridRetriever(
        bm25=bm25,
        embedding_matrix=emb_matrix,
        documents=documents,
        embedder=embedder,
        top_k=top_k,
    )

    knowledge_graph = ServiceKnowledgeGraph.build_from_files(data_dir)

    return retriever, knowledge_graph


__all__ = [
    "LocalEmbedder",
    "KnowledgeIndexer",
    "Document",
    "HybridRetriever",
    "RetrievedDoc",
    "ServiceKnowledgeGraph",
    "BlastRadiusReport",
    "build_rag_pipeline",
]
