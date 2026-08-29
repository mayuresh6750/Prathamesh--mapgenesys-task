"""
src/rag/indexer.py

Document chunking, BM25 index construction, and embedding matrix building.

Reads all source documents (runbooks + infra_metadata JSON files), chunks them
into overlapping windows, builds a BM25Okapi index for lexical search, and
generates an embedding matrix for semantic search.

Design decisions:
  - 300-word chunks, 50-word overlap: balances context preservation with
    embedding quality (BGE-small best range is 128–512 tokens).
  - Separate text extraction per doc_type (runbooks → raw Markdown,
    JSON files → human-readable text conversion) to maximise BM25 signal.
  - BM25 and embeddings are built from the SAME tokenized corpus for consistency.
  - Pickle-based persistence: load_index() returns in ~50ms vs rebuild (~10s).
"""

from __future__ import annotations

import json
import pickle
import re
from pathlib import Path
from typing import Any
import chromadb

import numpy as np
import structlog
from numpy.typing import NDArray
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

from src.rag.embedder import LocalEmbedder

logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CHUNK_SIZE: int = 300  # words per chunk
CHUNK_OVERLAP: int = 50  # overlapping words between adjacent chunks

# Known service names for metadata tagging
KNOWN_SERVICES: list[str] = [
    "payment-service",
    "auth-service",
    "db-proxy",
    "api-gateway",
    "kafka",
]

# File → service tags (for runbook metadata)
_RUNBOOK_SERVICE_MAP: dict[str, list[str]] = {
    "db-connection-pool-reset": ["db-proxy", "payment-service", "auth-service"],
    "payment-service-restart": ["payment-service"],
    "circuit-breaker-open": ["payment-service", "auth-service", "api-gateway"],
    "scale-out-procedure": ["payment-service", "auth-service"],
}


# ---------------------------------------------------------------------------
# Document model
# ---------------------------------------------------------------------------


class Document(BaseModel):
    """A single indexed chunk with its source and metadata.

    chunk_id is globally unique: "<relative_source_path>:chunk_<N>".
    metadata is used by HybridRetriever for post-fusion filtering.
    """

    text: str = Field(description="The chunk text as indexed.")
    source_file: str = Field(description="Relative path to the source file.")
    chunk_id: str = Field(description="Unique chunk identifier: '<source>:chunk_<N>'.")
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Structured metadata for filtering. Standard keys: "
            "'services' (list[str]), 'env' (str), 'doc_type' (str)."
        ),
    )


# ---------------------------------------------------------------------------
# Text extraction helpers
# ---------------------------------------------------------------------------


def _tokenize(text: str) -> list[str]:
    """Simple, reproducible tokenizer for BM25.

    Lowercases, removes punctuation (preserving hyphens for service names
    like 'db-proxy'), and splits on whitespace.

    Args:
        text: Raw text to tokenize.

    Returns:
        List of lowercase tokens.
    """
    text = text.lower()
    # Keep hyphens (service names), remove other punctuation
    text = re.sub(r"[^\w\s\-]", " ", text)
    return text.split()


def _chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping word-count-based chunks.

    Args:
        text:       Input text to chunk.
        chunk_size: Maximum words per chunk.
        overlap:    Number of overlapping words between adjacent chunks.

    Returns:
        List of chunk strings.
    """
    words = text.split()
    if not words:
        return []

    chunks: list[str] = []
    stride = chunk_size - overlap
    start = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start += stride

    return chunks


def _extract_services_from_stem(stem: str) -> list[str]:
    """Infer related service names from a file stem.

    Args:
        stem: Filename without extension (e.g. 'db-connection-pool-reset').

    Returns:
        List of known service names found in the stem or the _RUNBOOK_SERVICE_MAP.
    """
    # Exact map lookup first
    for key, services in _RUNBOOK_SERVICE_MAP.items():
        if key in stem:
            return services
    # Fallback: check if any known service name appears in the stem
    return [svc for svc in KNOWN_SERVICES if svc in stem]


def _json_to_text(data: dict, stem: str) -> str:
    """Convert a structured JSON metadata file into human-readable text.

    Produces text that is meaningful for both BM25 keyword matching and
    semantic embedding rather than raw JSON with braces and quotes.

    Args:
        data: Parsed JSON dict.
        stem: File stem (used to infer content type).

    Returns:
        Multi-line human-readable string.
    """
    lines: list[str] = []

    if "services" in data:
        # services.json
        for svc in data.get("services", []):
            name = svc.get("name", "")
            lang = svc.get("language", "")
            tier = svc.get("tier", "")
            desc = svc.get("description", "")
            deps = ", ".join(svc.get("dependencies", []))
            replicas = svc.get("replicas", "?")
            lines.append(
                f"Service {name} is a {tier}-tier {lang} service. "
                f"{desc} "
                f"It runs {replicas} replicas and depends on: {deps}."
            )
            conns = svc.get("db_connections_per_pod")
            if conns:
                lines.append(f"{name} uses {conns} database connections per pod.")

    elif "edges" in data and "blast_radius_rules" in data:
        # dependency_graph.json
        lines.append("Service dependency graph:")
        for edge in data.get("edges", []):
            src = edge.get("from", "")
            tgt = edge.get("to", "")
            etype = edge.get("type", "depends_on")
            lines.append(f"{src} {etype} {tgt}")
        lines.append("")
        lines.append("Blast radius rules:")
        for svc, rule in data.get("blast_radius_rules", {}).items():
            if not isinstance(rule, dict):
                continue  # skip top-level string fields like "description"
            affected = ", ".join(rule.get("directly_affected", []))
            total = rule.get("total_blast_radius", 0)
            note = rule.get("note", "")
            lines.append(
                f"If {svc} fails, it directly affects: {affected}. "
                f"Total blast radius: {total} services. {note}"
            )

    elif "owners" in data or any("email" in str(v) for v in data.values()):
        # owners.json
        lines.append("Service ownership:")
        for key, val in data.items():
            if isinstance(val, dict):
                email = val.get("email", val.get("oncall", ""))
                team = val.get("team", "")
                lines.append(f"{key} is owned by the {team} team. On-call: {email}.")
            else:
                lines.append(f"{key}: {val}")

    else:
        # Generic fallback: pretty-print JSON
        lines.append(json.dumps(data, indent=2))

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# KnowledgeIndexer
# ---------------------------------------------------------------------------


class KnowledgeIndexer:
    """Builds and persists the BM25 + embedding indexes for the RAG pipeline.

    Usage::

        embedder = LocalEmbedder()
        indexer = KnowledgeIndexer(data_dir="data/", embedder=embedder)
        bm25, emb_matrix, docs = indexer.build()
        indexer.save_index(".cache/index.pkl")

        # On subsequent runs:
        bm25, emb_matrix, docs = KnowledgeIndexer.load_index(".cache/index.pkl")
    """

    def __init__(self, data_dir: str, embedder: LocalEmbedder) -> None:
        """Initialise indexer.

        Args:
            data_dir: Absolute or relative path to the data/ directory.
            embedder: Configured LocalEmbedder instance.
        """
        self._data_dir = Path(data_dir).resolve()
        self._embedder = embedder
        self._log = logger.bind(data_dir=str(self._data_dir))

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------

    def build(self) -> tuple[BM25Okapi, Any, list[Document]]:
        """Scan data files, chunk, index with BM25 and build embedding matrix.

        Scans:
          - data/runbooks/*.md
          - data/infra_metadata/*.json

        Returns:
            (bm25_index, chroma_collection, documents)
            - bm25_index:       BM25Okapi built from tokenized chunks
            - chroma_collection: ChromaDB collection populated with vectors
            - documents:        Parallel list of Document objects (len == N)
        """
        documents: list[Document] = []

        # --- Walk runbooks ---
        runbooks_dir = self._data_dir / "runbooks"
        for md_file in sorted(runbooks_dir.glob("*.md")):
            raw_text = md_file.read_text(encoding="utf-8")
            stem = md_file.stem
            source_rel = f"data/runbooks/{md_file.name}"
            services = _extract_services_from_stem(stem)
            chunks = _chunk_text(raw_text)
            for i, chunk in enumerate(chunks):
                documents.append(
                    Document(
                        text=chunk,
                        source_file=source_rel,
                        chunk_id=f"{source_rel}:chunk_{i}",
                        metadata={
                            "doc_type": "runbook",
                            "services": services,
                            "env": "production",
                        },
                    )
                )

        # --- Walk infra metadata ---
        infra_dir = self._data_dir / "infra_metadata"
        for json_file in sorted(infra_dir.glob("*.json")):
            raw_data = json.loads(json_file.read_text(encoding="utf-8"))
            readable_text = _json_to_text(raw_data, json_file.stem)
            source_rel = f"data/infra_metadata/{json_file.name}"
            chunks = _chunk_text(readable_text)
            for i, chunk in enumerate(chunks):
                documents.append(
                    Document(
                        text=chunk,
                        source_file=source_rel,
                        chunk_id=f"{source_rel}:chunk_{i}",
                        metadata={
                            "doc_type": _infer_doc_type(json_file.stem),
                            "services": KNOWN_SERVICES,  # all services mentioned
                            "env": "production",
                        },
                    )
                )

        self._log.info(
            "indexer_build_complete",
            total_chunks=len(documents),
        )

        if not documents:
            raise RuntimeError(
                f"No documents found in {self._data_dir}. "
                "Ensure data/runbooks/ and data/infra_metadata/ are populated."
            )

        # --- BM25 index ---
        tokenized_corpus = [_tokenize(doc.text) for doc in documents]
        bm25 = BM25Okapi(tokenized_corpus)

        # --- Embedding matrix (ChromaDB) ---
        self._log.info("building_embedding_matrix", n_chunks=len(documents))
        texts = [doc.text for doc in documents]
        embedding_matrix = self._embedder.encode_documents(texts)
        
        # Initialise ChromaDB Persistent Client
        chroma_dir = self._data_dir / ".chroma"
        chroma_client = chromadb.PersistentClient(path=str(chroma_dir))
        
        # Reset collection if exists to avoid duplication
        try:
            chroma_client.delete_collection("knowledge")
        except Exception:
            pass
            
        collection = chroma_client.create_collection("knowledge")
        
        # Convert lists to valid ChromaDB inputs
        # ChromaDB metadata values must be strings, ints, floats, or bools
        clean_metadatas = []
        for doc in documents:
            meta = doc.metadata.copy()
            if "services" in meta and isinstance(meta["services"], list):
                meta["services"] = ",".join(meta["services"])
            clean_metadatas.append(meta)

        collection.add(
            ids=[doc.chunk_id for doc in documents],
            embeddings=embedding_matrix.tolist(),
            documents=[doc.text for doc in documents],
            metadatas=clean_metadatas,
        )

        self._log.info(
            "index_built",
            n_chunks=len(documents),
            chroma_dir=str(chroma_dir),
        )

        return bm25, collection, documents

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save_index(
        self,
        path: str,
        bm25: BM25Okapi,
        chroma_collection: Any,
        documents: list[Document],
    ) -> None:
        """Pickle the complete index to disk for fast subsequent loads.

        Args:
            path:             Output file path (e.g. '.cache/index.pkl').
            bm25:             BM25Okapi index.
            chroma_collection: ChromaDB collection (state is already saved via PersistentClient).
            documents:        List of Document objects.
        """
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("wb") as f:
            pickle.dump(
                {
                    "bm25": bm25,
                    "chroma_dir": str(self._data_dir / ".chroma"),
                    "documents": [doc.model_dump() for doc in documents],
                },
                f,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        logger.info("index_saved", path=str(out_path))

    @staticmethod
    def load_index(
        path: str,
    ) -> tuple[BM25Okapi, Any, list[Document]]:
        """Load a previously saved index from disk.

        Args:
            path: Path to the .pkl index file.

        Returns:
            (bm25_index, embedding_matrix, documents)

        Raises:
            FileNotFoundError: If the index file does not exist.
        """
        in_path = Path(path)
        if not in_path.exists():
            raise FileNotFoundError(
                f"Index file not found: {in_path}. "
                "Run KnowledgeIndexer.build() and save_index() first."
            )
        with in_path.open("rb") as f:
            data = pickle.load(f)

        documents = [Document(**d) for d in data["documents"]]
        
        import chromadb
        chroma_client = chromadb.PersistentClient(path=data["chroma_dir"])
        collection = chroma_client.get_collection("knowledge")
        
        logger.info("index_loaded", path=str(in_path), n_chunks=len(documents))
        return data["bm25"], collection, documents


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _infer_doc_type(stem: str) -> str:
    """Map a JSON file stem to a doc_type string."""
    mapping = {
        "services": "service_config",
        "dependency_graph": "dependency_graph",
        "owners": "owners",
    }
    return mapping.get(stem, "metadata")
