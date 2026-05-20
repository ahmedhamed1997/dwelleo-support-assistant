from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection

from app.config import (
    GENERATIVE_MODEL_FALLBACKS,
    Settings,
    get_settings,
    normalize_generative_model,
)
from app.prompts import NOT_FOUND_ANSWER, build_rag_prompt
from app.text_splitter import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "dwelleo_knowledge_v2"
RETRIEVAL_TOP_K = 3
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
# Cosine distance above this => treat as no KB match (skip Gemini).
MAX_COSINE_DISTANCE = 1.15

PROJECT_ROOT = Path(__file__).resolve().parent.parent
KNOWLEDGE_BASE_DIR = PROJECT_ROOT / "knowledge_base"


def _not_found_result() -> dict[str, Any]:
    """Safe fallback payload; never returns None."""
    return {"answer": NOT_FOUND_ANSWER, "sources": []}


def _safe_str(value: Any, default: str = "") -> str:
    """Coerce a value to a non-None string for LLM prompts."""
    if value is None:
        return default
    return str(value).strip()


def _normalize_embedding(embedding: list[float]) -> list[float]:
    """L2-normalize vectors — required for Chroma cosine space."""
    norm = sum(value * value for value in embedding) ** 0.5
    if norm == 0:
        return embedding
    return [value / norm for value in embedding]


def _distance_to_similarity(distance: float) -> float:
    """Map Chroma cosine distance (0=identical) to a 0–1 similarity score."""
    return max(0.0, min(1.0, 1.0 - float(distance)))


def _is_not_found_answer(text: str) -> bool:
    cleaned = _safe_str(text).strip().strip('"').strip("'")
    return cleaned == NOT_FOUND_ANSWER


def _is_retryable_gemini_error(exc: Exception) -> bool:
    """True when another generative model may succeed (404, 429, 503)."""
    status = getattr(exc, "status_code", None)
    if status in {404, 429, 503}:
        return True
    message = str(exc).upper()
    return any(token in message for token in ("NOT_FOUND", "UNAVAILABLE", "RESOURCE_EXHAUSTED"))


def _gemini_failure_message(exc: Exception | None) -> str | None:
    """User-facing message when Gemini fails but KB context was found."""
    if exc is None:
        return None
    message = str(exc).upper()
    if "RESOURCE_EXHAUSTED" in message or "429" in message:
        return (
            "The AI service is temporarily rate-limited. "
            "Please wait a minute and try again."
        )
    if "503" in message or "UNAVAILABLE" in message:
        return (
            "The AI service is temporarily busy. Please try again in a moment."
        )
    if "NOT_FOUND" in message or "404" in message:
        return (
            "The configured Gemini model is not available. "
            "Set MODEL_NAME=gemini-2.0-flash in your .env file and restart."
        )
    return None


class KnowledgeBase:
    """Markdown knowledge base ingestion, retrieval, and grounded answer generation."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._client: ClientAPI | None = None
        self._collection: Collection | None = None
        self._embedder: Any = None
        self._genai_client: Any = None
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )

    @property
    def _chroma_client(self) -> ClientAPI:
        if self._client is None:
            self._settings.chroma_path.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(self._settings.chroma_path))
        return self._client

    @property
    def _chroma_collection(self) -> Collection:
        if self._collection is None:
            self._collection = self._chroma_client.get_or_create_collection(
                name=COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )
        return self._collection

    @property
    def _embedding_model(self) -> Any:
        if self._embedder is None:
            import os

            os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer(EMBEDDING_MODEL)
        return self._embedder

    @property
    def _gemini_client(self) -> Any:
        if self._genai_client is None:
            from google import genai

            self._genai_client = genai.Client(api_key=self._settings.gemini_api_key)
        return self._genai_client

    def load_markdown_files(self, directory: Path | None = None) -> list[dict[str, Any]]:
        """Load raw text from all markdown files in the knowledge base directory."""
        kb_dir = directory or KNOWLEDGE_BASE_DIR
        if not kb_dir.exists():
            logger.warning("Knowledge base directory does not exist: %s", kb_dir)
            return []

        documents: list[dict[str, Any]] = []
        for path in sorted(kb_dir.rglob("*.md")):
            text = path.read_text(encoding="utf-8").strip()
            if not text:
                continue
            documents.append(
                {
                    "text": text,
                    "filename": path.name,
                    "source_path": str(path.relative_to(PROJECT_ROOT)),
                }
            )
        return documents

    def chunk_documents(self, documents: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Split documents into overlapping chunks with source metadata."""
        chunks: list[dict[str, Any]] = []
        for doc in documents:
            splits = self._splitter.split_text(doc["text"])
            for index, content in enumerate(splits):
                chunk_id = hashlib.sha256(
                    f"{doc['source_path']}:{index}:{content}".encode()
                ).hexdigest()[:16]
                chunks.append(
                    {
                        "id": chunk_id,
                        "text": content,
                        "filename": doc["filename"],
                        "source_path": doc["source_path"],
                        "chunk_index": index,
                    }
                )
        return chunks

    def index(self, chunks: list[dict[str, Any]] | None = None) -> None:
        """Embed and persist knowledge base chunks into ChromaDB."""
        if chunks is None:
            documents = self.load_markdown_files()
            chunks = self.chunk_documents(documents)

        collection = self._chroma_collection
        if not chunks:
            logger.warning("No chunks to index.")
            return

        existing_ids = set(collection.get(include=[])["ids"])
        new_chunks = [chunk for chunk in chunks if chunk["id"] not in existing_ids]
        if not new_chunks:
            return

        texts = [chunk["text"] for chunk in new_chunks]
        raw_embeddings = self._embedding_model.encode(texts, show_progress_bar=False).tolist()
        embeddings = [_normalize_embedding(vector) for vector in raw_embeddings]

        collection.add(
            ids=[chunk["id"] for chunk in new_chunks],
            documents=texts,
            embeddings=embeddings,
            metadatas=[
                {
                    "filename": chunk["filename"],
                    "source_path": chunk["source_path"],
                    "chunk_index": chunk["chunk_index"],
                }
                for chunk in new_chunks
            ],
        )

    def ensure_indexed(self) -> None:
        """Build the vector index when empty; backfill any missing chunks."""
        try:
            count = self._chroma_collection.count()
            if count == 0:
                logger.info("Indexing knowledge base (collection empty)...")
                self.index()
            else:
                self.index()
            logger.info("Knowledge base ready: %d chunks indexed", self._chroma_collection.count())
        except Exception:
            logger.exception("Failed to index knowledge base")

    def query(self, question: str, top_k: int | None = None) -> list[dict[str, Any]]:
        """Retrieve relevant chunks with metadata for citation."""
        question = _safe_str(question)
        if not question:
            return []

        try:
            self.ensure_indexed()
            k = top_k or RETRIEVAL_TOP_K
            if self._chroma_collection.count() == 0:
                logger.info("Chroma collection empty; no chunks to retrieve")
                return []

            raw_query = self._embedding_model.encode(
                [question], show_progress_bar=False
            ).tolist()[0]
            query_embedding = [_normalize_embedding(raw_query)]

            results = self._chroma_collection.query(
                query_embeddings=query_embedding,
                n_results=min(k, self._chroma_collection.count()),
                include=["documents", "metadatas", "distances"],
            )
        except Exception:
            logger.exception("Chroma retrieval failed for question=%r", question)
            return []

        chunks: list[dict[str, Any]] = []
        ids = results.get("ids") or []
        if not ids or not ids[0]:
            return chunks

        documents = results.get("documents") or [[]]
        metadatas = results.get("metadatas") or [[]]
        distances = results.get("distances") or [[]]

        for doc_id, document, metadata, distance in zip(
            ids[0],
            documents[0],
            metadatas[0],
            distances[0],
            strict=True,
        ):
            text = _safe_str(document)
            if not text:
                continue
            meta = metadata if isinstance(metadata, dict) else {}
            chunks.append(
                {
                    "id": _safe_str(doc_id),
                    "text": text,
                    "filename": meta.get("filename", "unknown"),
                    "source_path": meta.get("source_path", ""),
                    "score": _distance_to_similarity(distance),
                    "distance": float(distance),
                }
            )
        return chunks

    @staticmethod
    def _is_retrieval_relevant(chunks: list[dict[str, Any]]) -> bool:
        """True when the best retrieved chunk is close enough in cosine space."""
        if not chunks:
            return False
        best_distance = min(chunk["distance"] for chunk in chunks)
        return best_distance <= MAX_COSINE_DISTANCE

    def _build_context(self, chunks: list[dict[str, Any]]) -> str:
        sections: list[str] = []
        for index, chunk in enumerate(chunks, start=1):
            text = _safe_str(chunk.get("text"))
            filename = _safe_str(chunk.get("filename"), "unknown")
            if not text:
                continue
            sections.append(f"[Source {index}: {filename}]\n{text}")
        return "\n\n".join(sections)

    @staticmethod
    def _extract_gemini_text(response: Any) -> str:
        """Safely extract text from a Gemini response without raising."""
        text = getattr(response, "text", None)
        if text:
            return str(text).strip()

        candidates = getattr(response, "candidates", None) or []
        parts: list[str] = []
        for candidate in candidates:
            content = getattr(candidate, "content", None)
            if not content:
                continue
            for part in getattr(content, "parts", []) or []:
                part_text = getattr(part, "text", None)
                if part_text:
                    parts.append(str(part_text))
        return "\n".join(parts).strip()

    def _generate_answer(self, question: str, chunks: list[dict[str, Any]]) -> str:
        question = _safe_str(question)
        context = _safe_str(self._build_context(chunks))

        if not context:
            logger.info("Empty context after chunk merge; skipping Gemini call")
            return NOT_FOUND_ANSWER

        prompt = build_rag_prompt(context=context, question=question)
        if not isinstance(prompt, str) or not prompt.strip():
            logger.error("Invalid prompt type or empty prompt for question=%r", question)
            return NOT_FOUND_ANSWER

        logger.info("Retrieved chunks: %s", chunks)
        logger.info("Prompt sent to Gemini (%d chars): %s", len(prompt), prompt)

        configured = normalize_generative_model(_safe_str(self._settings.model_name))
        candidates: list[str] = []
        for name in (configured, *GENERATIVE_MODEL_FALLBACKS):
            if name and name not in candidates:
                candidates.append(name)

        last_error: Exception | None = None
        for model_name in candidates:
            try:
                logger.info("Calling Gemini generateContent with model=%s", model_name)
                response = self._gemini_client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                )
                logger.info("Gemini API response (model=%s): %s", model_name, response)

                generated = self._extract_gemini_text(response)
                logger.info("Gemini extracted text: %r", generated)
                if generated:
                    return generated
            except Exception as exc:
                last_error = exc
                if _is_retryable_gemini_error(exc):
                    logger.warning(
                        "Model %s unavailable (%s), trying next fallback",
                        model_name,
                        exc,
                    )
                    continue
                logger.exception(
                    "Gemini API call failed for question=%r with model=%s",
                    question,
                    model_name,
                )
                return NOT_FOUND_ANSWER

        if last_error:
            logger.error(
                "All Gemini models failed for question=%r. Last error: %s",
                question,
                last_error,
            )
            service_message = _gemini_failure_message(last_error)
            if service_message:
                return service_message
        return NOT_FOUND_ANSWER

    def _chunks_to_sources(self, chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "filename": chunk.get("filename", "unknown"),
                "source_path": chunk.get("source_path", ""),
                "excerpt": _safe_str(chunk.get("text"))[:300],
                "score": chunk.get("score"),
            }
            for chunk in chunks
            if _safe_str(chunk.get("text"))
        ]

    def answer(self, question: str) -> dict[str, Any]:
        """
        Retrieve context, generate a grounded answer with Gemini, and return sources.

        Always returns {"answer": str, "sources": list}; never None.
        """
        question = _safe_str(question)
        if not question:
            return _not_found_result()

        try:
            chunks = self.query(question, top_k=RETRIEVAL_TOP_K)
            logger.info(
                "Retrieved %d chunks for question=%r: %s",
                len(chunks),
                question,
                [
                    {
                        "filename": c.get("filename"),
                        "distance": round(c.get("distance", 0), 4),
                        "score": round(c.get("score", 0), 4),
                    }
                    for c in chunks
                ],
            )

            if not chunks or not self._is_retrieval_relevant(chunks):
                logger.info("No relevant KB match for question=%r", question)
                return _not_found_result()

            context = self._build_context(chunks)
            if not context.strip():
                logger.info("Empty context for question=%r", question)
                return _not_found_result()

            generated = self._generate_answer(question, chunks)
            if not generated or _is_not_found_answer(generated):
                return _not_found_result()

            return {
                "answer": generated,
                "sources": self._chunks_to_sources(chunks),
            }
        except Exception:
            logger.exception("RAG answer pipeline failed for question=%r", question)
            return _not_found_result()


def get_knowledge_base(settings: Settings | None = None) -> KnowledgeBase:
    """Factory for a configured knowledge base instance."""
    return KnowledgeBase(settings=settings)


def ask(question: str, settings: Settings | None = None) -> dict[str, Any]:
    """Run the full RAG pipeline for a single question. Never returns None."""
    result = get_knowledge_base(settings).answer(question)
    return result if isinstance(result, dict) else _not_found_result()
