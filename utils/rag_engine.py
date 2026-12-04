"""
NeuroLearn AI — Persistent RAG knowledge base
=============================================
A topic-scoped retrieval-augmented-generation store.

Primary backend
---------------
* `sentence-transformers` (`all-MiniLM-L6-v2`) for embeddings
* `faiss-cpu` for cosine-similarity search (normalised inner product)

Fallback backend
----------------
* A dependency-light NumPy/SciPy-free TF-IDF cosine index.  This keeps the
  feature fully functional on Windows machines where PyTorch/Faiss wheels are
  unavailable, without changing any calling code.

Persistence layout::

    kb_store/<safe_topic_id>/
        chunks.json
        store_meta.json
        embeddings.npy        # primary backend
        index.faiss           # primary backend
        tfidf_matrix.npy      # fallback backend
        tfidf_vocab.json      # fallback backend

All public functions are safe to call when the store does not exist yet.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:  # optional dependency
    import faiss  # type: ignore
except Exception:  # pragma: no cover - depends on platform wheels
    faiss = None  # type: ignore

EMBEDDING_MODEL_NAME = os.getenv("RAG_EMBED_MODEL", "all-MiniLM-L6-v2")
DEFAULT_CHUNK_WORDS = 450
DEFAULT_OVERLAP_WORDS = 80

_LOCK = threading.RLock()
_ST_MODEL = None
_ST_IMPORT_FAILED = False
_ST_LOAD_ATTEMPTED = False
_KB_CACHE: Dict[str, "TopicKnowledgeBase"] = {}

_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9'_-]*")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "he", "her", "his", "i", "in", "is", "it", "its", "of", "on", "or", "that",
    "the", "their", "them", "there", "these", "they", "this", "to", "was", "were",
    "will", "with", "you", "your", "we", "our", "us", "but", "not", "can", "do",
    "does", "did", "so", "if", "then", "than", "into", "about", "over", "under",
}


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def _tokenize(text: str) -> List[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text or "")]


def _content_tokens(text: str) -> List[str]:
    return [t for t in _tokenize(text) if t not in _STOPWORDS and len(t) > 1]


def chunk_segments(
    segments: Sequence[Dict[str, Any]],
    chunk_words: int = DEFAULT_CHUNK_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
) -> List[Dict[str, Any]]:
    """Create overlapping word chunks while preserving every source field."""
    chunk_words = max(80, int(chunk_words or DEFAULT_CHUNK_WORDS))
    overlap_words = max(0, min(int(overlap_words or 0), chunk_words - 20))
    stride = max(1, chunk_words - overlap_words)
    chunks: List[Dict[str, Any]] = []

    for seg in segments or []:
        text = (seg or {}).get("text", "") or ""
        words = text.split()
        if not words:
            continue
        source_name = seg.get("source_name") or "material"
        source_type = seg.get("source_type") or "text"
        page_or_slide = seg.get("page_or_slide")
        ocr_used = bool(seg.get("ocr_used"))
        confidence = float(seg.get("confidence") or 0.0)

        start = 0
        part = 0
        while start < len(words):
            end = min(len(words), start + chunk_words)
            chunk_text = " ".join(words[start:end]).strip()
            if chunk_text:
                digest = hashlib.sha1(
                    f"{source_name}|{page_or_slide}|{part}|{chunk_text[:200]}".encode(
                        "utf-8", errors="ignore"
                    )
                ).hexdigest()[:16]
                chunks.append(
                    {
                        "chunk_id": f"c_{digest}",
                        "text": chunk_text,
                        "chunk_index": len(chunks),
                        "part": part,
                        "word_count": len(words[start:end]),
                        "source_name": source_name,
                        "source_type": source_type,
                        "page_or_slide": page_or_slide,
                        "ocr_used": ocr_used,
                        "confidence": round(confidence, 4),
                    }
                )
            if end >= len(words):
                break
            start += stride
            part += 1

    return chunks


def format_citation(chunk: Dict[str, Any]) -> str:
    source = chunk.get("source_name") or "Source"
    source_type = chunk.get("source_type") or "material"
    page = chunk.get("page_or_slide")
    page_label = f"page/slide {page}" if page is not None else "full document"
    ocr_label = " · OCR" if chunk.get("ocr_used") else ""
    return f"{source} ({source_type}, {page_label}{ocr_label})"


def format_context_with_citations(chunks: Sequence[Dict[str, Any]], max_chars: int = 18000) -> str:
    """Render retrieved chunks as numbered, citation-labelled prompt context."""
    lines: List[str] = []
    used = 0
    for i, chunk in enumerate(chunks or [], start=1):
        header = f"[{i}] SOURCE: {format_citation(chunk)}"
        body = chunk.get("text", "").strip()
        block = f"{header}\n{body}"
        if used + len(block) > max_chars and lines:
            break
        lines.append(block)
        used += len(block) + 2
    return "\n\n".join(lines)


# ---------------------------------------------------------------------------
# Optional sentence-transformers backend
# ---------------------------------------------------------------------------

def _get_sentence_transformer():
    global _ST_MODEL, _ST_IMPORT_FAILED, _ST_LOAD_ATTEMPTED
    if _ST_MODEL is not None:
        return _ST_MODEL
    if _ST_IMPORT_FAILED or _ST_LOAD_ATTEMPTED:
        return _ST_MODEL
    _ST_LOAD_ATTEMPTED = True

    default_st = "0" if (os.getenv("RENDER") or os.getenv("RENDER_SERVICE_ID")) else "1"
    if os.getenv("RAG_USE_SENTENCE_TRANSFORMERS", default_st).strip() == "0":
        _ST_IMPORT_FAILED = True
        return None

    try:
        from sentence_transformers import SentenceTransformer  # type: ignore
    except Exception as exc:  # pragma: no cover
        print(f"[RAG] sentence-transformers unavailable; using TF-IDF fallback ({exc})")
        _ST_IMPORT_FAILED = True
        return None

    allow_download = os.getenv("RAG_ALLOW_MODEL_DOWNLOAD", "0").strip() == "1"
    try:
        try:
            _ST_MODEL = SentenceTransformer(
                EMBEDDING_MODEL_NAME, local_files_only=not allow_download
            )
        except Exception:
            if not allow_download:
                raise
            _ST_MODEL = SentenceTransformer(EMBEDDING_MODEL_NAME)
        print(f"[RAG] Loaded embedding model: {EMBEDDING_MODEL_NAME}")
    except Exception as exc:  # pragma: no cover
        print(f"[RAG] Could not load embedding model; using TF-IDF fallback ({exc})")
        _ST_MODEL = None
        _ST_IMPORT_FAILED = True
    return _ST_MODEL


def _normalise(matrix: np.ndarray) -> np.ndarray:
    if matrix.size == 0:
        return matrix
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


def _embed_texts(texts: Sequence[str]) -> Optional[np.ndarray]:
    model = _get_sentence_transformer()
    if model is None:
        return None
    try:
        vectors = model.encode(
            list(texts), convert_to_numpy=True, show_progress_bar=False, normalize_embeddings=False
        )
        return _normalise(np.asarray(vectors, dtype=np.float32))
    except Exception as exc:  # pragma: no cover
        print(f"[RAG] Embedding failed; using TF-IDF fallback ({exc})")
        return None


# ---------------------------------------------------------------------------
# TF-IDF fallback
# ---------------------------------------------------------------------------

def _build_tfidf(chunk_texts: Sequence[str]) -> Tuple[np.ndarray, List[str], np.ndarray]:
    tokenised = [_content_tokens(t) for t in chunk_texts]
    df: Dict[str, int] = {}
    for tokens in tokenised:
        for term in set(tokens):
            df[term] = df.get(term, 0) + 1

    # Keep the vocabulary bounded for large textbooks.
    vocab = sorted(df.keys(), key=lambda t: (-df[t], t))[:40000]
    vocab_index = {term: i for i, term in enumerate(vocab)}
    n_docs = max(1, len(chunk_texts))
    idf = np.array(
        [math.log((1.0 + n_docs) / (1.0 + df.get(term, 0))) + 1.0 for term in vocab],
        dtype=np.float32,
    )

    matrix = np.zeros((len(chunk_texts), len(vocab)), dtype=np.float32)
    for row, tokens in enumerate(tokenised):
        counts: Dict[str, int] = {}
        for term in tokens:
            if term in vocab_index:
                counts[term] = counts.get(term, 0) + 1
        for term, count in counts.items():
            col = vocab_index[term]
            matrix[row, col] = (1.0 + math.log(count)) * idf[col]
    return _normalise(matrix), vocab, idf


def _query_tfidf(query: str, vocab: List[str], idf: np.ndarray) -> np.ndarray:
    index = {term: i for i, term in enumerate(vocab)}
    vector = np.zeros((1, len(vocab)), dtype=np.float32)
    counts: Dict[str, int] = {}
    for term in _content_tokens(query):
        if term in index:
            counts[term] = counts.get(term, 0) + 1
    for term, count in counts.items():
        col = index[term]
        vector[0, col] = (1.0 + math.log(count)) * idf[col]
    return _normalise(vector)


# ---------------------------------------------------------------------------
# TopicKnowledgeBase
# ---------------------------------------------------------------------------

class TopicKnowledgeBase:
    """Persistent, topic-scoped chunk store with primary/fallback retrieval."""

    def __init__(self, topic_id: Any, base_dir: Optional[str] = None):
        self.topic_id = str(topic_id or "unassigned")
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", self.topic_id).strip("._") or "unassigned"
        root = base_dir or os.getenv(
            "NEUROLEARN_KB_DIR", os.path.join(os.getcwd(), "kb_store")
        )
        self.store_dir = Path(root) / safe
        self._ensure_dir()

    # -- low-level persistence -------------------------------------------
    def _ensure_dir(self) -> None:
        self.store_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, name: str) -> Path:
        return self.store_dir / name

    def exists(self) -> bool:
        return self._path("chunks.json").exists() and self._path("store_meta.json").exists()

    def _load_chunks(self) -> List[Dict[str, Any]]:
        path = self._path("chunks.json")
        if not path.exists():
            return []
        try:
            with open(path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
            return data if isinstance(data, list) else []
        except Exception as exc:
            print(f"[RAG] Could not load chunks for {self.topic_id}: {exc}")
            return []

    def _save_chunks(self, chunks: List[Dict[str, Any]]) -> None:
        tmp = self._path("chunks.json.tmp")
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(chunks, handle, ensure_ascii=False)
        os.replace(tmp, self._path("chunks.json"))

    def _load_meta(self) -> Dict[str, Any]:
        path = self._path("store_meta.json")
        if not path.exists():
            return {}
        try:
            with open(path, "r", encoding="utf-8") as handle:
                return json.load(handle) or {}
        except Exception:
            return {}

    def _save_meta(self, meta: Dict[str, Any]) -> None:
        meta = dict(meta)
        meta["topic_id"] = self.topic_id
        meta["updated_at"] = time.time()
        tmp = self._path("store_meta.json.tmp")
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(meta, handle, ensure_ascii=False, indent=2)
        os.replace(tmp, self._path("store_meta.json"))

    # -- indexing ---------------------------------------------------------
    def index(self, segments: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        chunks = chunk_segments(segments)
        with _LOCK:
            self._save_chunks(chunks)
            self._rebuild_vectors(chunks, replace=True)
            return self.get_stats()

    def append(self, segments: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        existing = self._load_chunks()
        new_chunks = chunk_segments(segments)
        seen = {
            (c.get("source_name"), c.get("page_or_slide"), c.get("text"))
            for c in existing
        }
        appended = 0
        for chunk in new_chunks:
            key = (chunk.get("source_name"), chunk.get("page_or_slide"), chunk.get("text"))
            if key in seen:
                continue
            chunk["chunk_index"] = len(existing)
            existing.append(chunk)
            seen.add(key)
            appended += 1

        with _LOCK:
            self._save_chunks(existing)
            self._rebuild_vectors(existing, replace=True)
            stats = self.get_stats()
            stats["appended_chunks"] = appended
            return stats

    def _rebuild_vectors(self, chunks: List[Dict[str, Any]], replace: bool = True) -> None:
        texts = [c.get("text", "") for c in chunks]
        backend = "empty"
        embedding_model = None

        if texts:
            vectors = _embed_texts(texts)
            if vectors is not None:
                np.save(self._path("embeddings.npy"), vectors)
                backend = "sentence-transformers+numpy"
                embedding_model = EMBEDDING_MODEL_NAME
                if faiss is not None:
                    try:
                        index = faiss.IndexFlatIP(vectors.shape[1])
                        index.add(vectors)
                        faiss.write_index(index, str(self._path("index.faiss")))
                        backend = "sentence-transformers+faiss"
                    except Exception as exc:  # pragma: no cover
                        print(f"[RAG] Faiss index write failed; numpy search will be used ({exc})")
            else:
                matrix, vocab, idf = _build_tfidf(texts)
                np.save(self._path("tfidf_matrix.npy"), matrix)
                with open(self._path("tfidf_vocab.json"), "w", encoding="utf-8") as handle:
                    json.dump({"vocab": vocab, "idf": idf.tolist()}, handle, ensure_ascii=False)
                backend = "tfidf-numpy"

        if replace:
            # Remove stale primary-backend artefacts when switching backends.
            if backend == "tfidf-numpy":
                for stale in ("embeddings.npy", "index.faiss"):
                    try:
                        self._path(stale).unlink(missing_ok=True)
                    except Exception:
                        pass

        sources = sorted({c.get("source_name", "material") for c in chunks})
        meta = {
            "backend": backend,
            "embedding_model": embedding_model,
            "chunk_count": len(chunks),
            "source_count": len(sources),
            "sources": sources,
            "created_at": self._load_meta().get("created_at", time.time()),
        }
        self._save_meta(meta)

    # -- retrieval --------------------------------------------------------
    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        query = (query or "").strip()
        chunks = self._load_chunks()
        if not query or not chunks:
            return []
        meta = self._load_meta()
        backend = meta.get("backend", "tfidf-numpy")
        top_k = max(1, int(top_k or 5))

        scores: Optional[np.ndarray] = None

        if backend.startswith("sentence-transformers"):
            query_vector = _embed_texts([query])
            if query_vector is not None:
                if backend.endswith("faiss") and faiss is not None and self._path("index.faiss").exists():
                    try:
                        index = faiss.read_index(str(self._path("index.faiss")))
                        distances, indices = index.search(query_vector, min(top_k, len(chunks)))
                        scores = np.full(len(chunks), -1.0, dtype=np.float32)
                        for score, idx in zip(distances[0], indices[0]):
                            if 0 <= int(idx) < len(chunks):
                                scores[int(idx)] = float(score)
                    except Exception as exc:  # pragma: no cover
                        print(f"[RAG] Faiss search failed; trying numpy ({exc})")
                        scores = None
                if scores is None and self._path("embeddings.npy").exists():
                    try:
                        matrix = np.load(self._path("embeddings.npy"))
                        scores = (matrix @ query_vector[0]).astype(np.float32)
                    except Exception as exc:
                        print(f"[RAG] Embedding search failed; using TF-IDF ({exc})")
                        scores = None

        if scores is None:
            # TF-IDF fallback, rebuilding if an older store lacks artefacts.
            if not self._path("tfidf_matrix.npy").exists() or not self._path("tfidf_vocab.json").exists():
                matrix, vocab, idf = _build_tfidf([c.get("text", "") for c in chunks])
                np.save(self._path("tfidf_matrix.npy"), matrix)
                with open(self._path("tfidf_vocab.json"), "w", encoding="utf-8") as handle:
                    json.dump({"vocab": vocab, "idf": idf.tolist()}, handle, ensure_ascii=False)
            matrix = np.load(self._path("tfidf_matrix.npy"))
            with open(self._path("tfidf_vocab.json"), "r", encoding="utf-8") as handle:
                payload = json.load(handle)
            query_vector = _query_tfidf(query, payload.get("vocab", []), np.array(payload.get("idf", []), dtype=np.float32))
            scores = (matrix @ query_vector[0]).astype(np.float32)

            # Absolute fallback for queries with no shared vocabulary: lexical overlap.
            if float(np.max(scores)) <= 0.0:
                q_terms = set(_content_tokens(query))
                scores = np.array(
                    [
                        len(q_terms.intersection(set(_content_tokens(c.get("text", "")))))
                        / max(1, len(q_terms))
                        for c in chunks
                    ],
                    dtype=np.float32,
                )

        order = np.argsort(-scores)[:top_k]
        results: List[Dict[str, Any]] = []
        for idx in order:
            idx = int(idx)
            score = float(scores[idx])
            if score <= 0:
                continue
            chunk = dict(chunks[idx])
            chunk["score"] = round(score, 5)
            chunk["citation"] = format_citation(chunk)
            results.append(chunk)
        return results

    # -- observability ----------------------------------------------------
    def get_stats(self) -> Dict[str, Any]:
        chunks = self._load_chunks()
        meta = self._load_meta()
        sources = sorted({c.get("source_name", "material") for c in chunks})
        ocr_pages = sum(1 for c in chunks if c.get("ocr_used"))
        stats = {
            "topic_id": self.topic_id,
            "backend": meta.get("backend", "empty"),
            "embedding_model": meta.get("embedding_model"),
            "chunk_count": len(chunks),
            "source_count": len(sources),
            "sources": sources,
            "ocr_chunks": ocr_pages,
            "store_path": str(self.store_dir),
            "updated_at": meta.get("updated_at"),
        }
        if not chunks:
            stats["backend"] = "empty"
        return stats


# ---------------------------------------------------------------------------
# Module-level convenience API
# ---------------------------------------------------------------------------

def _get_kb(topic_id: Any) -> TopicKnowledgeBase:
    key = str(topic_id or "unassigned")
    with _LOCK:
        kb = _KB_CACHE.get(key)
        if kb is None:
            kb = TopicKnowledgeBase(key)
            _KB_CACHE[key] = kb
        return kb


def index_topic_documents(topic_id: Any, segments: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Replace a topic's KB with the supplied segments."""
    return _get_kb(topic_id).index(segments)


def append_topic_documents(topic_id: Any, segments: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Add new material to an existing topic KB (or create one)."""
    kb = _get_kb(topic_id)
    if not kb.exists():
        return kb.index(segments)
    return kb.append(segments)


def retrieve_context(topic_id: Any, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    """Retrieve the most relevant, citation-bearing chunks for a query."""
    try:
        return _get_kb(topic_id).retrieve(query, top_k=top_k)
    except Exception as exc:
        print(f"[RAG] Retrieval error for topic {topic_id}: {exc}")
        return []


def get_kb_stats(topic_id: Any) -> Dict[str, Any]:
    try:
        return _get_kb(topic_id).get_stats()
    except Exception as exc:
        print(f"[RAG] Stats error for topic {topic_id}: {exc}")
        return {"topic_id": str(topic_id), "backend": "empty", "chunk_count": 0, "source_count": 0, "sources": []}


def topic_kb_exists(topic_id: Any) -> bool:
    try:
        return _get_kb(topic_id).exists()
    except Exception:
        return False


def clear_topic_kb(topic_id: Any) -> None:
    """Remove a topic knowledge base (used when a topic is deleted/rebuilt)."""
    import shutil

    try:
        kb = _get_kb(topic_id)
        shutil.rmtree(kb.store_dir, ignore_errors=True)
        with _LOCK:
            _KB_CACHE.pop(str(topic_id), None)
    except Exception as exc:
        print(f"[RAG] Clear error for topic {topic_id}: {exc}")


def segments_from_text(text: str, source_name: str = "Typed notes") -> List[Dict[str, Any]]:
    """Helper to turn a plain text blob (legacy sessions) into segments."""
    text = (text or "").strip()
    if not text:
        return []
    return [
        {
            "source_name": source_name,
            "source_type": "text",
            "page_or_slide": 1,
            "text": text,
            "ocr_used": False,
            "confidence": 1.0,
        }
    ]
