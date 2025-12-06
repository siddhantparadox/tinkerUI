"""
Docstore for Tinker documentation with semantic search.

Uses OpenRouter's qwen/qwen3-embedding-8b for embeddings.
Caches embeddings to disk to avoid recomputing on restart.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from openai import OpenAI


# Module-level state
_DOC_CHUNKS: List[str] = []
_DOC_EMBEDDINGS: Optional[np.ndarray] = None
_CLIENT: Optional[OpenAI] = None
_EMBED_MODEL: str = os.getenv("OPENROUTER_EMBED_MODEL", "qwen/qwen3-embedding-8b")
_INITIALIZED: bool = False


def _chunk_text(text: str, chunk_size: int = 1200, overlap: int = 200) -> List[str]:
    """
    Simple character-based chunking with overlap.
    
    Args:
        text: The full text to chunk
        chunk_size: Maximum characters per chunk
        overlap: Number of overlapping characters between chunks
        
    Returns:
        List of text chunks
    """
    chunks = []
    start = 0
    n = len(text)
    
    while start < n:
        end = min(start + chunk_size, n)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == n:
            break
        start = end - overlap
        if start < 0:
            start = 0
    
    return chunks


def _get_client() -> OpenAI:
    """Get or create the OpenRouter client."""
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = OpenAI(
            base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
            api_key=os.environ.get("OPENROUTER_API_KEY", ""),
        )
    return _CLIENT


def _embed_chunks(chunks: List[str], batch_size: int = 32) -> np.ndarray:
    """
    Embed chunks using OpenRouter's embedding API.
    
    Args:
        chunks: List of text chunks to embed
        batch_size: Number of chunks per API call
        
    Returns:
        Numpy array of shape (num_chunks, embedding_dim)
    """
    client = _get_client()
    vectors: List[List[float]] = []
    
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        resp = client.embeddings.create(
            model=_EMBED_MODEL,
            input=batch,
        )
        # OpenRouter uses OpenAI-compatible response format
        for item in resp.data:
            vectors.append(item.embedding)
    
    return np.array(vectors, dtype="float32")


def _compute_file_hash(file_path: str) -> str:
    """Compute MD5 hash of a file for cache invalidation."""
    with open(file_path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def _get_cache_paths(docs_dir: Path) -> tuple:
    """Get paths for cache files."""
    embeddings_path = docs_dir / "embeddings_cache.npy"
    chunks_path = docs_dir / "chunks_cache.json"
    meta_path = docs_dir / "cache_meta.json"
    return embeddings_path, chunks_path, meta_path


def _load_cache(docs_dir: Path, current_hash: str) -> tuple:
    """
    Try to load cached embeddings and chunks.
    
    Returns:
        (chunks, embeddings) if cache valid, (None, None) otherwise
    """
    embeddings_path, chunks_path, meta_path = _get_cache_paths(docs_dir)
    
    if not all(p.exists() for p in [embeddings_path, chunks_path, meta_path]):
        return None, None
    
    try:
        with open(meta_path, "r") as f:
            meta = json.load(f)
        
        # Check if cache is valid (same file hash and model)
        if meta.get("file_hash") != current_hash:
            print("📝 Document changed, will recompute embeddings...")
            return None, None
        if meta.get("model") != _EMBED_MODEL:
            print("🔄 Embedding model changed, will recompute embeddings...")
            return None, None
        
        # Load cached data
        with open(chunks_path, "r", encoding="utf-8") as f:
            chunks = json.load(f)
        embeddings = np.load(embeddings_path)
        
        return chunks, embeddings
        
    except Exception as e:
        print(f"⚠️ Cache load failed: {e}")
        return None, None


def _save_cache(docs_dir: Path, chunks: List[str], embeddings: np.ndarray, file_hash: str) -> None:
    """Save embeddings and chunks to cache."""
    embeddings_path, chunks_path, meta_path = _get_cache_paths(docs_dir)
    
    try:
        np.save(embeddings_path, embeddings)
        
        with open(chunks_path, "w", encoding="utf-8") as f:
            json.dump(chunks, f)
        
        with open(meta_path, "w") as f:
            json.dump({
                "file_hash": file_hash,
                "model": _EMBED_MODEL,
                "num_chunks": len(chunks),
                "embedding_dim": embeddings.shape[1],
            }, f, indent=2)
        
        print(f"💾 Cached embeddings to {docs_dir}")
        
    except Exception as e:
        print(f"⚠️ Failed to save cache: {e}")


def init_docstore(
    md_path: str,
    chunk_size: int = 1200,
    overlap: int = 200,
) -> Dict[str, Any]:
    """
    Load the Tinker documentation markdown, chunk it, and build embeddings.
    Uses cached embeddings if available and valid.
    
    Call this once at app startup.
    
    Args:
        md_path: Path to the combined markdown documentation file
        chunk_size: Maximum characters per chunk
        overlap: Overlap between chunks
        
    Returns:
        Dict with initialization status and metadata
    """
    global _DOC_CHUNKS, _DOC_EMBEDDINGS, _INITIALIZED
    
    path = Path(md_path)
    if not path.exists():
        return {
            "success": False,
            "initialized": False,
            "error": f"Doc file not found: {md_path}",
            "num_chunks": 0,
        }
    
    try:
        docs_dir = path.parent
        file_hash = _compute_file_hash(md_path)
        
        # Try to load from cache first
        cached_chunks, cached_embeddings = _load_cache(docs_dir, file_hash)
        
        if cached_chunks is not None and cached_embeddings is not None:
            _DOC_CHUNKS = cached_chunks
            _DOC_EMBEDDINGS = cached_embeddings
            _INITIALIZED = True
            
            print(f"✅ Loaded {len(_DOC_CHUNKS)} chunks from cache")
            return {
                "success": True,
                "initialized": True,
                "num_chunks": len(_DOC_CHUNKS),
                "embedding_dim": _DOC_EMBEDDINGS.shape[1],
                "model": _EMBED_MODEL,
                "from_cache": True,
            }
        
        # No valid cache, compute embeddings
        text = path.read_text(encoding="utf-8")
        _DOC_CHUNKS = _chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        
        if not _DOC_CHUNKS:
            return {
                "success": False,
                "initialized": False,
                "error": "No chunks produced - is the file empty?",
                "num_chunks": 0,
            }
        
        print(f"📚 Embedding {len(_DOC_CHUNKS)} chunks using {_EMBED_MODEL}...")
        _DOC_EMBEDDINGS = _embed_chunks(_DOC_CHUNKS)
        _INITIALIZED = True
        
        # Save to cache for next time
        _save_cache(docs_dir, _DOC_CHUNKS, _DOC_EMBEDDINGS, file_hash)
        
        return {
            "success": True,
            "initialized": True,
            "num_chunks": len(_DOC_CHUNKS),
            "embedding_dim": _DOC_EMBEDDINGS.shape[1],
            "model": _EMBED_MODEL,
            "from_cache": False,
        }
        
    except Exception as e:
        return {
            "success": False,
            "initialized": False,
            "error": str(e),
            "num_chunks": 0,
        }


def is_initialized() -> bool:
    """Check if the docstore has been initialized."""
    return _INITIALIZED


def search_tinker_docs(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    """
    Search for documentation chunks relevant to the query.
    
    Uses cosine similarity between query embedding and doc embeddings.
    
    Args:
        query: The search query
        top_k: Number of top results to return
        
    Returns:
        List of dicts with chunk_id, score, and text
    """
    global _DOC_CHUNKS, _DOC_EMBEDDINGS, _INITIALIZED
    
    if not _INITIALIZED:
        return [{
            "chunk_id": -1,
            "score": 0.0,
            "text": "Docstore not initialized. Please add docs/tinker_all.md.",
        }]
    
    query = query.strip()
    if not query:
        return []
    
    try:
        # Embed the query
        client = _get_client()
        resp = client.embeddings.create(
            model=_EMBED_MODEL,
            input=[query],
        )
        q_vec = np.array(resp.data[0].embedding, dtype="float32")
        
        # Compute cosine similarity
        doc_emb = _DOC_EMBEDDINGS
        q_norm = np.linalg.norm(q_vec) + 1e-8
        d_norms = np.linalg.norm(doc_emb, axis=1) + 1e-8
        similarities = (doc_emb @ q_vec) / (d_norms * q_norm)
        
        # Get top-k results
        k = min(top_k, len(_DOC_CHUNKS))
        top_indices = np.argsort(-similarities)[:k]
        
        results: List[Dict[str, Any]] = []
        for idx in top_indices:
            results.append({
                "chunk_id": int(idx),
                "score": float(similarities[idx]),
                "text": _DOC_CHUNKS[idx],
            })
        
        return results
        
    except Exception as e:
        return [{
            "chunk_id": -1,
            "score": 0.0,
            "text": f"Search error: {str(e)}",
        }]
