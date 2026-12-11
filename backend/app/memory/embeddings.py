from __future__ import annotations

import hashlib
import math
import re
from typing import Dict, List, Sequence

import httpx
import numpy as np

from app.core.config import Settings

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall((text or "").lower())


def local_hash_embed(text: str, dim: int = 256) -> List[float]:
    """
    Deterministic, zero-dependency dense vector embedding using signed feature hashing
    over word unigrams, bigrams, and character 3-grams, L2-normalized.
    """
    vec = np.zeros(dim, dtype=np.float32)
    tokens = tokenize(text)
    if not tokens:
        return vec.tolist()

    # Word unigrams (weight 1.0)
    for tok in tokens:
        h = hashlib.blake2b(f"w:{tok}".encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(h, "little")
        idx = val % dim
        sign = 1.0 if ((val >> 8) & 1) == 0 else -1.0
        vec[idx] += sign

    # Word bigrams (weight 0.8)
    for a, b in zip(tokens, tokens[1:]):
        h = hashlib.blake2b(f"b:{a}_{b}".encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(h, "little")
        idx = val % dim
        sign = 1.0 if ((val >> 8) & 1) == 0 else -1.0
        vec[idx] += 0.8 * sign

    # Char 3-grams for morphological/fuzzy matching (weight 0.35)
    joined = " ".join(tokens)
    for i in range(max(0, len(joined) - 2)):
        gram = joined[i : i + 3]
        h = hashlib.blake2b(f"c:{gram}".encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(h, "little")
        idx = val % dim
        sign = 1.0 if ((val >> 8) & 1) == 0 else -1.0
        vec[idx] += 0.35 * sign

    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    return [round(float(x), 6) for x in vec]


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom == 0.0:
        return 0.0
    return float(np.dot(va, vb) / denom)


def keyword_overlap_score(query: str, text: str) -> float:
    q_tokens = set(tokenize(query))
    if not q_tokens:
        return 0.0
    t_tokens = set(tokenize(text))
    if not t_tokens:
        return 0.0
    return len(q_tokens & t_tokens) / math.sqrt(len(q_tokens) * len(t_tokens))


class EmbeddingService:
    """Configurable vector embedding service with offline local-hash fallback."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.provider = (settings.embedding_provider or "local").lower().strip()

    @property
    def model_id(self) -> str:
        if self.provider == "ollama":
            return f"ollama:{self.settings.ollama_embedding_model}"
        if self.provider == "gemini" and self.settings.gemini_api_key.strip():
            return "gemini:text-embedding-004"
        if self.provider == "openai" and self.settings.openai_api_key.strip():
            return "openai:text-embedding-3-small"
        return "local:hash-256"

    async def embed_text(self, text: str) -> tuple[List[float], str]:
        """Return (embedding_vector, model_id_used), falling back cleanly to local hash."""
        if self.provider == "ollama":
            try:
                async with httpx.AsyncClient(timeout=10.0) as client:
                    resp = await client.post(
                        f"{self.settings.ollama_base_url.rstrip('/')}/api/embeddings",
                        json={
                            "model": self.settings.ollama_embedding_model,
                            "prompt": text,
                        },
                    )
                    resp.raise_for_status()
                    emb = resp.json().get("embedding")
                    if isinstance(emb, list) and emb:
                        return [float(x) for x in emb], self.model_id
            except Exception:
                pass
        elif self.provider == "gemini" and self.settings.gemini_api_key.strip():
            try:
                url = (
                    "https://generativelanguage.googleapis.com/v1beta/"
                    "models/text-embedding-004:embedContent"
                )
                async with httpx.AsyncClient(timeout=10.0) as client:
                    resp = await client.post(
                        url,
                        params={"key": self.settings.gemini_api_key.strip()},
                        json={"content": {"parts": [{"text": text}]}},
                    )
                    resp.raise_for_status()
                    emb = resp.json().get("embedding", {}).get("values")
                    if isinstance(emb, list) and emb:
                        return [float(x) for x in emb], self.model_id
            except Exception:
                pass
        elif self.provider == "openai" and self.settings.openai_api_key.strip():
            try:
                async with httpx.AsyncClient(timeout=10.0) as client:
                    resp = await client.post(
                        "https://api.openai.com/v1/embeddings",
                        headers={"Authorization": f"Bearer {self.settings.openai_api_key.strip()}"},
                        json={"model": "text-embedding-3-small", "input": text},
                    )
                    resp.raise_for_status()
                    data = resp.json().get("data", [])
                    if data and isinstance(data[0].get("embedding"), list):
                        return [float(x) for x in data[0]["embedding"]], self.model_id
            except Exception:
                pass

        return local_hash_embed(text), "local:hash-256"

    def hybrid_score(
        self,
        *,
        query: str,
        query_vec: Sequence[float],
        target_text: str,
        target_vec: Sequence[float],
    ) -> float:
        cos = cosine_similarity(query_vec, target_vec)
        kw = keyword_overlap_score(query, target_text)
        return round(0.65 * max(0.0, cos) + 0.35 * kw, 4)
