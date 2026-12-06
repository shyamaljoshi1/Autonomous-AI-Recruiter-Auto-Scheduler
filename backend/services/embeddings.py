"""Vector embedding generator.

Providers (EMBEDDING_PROVIDER):
  * gemini  - Gemini embeddings API (default model gemini-embedding-001, truncated to EMBEDDING_DIM)
  * openai  - OpenAI text-embedding-3-small with `dimensions=EMBEDDING_DIM`
  * local   - sentence-transformers on CPU (default all-mpnet-base-v2, 768-dim)
  * hash    - deterministic feature-hashing bag-of-words; no model, no network. Dev/test only.

The vector size must equal EMBEDDING_DIM, which sizes the `vector(...)` columns.
"""

import hashlib
import logging
import math
import re
import threading

from backend.config import settings
from backend.schemas.canonical import CanonicalProfile

logger = logging.getLogger(__name__)

_DEFAULT_MODELS = {
    "gemini": "gemini-embedding-001",
    "openai": "text-embedding-3-small",
    "local": "sentence-transformers/all-mpnet-base-v2",
    "hash": "feature-hash-v1",
}

_local_model = None
_local_lock = threading.Lock()


class EmbeddingError(RuntimeError):
    pass


def build_embedding_text(profile: CanonicalProfile) -> str:
    skills = ", ".join(profile.core_skills + profile.secondary_skills)
    return (
        f"Role: {profile.title_or_role}. Skills: {skills}. "
        f"Experience: {profile.summary_text}. Projects: {'; '.join(profile.projects)}"
    )


def provider_name() -> str:
    return settings.embedding_provider.lower()


def model_name() -> str:
    return settings.embedding_model or _DEFAULT_MODELS.get(provider_name(), "")


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm else vec


def _hash_embed(text: str, dim: int) -> list[float]:
    vec = [0.0] * dim
    tokens = re.findall(r"[a-z0-9+#.]+", text.lower())
    grams = tokens + [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]
    for g in grams:
        h = int.from_bytes(hashlib.blake2b(g.encode(), digest_size=8).digest(), "little")
        vec[h % dim] += 1.0 if (h >> 63) == 0 else -1.0
    return _l2_normalize(vec)


def _gemini_embed(text: str, dim: int) -> list[float]:
    from google import genai
    from google.genai import types

    if not settings.llm_api_key:
        raise EmbeddingError("EMBEDDING_PROVIDER=gemini requires LLM_API_KEY")
    client = genai.Client(api_key=settings.llm_api_key)
    resp = client.models.embed_content(
        model=model_name(),
        contents=text,
        config=types.EmbedContentConfig(output_dimensionality=dim, task_type="SEMANTIC_SIMILARITY"),
    )
    # Truncated Gemini embeddings are not unit-length; normalise for cosine distance.
    return _l2_normalize(list(resp.embeddings[0].values))


def _openai_embed(text: str, dim: int) -> list[float]:
    from openai import OpenAI

    if not settings.llm_api_key:
        raise EmbeddingError("EMBEDDING_PROVIDER=openai requires LLM_API_KEY")
    client = OpenAI(api_key=settings.llm_api_key)
    resp = client.embeddings.create(model=model_name(), input=text, dimensions=dim)
    return list(resp.data[0].embedding)


def _local_embed(text: str, dim: int) -> list[float]:
    global _local_model
    if _local_model is None:
        with _local_lock:
            if _local_model is None:
                from sentence_transformers import SentenceTransformer

                logger.info("Loading local embedding model %s", model_name())
                _local_model = SentenceTransformer(model_name(), device="cpu")
    vec = _local_model.encode(text, normalize_embeddings=True).tolist()
    if len(vec) != dim:
        raise EmbeddingError(
            f"Local model {model_name()} produces {len(vec)}-dim vectors but EMBEDDING_DIM={dim}. "
            "Pick a matching model or change EMBEDDING_DIM (requires a migration)."
        )
    return vec


def embed_text(text: str) -> list[float]:
    dim = settings.embedding_dim
    provider = provider_name()
    text = text[: settings.llm_max_input_chars]
    if provider == "gemini":
        vec = _gemini_embed(text, dim)
    elif provider == "openai":
        vec = _openai_embed(text, dim)
    elif provider == "local":
        vec = _local_embed(text, dim)
    elif provider == "hash":
        vec = _hash_embed(text, dim)
    else:
        raise EmbeddingError(f"Unknown EMBEDDING_PROVIDER '{provider}'")
    if len(vec) != dim:
        raise EmbeddingError(f"Embedding has {len(vec)} dims, expected {dim}")
    return vec


def embed_profile(profile: CanonicalProfile) -> list[float]:
    return embed_text(build_embedding_text(profile))
