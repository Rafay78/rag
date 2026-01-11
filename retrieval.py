"""Rank passages by cosine similarity using normalized embeddings."""

from pathlib import Path
import json

import numpy as np

from embeddings import EMBEDDING_MODEL, load_encoder


def rank(vectors, query, chunks: list[dict], top_k: int) -> list[dict]:
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")
    scores = vectors @ query
    positions = np.argsort(-scores, kind="stable")[:top_k]
    return [{**chunks[i], "score": float(scores[i])} for i in positions]


def retrieve(index: Path, question: str, top_k: int = 3) -> tuple[str, list[dict]]:
    try:
        with np.load(index, allow_pickle=False) as data:
            metadata = json.loads(data["metadata"].item())
            vectors = data["vectors"]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Invalid index. Rebuild it from the source PDF.") from error
    if metadata.get("version", 1) != 1:
        raise ValueError("Unsupported index version. Rebuild the index.")
    if metadata["model"] != EMBEDDING_MODEL:
        raise ValueError("The index uses a different embedding model. Rebuild it.")
    encoder = load_encoder()
    if len(encoder.tokenizer(question, truncation=False)["input_ids"]) > encoder.max_seq_length:
        raise ValueError("Question is too long for the embedding model.")
    query = encoder.encode(question, normalize_embeddings=True)
    return metadata["source"], rank(vectors, query, metadata["chunks"], top_k)
