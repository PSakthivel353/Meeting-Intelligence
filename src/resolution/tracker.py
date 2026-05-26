# src/resolution/tracker.py
"""
Checks whether open commitments from past meetings were resolved
in a new meeting's transcript.

How it works:
  1. Fetch all open commitments from the graph.
  2. Encode them + the new meeting's segments with sentence-transformers.
  3. Compute cosine similarity between each new utterance and each open commitment.
  4. If similarity ≥ threshold, mark the commitment resolved in the graph.

This is the same cosine similarity approach used in the Semantic Diff Engine,
applied here to commitment resolution instead of clause comparison.
"""

from typing import Optional
import numpy as np
from sentence_transformers import SentenceTransformer

from src.utils.config import CONFIG
from src.utils.logger import get_logger
from src.utils.models import Segment
from src.graph.store import GraphStore

logger = get_logger(__name__)

_model: Optional[SentenceTransformer] = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        model_name = CONFIG["embeddings"]["model"]
        logger.info(f"Loading embedding model: {model_name}")
        _model = SentenceTransformer(model_name)
    return _model


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two 1-D vectors."""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def check_resolutions(
    new_segments: list[Segment],
    meeting_id: str,
    store: GraphStore,
) -> list[dict]:
    """
    Compare new meeting utterances against all open commitments.
    Marks resolved commitments in the graph and returns a list of
    resolved items for reporting.

    Args:
        new_segments: Transcribed segments from the current meeting.
        meeting_id:   ID of the current meeting.
        store:        GraphStore instance (shared with main pipeline).

    Returns:
        List of dicts describing what was resolved: {commitment_id, text, owner, matched_utterance, similarity}
    """
    open_items = store.get_open_commitments()
    if not open_items:
        logger.info("No open commitments to check against.")
        return []

    threshold = CONFIG["embeddings"]["resolution_threshold"]
    model = _get_model()

    # Encode all open commitment texts
    commitment_texts = [item["text"] for item in open_items]
    commitment_embeddings = model.encode(commitment_texts, convert_to_numpy=True)

    # Encode all new utterances (skip very short ones — noise)
    utterances = [s.text for s in new_segments if len(s.text.strip()) > 15]
    if not utterances:
        return []

    utterance_embeddings = model.encode(utterances, convert_to_numpy=True)

    resolved = []

    for i, commitment in enumerate(open_items):
        best_sim = 0.0
        best_utterance = ""

        for j, utterance in enumerate(utterances):
            sim = _cosine_similarity(commitment_embeddings[i], utterance_embeddings[j])
            if sim > best_sim:
                best_sim = sim
                best_utterance = utterance

        if best_sim >= threshold:
            success = store.mark_resolved(commitment["id"], meeting_id)
            if success:
                resolved.append({
                    "commitment_id": commitment["id"],
                    "text": commitment["text"],
                    "owner": commitment["owner"],
                    "matched_utterance": best_utterance,
                    "similarity": round(best_sim, 3),
                })
                logger.info(
                    f"Resolved: '{commitment['text'][:60]}…' "
                    f"(sim={best_sim:.2f}, owner={commitment['owner']})"
                )

    logger.info(f"Resolution check complete: {len(resolved)}/{len(open_items)} resolved")
    return resolved
