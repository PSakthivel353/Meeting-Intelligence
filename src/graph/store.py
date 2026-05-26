# src/graph/store.py
"""
Commitment graph store.

Models commitments as a directed graph:
  Meeting ──CONTAINS──▶ Commitment ──OWNED_BY──▶ Person
  Commitment ──RESOLVED_IN──▶ Meeting

Default backend: NetworkX + pickle (zero external dependencies).
Optional backend: Neo4j for production use (set graph.backend = "neo4j" in config).

Public API:
  store = GraphStore()
  store.add_meeting(meeting)
  store.add_commitments(commitments)
  open_items = store.get_open_commitments(owner="Alice")
  store.mark_resolved(commitment_id, resolved_in_meeting_id)
  store.save() / store.load()
"""

import pickle
from pathlib import Path
from typing import Optional

import networkx as nx

from src.utils.config import CONFIG
from src.utils.logger import get_logger
from src.utils.models import Commitment, Meeting

logger = get_logger(__name__)

_PERSIST_PATH = Path(CONFIG["graph"]["persist_path"])


class GraphStore:
    """
    Wraps a NetworkX DiGraph.

    Node types (identified by node attribute 'type'):
      - 'meeting'     : node id = meeting.id
      - 'commitment'  : node id = commitment.id
      - 'person'      : node id = owner name (lowercased)

    Edge types (identified by edge attribute 'rel'):
      - 'CONTAINS'    : meeting → commitment
      - 'OWNED_BY'    : commitment → person
      - 'RESOLVED_IN' : commitment → meeting (the later meeting where resolved)
    """

    def __init__(self):
        self.graph = nx.DiGraph()
        self._load_if_exists()

    # ------------------------------------------------------------------ #
    # Write operations                                                     #
    # ------------------------------------------------------------------ #

    def add_meeting(self, meeting: Meeting) -> None:
        """Add a meeting node to the graph."""
        self.graph.add_node(
            meeting.id,
            type="meeting",
            title=meeting.title,
            processed_at=str(meeting.processed_at),
            participants=meeting.participants,
        )
        logger.debug(f"Graph: added meeting node {meeting.id!r}")

    def add_commitments(self, commitments: list[Commitment]) -> None:
        """
        Add commitment nodes and their edges (CONTAINS, OWNED_BY).
        Automatically creates Person nodes if they don't exist.
        """
        for c in commitments:
            # Commitment node
            self.graph.add_node(
                c.id,
                type="commitment",
                meeting_id=c.meeting_id,
                owner=c.owner,
                text=c.text,
                deadline=c.deadline,
                deadline_parsed=str(c.deadline_parsed) if c.deadline_parsed else None,
                confidence=c.confidence,
                status=c.status,
                extracted_at=str(c.extracted_at),
            )

            # Meeting → Commitment
            self.graph.add_edge(c.meeting_id, c.id, rel="CONTAINS")

            # Person node + Commitment → Person
            person_id = c.owner.lower()
            if not self.graph.has_node(person_id):
                self.graph.add_node(person_id, type="person", name=c.owner)
            self.graph.add_edge(c.id, person_id, rel="OWNED_BY")

        logger.debug(f"Graph: added {len(commitments)} commitment nodes")

    def mark_resolved(self, commitment_id: str, resolved_in_meeting_id: str) -> bool:
        """
        Mark a commitment as resolved. Returns True if found, False otherwise.
        Adds a RESOLVED_IN edge from the commitment to the resolution meeting.
        """
        if not self.graph.has_node(commitment_id):
            logger.warning(f"Commitment {commitment_id!r} not found in graph.")
            return False

        self.graph.nodes[commitment_id]["status"] = "resolved"
        self.graph.nodes[commitment_id]["resolved_in_meeting"] = resolved_in_meeting_id

        # Add resolution edge if resolution meeting node exists
        if self.graph.has_node(resolved_in_meeting_id):
            self.graph.add_edge(commitment_id, resolved_in_meeting_id, rel="RESOLVED_IN")

        logger.info(f"Marked commitment {commitment_id!r} as resolved.")
        return True

    # ------------------------------------------------------------------ #
    # Read operations                                                      #
    # ------------------------------------------------------------------ #

    def get_open_commitments(self, owner: Optional[str] = None) -> list[dict]:
        """
        Return all commitments with status='open'.
        Optionally filter by owner (case-insensitive).
        """
        results = []
        for node_id, data in self.graph.nodes(data=True):
            if data.get("type") != "commitment":
                continue
            if data.get("status") != "open":
                continue
            if owner and data.get("owner", "").lower() != owner.lower():
                continue
            results.append({"id": node_id, **data})
        return results

    def get_all_commitments(self) -> list[dict]:
        """Return all commitment nodes regardless of status."""
        return [
            {"id": nid, **data}
            for nid, data in self.graph.nodes(data=True)
            if data.get("type") == "commitment"
        ]

    def get_commitments_for_meeting(self, meeting_id: str) -> list[dict]:
        """Return all commitments from a specific meeting."""
        return [
            {"id": nid, **data}
            for nid, data in self.graph.nodes(data=True)
            if data.get("type") == "commitment" and data.get("meeting_id") == meeting_id
        ]

    def get_person_summary(self) -> dict[str, dict]:
        """
        Return a summary keyed by person: total, open, resolved.
        Useful for the dashboard owner-level view.
        """
        summary: dict[str, dict] = {}
        for _, data in self.graph.nodes(data=True):
            if data.get("type") != "commitment":
                continue
            owner = data.get("owner", "Unknown")
            if owner not in summary:
                summary[owner] = {"total": 0, "open": 0, "resolved": 0}
            summary[owner]["total"] += 1
            summary[owner][data.get("status", "open")] += 1
        return summary

    # ------------------------------------------------------------------ #
    # Persistence                                                          #
    # ------------------------------------------------------------------ #

    def save(self) -> None:
        """Persist graph to disk using pickle."""
        _PERSIST_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(_PERSIST_PATH, "wb") as f:
            pickle.dump(self.graph, f)
        logger.info(f"Graph saved to {_PERSIST_PATH}")

    def _load_if_exists(self) -> None:
        """Load graph from disk if a persisted file exists."""
        if _PERSIST_PATH.exists():
            with open(_PERSIST_PATH, "rb") as f:
                self.graph = pickle.load(f)
            node_count = self.graph.number_of_nodes()
            logger.info(f"Graph loaded from {_PERSIST_PATH} ({node_count} nodes)")
        else:
            logger.info("No existing graph found. Starting fresh.")

    def reset(self) -> None:
        """Wipe the graph. Useful for testing."""
        self.graph = nx.DiGraph()
        if _PERSIST_PATH.exists():
            _PERSIST_PATH.unlink()
        logger.warning("Graph reset.")
