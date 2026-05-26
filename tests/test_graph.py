# tests/test_graph.py
"""
Unit tests for the GraphStore.
Uses a fresh in-memory graph (reset before each test) so tests don't
interfere with a real persisted graph.
"""

import pytest
from unittest.mock import patch
from src.graph.store import GraphStore
from src.utils.models import Commitment, Meeting
from datetime import datetime


@pytest.fixture
def store(tmp_path):
    """Fresh store pointing to a temp path so nothing is persisted between tests."""
    with patch("src.graph.store._PERSIST_PATH", tmp_path / "graph.pkl"):
        s = GraphStore()
        yield s


def _make_meeting(title="Test Meeting") -> Meeting:
    return Meeting(id="meet_001", title=title, participants=["Alice", "Bob"])


def _make_commitment(owner="Alice", text="Send report", confidence=0.9) -> Commitment:
    return Commitment(
        meeting_id="meet_001",
        owner=owner,
        text=text,
        deadline="Friday",
        confidence=confidence,
    )


# ── add and query ────────────────────────────────────────────────────

def test_add_and_get_open_commitments(store):
    store.add_meeting(_make_meeting())
    c = _make_commitment()
    store.add_commitments([c])

    open_items = store.get_open_commitments()
    assert len(open_items) == 1
    assert open_items[0]["text"] == "Send report"


def test_filter_open_by_owner(store):
    store.add_meeting(_make_meeting())
    store.add_commitments([
        _make_commitment(owner="Alice", text="Task A"),
        _make_commitment(owner="Bob", text="Task B"),
    ])

    alice_items = store.get_open_commitments(owner="Alice")
    assert all(c["owner"] == "Alice" for c in alice_items)
    assert len(alice_items) == 1


def test_get_commitments_for_meeting(store):
    store.add_meeting(_make_meeting())
    store.add_commitments([_make_commitment()])

    items = store.get_commitments_for_meeting("meet_001")
    assert len(items) == 1


# ── mark resolved ────────────────────────────────────────────────────

def test_mark_resolved(store):
    store.add_meeting(_make_meeting())
    c = _make_commitment()
    store.add_commitments([c])

    success = store.mark_resolved(c.id, "meet_002")
    assert success is True

    open_items = store.get_open_commitments()
    assert len(open_items) == 0  # no longer open

    all_items = store.get_all_commitments()
    resolved = [i for i in all_items if i["status"] == "resolved"]
    assert len(resolved) == 1


def test_mark_resolved_nonexistent_returns_false(store):
    result = store.mark_resolved("nonexistent_id", "meet_002")
    assert result is False


# ── person summary ───────────────────────────────────────────────────

def test_person_summary(store):
    store.add_meeting(_make_meeting())
    store.add_commitments([
        _make_commitment(owner="Alice", text="Task 1"),
        _make_commitment(owner="Alice", text="Task 2"),
        _make_commitment(owner="Bob", text="Task 3"),
    ])

    summary = store.get_person_summary()
    assert summary["Alice"]["total"] == 2
    assert summary["Alice"]["open"] == 2
    assert summary["Bob"]["total"] == 1


# ── reset ────────────────────────────────────────────────────────────

def test_reset_clears_graph(store):
    store.add_meeting(_make_meeting())
    store.add_commitments([_make_commitment()])
    store.reset()

    assert len(store.get_all_commitments()) == 0
