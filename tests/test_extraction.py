# tests/test_extraction.py
"""
Unit tests for the commitment extractor.

These tests mock the Groq API call so no real API key is needed.
Run with: pytest tests/
"""

import pytest
from unittest.mock import patch, MagicMock
from src.extraction.extractor import _parse_llm_response, _parse_deadline, extract_commitments


# ── _parse_llm_response ──────────────────────────────────────────────

def test_parse_clean_json():
    raw = '[{"owner": "SPEAKER_01", "text": "Send report", "deadline": "Friday", "confidence": 0.9}]'
    result = _parse_llm_response(raw, "meeting_001")
    assert len(result) == 1
    assert result[0]["owner"] == "SPEAKER_01"
    assert result[0]["confidence"] == 0.9


def test_parse_json_with_markdown_fences():
    raw = '```json\n[{"owner": "Alice", "text": "Write tests", "deadline": null, "confidence": 0.85}]\n```'
    result = _parse_llm_response(raw, "meeting_001")
    assert len(result) == 1
    assert result[0]["owner"] == "Alice"


def test_parse_empty_array():
    result = _parse_llm_response("[]", "meeting_001")
    assert result == []


def test_parse_invalid_json_returns_empty():
    result = _parse_llm_response("This is not JSON at all", "meeting_001")
    assert result == []


def test_parse_json_embedded_in_prose():
    raw = 'Here are the commitments: [{"owner": "Bob", "text": "Fix bug", "deadline": null, "confidence": 0.75}] Done.'
    result = _parse_llm_response(raw, "meeting_001")
    assert len(result) == 1
    assert result[0]["text"] == "Fix bug"


# ── _parse_deadline ──────────────────────────────────────────────────

def test_parse_deadline_none():
    assert _parse_deadline(None) is None


def test_parse_deadline_empty():
    assert _parse_deadline("") is None


def test_parse_deadline_future():
    result = _parse_deadline("next Friday")
    # dateparser should return something ISO-formatted
    assert result is None or "T" in result  # ISO format contains 'T'


# ── extract_commitments (integration, mocked LLM) ────────────────────

MOCK_LLM_OUTPUT = '''[
  {"owner": "SPEAKER_00", "text": "Send the proposal to the client", "deadline": "Monday", "confidence": 0.92},
  {"owner": "SPEAKER_01", "text": "Review the design mockups", "deadline": null, "confidence": 0.78},
  {"owner": "SPEAKER_02", "text": "I will maybe look at that", "deadline": null, "confidence": 0.35}
]'''


@patch("src.extraction.extractor._call_llm", return_value=MOCK_LLM_OUTPUT)
def test_extract_separates_by_threshold(mock_llm):
    result = extract_commitments("Fake transcript text", "meeting_test")

    # Default threshold is 0.55, so 0.35 should go to weak
    assert len(result.commitments) == 2
    assert len(result.weak_commitments) == 1
    assert result.weak_commitments[0].confidence == 0.35


@patch("src.extraction.extractor._call_llm", return_value=MOCK_LLM_OUTPUT)
def test_extract_applies_speaker_map(mock_llm):
    speaker_map = {"SPEAKER_00": "Alice", "SPEAKER_01": "Bob"}
    result = extract_commitments("Fake transcript", "meeting_test", speaker_map=speaker_map)

    owners = [c.owner for c in result.commitments]
    assert "Alice" in owners
    assert "Bob" in owners


@patch("src.extraction.extractor._call_llm", return_value="[]")
def test_extract_handles_no_commitments(mock_llm):
    result = extract_commitments("Nothing happened in this meeting.", "meeting_empty")
    assert result.commitments == []
    assert result.weak_commitments == []
