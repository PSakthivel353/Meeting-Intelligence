# src/utils/models.py
"""
Shared Pydantic models used across all modules.
Defining them here prevents circular imports and gives a single source of truth.
"""

from __future__ import annotations
from datetime import datetime, timezone
from typing import Optional, Literal
from pydantic import BaseModel, Field
import uuid


class Segment(BaseModel):
    """One timestamped utterance from a speaker, output of transcription."""
    speaker: str
    start: float       # seconds from start of audio
    end: float
    text: str


class Commitment(BaseModel):
    """
    A single commitment extracted from a meeting.
    confidence: 0.0–1.0, where < 0.55 = weak intent ("I'll look into it")
    status: open → resolved or dropped
    """
    id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    meeting_id: str
    owner: str
    text: str                                        # original commitment text
    deadline: Optional[str] = None                  # natural language, e.g. "Friday"
    deadline_parsed: Optional[datetime] = None      # parsed datetime if available
    confidence: float = Field(ge=0.0, le=1.0)
    status: Literal["open", "resolved", "dropped"] = "open"
    resolved_in_meeting: Optional[str] = None       # meeting_id where resolved
    extracted_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class Meeting(BaseModel):
    """Metadata for one processed meeting."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    title: str
    audio_path: Optional[str] = None
    transcript_path: Optional[str] = None
    processed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    participants: list[str] = Field(default_factory=list)
    commitment_ids: list[str] = Field(default_factory=list)


class ExtractionResult(BaseModel):
    """Structured output from the LLM extraction step."""
    commitments: list[Commitment]
    weak_commitments: list[Commitment]   # confidence below threshold
    raw_llm_response: Optional[str] = None
