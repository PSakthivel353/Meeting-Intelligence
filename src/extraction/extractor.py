# src/extraction/extractor.py
"""
Extracts commitments from meeting transcripts using Groq's LLaMA3.

Uses few-shot prompting to return structured JSON with:
  - owner (who committed)
  - text (what they committed to)
  - deadline (natural language)
  - confidence (0.0–1.0)

Then validates with Pydantic and separates strong from weak commitments.
"""

import json
import re
from typing import Optional

import dateparser
from groq import Groq

from src.utils.config import CONFIG
from src.utils.logger import get_logger
from src.utils.models import Commitment, ExtractionResult

logger = get_logger(__name__)

_SYSTEM_PROMPT = """You are a meeting analyst. Extract every commitment made in the transcript below.

A commitment is when someone agrees to DO something — an action, a deliverable, or a follow-up.
Classify confidence:
  - 1.0 = definite: "I will send the report by Friday"
  - 0.8 = strong: "I'll get that done this week"
  - 0.6 = moderate: "I should be able to finish that"
  - 0.4 = weak: "I'll try to look into it"
  - 0.2 = vague: "Sure, yeah, maybe"

Return ONLY a JSON array. No prose, no markdown fences. Each element:
{
  "owner": "SPEAKER_01",
  "text": "Send the Q3 report to the client",
  "deadline": "Friday",
  "confidence": 0.9
}

If no deadline is mentioned, set "deadline" to null.
If there are no commitments, return an empty array [].
"""

_FEW_SHOT_EXAMPLES = """
EXAMPLE TRANSCRIPT:
SPEAKER_00 [0:12]: Can someone send the budget spreadsheet to finance?
SPEAKER_01 [0:15]: Yeah I'll do that by end of day today.
SPEAKER_00 [0:45]: We also need to schedule the client demo.
SPEAKER_02 [0:48]: I'll look into that.

EXAMPLE OUTPUT:
[
  {"owner": "SPEAKER_01", "text": "Send budget spreadsheet to finance", "deadline": "end of day today", "confidence": 0.95},
  {"owner": "SPEAKER_02", "text": "Look into scheduling the client demo", "deadline": null, "confidence": 0.40}
]
"""


def _call_llm(transcript_text: str, meeting_id: str, attempt: int = 1) -> str:
    """Call Groq API and return raw text response."""
    client = Groq(api_key=CONFIG["groq"]["api_key"])

    user_message = f"{_FEW_SHOT_EXAMPLES}\n\nNOW EXTRACT FROM THIS TRANSCRIPT:\n{transcript_text}"

    response = client.chat.completions.create(
        model=CONFIG["groq"]["model"],
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        temperature=0.1,   # low temperature = more deterministic JSON
        max_tokens=2000,
    )
    return response.choices[0].message.content


def _parse_llm_response(raw: str, meeting_id: str) -> list[dict]:
    """
    Safely parse LLM output. Strips markdown fences if the model
    added them despite instructions, then parses JSON.
    """
    # Strip ```json ... ``` if present
    clean = re.sub(r"```(?:json)?", "", raw).strip().strip("`").strip()

    # Find the JSON array even if surrounded by extra text
    match = re.search(r"\[.*\]", clean, re.DOTALL)
    if not match:
        logger.warning("No JSON array found in LLM response.")
        return []

    try:
        data = json.loads(match.group())
        return data if isinstance(data, list) else []
    except json.JSONDecodeError as e:
        logger.error(f"JSON decode error: {e}\nRaw: {raw[:300]}")
        return []


def _parse_deadline(deadline_str: Optional[str]) -> Optional[str]:
    """
    Use dateparser to convert natural language deadlines to ISO datetime strings.
    Returns None if unparseable.
    """
    if not deadline_str:
        return None
    parsed = dateparser.parse(deadline_str, settings={"PREFER_DATES_FROM": "future"})
    return parsed.isoformat() if parsed else None


def extract_commitments(
    transcript_text: str,
    meeting_id: str,
    speaker_map: Optional[dict] = None,
) -> ExtractionResult:
    """
    Main extraction pipeline.

    Args:
        transcript_text: Full dialogue string from segments_to_text().
        meeting_id: ID of the current meeting (stamped on each commitment).
        speaker_map: Optional dict mapping SPEAKER_00 → real name.

    Returns:
        ExtractionResult with .commitments (strong) and .weak_commitments.
    """
    threshold = CONFIG["extraction"]["confidence_threshold"]
    max_retries = CONFIG["extraction"]["max_retries"]

    raw_response = None
    items = []

    for attempt in range(1, max_retries + 1):
        try:
            logger.info(f"LLM extraction attempt {attempt}/{max_retries}")
            raw_response = _call_llm(transcript_text, meeting_id, attempt)
            items = _parse_llm_response(raw_response, meeting_id)
            if items is not None:  # even empty list is valid
                break
        except Exception as e:
            logger.error(f"LLM call failed (attempt {attempt}): {e}")
            if attempt == max_retries:
                raise

    strong, weak = [], []
    for item in items:
        # Resolve speaker ID to real name if mapping provided
        owner = item.get("owner", "Unknown")
        if speaker_map and owner in speaker_map:
            owner = speaker_map[owner]

        deadline_str = item.get("deadline")
        deadline_parsed_str = _parse_deadline(deadline_str)

        commitment = Commitment(
            meeting_id=meeting_id,
            owner=owner,
            text=item.get("text", "").strip(),
            deadline=deadline_str,
            deadline_parsed=deadline_parsed_str,
            confidence=float(item.get("confidence", 0.5)),
        )

        if commitment.confidence >= threshold:
            strong.append(commitment)
        else:
            weak.append(commitment)

    logger.info(
        f"Extracted {len(strong)} commitments, {len(weak)} weak intents "
        f"(threshold={threshold})"
    )

    return ExtractionResult(
        commitments=strong,
        weak_commitments=weak,
        raw_llm_response=raw_response,
    )
