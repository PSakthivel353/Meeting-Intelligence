# src/transcription/transcriber.py
"""
Transcribes audio files using OpenAI Whisper.
Optionally runs pyannote speaker diarization to label each segment
with a speaker ID (SPEAKER_00, SPEAKER_01, etc.).

Output: list[Segment] — timestamped utterances with speaker labels.
"""

import json
from pathlib import Path
from typing import Optional

import whisper

from src.utils.config import CONFIG
from src.utils.logger import get_logger
from src.utils.models import Segment

logger = get_logger(__name__)


def _load_whisper_model():
    size = CONFIG["whisper"]["model_size"]
    logger.info(f"Loading Whisper model: {size}")
    return whisper.load_model(size)


def _run_diarization(audio_path: str, num_speakers: Optional[int]) -> dict:
    """
    Run pyannote diarization. Returns a dict mapping time windows to speaker IDs.
    Only called when diarization.enabled = true in config.
    """
    try:
        from pyannote.audio import Pipeline
        import torch
    except ImportError:
        logger.warning("pyannote.audio not installed. Skipping diarization.")
        return {}

    hf_token = CONFIG["diarization"]["hf_token"]
    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        use_auth_token=hf_token,
    )

    kwargs = {}
    if num_speakers:
        kwargs["num_speakers"] = num_speakers

    diarization = pipeline(audio_path, **kwargs)

    # Build a list of (start, end, speaker) tuples
    turns = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        turns.append((turn.start, turn.end, speaker))
    return turns


def _assign_speakers(whisper_segments: list[dict], diarization_turns: list) -> list[Segment]:
    """
    Match each Whisper segment to the speaker who was talking at that time.
    Uses midpoint of the segment to find the best-matching diarization window.
    Falls back to 'SPEAKER_00' if no diarization data is available.
    """
    segments = []
    for seg in whisper_segments:
        mid = (seg["start"] + seg["end"]) / 2
        speaker = "SPEAKER_00"  # default fallback

        if diarization_turns:
            for (start, end, spk) in diarization_turns:
                if start <= mid <= end:
                    speaker = spk
                    break

        segments.append(
            Segment(
                speaker=speaker,
                start=seg["start"],
                end=seg["end"],
                text=seg["text"].strip(),
            )
        )
    return segments


def transcribe(audio_path: str, transcript_save_path: Optional[str] = None) -> list[Segment]:
    """
    Main entry point. Transcribes audio and returns a list of Segment objects.

    Args:
        audio_path: Path to .mp3 / .wav / .m4a file.
        transcript_save_path: If provided, saves segments as JSON here.

    Returns:
        List of Segment objects with speaker labels.
    """
    audio_path = str(audio_path)
    logger.info(f"Transcribing: {audio_path}")

    model = _load_whisper_model()
    result = model.transcribe(
        audio_path,
        language=CONFIG["whisper"]["language"],
        verbose=False,
    )

    diarization_turns = []
    if CONFIG["diarization"]["enabled"]:
        logger.info("Running speaker diarization...")
        diarization_turns = _run_diarization(
            audio_path,
            CONFIG["diarization"]["num_speakers"],
        )

    segments = _assign_speakers(result["segments"], diarization_turns)
    logger.info(f"Transcription complete: {len(segments)} segments")

    if transcript_save_path:
        Path(transcript_save_path).parent.mkdir(parents=True, exist_ok=True)
        with open(transcript_save_path, "w") as f:
            json.dump([s.model_dump() for s in segments], f, indent=2, default=str)
        logger.info(f"Transcript saved to {transcript_save_path}")

    return segments


def load_transcript(path: str) -> list[Segment]:
    """Load previously saved transcript JSON back into Segment objects."""
    with open(path, "r") as f:
        data = json.load(f)
    return [Segment(**item) for item in data]


def segments_to_text(segments: list[Segment]) -> str:
    """
    Flatten segments into a readable dialogue string for LLM input.
    Format: 'SPEAKER_00 [0:00]: Let me look into that by Friday.'
    """
    lines = []
    for seg in segments:
        mins = int(seg.start // 60)
        secs = int(seg.start % 60)
        lines.append(f"{seg.speaker} [{mins}:{secs:02d}]: {seg.text}")
    return "\n".join(lines)
