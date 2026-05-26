# main.py
"""
Main pipeline entry point.

Usage:
  python main.py --audio audio/meeting.mp3 --title "Weekly Sync"
  python main.py --transcript transcripts/meeting_abc.json --title "Design Review"
  python main.py --brief "Friday Planning"        # post pre-meeting brief to Slack
  python main.py --reset                          # wipe the graph (for testing)

Pipeline order:
  1. Transcribe audio (or load saved transcript)
  2. Check if any past open commitments were resolved in this new meeting
  3. Extract new commitments from this meeting
  4. Add everything to the graph
  5. Save graph + transcript
  6. (Optional) Post summary to Slack
"""

import argparse
import json
import sys
from pathlib import Path
from datetime import datetime, timezone

from rich.console import Console
from rich.table import Table

from src.transcription.transcriber import transcribe, load_transcript, segments_to_text
from src.extraction.extractor import extract_commitments
from src.graph.store import GraphStore
from src.resolution.tracker import check_resolutions
from src.outputs.slack_notifier import post_meeting_summary, post_pre_meeting_brief
from src.utils.config import CONFIG
from src.utils.logger import get_logger
from src.utils.models import Meeting

logger = get_logger(__name__)
console = Console()


def run_pipeline(audio_path: str = None, transcript_path: str = None, title: str = None):
    """
    Full meeting processing pipeline.

    Args:
        audio_path:      Path to audio file (mp3/wav/m4a).
        transcript_path: Path to previously saved transcript JSON (skip transcription).
        title:           Human-readable meeting title.
    """
    store = GraphStore()
    meeting_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    title = title or f"Meeting {meeting_id}"

    # ── Step 1: Transcription ─────────────────────────────────────────
    if transcript_path:
        console.print(f"[cyan]Loading transcript from {transcript_path}[/cyan]")
        segments = load_transcript(transcript_path)
    elif audio_path:
        save_path = f"transcripts/{meeting_id}.json"
        console.print(f"[cyan]Transcribing {audio_path}...[/cyan]")
        segments = transcribe(audio_path, transcript_save_path=save_path)
    else:
        console.print("[red]Error: provide --audio or --transcript[/red]")
        sys.exit(1)

    console.print(f"[green]✓ {len(segments)} segments transcribed[/green]")

    # ── Step 2: Resolution check (before extracting new commitments) ──
    console.print("[cyan]Checking for resolutions of past commitments...[/cyan]")
    resolved_items = check_resolutions(segments, meeting_id, store)
    if resolved_items:
        console.print(f"[green]✓ {len(resolved_items)} past commitments resolved[/green]")
        for r in resolved_items:
            console.print(f"  ✅ [bold]{r['owner']}[/bold]: {r['text'][:60]}…")
    else:
        console.print("[dim]No past commitments resolved.[/dim]")

    # ── Step 3: Commitment extraction ────────────────────────────────
    console.print("[cyan]Extracting commitments from transcript...[/cyan]")
    transcript_text = segments_to_text(segments)
    extraction = extract_commitments(transcript_text, meeting_id)

    # ── Step 4: Graph storage ─────────────────────────────────────────
    participants = list(set(s.speaker for s in segments))
    meeting = Meeting(
        id=meeting_id,
        title=title,
        audio_path=audio_path,
        transcript_path=transcript_path or f"transcripts/{meeting_id}.json",
        participants=participants,
        commitment_ids=[c.id for c in extraction.commitments],
    )

    store.add_meeting(meeting)
    store.add_commitments(extraction.commitments)
    store.add_commitments(extraction.weak_commitments)  # store weak too, for reference
    store.save()

    # ── Step 5: Console output ────────────────────────────────────────
    _print_results(extraction.commitments, extraction.weak_commitments, resolved_items)

    # ── Step 6: Slack notification ────────────────────────────────────
    if CONFIG["slack"]["enabled"]:
        post_meeting_summary(title, meeting_id, store, resolved_items)

    console.print(f"\n[bold green]Pipeline complete.[/bold green] Meeting ID: [bold]{meeting_id}[/bold]")
    console.print("Run [bold]streamlit run src/outputs/dashboard.py[/bold] to view the dashboard.")

    return meeting_id, extraction


def _print_results(commitments, weak_commitments, resolved_items):
    """Pretty-print extraction results to console using Rich tables."""
    if commitments:
        table = Table(title="Commitments Extracted", show_header=True, header_style="bold cyan")
        table.add_column("Owner", style="bold")
        table.add_column("Commitment")
        table.add_column("Deadline")
        table.add_column("Confidence", justify="right")

        for c in commitments:
            table.add_row(
                c.owner,
                c.text[:65] + ("…" if len(c.text) > 65 else ""),
                c.deadline or "—",
                f"{c.confidence:.0%}",
            )
        console.print(table)
    else:
        console.print("[yellow]No strong commitments found.[/yellow]")

    if weak_commitments:
        console.print(f"\n[dim]Weak intents ({len(weak_commitments)}):[/dim]")
        for c in weak_commitments:
            console.print(f"  [dim]• {c.owner}: {c.text[:60]}… ({c.confidence:.0%})[/dim]")


def main():
    parser = argparse.ArgumentParser(description="Meeting Intelligence Layer")
    parser.add_argument("--audio", help="Path to audio file")
    parser.add_argument("--transcript", help="Path to saved transcript JSON")
    parser.add_argument("--title", help="Meeting title", default=None)
    parser.add_argument("--brief", help="Post pre-meeting brief to Slack for this meeting title")
    parser.add_argument("--reset", action="store_true", help="Reset the graph database")
    args = parser.parse_args()

    if args.reset:
        store = GraphStore()
        store.reset()
        console.print("[yellow]Graph reset.[/yellow]")
        return

    if args.brief:
        store = GraphStore()
        post_pre_meeting_brief(args.brief, store)
        open_items = store.get_open_commitments()
        console.print(f"\n[bold]Open items:[/bold] {len(open_items)}")
        for item in open_items:
            console.print(f"  • [bold]{item['owner']}[/bold]: {item['text'][:70]}")
        return

    run_pipeline(
        audio_path=args.audio,
        transcript_path=args.transcript,
        title=args.title,
    )


if __name__ == "__main__":
    main()
