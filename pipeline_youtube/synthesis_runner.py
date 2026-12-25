"""Stage 05 周辺制御 (synthesis runner)。

固有名詞シートのユーザー訂正を反映する用語集を組み立て、Stage 05 統合
(``run_stage_synthesis``) を実行して結果を返す。「Stage 05 の工程管理者」。
統合本体の HOW は ``stages/synthesis`` が持ち、ここは入力準備と起動のみ。
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import click

from .cli_types import CliRequest, ResolvedInput, Runtime
from .glossary import Glossary, correction_glossary, load_sheet
from .playlist import VideoMeta
from .resume import _find_reviewed_summary_md, _iter_summary_notes
from .stages.capture import SummaryRange, parse_summary_ranges
from .stages.synthesis import (
    SynthesisStageResult,
    log_synthesis_preflight,
    run_stage_synthesis,
)
from .synthesis.agents import compute_synthesis_timeouts


def _load_summary_ranges(
    videos: list[VideoMeta],
    playlist_title: str,
    run_time: datetime,
    folder_override: str | None,
    *,
    reviewed_only: bool,
    vault_root: Path,
) -> dict[str, list[SummaryRange]]:
    """Read the time ranges of each video's 02 note, keyed by video ID.

    The first note that has any ranges counts, in the order of
    ``_iter_summary_notes``; a reviewed run takes the reviewed note, as Stage 04
    did. A video whose 02 note is missing or unreadable is left out: the
    timeline is an addition to the MOC, never a reason to stop Stage 05.
    """
    ranges: dict[str, list[SummaryRange]] = {}
    for video in videos:
        try:
            reviewed = (
                _find_reviewed_summary_md(
                    video.video_id, playlist_title, run_time, vault_root=vault_root
                )
                if reviewed_only
                else None
            )
            notes = (
                [reviewed]
                if reviewed
                else _iter_summary_notes(
                    video,
                    playlist_title,
                    run_time,
                    vault_root=vault_root,
                    folder_name=folder_override,
                )
            )
            for note in notes:
                found = parse_summary_ranges(note.read_text(encoding="utf-8", errors="replace"))
                if found:
                    ranges[video.video_id] = found
                    break
        except OSError:
            continue
    return ranges


def run_synthesis(
    request: CliRequest,
    runtime: Runtime,
    resolved: ResolvedInput,
    run_time: datetime,
    synthesis_videos: list[VideoMeta],
    synthesis_bodies: list[str],
    folder_override: str | None,
    proper_noun_sheet_path: Path | None,
) -> SynthesisStageResult:
    """Build the proper-noun glossary and run Stage 05 synthesis."""
    # Apply the user's proper-noun corrections to the Stage 05 output: build a
    # glossary from the sheet's user-corrected rows (correction = canonical,
    # system spelling = alias) and rewrite the MOC + chapters with it.
    proper_noun_glossary: Glossary | None = None
    if proper_noun_sheet_path is not None:
        sheet_glossary = correction_glossary(load_sheet(proper_noun_sheet_path))
        if sheet_glossary.entries:
            proper_noun_glossary = sheet_glossary

    click.echo("\n=== Stage 05 Synthesis (Agent Teams) ===")
    synth_timeouts = compute_synthesis_timeouts(
        len(synthesis_videos), override=runtime.synthesis_timeout
    )
    click.echo(log_synthesis_preflight(len(synthesis_videos), synthesis_bodies, synth_timeouts))
    return run_stage_synthesis(
        synthesis_videos,
        synthesis_bodies,
        run_time=run_time,
        playlist_title=resolved.playlist_title,
        model=request.model,
        agent_models={k: runtime.models[k] for k in ("alpha", "beta", "leader", "reviewer")},
        min_playlist_size=request.min_playlist_size,
        max_chapters=request.max_chapters,
        dry_run=request.dry_run,
        folder_name_override=folder_override,
        synthesis_timeout=runtime.synthesis_timeout,
        profile=runtime.synthesis_profile,
        proper_noun_glossary=proper_noun_glossary,
        summary_ranges=_load_summary_ranges(
            synthesis_videos,
            resolved.playlist_title,
            run_time,
            folder_override,
            reviewed_only=request.resume_reviewed,
            vault_root=runtime.vault_root,
        ),
        cache=runtime.cache,
        vault_root=runtime.vault_root,
    )
