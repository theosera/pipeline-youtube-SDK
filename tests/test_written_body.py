"""What a synthesis or hands-on note holds is the body as it was checked."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import pytest

from pipeline_youtube.handson.schemas import HandsonMocOutput, StepBody, StepPlan
from pipeline_youtube.handson.writer import (
    write_handson_moc,
    write_qa_tips_summary,
    write_step_note,
)
from pipeline_youtube.playlist import VideoMeta
from pipeline_youtube.synthesis.body_validator import validate_chapter_body
from pipeline_youtube.synthesis.chapter import write_chapter
from pipeline_youtube.synthesis.moc import write_moc
from pipeline_youtube.synthesis.scoring import SynthesisChapterBody, SynthesisMoc

_RUN_TIME = datetime(2026, 12, 25, 9, 0)
_VIDEO = VideoMeta(
    video_id="vid001",
    title="t",
    url="https://www.youtube.com/watch?v=vid001",
    duration=600,
    channel="c",
    upload_date="20261201",
    playlist_title=None,
)
# The indent of the first text line decides which of the lines are code.
_BODY = "\n    ```\n    a\n    ```\n```\n<x>\n```"


def _chapter(folder: Path) -> Path:
    chapter = SynthesisChapterBody(1, "c", "core", ["vid001"], _BODY)
    return write_chapter(chapter, folder, run_time=_RUN_TIME, playlist_title="p")


def _moc(folder: Path) -> Path:
    path = folder / "00.md"
    write_moc(SynthesisMoc("t", _BODY), path, run_time=_RUN_TIME, playlist_title="p")
    return path


def _step(folder: Path) -> Path:
    step = StepPlan(index=1, label="s", start_sec=0, end_sec=60, goal="g")
    return write_step_note(
        StepBody(1, "s", _BODY), step, [], None, folder, run_time=_RUN_TIME, video=_VIDEO
    )


def _handson_moc(folder: Path) -> Path:
    path = folder / "00.md"
    write_handson_moc(
        HandsonMocOutput("t", _BODY, ""),
        path,
        run_time=_RUN_TIME,
        video=_VIDEO,
        step_link_targets=frozenset(),
        has_insights=False,
    )
    return path


def _handson_summary(folder: Path) -> Path:
    path = folder / "99.md"
    write_qa_tips_summary(
        HandsonMocOutput("t", "", _BODY), [], {}, path, run_time=_RUN_TIME, video=_VIDEO
    )
    return path


@pytest.mark.parametrize("write", [_chapter, _moc, _step, _handson_moc, _handson_summary])
def test_the_note_holds_the_body_as_it_was_checked(write: Callable[[Path], Path], tmp_path: Path):
    text = write(tmp_path).read_text(encoding="utf-8")
    body = text.split("\n---\n", 1)[1].strip("\n")
    assert validate_chapter_body(body, frozenset()) == body
