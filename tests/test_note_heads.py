"""Every writer that starts a note has to put plain text in its frontmatter.

One test per writer, reading the file it wrote: a writer that stops going
through ``build_frontmatter`` turns its own test red.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from pipeline_youtube import config
from pipeline_youtube.handson.schemas import HandsonMocOutput, StepBody, StepPlan
from pipeline_youtube.handson.writer import write_handson_moc, write_step_note
from pipeline_youtube.pipeline import NoteReservations, reserve_note_paths
from pipeline_youtube.playlist import VideoMeta
from pipeline_youtube.stages import learning
from pipeline_youtube.synthesis.chapter import write_chapter
from pipeline_youtube.synthesis.moc import write_moc
from pipeline_youtube.synthesis.scoring import SynthesisChapterBody, SynthesisMoc

_RUN_TIME = datetime(2026, 12, 24, 9, 0)
_RAW = "T <%* x %> U"
_PLAIN = "T < %* x % > U"


@pytest.fixture(autouse=True)
def _real_run():
    config.set_dry_run(False)


def _video(title: str = _RAW, playlist: str | None = _RAW) -> VideoMeta:
    return VideoMeta(
        video_id="vid001",
        title=title,
        url="https://www.youtube.com/watch?v=vid001",
        duration=600,
        channel="Test",
        upload_date="20261201",
        playlist_title=playlist,
    )


def _head(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    assert "<%" not in text and "%>" not in text
    return text.split("\n---\n", 1)[0]


def test_reserved_placeholders(tmp_path: Path):
    paths = reserve_note_paths(
        _video(), _RUN_TIME, reservations=NoteReservations(), vault_root=tmp_path
    )
    written = [p for p in paths.values() if p.exists()]
    assert len(written) == 3
    for path in written:
        head = _head(path)
        assert f'title: "{_PLAIN}"' in head
        assert f'playlist: "{_PLAIN}"' in head


def test_learning_note(tmp_path: Path):
    path = tmp_path / "04.md"
    learning._write_md(_video(), _RUN_TIME, path, "body")
    head = _head(path)
    assert f'title: "{_PLAIN}"' in head
    assert f'playlist: "{_PLAIN}"' in head


def test_chapter_note(tmp_path: Path):
    chapter = SynthesisChapterBody(1, _RAW, "core", ["vid001", _RAW], "body")
    head = _head(write_chapter(chapter, tmp_path, run_time=_RUN_TIME, playlist_title=_RAW))
    assert f'title: "{_PLAIN}"' in head
    assert f'playlist: "{_PLAIN}"' in head
    assert f'sources: "vid001, {_PLAIN}"' in head


@pytest.mark.parametrize(("title", "expected"), [(_RAW, _PLAIN), ("", f"{_PLAIN} ハンズオン")])
def test_moc_note(tmp_path: Path, title: str, expected: str):
    path = tmp_path / "00_MOC.md"
    write_moc(SynthesisMoc(title, "body"), path, run_time=_RUN_TIME, playlist_title=_RAW)
    head = _head(path)
    assert f'title: "{expected}"' in head
    assert f'playlist: "{_PLAIN}"' in head


@pytest.mark.parametrize("label", [_RAW, ""])
def test_step_note(tmp_path: Path, label: str):
    step = StepPlan(index=1, label=_RAW, start_sec=0, end_sec=60, goal="g")
    path = write_step_note(
        StepBody(1, label, "body"),
        step,
        [],
        None,
        tmp_path,
        run_time=_RUN_TIME,
        video=_video(),
    )
    assert f'title: "{_PLAIN}"' in _head(path)


@pytest.mark.parametrize(("title", "expected"), [(_RAW, _PLAIN), ("", f"{_PLAIN} ハンズオン")])
def test_handson_moc_note(tmp_path: Path, title: str, expected: str):
    path = tmp_path / "00_MOC.md"
    write_handson_moc(
        HandsonMocOutput(title=title, moc_markdown="body", summary_markdown=""),
        path,
        run_time=_RUN_TIME,
        video=_video(),
        step_link_targets=frozenset(),
        has_insights=False,
    )
    assert f'title: "{expected}"' in _head(path)
