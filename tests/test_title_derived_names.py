"""Names that come from titles have to stay plain inside paths and embeds."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from pipeline_youtube import config
from pipeline_youtube.obsidian import format_playlist_folder_name, sanitize_title_for_filename
from pipeline_youtube.pipeline import NoteReservations, reserve_note_paths
from pipeline_youtube.playlist import VideoMeta
from pipeline_youtube.stages.capture import CaptureOutcome, SummaryRange, _render_body

_RUN_TIME = datetime(2026, 12, 24, 9, 0)


def _body(folder: str) -> str:
    outcome = CaptureOutcome(
        range=SummaryRange(0, 30, "x"), image_path=Path("/v") / folder / "pyt_a_00.webp"
    )
    return _render_body([outcome])


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("a]] ![[b", "a] ![b"),
        ("a]]] b", "a] b"),
        ("[LLM] talk", "[LLM] talk"),
        ("a%2F..%2Fb", "a .. b"),
        ("a%5c..%5Cb", "a .. b"),
        ("100% done, 50%25", "100% done, 50%25"),
        ("`x` y", "x y"),
        ("a%%b!![c] d!!", "a%b![c] d!!"),
        ("[a](b c", "[a] (b c"),
    ],
)
def test_title_in_a_name(raw: str, expected: str):
    assert sanitize_title_for_filename(raw) == expected


def test_capture_note_keeps_a_normal_embed():
    folder = format_playlist_folder_name(_RUN_TIME, "[LLM] 100% Talk")
    assert f"![[{folder}/pyt_a_00.webp]]" in _body(folder)


@pytest.mark.parametrize(
    "title",
    ["a]] ![[other]] `=x` [[b", "`x` y", "x ` y", "a!![b] c", "[a](b c", "a %% b", "$x$ [a]: b"],
)
def test_capture_note_holds_one_embed_for_any_title(title: str):
    folder = format_playlist_folder_name(_RUN_TIME, title)
    text = _body(folder)
    assert text.count("![[") == 1 and text.count("]]") == 1
    assert f"![[{folder}/pyt_a_00.webp]]" in text


def test_capture_note_is_checked_as_a_whole():
    # A folder that was not named by this code.
    text = _body("a]] ![[other]] <% x %> [[b")
    assert "![[" not in text
    assert "<%" not in text


def test_units_never_share_a_file(tmp_path: Path):
    config.set_dry_run(False)
    video = VideoMeta(
        video_id="vid001",
        title="t",
        url="https://www.youtube.com/watch?v=vid001",
        duration=600,
        channel="Test",
        upload_date="20261201",
        playlist_title="a%2F..%2Fb",
    )
    paths = reserve_note_paths(
        video, _RUN_TIME, reservations=NoteReservations(), vault_root=tmp_path
    )
    assert len(set(paths.values())) == len(paths)
    assert {p.parent.name for p in paths.values()} == {
        format_playlist_folder_name(_RUN_TIME, "a%2F..%2Fb")
    }
