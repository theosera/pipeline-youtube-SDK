"""Source-video sections of the Stage 05 MOC, built without an LLM.

Two sections close ``00_MOC.md``: the list of source videos with the chapters
that draw on them, and one ``時間帯 | 解説`` table per video. The ranges and
their headings are those of the video's 02 summary, so every link opens the
video at the start of a range that exists.

Titles, headings and URLs are external text. They are escaped to stay inside
their table cell or link text; ``write_moc`` then passes the whole body through
``validate_chapter_body`` like any other text. A line which that check refuses is
written without its external text, so no single video stops the stage.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from ..playlist import VideoMeta
from ..sanitize import sanitize_untrusted_text
from ..services.confusables import fold_markdown_mixed_script_confusables
from .body_validator import BodyValidationError, validate_chapter_body
from .chapter import chapter_note_stem
from .scoring import SynthesisChapterBody

if TYPE_CHECKING:
    from ..stages.capture import SummaryRange

SOURCE_VIDEOS_HEADING = "## ソース動画一覧"
TIMELINE_HEADING = "## 動画の時間帯"

_MAX_TEXT_CHARS = 300
# The `#` of an entity such as `&#37;`, which a 02 heading may hold, stays.
_SPECIAL_RE = re.compile(r"([\\`*_\[\]|$~]|(?<!&)#)")


def _plain(text: str) -> str:
    """``text`` on one line, with the characters Markdown and Obsidian act on escaped."""
    cleaned = sanitize_untrusted_text(text, _MAX_TEXT_CHARS, context="synthesis.timeline")
    return _SPECIAL_RE.sub(r"\\\1", " ".join(cleaned.split()))


def _accepted(line: str, fallback: str) -> str:
    """``line``, or ``fallback`` when ``write_moc`` would refuse to write it."""
    try:
        validate_chapter_body(fold_markdown_mixed_script_confusables(line), frozenset())
    except BodyValidationError:
        return fallback
    return line


def _video_line(video: VideoMeta, before: str, after: str = "") -> str:
    """One line linking the video by its title, or by its ID when that is refused."""
    by_id = f"{before}[{video.video_id}]({video.watch_url}){after}"
    title = _plain(video.title or "")
    return _accepted(f"{before}[{title}]({video.watch_url}){after}", by_id) if title else by_id


def _source_videos_section(
    videos: Sequence[VideoMeta], chapters: Sequence[SynthesisChapterBody]
) -> str:
    rows = [SOURCE_VIDEOS_HEADING, "", "| 動画 | 主な貢献章 |", "|---|---|"]
    for video in videos:
        links = [
            f"[[{chapter_note_stem(chapter.chapter_index, chapter.label)}]]"
            for chapter in chapters
            if video.video_id in chapter.source_video_ids
        ]
        rows.append(_video_line(video, "| ", f" | {'、'.join(links) or '—'} |"))
    return "\n".join(rows)


def _timeline_table(video: VideoMeta, ranges: Sequence[SummaryRange]) -> str:
    rows = ["| 時間帯 | 解説 |", "|---|---|"]
    for item in ranges:
        start = f"[{item.start_mmss}]({video.timestamp_url}&t={item.start_sec})"
        cell = f"| {start}〜{item.end_mmss} | "
        rows.append(_accepted(f"{cell}{_plain(item.heading)} |", f"{cell}— |"))
    return "\n".join(rows)


def build_video_sections(
    videos: Sequence[VideoMeta],
    chapters: Sequence[SynthesisChapterBody],
    summary_ranges: Mapping[str, Sequence[SummaryRange]],
) -> str:
    """Markdown for the source-video list and the per-video timelines.

    ``summary_ranges`` maps a video ID to its 02 ranges. A video without ranges
    keeps its row in the list and gets no table.
    """
    parts = [_source_videos_section(videos, chapters)]
    tables = [
        f"{_video_line(video, '### ')}\n\n{_timeline_table(video, ranges)}"
        for video in videos
        if (ranges := summary_ranges.get(video.video_id))
    ]
    if tables:
        parts.extend((TIMELINE_HEADING, *tables))
    return "\n\n".join(parts)
