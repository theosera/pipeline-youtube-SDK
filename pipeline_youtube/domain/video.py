"""Domain entity: a single video's metadata (pure contract, no behavior deps)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TypeGuard

_YOUTUBE_VIDEO_ID_RE = re.compile(r"[A-Za-z0-9_-]{11}")


def is_youtube_video_id(value: object) -> TypeGuard[str]:
    """True for the 11-character ID that names one YouTube video.

    The ID becomes part of file names, so everything downstream of the fetch
    boundary relies on this shape.
    """
    return isinstance(value, str) and _YOUTUBE_VIDEO_ID_RE.fullmatch(value) is not None


@dataclass(frozen=True)
class VideoMeta:
    video_id: str
    title: str
    url: str
    duration: int | None  # seconds, may be None on flat-playlist mode
    channel: str | None
    upload_date: str | None  # YYYYMMDD format from yt-dlp
    playlist_title: str | None

    @property
    def watch_url(self) -> str:
        return f"https://www.youtube.com/watch?v={self.video_id}"

    @property
    def timestamp_url(self) -> str:
        """Base URL suitable for appending &t=<seconds>."""
        return self.watch_url
