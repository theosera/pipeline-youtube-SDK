"""Playlist and video metadata fetching via yt-dlp's Python API.

Uses `extract_flat='in_playlist'` so only metadata is fetched (no
actual video downloads). No YouTube Data API key is required —
yt-dlp scrapes the public playlist page.
"""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import parse_qs, urlencode, urlparse

import yt_dlp  # type: ignore[import-untyped]

from .domain.video import VideoMeta as VideoMeta
from .domain.video import is_youtube_video_id
from .services.confusables import analyze_filename_text
from .services.sanitize import record_alert

_ALLOWED_HOSTS = frozenset(
    {
        "www.youtube.com",
        "youtube.com",
        "m.youtube.com",
        "youtu.be",
    }
)

# Max URL length. YouTube URLs with playlist + timestamp params fit in
# well under 500 chars; anything longer is almost certainly attacker
# padding or an accidental paste of an entirely different payload.
_MAX_URL_LEN = 500

# Per-host path whitelist. `youtu.be` uses short form `/<VIDEO_ID>`;
# canonical hosts use `/watch`, `/playlist`, `/shorts/...`, `/live/...`,
# or a bare `/` when all parameters live in the query string.
_SHORT_PATH_RE = re.compile(r"/[^/]+/?")
_CANONICAL_PATHS = frozenset({"", "/", "/watch", "/watch/", "/playlist", "/playlist/"})
_CANONICAL_PREFIXES = ("/shorts/", "/live/", "/embed/")

# Playlist IDs have no single length (`WL`, `PL…`, `OLAK5uy_…`), only an alphabet.
_PLAYLIST_ID_RE = re.compile(r"[A-Za-z0-9_-]{2,100}")

# `/embed/videoseries?list=…` names a playlist and `/embed/live_stream` a
# channel. Both words have the length of a video ID, so they are excluded by name.
_EMBED_WORDS = frozenset({"videoseries", "live_stream"})


def _validate_path(hostname: str, path: str) -> None:
    if hostname == "youtu.be":
        if path in ("", "/"):
            return
        if _SHORT_PATH_RE.fullmatch(path):
            return
        raise ValueError(f"youtu.be path must be `/VIDEO_ID`: {path!r}")
    # canonical hosts (www/m youtube.com, youtube.com)
    if path in _CANONICAL_PATHS:
        return
    if any(path.startswith(prefix) for prefix in _CANONICAL_PREFIXES):
        return
    raise ValueError(
        f"URL path must be one of /watch, /playlist, /shorts/..., /live/..., /embed/...; got {path!r}"
    )


def _video_id_segment(host: str, path: str) -> str | None:
    """The path segment that names a video, for the URL forms that carry one."""
    segments = path.split("/")
    if host == "youtu.be":
        return segments[1] if len(segments) > 1 and segments[1] else None
    if path.startswith(_CANONICAL_PREFIXES):
        return None if segments[2] in _EMBED_WORDS else segments[2]
    return None


def _canonical_url(host: str, path: str, query: str) -> str:
    """Build the one URL form handed to yt-dlp, from the IDs alone.

    ``v`` and ``list`` are kept together when both are given: some playlists
    (mixes) only open next to a video.
    """
    params = parse_qs(query)
    playlist_id = params.get("list", [None])[0]
    video_id = _video_id_segment(host, path)
    if video_id is None and not path.startswith("/playlist"):
        video_id = params.get("v", [None])[0]

    ids: dict[str, str] = {}
    if video_id is not None:
        if not is_youtube_video_id(video_id):
            raise ValueError(f"video ID must be 11 characters of [A-Za-z0-9_-]: {video_id!r}")
        ids["v"] = video_id
    if playlist_id is not None:
        if _PLAYLIST_ID_RE.fullmatch(playlist_id) is None:
            raise ValueError(f"playlist ID must match [A-Za-z0-9_-]: {playlist_id!r}")
        ids["list"] = playlist_id
    if not ids:
        raise ValueError("URL must name a video or a playlist")
    page = "watch" if "v" in ids else "playlist"
    return f"https://www.youtube.com/{page}?{urlencode(ids)}"


def validate_youtube_url(url: str) -> str:
    """Validate a YouTube playlist or video URL and return its canonical form.

    The input is only read, never passed on: the caller gets a URL rebuilt
    from the IDs it names, so every later reader sees the same host and path.
    Defence layers:

      1. Type + non-empty check
      2. Length cap (reject unusually long payloads)
      3. Scheme whitelist (http / https only)
      4. Host whitelist: the whole authority is one YouTube domain, with
         nothing before or after it
      5. Path pattern per-host (reject unknown surface like `/api/*`)
      6. The IDs match the YouTube alphabet

    Raises ValueError when any layer does not hold.
    """
    if not isinstance(url, str) or not url:
        raise ValueError("URL is empty or not a string")
    if len(url) > _MAX_URL_LEN:
        raise ValueError(f"URL exceeds {_MAX_URL_LEN} chars: {len(url)}")
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"URL scheme must be http/https: {parsed.scheme!r}")
    host = parsed.netloc.lower()
    if host not in _ALLOWED_HOSTS:
        raise ValueError(f"URL host must be a YouTube domain: {parsed.netloc!r}")
    _validate_path(host, parsed.path)
    return _canonical_url(host, parsed.path, parsed.query)


_BASE_OPTS: dict[str, Any] = {
    "quiet": True,
    "no_warnings": True,
    "skip_download": True,
    # Metadata comes from YouTube's own extractors only (matched as a full regex).
    "allowed_extractors": [r"youtube(:.*)?"],
}


def _alert_concealment(context: str, text: str | None) -> None:
    """Surface filename-concealment signals in fetched metadata, once.

    ``fetch_metadata`` is the single boundary where attacker-controllable
    YouTube titles enter the pipeline, so invisible/bidi chars and mixed-script
    homoglyph tokens are detected and logged to the shared sanitize alert trail
    here. The downstream filename/frontmatter chokepoints stay pure and never
    re-alert on the many read/dedup scans that also sanitize the same title.
    """
    report = analyze_filename_text(text)
    if not report.has_signal:
        return
    record_alert(
        context,
        f"filename concealment: {report.invisible_removed} invisible char(s), "
        f"{len(report.mixed_script_tokens)} mixed-script token(s)",
        sample=text or "",
    )


def fetch_metadata(url: str) -> list[VideoMeta]:
    """Fetch metadata for a playlist URL or a single-video URL.

    Returns a list of VideoMeta (single entry for a video URL, multiple
    for a playlist). On a playlist URL, the playlist title is propagated
    to every VideoMeta.playlist_title for downstream folder naming.

    Every returned ``video_id`` satisfies ``is_youtube_video_id``; an entry
    with any other ID is left out and recorded in the alert trail.
    """
    canonical_url = validate_youtube_url(url)
    opts = {**_BASE_OPTS, "extract_flat": "in_playlist"}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info: dict[str, Any] = ydl.extract_info(canonical_url, download=False)  # type: ignore[assignment]

    if info is None:
        return []

    playlist_title: str | None = None
    if info.get("_type") == "playlist":
        playlist_title = info.get("title")
    _alert_concealment("playlist.fetch.playlist_title", playlist_title)

    entries = info.get("entries")
    if entries is None:
        entries = [info]

    videos: list[VideoMeta] = []
    for entry in entries:
        if entry is None:
            continue
        video_id = entry.get("id") or ""
        if not video_id:
            continue
        if not is_youtube_video_id(video_id):
            record_alert(
                "playlist.fetch.video_id",
                "entry left out: the ID is not an 11-character YouTube video ID",
                sample=str(video_id),
            )
            continue
        title = entry.get("title") or ""
        _alert_concealment(f"playlist.fetch.title:{video_id}", title)
        videos.append(
            VideoMeta(
                video_id=video_id,
                title=title,
                url=f"https://www.youtube.com/watch?v={video_id}",
                duration=entry.get("duration"),
                channel=entry.get("channel") or entry.get("uploader"),
                upload_date=entry.get("upload_date"),
                playlist_title=playlist_title,
            )
        )
    return videos
