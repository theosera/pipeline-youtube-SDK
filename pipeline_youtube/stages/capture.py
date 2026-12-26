"""Stage 03: one image at the center of each stage-02 theme range.

Flow:
    1. Parse `[MM:SS ~ MM:SS]` headings from stage 02's 02_Summary md
    2. Download the video via yt-dlp to pipeline-youtube/tmp/ (480p mp4)
    3. For each range, run ffmpeg on a window centered on
       `(start + end) / 2`, duration = `window_seconds`, fps = 5: an
       animated clip, or one still frame when nothing moves in it
    4. Save files into a per-playlist subfolder of
       `Permanent Note/_assets/2026/pipeline-youtube/` as
       `pyt_{video_id}_{idx}.{ext}` — a naming scheme Obsidian's
       Attachment Management leaves alone, nested under a subfolder whose
       name matches the playlist's 01~05 note folders so the captures can
       be deleted alongside them.
    5. Append `[MM:SS ~ MM:SS]\\n![[{playlist_folder}/filename.ext]]`
       blocks to the 03_Capture placeholder md (the embed is path-qualified
       so duplicate basenames across playlists stay unambiguous in Obsidian)
    6. Delete the temp video file

Capture format (WebP vs GIF)
----------------------------
WebP is preferred (~3x smaller than GIF for the same content). Three
extraction strategies are supported, picked automatically in this
priority order:

    1. `direct`: ffmpeg `-c:v libwebp` (1-pass, fastest)
        → needs ffmpeg built with `--enable-libwebp`.
    2. `via_gif2webp`: ffmpeg 2-pass GIF then `gif2webp` conversion
        → works when ffmpeg lacks libwebp but `gif2webp` binary exists
          (e.g. `brew install webp`). Still produces `.webp` output.
    3. `native_gif`: ffmpeg 2-pass GIF only
        → universal fallback, outputs `.gif` files.

The caller can force a strategy via `capture_format="webp"|"gif"|"auto"`.
Default is `"auto"`, which walks the priority order above.

Failures per-range are isolated: if one ffmpeg call fails, the rest
still run and the md records the failure as an HTML comment.
"""

from __future__ import annotations

import contextlib
import errno
import os
import re
import shutil
import stat
import subprocess
import tempfile
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from ..path_safety import ensure_safe_path
from ..playlist import VideoMeta
from ..synthesis.body_validator import validate_chapter_body
from .capture_backend import CaptureBackend, CaptureBackendError, HostCaptureBackend
from .capture_motion import find_still_frame

if TYPE_CHECKING:
    from ..services.cache import Cache

# Resource-class semaphore (Phase 3 A): bounds concurrent video downloads
# (yt-dlp network I/O) independently of the per-video --concurrency. ``None`` =
# unbounded (default, preserves prior behavior). Covers both the Stage 03
# download and the parallel prefetch thread since both go through
# ``_download_video``.
_download_semaphore: threading.BoundedSemaphore | None = None


def configure_download_concurrency(limit: int | None) -> None:
    """Cap concurrent video downloads. ``None`` / <=0 removes the cap."""
    global _download_semaphore
    _download_semaphore = threading.BoundedSemaphore(limit) if limit and limit > 0 else None


# Pipeline-managed subfolder separate from Obsidian's default _assets/2026/img/.
# Reason: Obsidian's Attachment Management plugin treats img/ as an auto-managed
# attachment folder and will rename files to match note titles (`${notename}`
# template) whenever it detects a wiki-link. By using a distinct folder +
# a `pyt_<video_id>_<idx>.webp` naming scheme that doesn't match any note
# title, Attachment Management leaves our files alone.
ASSETS_REL_PATH = "Permanent Note/_assets/2026/pipeline-youtube"
DEFAULT_WINDOW_SECONDS = 3.5
DEFAULT_FPS = 5
DEFAULT_SCALE_HEIGHT = 480
DEFAULT_RESOLUTION = "480"

CaptureFormat = Literal["auto", "webp", "gif"]

_TMP_SWEEP_EXTENSIONS = (".mp4", ".webm", ".m4a", ".mkv")

# Each run_stage_capture call makes one hidden staging directory under the
# assets folder (same filesystem, so a finished image can be hard-linked into
# place, and inside the Docker backend's /assets mount). Obsidian skips
# dot-folders, so a directory left behind by a killed parent stays out of the
# vault's file list.
_STAGING_PREFIX = ".pyt-capture-"
# Upper bound on the -2, -3 ... names tried when publishing, so a folder that
# somehow holds every candidate fails the range instead of looping.
_PUBLISH_MAX_CANDIDATES = 10_000


def _tmp_video_path(video: VideoMeta) -> Path:
    """Stable temp path for a video within the calling process and thread.

    Prefetch chooses this path on the caller before starting its worker.
    A later Stage 03 retry on that caller reuses it after prefetch finishes;
    other processes and threads get separate download and cleanup targets.
    A restarted run no longer resumes fragments from a different identity.

    Directory permissions are tightened to 0o700 (owner-only) at
    creation and on every call so the video binary never becomes
    world-readable on shared hosts.
    """
    import os
    import threading

    project_root = Path(__file__).resolve().parent.parent.parent
    tmp_dir = project_root / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        # Non-POSIX filesystems (e.g. FAT) silently ignore — best-effort.
        os.chmod(tmp_dir, 0o700)
    return tmp_dir / f"{video.video_id}-{os.getpid()}-{threading.get_ident()}.mp4"


@dataclass
class VideoPrefetch:
    """Handle for a background video download started before Stage 02."""

    path: Path
    future: Any  # concurrent.futures.Future[None]

    def wait(self, timeout: float | None = 600.0) -> Exception | None:
        """Block until the download finishes. Returns the exception (if any).

        `timeout=None` blocks until the download thread completes (success
        or failure). Callers that own `path` must wait to completion before
        any fallback download to the same path, otherwise a queued prefetch
        can outlive the timeout and race the fallback on `path`.
        """
        try:
            self.future.result(timeout=timeout)
            return None
        except Exception as exc:  # noqa: BLE001 — propagate as return value
            return exc


def prefetch_video_download(
    video: VideoMeta,
    resolution: str = DEFAULT_RESOLUTION,
    *,
    backend: CaptureBackend | None = None,
) -> VideoPrefetch:
    """Kick off a video download on a daemon thread and return the handle.

    The caller should `wait()` on the handle before calling
    `run_stage_capture(..., prefetched_video_path=handle.path)`.

    `backend` defaults to `HostCaptureBackend()` for backward compat.
    Pass a `DockerCaptureBackend` instance to download inside the
    hardened container (slower per-call due to docker start overhead,
    but eliminates the R1 residual risk).
    """
    from concurrent.futures import ThreadPoolExecutor

    path = _tmp_video_path(video)
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"pyt-dl-{video.video_id}")
    future = executor.submit(_download_video, video.watch_url, path, resolution, backend=backend)
    executor.shutdown(wait=False)  # thread keeps running until task completes
    return VideoPrefetch(path=path, future=future)


def _assert_not_flaglike(path: Path) -> None:
    """Guard against path arguments whose *string form* starts with `-`.

    ffmpeg (and other CLIs) would interpret a leading dash as a flag.
    Our paths are always absolute (built from `project_root / ...`) so
    the string form starts with `/` — this check catches regressions if
    a relative path ever slips in.
    """
    arg = str(path)
    if arg.startswith("-"):
        raise ValueError(f"path argument starts with '-' (flag-like): {arg!r}")


def sweep_stale_tmp(tmp_dir: Path, *, older_than_hours: float = 24.0) -> int:
    """Remove stale video tempfiles left behind by OOM-killed runs.

    Called at CLI startup. Returns the number of files removed.
    Missing dir is a no-op (returns 0).
    """
    if not tmp_dir.exists():
        return 0
    import time

    cutoff = time.time() - older_than_hours * 3600.0
    removed = 0
    for entry in tmp_dir.iterdir():
        if not entry.is_file() or entry.suffix.lower() not in _TMP_SWEEP_EXTENSIONS:
            continue
        try:
            if entry.stat().st_mtime < cutoff:
                entry.unlink(missing_ok=True)
                removed += 1
        except OSError:
            continue
    return removed


# Match '### [MM:SS ~ MM:SS] 見出し' — tolerates full-width ~ and ASCII ~.
_RANGE_PATTERN = re.compile(
    r"^###\s*\[\s*(\d{1,3}):(\d{2})\s*[~〜～]\s*(\d{1,3}):(\d{2})\s*\]\s*(.+?)\s*$",
    re.MULTILINE,
)


@dataclass(frozen=True)
class SummaryRange:
    start_sec: int
    end_sec: int
    heading: str

    @property
    def center_sec(self) -> float:
        return (self.start_sec + self.end_sec) / 2.0

    @property
    def start_mmss(self) -> str:
        mm, ss = divmod(self.start_sec, 60)
        return f"{mm:02d}:{ss:02d}"

    @property
    def end_mmss(self) -> str:
        mm, ss = divmod(self.end_sec, 60)
        return f"{mm:02d}:{ss:02d}"


class CaptureCheckError(Exception):
    """A capture ffmpeg reported as finished is not a complete image (#190)."""


@dataclass(frozen=True)
class CaptureOutcome:
    range: SummaryRange
    image_path: Path | None  # None if extraction failed
    error: str | None = None

    @property
    def success(self) -> bool:
        return self.image_path is not None


@dataclass(frozen=True)
class CaptureResult:
    ranges: list[SummaryRange]
    outcomes: list[CaptureOutcome] = field(default_factory=list)
    video_downloaded: bool = False
    capture_format: str | None = None  # resolved format actually used
    error: str | None = None

    @property
    def success_count(self) -> int:
        return sum(1 for o in self.outcomes if o.success)

    @property
    def failure_count(self) -> int:
        return sum(1 for o in self.outcomes if not o.success)

    @property
    def image_paths(self) -> list[Path]:
        return [o.image_path for o in self.outcomes if o.image_path is not None]


# =====================================================
# ffmpeg capability detection
# =====================================================


ExtractStrategy = Literal["direct", "via_gif2webp", "native_gif"]


@dataclass(frozen=True)
class _FormatChoice:
    ext: Literal["webp", "gif"]
    strategy: ExtractStrategy


def _resolve_capture_format(requested: CaptureFormat, backend: CaptureBackend) -> _FormatChoice:
    """Decide the output extension + extraction strategy.

    Priority for `auto`: libwebp encoder > gif2webp > native GIF.
    Capability probes are delegated to the backend (host or docker) so
    the decision reflects what will actually execute the capture.
    """
    encoders = backend.ffmpeg_encoders()
    has_libwebp = "libwebp" in encoders or "libwebp_anim" in encoders
    has_gif2webp = backend.has_gif2webp()

    if requested == "webp":
        if has_libwebp:
            return _FormatChoice(ext="webp", strategy="direct")
        if has_gif2webp:
            return _FormatChoice(ext="webp", strategy="via_gif2webp")
        raise RuntimeError(
            "capture_format='webp' requested but neither ffmpeg libwebp encoder "
            "nor `gif2webp` binary is available. Install via `brew install webp` "
            "or switch capture_format to 'gif'/'auto'."
        )

    if requested == "gif":
        return _FormatChoice(ext="gif", strategy="native_gif")

    # auto
    if has_libwebp:
        return _FormatChoice(ext="webp", strategy="direct")
    if has_gif2webp:
        return _FormatChoice(ext="webp", strategy="via_gif2webp")
    return _FormatChoice(ext="gif", strategy="native_gif")


# =====================================================
# Public API
# =====================================================


def parse_summary_ranges(summary_md: str) -> list[SummaryRange]:
    """Extract semantic ranges from stage 02's markdown output.

    Only matches the h3 heading format produced by stage 02:
        `### [MM:SS ~ MM:SS] heading text`

    Ignores malformed ranges where end <= start.
    """
    ranges: list[SummaryRange] = []
    for m in _RANGE_PATTERN.finditer(summary_md):
        start = int(m.group(1)) * 60 + int(m.group(2))
        end = int(m.group(3)) * 60 + int(m.group(4))
        heading = m.group(5).strip()
        if end > start:
            ranges.append(SummaryRange(start, end, heading))
    return ranges


def run_stage_capture(
    video: VideoMeta,
    summary_md_path: Path,
    capture_md_path: Path,
    *,
    window_seconds: float = DEFAULT_WINDOW_SECONDS,
    fps: int = DEFAULT_FPS,
    scale_height: int = DEFAULT_SCALE_HEIGHT,
    resolution: str = DEFAULT_RESOLUTION,
    capture_format: CaptureFormat = "auto",
    dry_run: bool = False,
    prefetched_video_path: Path | None = None,
    backend: CaptureBackend | None = None,
    allow_download: bool = True,
    delete_video: bool = True,
    cache: Cache,
    vault_root: Path,
) -> CaptureResult:
    """Download the video, extract one image per range, update the 03 md.

    A range in which nothing moves becomes a still, any other a short clip.

    Image files are named `pyt_{video_id}_{idx}.{ext}` (`-2`, `-3` ... before
    the extension when a same-folder rerun already holds that name) and placed in
    `Permanent Note/_assets/2026/pipeline-youtube/{playlist_folder}/` — a
    per-playlist subfolder (named to match the 01~05 unit folders) inside a
    dedicated assets dir outside Obsidian's Attachment Management
    `${notename}` auto-rename scope. The per-playlist nesting means
    deleting a playlist's 01~05 note folders has a matching assets
    subfolder to drop, so captures never linger as orphans.

    Parameters
    ----------
    capture_format:
        `"auto"` (default): WebP if ffmpeg has libwebp, else GIF.
        `"webp"`: force WebP, error if missing encoder.
        `"gif"`: force GIF (2-pass palette).
    prefetched_video_path:
        Optional existing mp4 file prepared by a background thread
        (see `prefetch_video_download`). When supplied and present,
        the internal yt-dlp download is skipped.
    allow_download:
        Set to `False` for caller-owned local media (``--local-media``). If
        the provided source is missing, Stage 03 fails closed instead of
        consulting the cache or reaching out to YouTube — preserving the
        offline contract and never mixing a downloaded video with
        locally-sourced transcripts.
    cache:
        Injected by the caller: the persistent video cache (a disabled
        ``Cache`` no-ops every lookup/store).
    vault_root:
        Injected vault root (``runtime.vault_root``); the capture assets dir
        is resolved under it via ``ensure_safe_path``.
    """
    if not summary_md_path.exists():
        return CaptureResult(ranges=[], error="summary_md_not_found")

    summary_md = summary_md_path.read_text(encoding="utf-8")
    ranges = parse_summary_ranges(summary_md)

    if not ranges:
        return CaptureResult(ranges=[], error="no_ranges_parsed")

    if dry_run:
        return CaptureResult(ranges=ranges, capture_format=capture_format)

    if backend is None:
        active_backend: CaptureBackend = HostCaptureBackend()
    else:
        active_backend = backend

    try:
        choice = _resolve_capture_format(capture_format, active_backend)
    except RuntimeError as e:
        return CaptureResult(ranges=ranges, error=f"format_unavailable: {e}")

    ext = choice.ext

    # Resolve the assets dir (subject to path safety). Captures are nested
    # under a per-playlist subfolder whose name is taken from the 03_Capture
    # md's parent — i.e. the same `{playlist_folder}` used by the 01~05 unit
    # dirs. Deleting a playlist's 01~05 note folders then maps to one obvious
    # assets subfolder, instead of leaving orphaned webp/gif files behind.
    playlist_folder = capture_md_path.parent.name
    assets_rel = ensure_safe_path(f"{ASSETS_REL_PATH}/{playlist_folder}", vault_root=vault_root)
    assets_dir = vault_root / assets_rel
    assets_dir.mkdir(parents=True, exist_ok=True)

    # `cleanup_path` is the working copy to delete in `finally`. A cache HIT
    # points extraction at the persistent copy, which must NOT be deleted.
    cleanup_path: Path | None = None
    # True only when we actually pull from YouTube (not for prefetched / local
    # media / cache-hit), so `video_downloaded` stays accurate.
    downloaded = False

    if prefetched_video_path is not None and prefetched_video_path.exists():
        tmp_video_path = prefetched_video_path
        # delete_video=False (a caller-owned --local-media file): use it in
        # place — never schedule it for deletion, and don't move it into the
        # cache (cache.put_video may relocate the file).
        if delete_video:
            cleanup_path = prefetched_video_path
            cache.put_video(video.video_id, resolution, prefetched_video_path)
    else:
        if not allow_download:
            # Local media is offline-only: a missing source must not silently
            # fall back to a cached or freshly-downloaded YouTube video.
            return CaptureResult(
                ranges=ranges,
                capture_format=ext,
                error=f"local_media_file_missing: {prefetched_video_path}",
            )
        cached_video = cache.get_video(video.video_id, resolution)
        if cached_video is not None:
            tmp_video_path = cached_video  # reuse persistent copy; do not delete
        else:
            tmp_video_path = _tmp_video_path(video)
            cleanup_path = tmp_video_path
            try:
                _download_video(
                    video.watch_url,
                    tmp_video_path,
                    resolution=resolution,
                    backend=active_backend,
                )
                downloaded = True
            except Exception as e:
                return CaptureResult(
                    ranges=ranges,
                    capture_format=ext,
                    error=f"download_failed: {type(e).__name__}: {e}",
                )
            cache.put_video(video.video_id, resolution, tmp_video_path)

    extractor = _dispatch_extractor(choice.strategy)

    outcomes: list[CaptureOutcome] = []
    success_counter = 0
    staging_dir: Path | None = None
    staging_fd: int | None = None
    assets_fd: int | None = None
    try:
        # ffmpeg creates its output the moment it starts and fills it in
        # 256 KiB writes, so a run that is killed (the subprocess timeout)
        # or stops early leaves a partial file at whatever name it was given
        # (#190). Every image is therefore made in this run's own staging
        # directory, checked, and only then published under its final name.
        #
        # The staging directory sits in the assets folder, which the Docker
        # backend's containers can write, so a name in it can be swapped
        # between the check and the publish. Both directories are therefore
        # opened once, without following a link, and the check and the publish
        # name files relative to those descriptors; the publish then confirms
        # that it linked the file it checked.
        # Windows lacks these secure descriptor flags. Fail the stage with a
        # result instead of raising AttributeError or using a weaker publish
        # fallback; the outer finally still cleans up the working video.
        if any(not hasattr(os, flag) for flag in ("O_DIRECTORY", "O_NOFOLLOW", "O_NONBLOCK")):
            return CaptureResult(
                ranges=ranges,
                video_downloaded=downloaded,
                capture_format=ext,
                error="staging_unavailable: secure_file_operations_not_supported",
            )
        try:
            staging_dir = Path(tempfile.mkdtemp(prefix=_STAGING_PREFIX, dir=assets_dir))
            staging_fd = os.open(staging_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            assets_fd = os.open(assets_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        except OSError as e:
            return CaptureResult(
                ranges=ranges,
                video_downloaded=downloaded,
                capture_format=ext,
                error=f"staging_dir_failed: {type(e).__name__}",
            )
        for rng in ranges:
            image_name = _capture_image_name(video.video_id, success_counter, ext)
            # A rerun in the same minute (e.g. --force-video) reuses this
            # playlist folder, and reserve_note_paths moves its notes to
            # Title-2.md. The pyt_{id}_NN.* the earlier notes embed must not be
            # replaced, so publishing takes the first free name: -2, -3 ...
            # Each range gets a staged name of its own: a published image is a
            # hard link to its staged file, so ffmpeg's -y on a shared name
            # would rewrite an image already published.
            staged_name = f"{len(outcomes):03d}.{ext}"
            staged_path = staging_dir / staged_name

            # The ranges come from an LLM's summary and can lie past the
            # video's end (#167). The window stays centered on the range, and
            # the listed length is not used to refuse or move it: it comes from
            # a flat playlist extract and can be shorter than the video, so a
            # range it calls past the end may still be there, and a window moved
            # back by it would show another moment. A range really past the end
            # gives ffmpeg an empty output, which the check below fails.
            start = max(0.0, rng.center_sec - window_seconds / 2.0)
            try:
                _extract_image(
                    extractor,
                    tmp_video_path,
                    staged_path,
                    start_sec=start,
                    duration=window_seconds,
                    fps=fps,
                    scale_height=scale_height,
                    backend=active_backend,
                )
                checked = _check_capture(staging_fd, staged_name, ext)
                image_path = assets_dir / _publish_capture(
                    staging_fd, staged_name, assets_fd, Path(image_name).stem, f".{ext}", checked
                )
            except subprocess.CalledProcessError as e:
                stderr = (e.stderr or b"").decode("utf-8", errors="replace")[-200:]
                outcomes.append(
                    CaptureOutcome(
                        range=rng,
                        image_path=None,
                        error=f"ffmpeg_exit_{e.returncode}: {stderr}",
                    )
                )
                continue
            except Exception as e:
                outcomes.append(
                    CaptureOutcome(
                        range=rng,
                        image_path=None,
                        error=f"{type(e).__name__}: {e}",
                    )
                )
                continue

            outcomes.append(CaptureOutcome(range=rng, image_path=image_path))
            success_counter += 1

        if outcomes:
            body = _render_body(outcomes)
            _append_body(capture_md_path, body)

        return CaptureResult(
            ranges=ranges,
            outcomes=outcomes,
            video_downloaded=downloaded,
            capture_format=ext,
        )
    finally:
        # Only this run's staging directory: published images are hard links
        # outside it, so removing it takes the staged names, partial outputs
        # and palettes and nothing else. A failure here does not undo an
        # image that was published.
        if staging_fd is not None:
            os.close(staging_fd)
        if assets_fd is not None:
            os.close(assets_fd)
        if staging_dir is not None:
            shutil.rmtree(staging_dir, ignore_errors=True)
        # Only delete the working copy. When `--no-cache` is set the download
        # path above is the working copy, so delete-after-use is preserved.
        if cleanup_path is not None:
            with contextlib.suppress(OSError):
                cleanup_path.unlink(missing_ok=True)


def capture_step_clips(
    video: VideoMeta,
    ranges: list[SummaryRange],
    *,
    assets_subfolder: str,
    window_seconds: float = DEFAULT_WINDOW_SECONDS,
    fps: int = DEFAULT_FPS,
    scale_height: int = DEFAULT_SCALE_HEIGHT,
    resolution: str = DEFAULT_RESOLUTION,
    capture_format: CaptureFormat = "auto",
    dry_run: bool = False,
    backend: CaptureBackend | None = None,
    cache: Cache,
    vault_root: Path,
) -> CaptureResult:
    """Extract one image per pre-built range (hands-on mode): a still or a clip.

    The seam ``run_stage_capture`` cannot provide: it reads and regex-parses
    the Stage 02 md (``[MM:SS ~ MM:SS]``, minutes and seconds only), while
    hands-on steps are planned in integer seconds. Callers construct
    ``SummaryRange`` objects directly (no clock-string parsing) and this
    function reuses the existing machinery: format resolution,
    cached/downloaded source video, the per-range extractor dispatch, per-range
    failure isolation, and the cleanup discipline.

    Differences from ``run_stage_capture`` (both deliberate):

    - Image index follows the RANGE position (``pyt_<id>_h00…``), not a
      success counter, so outcome N always maps to step N even when an
      earlier extraction failed. The ``h`` marks hands-on files so a
      normal-mode run of the same video can never collide on basename.
    - No md is appended here — embedding into the step notes is the
      hands-on writer's job (the md contract of 03_Capture does not exist
      in this mode).

    Degradation contract: a download failure returns ``CaptureResult`` with
    ``error`` set (never raises); a single range failing records its error
    in that outcome and the rest continue.
    """
    if not ranges:
        return CaptureResult(ranges=[], error="no_ranges")

    if dry_run:
        return CaptureResult(ranges=ranges, capture_format=capture_format)

    active_backend: CaptureBackend = backend if backend is not None else HostCaptureBackend()

    try:
        choice = _resolve_capture_format(capture_format, active_backend)
    except RuntimeError as e:
        return CaptureResult(ranges=ranges, error=f"format_unavailable: {e}")
    ext = choice.ext

    assets_rel = ensure_safe_path(f"{ASSETS_REL_PATH}/{assets_subfolder}", vault_root=vault_root)
    assets_dir = vault_root / assets_rel
    assets_dir.mkdir(parents=True, exist_ok=True)

    # Same working-copy discipline as run_stage_capture: a cache HIT points
    # extraction at the persistent copy (never deleted); a fresh download is
    # the working copy, cached then removed in `finally`.
    cleanup_path: Path | None = None
    downloaded = False
    cached_video = cache.get_video(video.video_id, resolution)
    if cached_video is not None:
        tmp_video_path = cached_video
    else:
        tmp_video_path = _tmp_video_path(video)
        cleanup_path = tmp_video_path
        try:
            _download_video(
                video.watch_url, tmp_video_path, resolution=resolution, backend=active_backend
            )
            downloaded = True
        except Exception as e:
            # This early return is outside the extraction try/finally below, so
            # clean up here: yt-dlp may have left a partial (large) file behind.
            with contextlib.suppress(OSError):
                tmp_video_path.unlink(missing_ok=True)
            return CaptureResult(
                ranges=ranges,
                capture_format=ext,
                error=f"download_failed: {type(e).__name__}: {e}",
            )
        cache.put_video(video.video_id, resolution, tmp_video_path)

    extractor = _dispatch_extractor(choice.strategy)
    outcomes: list[CaptureOutcome] = []
    try:
        for idx, rng in enumerate(ranges):
            image_path = assets_dir / _handson_image_name(video.video_id, idx, ext)
            start = max(0.0, rng.center_sec - window_seconds / 2.0)
            try:
                _extract_image(
                    extractor,
                    tmp_video_path,
                    image_path,
                    start_sec=start,
                    duration=window_seconds,
                    fps=fps,
                    scale_height=scale_height,
                    backend=active_backend,
                )
            except subprocess.CalledProcessError as e:
                stderr = (e.stderr or b"").decode("utf-8", errors="replace")[-200:]
                outcomes.append(
                    CaptureOutcome(
                        range=rng,
                        image_path=None,
                        error=f"ffmpeg_exit_{e.returncode}: {stderr}",
                    )
                )
                continue
            except Exception as e:
                outcomes.append(
                    CaptureOutcome(
                        range=rng,
                        image_path=None,
                        error=f"{type(e).__name__}: {e}",
                    )
                )
                continue
            outcomes.append(CaptureOutcome(range=rng, image_path=image_path))

        return CaptureResult(
            ranges=ranges,
            outcomes=outcomes,
            video_downloaded=downloaded,
            capture_format=ext,
        )
    finally:
        if cleanup_path is not None:
            with contextlib.suppress(OSError):
                cleanup_path.unlink(missing_ok=True)


# =====================================================
# Internals
# =====================================================


def _handson_image_name(video_id: str, idx: int, ext: str = "webp") -> str:
    """Hands-on clip filename: ``pyt_{video_id}_h{idx:02d}.{ext}``.

    Range-positional index (see ``capture_step_clips``); the ``h`` infix
    keeps hands-on files disjoint from ``_capture_image_name`` output for
    the same video.
    """
    return f"pyt_{video_id}_h{idx:02d}.{ext}"


def _capture_image_name(video_id: str, idx: int, ext: str = "webp") -> str:
    """Generate a stable image filename that Attachment Management ignores.

    Format: `pyt_{video_id}_{idx:02d}.{ext}` — deliberately does NOT
    match the `${notename}` template Obsidian uses, so the plugin
    treats these files as "not our attachments" and leaves them
    alone. Contiguous zero-padded indices starting from 00.
    """
    return f"pyt_{video_id}_{idx:02d}.{ext}"


def _check_capture(dir_fd: int | None, name: str, ext: str) -> tuple[int, int]:
    """Raise ``CaptureCheckError`` unless ``name`` in ``dir_fd`` looks like a whole image.

    Returns the checked file's ``(st_dev, st_ino)``, which the publish compares.
    Structural checks only, read through one descriptor opened relative to the
    staging directory's (``None``: ``name`` is a whole path), without following a link and without blocking on a
    FIFO: a regular file with one link (a file linked in from elsewhere is not
    one ffmpeg wrote), not empty, the format's signature, and the format's own
    end — a WebP's RIFF size must equal the file size, and a GIF must end with
    its trailer byte. A writer killed part way leaves 0 bytes or a cut-off file,
    and both fail here; a clip that is short but whole passes.
    """
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
    except OSError as e:
        raise CaptureCheckError(f"output_unreadable: {_errno_name(e)}") from None
    with os.fdopen(fd, "rb") as f:
        st = os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode):
            raise CaptureCheckError("output_not_a_regular_file")
        if st.st_nlink != 1:
            raise CaptureCheckError("output_linked")
        if st.st_size == 0:
            raise CaptureCheckError("output_empty")
        head = f.read(12)
        if ext == "webp":
            if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WEBP":
                raise CaptureCheckError("output_not_webp")
            declared = int.from_bytes(head[4:8], "little") + 8
            if declared > st.st_size:
                raise CaptureCheckError("output_truncated")
            if declared < st.st_size:
                raise CaptureCheckError("output_overlong")
        elif ext == "gif":
            if head[:6] not in (b"GIF87a", b"GIF89a"):
                raise CaptureCheckError("output_not_gif")
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\x3b":
                raise CaptureCheckError("output_truncated")
        else:
            raise CaptureCheckError(f"unknown_format: {ext}")
        return st.st_dev, st.st_ino


def _publish_capture(
    src_dir_fd: int, name: str, dst_dir_fd: int, stem: str, ext: str, checked: tuple[int, int]
) -> str:
    """Give a checked image its final name, never replacing a file; return that name.

    Tries ``{stem}{ext}``, then ``{stem}-2{ext}``, ``-3`` ... — the names
    ``resolve_unique_path`` picks — with ``os.link``, which fails when the name
    exists, so a name taken between looking and writing (a concurrent run) is
    skipped rather than overwritten. The link is made between the two directory
    descriptors and does not follow a link, and the new name must then be the
    very file that was checked (``checked``): a staged name swapped between the
    check and the link — for a symbolic link to a file outside, say, by a
    container that can write the staging directory — is unlinked again and the
    range fails. There is no fallback to a rename or a copy: a filesystem
    without hard links fails the range instead. Reasons carry no path.
    """
    for i in range(1, _PUBLISH_MAX_CANDIDATES + 1):
        candidate = f"{stem}{ext}" if i == 1 else f"{stem}-{i}{ext}"
        try:
            os.link(
                name, candidate, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd, follow_symlinks=False
            )
        except FileExistsError:
            continue
        except OSError as e:
            raise CaptureCheckError(f"publish_failed: {_errno_name(e)}") from None
        st = os.stat(candidate, dir_fd=dst_dir_fd, follow_symlinks=False)
        if (st.st_dev, st.st_ino) != checked:
            os.unlink(candidate, dir_fd=dst_dir_fd)
            raise CaptureCheckError("output_replaced")
        return candidate
    raise CaptureCheckError("no_free_name")


def _errno_name(error: OSError) -> str:
    """The error's errno name (``EPERM``), never its message, which names paths."""
    return errno.errorcode.get(error.errno or 0, type(error).__name__)


def _download_video(
    url: str,
    dest: Path,
    resolution: str = "480",
    *,
    backend: CaptureBackend | None = None,
) -> None:
    """Download a single video at <= `resolution` height to `dest`.

    Delegates the actual yt-dlp call to the configured backend (host
    subprocess or hardened container). `backend=None` preserves the
    prefetch-thread signature that existed before R1 hardening and
    defaults to the host backend.
    """
    if dest.exists():
        dest.unlink()

    active = backend or HostCaptureBackend()
    sem = _download_semaphore
    if sem is not None:
        with sem:
            active.download_video(url, dest, resolution=resolution)
    else:
        active.download_video(url, dest, resolution=resolution)


ExtractorFn = Callable[..., None]


def _dispatch_extractor(strategy: ExtractStrategy) -> ExtractorFn:
    if strategy == "direct":
        return _extract_webp_direct
    if strategy == "via_gif2webp":
        return _extract_webp_via_gif2webp
    if strategy == "native_gif":
        return _extract_gif
    raise ValueError(f"unknown strategy: {strategy}")


def _extract_image(
    extractor: ExtractorFn,
    video_path: Path,
    output_path: Path,
    *,
    start_sec: float,
    duration: float,
    fps: int,
    scale_height: int,
    backend: CaptureBackend,
) -> None:
    """Make one range's image: a still when nothing moves in it, else a clip.

    A still that ffmpeg cannot make, or not whole, falls back to the clip. A
    timeout does not: a container outlives its client, and would go on writing
    the still to ``output_path`` under the clip.
    """
    _assert_not_flaglike(video_path)
    _assert_not_flaglike(output_path)
    frame = find_still_frame(
        video_path,
        output_path,
        start_sec=start_sec,
        duration=duration,
        fps=fps,
        backend=backend,
    )
    extract = partial(
        extractor,
        video_path,
        output_path,
        start_sec=start_sec,
        duration=duration,
        fps=fps,
        scale_height=scale_height,
        backend=backend,
    )
    if frame is not None:
        with contextlib.suppress(
            OSError, subprocess.CalledProcessError, CaptureBackendError, CaptureCheckError
        ):
            extract(frame=frame)
            _check_capture(None, str(output_path), output_path.suffix.removeprefix("."))
            return
    extract()


def _video_filter(fps: int, scale_height: int, frame: int | None) -> str:
    """The clip's frames, or only number ``frame`` of them.

    `scale=-2:H` preserves aspect ratio and ensures even width.
    """
    only = "" if frame is None else f"select=eq(n\\,{frame}),"
    return f"fps={fps},{only}scale=-2:{scale_height}:flags=lanczos"


def _extract_webp_direct(
    video_path: Path,
    output_path: Path,
    *,
    start_sec: float,
    duration: float,
    fps: int,
    scale_height: int,
    backend: CaptureBackend,
    frame: int | None = None,
) -> None:
    """Strategy 1: ffmpeg with -c:v libwebp (1-pass, requires libwebp encoder)."""
    _assert_not_flaglike(video_path)
    _assert_not_flaglike(output_path)
    args = [
        "-ss",
        f"{start_sec:.2f}",
        "-t",
        f"{duration:.2f}",
        "-i",
        str(video_path),
        "-vf",
        _video_filter(fps, scale_height, frame),
        "-c:v",
        "libwebp",
        "-loop",
        "0",
        "-an",
        "-y",
        str(output_path),
    ]
    backend.ffmpeg(args, timeout=180)


def _extract_webp_via_gif2webp(
    video_path: Path,
    output_path: Path,
    *,
    start_sec: float,
    duration: float,
    fps: int,
    scale_height: int,
    backend: CaptureBackend,
    frame: int | None = None,
) -> None:
    """Strategy 2: ffmpeg 2-pass GIF then gif2webp conversion.

    Used when ffmpeg lacks libwebp but gif2webp binary is installed
    (typical Homebrew `brew install webp` setup). Produces a `.webp`
    file roughly 3x smaller than the intermediate GIF.
    """
    # Step A: write 2-pass GIF to a sibling temp file
    tmp_gif = output_path.with_suffix(".tmp.gif")
    try:
        _extract_gif(
            video_path,
            tmp_gif,
            start_sec=start_sec,
            duration=duration,
            fps=fps,
            scale_height=scale_height,
            backend=backend,
            frame=frame,
        )
        # Step B: gif2webp converts animated GIF -> animated WebP
        #   -q 75: quality (lossy) — good balance for UI/code captures
        #   -mt: multi-threaded (faster)
        #   -m 6: compression method 6 = max quality/size tradeoff
        args = [
            "-q",
            "75",
            "-m",
            "6",
            "-mt",
            "-quiet",
            str(tmp_gif),
            "-o",
            str(output_path),
        ]
        backend.gif2webp(args, timeout=120)
    finally:
        with contextlib.suppress(OSError):
            tmp_gif.unlink(missing_ok=True)


def _extract_gif(
    video_path: Path,
    output_path: Path,
    *,
    start_sec: float,
    duration: float,
    fps: int,
    scale_height: int,
    backend: CaptureBackend,
    frame: int | None = None,
) -> None:
    """Extract an animated GIF via 2-pass palette (palettegen + paletteuse).

    2-pass gives significantly better color quality than naive 1-pass
    since GIF is limited to 256 colors and needs a curated palette.
    Always available on any ffmpeg build (no external dependencies).
    """
    vf = _video_filter(fps, scale_height, frame)

    _assert_not_flaglike(video_path)
    _assert_not_flaglike(output_path)
    # Pass 1: generate optimized palette
    palette_path = output_path.with_suffix(".palette.png")
    palettegen_args = [
        "-ss",
        f"{start_sec:.2f}",
        "-t",
        f"{duration:.2f}",
        "-i",
        str(video_path),
        "-vf",
        f"{vf},palettegen",
        "-y",
        str(palette_path),
    ]
    backend.ffmpeg(palettegen_args, timeout=120)

    try:
        # Pass 2: apply palette to produce the final GIF
        paletteuse_args = [
            "-ss",
            f"{start_sec:.2f}",
            "-t",
            f"{duration:.2f}",
            "-i",
            str(video_path),
            "-i",
            str(palette_path),
            "-lavfi",
            f"{vf} [x]; [x][1:v] paletteuse",
            "-loop",
            "0",
            "-an",
            "-y",
            str(output_path),
        ]
        backend.ffmpeg(paletteuse_args, timeout=180)
    finally:
        with contextlib.suppress(OSError):
            palette_path.unlink(missing_ok=True)


def _render_body(outcomes: list[CaptureOutcome]) -> str:
    """Render capture md body: one range per block.

    The result is validated like every other note body, with exactly the clips
    rendered here allowed.
    """
    blocks: list[str] = []
    embeds: set[str] = set()
    for outcome in outcomes:
        rng = outcome.range
        header = f"[{rng.start_mmss} ~ {rng.end_mmss}]"
        if outcome.image_path is not None:
            # Qualify the embed with the per-playlist subfolder. Because the
            # same video can be captured into multiple playlist folders (e.g.
            # a rerun creates a new dated folder), bare `![[pyt_<id>_NN.ext]]`
            # links would collide on basename and Obsidian would resolve them
            # ambiguously. `{playlist_folder}/{name}` is a unique path suffix.
            embed = f"{outcome.image_path.parent.name}/{outcome.image_path.name}"
            embeds.add(embed)
            blocks.append(f"{header}\n![[{embed}]]")
        else:
            blocks.append(f"{header}\n(capture failed: {outcome.error})")
    return validate_chapter_body("\n\n".join(blocks) + "\n", embeds)


def _append_body(path: Path, body: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"placeholder md not found: {path}")
    existing = path.read_text(encoding="utf-8")
    if existing.endswith("\n\n"):
        sep = ""
    elif existing.endswith("\n"):
        sep = "\n"
    else:
        sep = "\n\n"
    path.write_text(existing + sep + body, encoding="utf-8")
