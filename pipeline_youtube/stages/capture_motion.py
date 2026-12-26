"""Decide whether a Stage 03 clip needs to move or can be one still image.

Slides and screen recordings often do not change during a clip's few seconds.
The clip is first decoded to small grayscale frames; when the picture changes
less than ``MIN_CHANGES_FOR_MOTION`` times (a caption that appears, one slide
change), one frame is enough: the middle of the longest stretch without a
change. Everything else stays animated, and so does a clip that cannot be
measured: the measurement never costs a capture.
"""

from __future__ import annotations

import contextlib
import os
import subprocess
from collections.abc import Sequence
from pathlib import Path

from .capture_backend import CaptureBackend, CaptureBackendError

PROBE_WIDTH = 640
PROBE_HEIGHT = 360
_FRAME_BYTES = PROBE_WIDTH * PROBE_HEIGHT
# A clip has window_seconds * fps frames (18 by default). The cap bounds what is
# read into memory if the file is not what ffmpeg was asked to write.
_MAX_FRAMES = 200

# A frame differs when, in one of its 16x9 cells, more than _CELL_PIXELS pixels
# moved by more than _PIXEL_DELTA of 255 levels. Measured on 480p video: at most
# 1 such pixel in a still slide, and 4 keeps the pointer of a 4K screen
# recording, about 2x3 pixels here, above the line unless it hardly stands out
# (black on mid-gray). An average over the whole frame would miss it.
_CELL = 40
_PIXEL_DELTA = 24
_CELL_PIXELS = 4

# Measured over 18 frames: 0 changes for a still slide, 1 for a caption or a cut,
# 11 or more for slow typing, a moving pointer, scrolling and film.
MIN_CHANGES_FOR_MOTION = 3


def _differs(a: bytes, b: bytes) -> bool:
    for top in range(0, PROBE_HEIGHT, _CELL):
        for left in range(0, PROBE_WIDTH, _CELL):
            changed = 0
            for row in range(top, top + _CELL):
                start = row * PROBE_WIDTH + left
                old, new = a[start : start + _CELL], b[start : start + _CELL]
                if old != new:
                    changed += sum(abs(x - y) > _PIXEL_DELTA for x, y in zip(old, new, strict=True))
            if changed > _CELL_PIXELS:
                return True
    return False


def still_frame_index(frames: Sequence[bytes]) -> int | None:
    """Index of the frame that can stand for the clip, or None when it moves.

    Each frame is compared with the one at the last change, not with its
    neighbour, so a slow movement adds up instead of going unnoticed.
    """
    if not frames:
        return None
    starts = [0]
    for i in range(1, len(frames)):
        if _differs(frames[starts[-1]], frames[i]):
            starts.append(i)
    changes = len(starts) - 1
    if changes >= MIN_CHANGES_FOR_MOTION:
        return None
    if changes and len(frames) <= MIN_CHANGES_FOR_MOTION:
        return None  # too short to tell one cut from motion
    stretches = zip(starts, [*starts[1:], len(frames)], strict=True)
    start, end = max(stretches, key=lambda s: s[1] - s[0])
    return (start + end - 1) // 2


def _read_frames(path: Path) -> list[bytes]:
    """The probe's frames, or an empty list when the file is not a whole probe."""
    limit = _MAX_FRAMES * _FRAME_BYTES
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    with os.fdopen(fd, "rb") as f:
        data = f.read(limit + 1)
    if len(data) > limit or len(data) % _FRAME_BYTES:
        return []
    return [data[i : i + _FRAME_BYTES] for i in range(0, len(data), _FRAME_BYTES)]


def find_still_frame(
    video_path: Path,
    output_path: Path,
    *,
    start_sec: float,
    duration: float,
    fps: int,
    backend: CaptureBackend,
) -> int | None:
    """Frame number (at ``fps``, from ``start_sec``) to keep, or None to animate.

    The probe is written beside ``output_path``, where the backend can write,
    and removed again. A container that outlives a timeout still writes only to
    the probe, so the clip may follow.
    """
    probe = output_path.with_suffix(".probe.raw")
    args = [
        "-ss",
        f"{start_sec:.2f}",
        "-t",
        f"{duration:.2f}",
        "-i",
        str(video_path),
        "-vf",
        f"fps={fps},scale={PROBE_WIDTH}:{PROBE_HEIGHT}:flags=area,format=gray",
        # The frames as the filter numbers them: with an audio track, ffmpeg
        # would otherwise repeat the first one to fill a gap before it.
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-an",
        "-y",
        str(probe),
    ]
    try:
        backend.ffmpeg(args, timeout=120)
        return still_frame_index(_read_frames(probe))
    except (OSError, subprocess.SubprocessError, CaptureBackendError):
        return None
    finally:
        with contextlib.suppress(OSError):
            probe.unlink(missing_ok=True)
