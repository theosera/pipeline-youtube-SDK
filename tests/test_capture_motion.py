"""Stage 03 makes a still image of a range in which nothing moves."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from pipeline_youtube.playlist import VideoMeta
from pipeline_youtube.services.cache import Cache
from pipeline_youtube.stages import capture as capture_stage
from pipeline_youtube.stages import capture_motion
from pipeline_youtube.stages.capture import (
    SummaryRange,
    _dispatch_extractor,
    _extract_image,
    capture_step_clips,
    run_stage_capture,
)
from pipeline_youtube.stages.capture_backend import CaptureBackendError, HostCaptureBackend
from pipeline_youtube.stages.capture_motion import (
    PROBE_HEIGHT,
    PROBE_WIDTH,
    find_still_frame,
    still_frame_index,
)

W, H = PROBE_WIDTH, PROBE_HEIGHT


def _frame(level: int = 200, box: tuple[int, int, int, int] | None = None) -> bytes:
    """A flat frame, with an optional black box given as (x, y, width, height)."""
    data = bytearray([level]) * (W * H)
    if box is not None:
        x, y, width, height = box
        for row in range(y, y + height):
            data[row * W + x : row * W + x + width] = bytes(width)
    return bytes(data)


A, B, C, D = (_frame(level) for level in (40, 90, 140, 190))


class TestStillFrameIndex:
    @pytest.mark.parametrize(
        ("frames", "index"),
        [
            ([A] * 18, 8),
            ([A] * 17 + [B], 8),
            ([A] * 5 + [B] * 13, 11),
            ([A] * 3 + [B] * 11 + [C] * 4, 8),
            ([A], 0),
        ],
    )
    def test_middle_of_the_longest_stretch(self, frames: list[bytes], index: int) -> None:
        assert still_frame_index(frames) == index

    def test_three_changes_are_motion(self) -> None:
        assert still_frame_index([A] * 9 + [B] * 3 + [C] * 3 + [D] * 3) is None

    def test_no_frames(self) -> None:
        assert still_frame_index([]) is None

    def test_noise_is_no_change(self) -> None:
        noisy = [bytes(200 + (i * 7 + n) % 24 for i in range(W * H)) for n in range(4)]
        assert still_frame_index(noisy) == 1

    @pytest.mark.parametrize(("pixels", "index"), [(4, 8), (5, None)])
    def test_a_few_pixels_are_no_change(self, pixels: int, index: int | None) -> None:
        """Each frame has its own ``pixels`` dark ones, all inside one cell."""
        frames = [_frame()] + [_frame(box=(40, 40 + n, pixels, 1)) for n in range(17)]
        # Two such frames differ by both of their marks; compare with a plain one.
        frames[2::2] = [_frame()] * 8
        assert still_frame_index(frames) == index

    def test_the_pointer_of_a_4k_screen_is_motion(self) -> None:
        """It is 12x19 there, so about 2x3 in the probe."""
        frames = [_frame(box=(40 + 4 * n, 60, 2, 3)) for n in range(6)]
        assert still_frame_index(frames) is None

    def test_a_window_too_short_to_count_is_motion_when_it_changes(self) -> None:
        assert still_frame_index([A, B, B]) is None
        assert still_frame_index([A, A, A]) == 1

    def test_a_slow_change_adds_up(self) -> None:
        """No frame differs from its neighbour, yet the picture does change."""
        assert still_frame_index([_frame(100 + 5 * n) for n in range(18)]) is None


class _Backend:
    """Writes ``frames`` for a probe and a small WebP for an image."""

    name = "fake"

    def __init__(self, frames: list[bytes]) -> None:
        self.frames = frames
        self.probes: list[list[str]] = []
        self.images: list[list[str]] = []

    def ffmpeg_encoders(self) -> frozenset[str]:
        return frozenset({"libwebp"})

    def has_gif2webp(self) -> bool:
        return False

    def ffmpeg(self, args: list[str], *, timeout: int) -> None:
        if "rawvideo" in args:
            self.probes.append(args)
            Path(args[-1]).write_bytes(b"".join(self.frames))
        else:
            self.images.append(args)
            Path(args[-1]).write_bytes(b"RIFF\x04\x00\x00\x00WEBP")

    def gif2webp(self, args: list[str], *, timeout: int) -> None:
        raise AssertionError("not used")

    def download_video(self, url: str, dest: Path, *, resolution: str) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"mp4")


def _find(tmp_path: Path, backend: object) -> int | None:
    return find_still_frame(
        tmp_path / "v.mp4",
        tmp_path / "000.webp",
        start_sec=3.0,
        duration=3.5,
        fps=5,
        backend=backend,  # type: ignore[arg-type]
    )


class TestFindStillFrame:
    def test_reads_the_same_window_and_leaves_nothing(self, tmp_path: Path) -> None:
        backend = _Backend([A] * 18)

        assert _find(tmp_path, backend) == 8
        (probe,) = backend.probes
        assert probe[:6] == ["-ss", "3.00", "-t", "3.50", "-i", str(tmp_path / "v.mp4")]
        assert probe[probe.index("-vf") + 1].startswith("fps=5,")
        assert probe[probe.index("-fps_mode") + 1] == "passthrough"
        assert list(tmp_path.iterdir()) == []

    @pytest.mark.parametrize(
        "error",
        [
            subprocess.CalledProcessError(1, ["ffmpeg"]),
            subprocess.TimeoutExpired(["ffmpeg"], 1),
            FileNotFoundError("ffmpeg"),
            CaptureBackendError("no mount"),
        ],
    )
    def test_a_failed_probe_means_animate(self, tmp_path: Path, error: Exception) -> None:
        class Failing(_Backend):
            def ffmpeg(self, args: list[str], *, timeout: int) -> None:
                Path(args[-1]).write_bytes(A)
                raise error

        assert _find(tmp_path, Failing([])) is None
        assert list(tmp_path.iterdir()) == []

    def test_a_cut_off_probe_means_animate(self, tmp_path: Path) -> None:
        assert _find(tmp_path, _Backend([A, A, A[:-1]])) is None

    def test_an_oversized_probe_is_not_read(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(capture_motion, "_MAX_FRAMES", 2)
        assert _find(tmp_path, _Backend([A] * 3)) is None

    @pytest.mark.parametrize("kind", ["fifo", "symlink"])
    def test_a_probe_that_is_no_plain_file_means_animate(self, tmp_path: Path, kind: str) -> None:
        outside = tmp_path / "outside"
        outside.write_bytes(A * 18)

        class Planting(_Backend):
            def ffmpeg(self, args: list[str], *, timeout: int) -> None:
                if kind == "fifo":
                    os.mkfifo(args[-1])
                else:
                    Path(args[-1]).symlink_to(outside)

        assert _find(tmp_path, Planting([])) is None
        assert outside.read_bytes() == A * 18


STILL_FILTER = "fps=5,select=eq(n\\,8),scale=-2:480:flags=lanczos"
CLIP_FILTER = "fps=5,scale=-2:480:flags=lanczos"
MOVING = [A, B, C, D] * 4


def _video() -> VideoMeta:
    return VideoMeta(
        video_id="abcdefghijk",
        title="T",
        url="https://www.youtube.com/watch?v=abcdefghijk",
        duration=600,
        channel=None,
        upload_date=None,
        playlist_title="PL",
    )


@pytest.mark.parametrize(("frames", "expected"), [([A] * 18, STILL_FILTER), (MOVING, CLIP_FILTER)])
class TestStagesChoose:
    def test_stage_03(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        frames: list[bytes],
        expected: str,
    ) -> None:
        monkeypatch.setattr(
            capture_stage, "_tmp_video_path", lambda _video: tmp_path / "tmp" / "v.mp4"
        )
        note = tmp_path / "PL" / "T.md"
        note.parent.mkdir()
        note.write_text("---\ntitle: T\n---\n", encoding="utf-8")
        summary = tmp_path / "summary.md"
        summary.write_text("### [00:10 ~ 00:20] A\n", encoding="utf-8")
        backend = _Backend(frames)

        result = run_stage_capture(
            _video(),
            summary_md_path=summary,
            capture_md_path=note,
            backend=backend,  # type: ignore[arg-type]
            cache=Cache(root=tmp_path / "cache", enabled=False),
            vault_root=tmp_path,
        )

        assert result.success_count == 1
        (image,) = backend.images
        assert image[image.index("-vf") + 1] == expected
        assert [p.name for p in result.image_paths[0].parent.iterdir()] == [
            result.image_paths[0].name
        ]

    def test_hands_on(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        frames: list[bytes],
        expected: str,
    ) -> None:
        monkeypatch.setattr(
            capture_stage, "_tmp_video_path", lambda _video: tmp_path / "tmp" / "v.mp4"
        )
        backend = _Backend(frames)

        result = capture_step_clips(
            _video(),
            [SummaryRange(10, 20, "step")],
            assets_subfolder="f",
            backend=backend,  # type: ignore[arg-type]
            cache=Cache(root=tmp_path / "cache", enabled=False),
            vault_root=tmp_path,
        )

        assert result.success_count == 1
        (image,) = backend.images
        assert image[image.index("-vf") + 1] == expected
        assert [p.name for p in result.image_paths[0].parent.iterdir()] == [
            result.image_paths[0].name
        ]


@pytest.mark.parametrize("broken", ["error", "backend", "empty", "cut off"])
def test_a_still_that_cannot_be_made_becomes_a_clip(tmp_path: Path, broken: str) -> None:
    class NoStill(_Backend):
        def ffmpeg(self, args: list[str], *, timeout: int) -> None:
            super().ffmpeg(args, timeout=timeout)
            if "select=" in args[args.index("-vf") + 1]:
                whole = Path(args[-1]).read_bytes()
                Path(args[-1]).write_bytes(whole[:-1] if broken == "cut off" else b"")
                if broken == "error":
                    raise subprocess.CalledProcessError(1, ["ffmpeg"])
                if broken == "backend":
                    raise CaptureBackendError("not ready")

    backend = NoStill([A] * 18)
    image = tmp_path / "000.webp"
    _make(tmp_path / "v.mp4", image, "direct", backend)

    assert [args[args.index("-vf") + 1] for args in backend.images] == [STILL_FILTER, CLIP_FILTER]
    assert image.stat().st_size > 0


@pytest.mark.parametrize(("video", "image"), [("-v.mp4", "0.webp"), ("v.mp4", "-0.webp")])
def test_a_path_that_looks_like_an_option_reaches_no_ffmpeg(video: str, image: str) -> None:
    backend = _Backend([A] * 18)
    with pytest.raises(ValueError):
        _make(Path(video), Path(image), "direct", backend)

    assert backend.probes == backend.images == []


def test_a_still_that_times_out_is_not_followed_by_a_clip(tmp_path: Path) -> None:
    class SlowStill(_Backend):
        def ffmpeg(self, args: list[str], *, timeout: int) -> None:
            super().ffmpeg(args, timeout=timeout)
            if "select=" in args[args.index("-vf") + 1]:
                raise subprocess.TimeoutExpired(["ffmpeg"], timeout)

    backend = SlowStill([A] * 18)
    with pytest.raises(subprocess.TimeoutExpired):
        _make(tmp_path / "v.mp4", tmp_path / "000.webp", "direct", backend)

    assert [args[args.index("-vf") + 1] for args in backend.images] == [STILL_FILTER]


def _make(video: Path, image: Path, strategy: str, backend: object, start: float = 1.0) -> None:
    _extract_image(
        _dispatch_extractor(strategy),  # type: ignore[arg-type]
        video,
        image,
        start_sec=start,
        duration=3.5,
        fps=5,
        scale_height=480,
        backend=backend,  # type: ignore[arg-type]
    )


def _strategies() -> list[str]:
    if shutil.which("ffmpeg") is None:
        return []
    encoders = HostCaptureBackend().ffmpeg_encoders()
    return [
        *(["direct"] if "libwebp" in encoders else []),
        *(["via_gif2webp"] if shutil.which("gif2webp") else []),
        "native_gif",
    ]


BLACK = "color=black:s=320x180:r=30"
# No frame between 0.1 s and 10 s, so a window from 7.5 s starts with a gap. Its
# 3.5 s run from the first frame: 9 black ones, then 8 white ones. A probe that
# filled the gap would count 13 more black ones and point at a white frame.
LATE = f"{BLACK},negate=enable='gte(t,11.9)',select='lt(t,0.1)+gte(t,10)'"


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
class TestRealFfmpeg:
    def _clip(self, path: Path, source: str) -> None:
        subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", source, "-f", "lavfi", "-i"]
            + ["anullsrc=r=8000:cl=mono", "-t", "14", "-fps_mode", "vfr", "-y", str(path)],
            check=True,
            capture_output=True,
        )

    def _levels(self, image: Path) -> list[int]:
        """The mean brightness of each frame of a still or a GIF."""
        shown = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(image), "-fps_mode", "passthrough", "-vf"]
            + ["scale=1:1:flags=area,format=gray", "-f", "rawvideo", "-"],
            check=True,
            capture_output=True,
        )
        return list(shown.stdout)

    @pytest.mark.parametrize("strategy", _strategies())
    @pytest.mark.parametrize(
        ("source", "start", "white"),
        [
            (f"{BLACK},negate=enable='gte(t,2)'", 1.0, True),
            (f"{BLACK},negate=enable='gte(t,4)'", 1.0, False),
            (LATE, 7.5, False),
        ],
    )
    def test_the_still_is_the_picture_shown_longest(
        self, tmp_path: Path, strategy: str, source: str, start: float, white: bool
    ) -> None:
        video = tmp_path / "v.mp4"
        image = tmp_path / ("out.gif" if strategy == "native_gif" else "out.webp")
        self._clip(video, source)

        _make(video, image, strategy, HostCaptureBackend(), start)

        (level,) = self._levels(image)
        assert (level > 200) is white
        assert sorted(p.name for p in tmp_path.iterdir()) == sorted([image.name, "v.mp4"])

    def test_film_stays_a_clip(self, tmp_path: Path) -> None:
        video, image = tmp_path / "v.mp4", tmp_path / "out.gif"
        self._clip(video, "mandelbrot=s=320x180:r=30")

        _make(video, image, "native_gif", HostCaptureBackend())

        assert len(self._levels(image)) == 18
