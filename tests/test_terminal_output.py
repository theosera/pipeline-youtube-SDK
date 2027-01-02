"""Text from outside never reaches the terminal as control characters or extra lines."""

from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import click
import pytest

from pipeline_youtube import input_resolver, reporting, video_processing
from pipeline_youtube.genres import Genre
from pipeline_youtube.pipeline import NoteReservations
from pipeline_youtube.playlist import VideoMeta
from pipeline_youtube.run_result import VideoRunResult
from pipeline_youtube.sanitize import (
    print_exception_for_terminal,
    sanitize_for_terminal,
    sanitize_untrusted_text,
)
from pipeline_youtube.services.cache import Cache
from pipeline_youtube.stages import handson as handson_stage
from pipeline_youtube.stages.capture import CaptureResult
from pipeline_youtube.stages.handson import HandsonStageResult
from pipeline_youtube.stages.synthesis import SynthesisStageResult
from pipeline_youtube.transcript.base import TranscriptNotAvailable
from scripts import verify_innertube

# ESC colour, 8-bit CSI, CR, LF and a forged status line.
HOSTILE = "bad\x1b[31m\x9b2J\rok\nsucceeded: 9/9"
SAFE = "bad[31m2J ok succeeded: 9/9"

VIDEO = VideoMeta(
    video_id="abcdefghijk",
    title="Title",
    url="https://www.youtube.com/watch?v=abcdefghijk",
    duration=60,
    channel="Test",
    upload_date=None,
    playlist_title="Playlist",
)


@pytest.fixture
def shown(capsys):
    """Return the output after checking that it holds no control character but LF."""

    def read() -> str:
        captured = capsys.readouterr()
        text = captured.out + captured.err
        assert not [c for c in text if c != "\n" and (c < " " or "\x7f" <= c <= "\x9f")]
        assert not [line for line in text.split("\n") if line.startswith("succeeded: 9/9")]
        return text

    # capsys is not a TTY: keep ANSI sequences as a real terminal would.
    with click.Context(click.Command("test"), color=True):
        yield read


class TestSanitizeForTerminal:
    def test_one_line_without_controls(self):
        assert sanitize_for_terminal(HOSTILE, context="t") == SAFE

    def test_limit_applies_after_cleaning(self):
        assert sanitize_for_terminal("a\r\n" * 9, 4, context="t") == "a a "

    @pytest.mark.parametrize("raw", [None, ""])
    def test_nothing_to_show(self, raw):
        assert sanitize_for_terminal(raw, context="t") == ""

    def test_hidden_text_is_still_reported(self, capsys):
        sanitize_for_terminal("a" + "\u200b" * 5, context="t")
        assert "potential injection" in capsys.readouterr().err


class TestSanitizeUntrustedText:
    @pytest.mark.parametrize(
        "code",
        [0x80, 0x85, 0x9B, 0x9D, 0x9F, 0x061C, 0x2066, 0x2069, 0xE0001, 0xE0020, 0xE007F],
    )
    def test_8_bit_controls_and_hidden_marks_are_removed(self, code):
        assert sanitize_untrusted_text(f"a{chr(code)}b", 10) == "ab"

    @pytest.mark.parametrize(
        "text", ["a\tb\nc", "a\r\nb", "\u00a0\u00e9", "\u3000題", "葛\U000e0100", "\u2764\ufe0f"]
    )
    def test_text_for_the_model_is_unchanged(self, text):
        assert sanitize_untrusted_text(text, 10) == text


def test_genre_rationale(shown, monkeypatch):
    monkeypatch.setattr(input_resolver, "fetch_metadata", lambda url: [VIDEO])
    monkeypatch.setattr(
        input_resolver, "classify_playlist_genre", lambda *a, **k: (Genre.OTHER, HOSTILE)
    )
    input_resolver.resolve_input(
        SimpleNamespace(local_media=None, url=VIDEO.url, code_bearing_override=None),
        SimpleNamespace(models={"router": "haiku"}, cache=None),
    )
    assert f"— {SAFE}\n" in shown()


@pytest.mark.parametrize(
    "show",
    [
        lambda: reporting.report_video_summary(1, [], [VideoRunResult(video=VIDEO, error=HOSTILE)]),
        lambda: reporting.report_synthesis(SynthesisStageResult(error=HOSTILE)),
        lambda: reporting.report_handson(HandsonStageResult(error=HOSTILE)),
        lambda: reporting.report_handson(HandsonStageResult(segment_fallback_reason=HOSTILE)),
    ],
    ids=["video", "synthesis", "handson", "handson-segments"],
)
def test_run_report(shown, show):
    show()
    assert SAFE in shown()


def _transcript(**kw):
    return SimpleNamespace(
        source=SimpleNamespace(value="official"),
        snippets=["x"],
        language="ja",
        correction_cost_usd=None,
        fallback_reason=None,
        confirmed_terms=[],
        **kw,
    )


def _process_video(tmp_path: Path, monkeypatch, *, capture, reason=None) -> VideoRunResult:
    transcript = _transcript()
    transcript.fallback_reason = transcript.language = reason
    response = SimpleNamespace(
        input_tokens=1, output_tokens=1, total_cost_usd=0.0, model="m", text="x"
    )
    names = ("scripts", "summary", "capture", "learning")
    stubs = {
        "reserve_note_paths": {n: tmp_path / f"{n}.md" for n in names},
        "run_stage_scripts": transcript,
        "record_transcript_stat": None,
        "run_stage_summary": response,
        "prefetch_video_download": None,
    }
    for name, value in stubs.items():
        monkeypatch.setattr(video_processing, name, lambda *a, _v=value, **k: _v)
    monkeypatch.setattr(video_processing, "run_stage_capture", capture)
    return video_processing._process_video(
        VIDEO,
        datetime(2026, 1, 1),
        dry_run=False,
        capture_format="auto",
        models={"stage_02": "sonnet", "stage_04": "sonnet"},
        stop_after_capture=True,
        cache=Cache(tmp_path / "cache", enabled=False),
        vault_root=tmp_path,
        reservations=NoteReservations(),
    )


def _raise(*a, **k):
    raise RuntimeError(HOSTILE)


def test_video_transcript_and_capture_errors(shown, tmp_path, monkeypatch):
    _process_video(
        tmp_path,
        monkeypatch,
        reason=HOSTILE,
        capture=lambda *a, **k: CaptureResult(ranges=[], error=HOSTILE),
    )
    text = shown()
    assert f"lang={SAFE} reason=({SAFE})" in text
    assert f"FAILED: {SAFE}\n" in text


def test_video_traceback(shown, tmp_path, monkeypatch):
    result = _process_video(tmp_path, monkeypatch, capture=_raise)
    assert result.error == f"RuntimeError: {HOSTILE}"
    text = shown()
    assert "Traceback (most recent call last):" in text
    assert "| RuntimeError: bad[31m2J ok\n| succeeded: 9/9\n" in text


def test_handson_traceback(shown, tmp_path, monkeypatch):
    monkeypatch.setattr(handson_stage, "_run", _raise)
    handson_stage.run_stage_handson(
        VIDEO,
        run_time=datetime(2026, 1, 1),
        folder_title="t",
        models={},
        cache=Cache(tmp_path / "cache", enabled=False),
        vault_root=tmp_path,
    )
    assert "| RuntimeError: bad[31m2J ok\n| succeeded: 9/9\n" in shown()


class TestVerifyInnertube:
    def test_caption_text_and_track_names(self, shown, monkeypatch):
        tracks = [{"languageCode": HOSTILE}]
        monkeypatch.setattr(verify_innertube, "_default_fetch_player_json", lambda *a: {})
        monkeypatch.setattr(verify_innertube, "_extract_caption_tracks", lambda p: tracks)
        monkeypatch.setattr(verify_innertube, "_select_track", lambda t, langs: t[0])
        monkeypatch.setattr(
            verify_innertube,
            "fetch_innertube",
            lambda *a: SimpleNamespace(
                source="innertube",
                language=HOSTILE,
                snippets=[SimpleNamespace(start=1.0, text=HOSTILE)],
            ),
        )
        assert verify_innertube.main([VIDEO.video_id]) == 0
        text = shown()
        assert f"[select] -> {SAFE} (manual)" in text
        assert f"language={SAFE} " in text
        assert f"[00:01] {SAFE}\n" in text

    @pytest.mark.parametrize("step", ["_default_fetch_player_json", "fetch_innertube"])
    def test_errors(self, shown, monkeypatch, step):
        def fail(*a):
            raise TranscriptNotAvailable(HOSTILE)

        monkeypatch.setattr(verify_innertube, "_default_fetch_player_json", lambda *a: {})
        monkeypatch.setattr(verify_innertube, "_extract_caption_tracks", lambda p: [{}])
        monkeypatch.setattr(verify_innertube, "_select_track", lambda t, langs: None)
        monkeypatch.setattr(verify_innertube, step, fail)
        assert verify_innertube.main([VIDEO.video_id]) == 1
        assert SAFE in shown()


def test_traceback_is_one_write(monkeypatch):
    """Videos run in parallel, so a traceback written in parts could mix with another one."""
    writes = []
    monkeypatch.setattr("sys.stderr", SimpleNamespace(write=writes.append, flush=lambda: None))
    try:
        raise RuntimeError("first\nsecond")
    except RuntimeError:
        print_exception_for_terminal()
    assert len(writes) == 1
    assert writes[0].endswith("| second\n")
    assert all(line.startswith("| ") for line in writes[0].splitlines())
