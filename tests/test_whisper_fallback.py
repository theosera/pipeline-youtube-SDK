"""Tests for transcript/whisper_fallback.py.

All tests mock the whisper and yt-dlp imports — no actual audio
download or model inference happens.
"""

from __future__ import annotations

import os
import stat
import sys
import tempfile
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from pipeline_youtube.transcript import whisper_fallback as whisper_mod
from pipeline_youtube.transcript.base import TranscriptNotAvailable, TranscriptSource
from pipeline_youtube.transcript.whisper_fallback import (
    _noop_lock,
    _segments_to_snippets,
    fetch_whisper,
)


class TestSegmentsToSnippets:
    def test_basic_conversion(self):
        segments = [
            {"start": 0.0, "end": 3.5, "text": "Hello world"},
            {"start": 3.5, "end": 7.0, "text": "Second segment"},
        ]
        snippets = _segments_to_snippets(segments)
        assert len(snippets) == 2
        assert snippets[0].text == "Hello world"
        assert snippets[0].start == 0.0
        assert snippets[0].duration == 3.5
        assert snippets[1].start == 3.5

    def test_empty_text_filtered(self):
        segments = [
            {"start": 0.0, "end": 1.0, "text": ""},
            {"start": 1.0, "end": 2.0, "text": "   "},
            {"start": 2.0, "end": 3.0, "text": "Valid"},
        ]
        snippets = _segments_to_snippets(segments)
        assert len(snippets) == 1
        assert snippets[0].text == "Valid"

    def test_empty_segments(self):
        assert _segments_to_snippets([]) == []

    def test_missing_fields_use_defaults(self):
        segments = [{"text": "Only text"}]
        snippets = _segments_to_snippets(segments)
        assert len(snippets) == 1
        assert snippets[0].start == 0.0
        assert snippets[0].duration == 0.0


class TestNoopLock:
    def test_context_manager(self):
        with _noop_lock() as lock:
            assert lock is not None


class TestFetchWhisper:
    @pytest.mark.parametrize("mlx_installed", [False, True], ids=["mlx-absent", "mlx-present"])
    def test_whisper_not_installed_raises(self, mlx_installed: bool):
        """The OpenAI import check must not depend on an installed MLX backend."""
        with (
            patch("platform.system", return_value="Darwin"),
            patch("platform.machine", return_value="arm64"),
            patch.dict(
                "sys.modules",
                {
                    "whisper": None,
                    "mlx_whisper": ModuleType("mlx_whisper") if mlx_installed else None,
                },
            ),
            patch("pipeline_youtube.transcript.whisper_fallback._BACKEND", "openai"),
            patch(
                "pipeline_youtube.transcript.whisper_fallback._guard_audio_duration",
                side_effect=AssertionError("Missing runtime must fail before audio setup"),
            ),
            pytest.raises(TranscriptNotAvailable, match="^whisper_not_installed$"),
        ):
            fetch_whisper("test_id", ["ja"])

    def test_mlx_whisper_not_installed_raises(self):
        """Explicit MLX selection reports its own missing runtime before any I/O."""
        with (
            patch.dict("sys.modules", {"mlx_whisper": None}),
            patch("pipeline_youtube.transcript.whisper_fallback._BACKEND", "mlx"),
            patch(
                "pipeline_youtube.transcript.whisper_fallback._guard_audio_duration",
                side_effect=AssertionError("Missing runtime must fail before audio setup"),
            ),
            pytest.raises(TranscriptNotAvailable, match="^mlx_whisper_not_installed$"),
        ):
            fetch_whisper("test_id", ["ja"])

    @patch("pipeline_youtube.transcript.whisper_fallback._download_audio")
    @patch("pipeline_youtube.transcript.whisper_fallback._run_whisper")
    def test_successful_transcription(self, mock_run, mock_download, tmp_path):
        """Happy path: download audio, run whisper, return result."""
        audio_file = tmp_path / "test.mp3"
        audio_file.write_text("fake audio")
        mock_download.return_value = audio_file
        mock_run.return_value = [
            {"start": 0.0, "end": 5.0, "text": "テスト"},
            {"start": 5.0, "end": 10.0, "text": "成功"},
        ]

        # Mock whisper import check
        with (
            patch("pipeline_youtube.transcript.whisper_fallback._BACKEND", "openai"),
            patch.dict("sys.modules", {"whisper": MagicMock()}),
        ):
            result = fetch_whisper("test_id", ["ja"])

        assert result.source == TranscriptSource.WHISPER
        assert result.language == "ja"
        assert len(result.snippets) == 2
        assert result.snippets[0].text == "テスト"

    @patch("pipeline_youtube.transcript.whisper_fallback._download_audio")
    @patch("pipeline_youtube.transcript.whisper_fallback._run_whisper")
    def test_no_segments_raises(self, mock_run, mock_download, tmp_path):
        """When whisper produces no segments, TranscriptNotAvailable is raised."""
        audio_file = tmp_path / "test.mp3"
        audio_file.write_text("fake audio")
        mock_download.return_value = audio_file
        mock_run.return_value = []

        with (
            patch("pipeline_youtube.transcript.whisper_fallback._BACKEND", "openai"),
            patch.dict("sys.modules", {"whisper": MagicMock()}),
            pytest.raises(TranscriptNotAvailable, match="whisper_produced_no_segments"),
        ):
            fetch_whisper("test_id", ["ja"])

    @patch("pipeline_youtube.transcript.whisper_fallback._download_audio")
    def test_download_failure_raises(self, mock_download):
        """When audio download fails, TranscriptNotAvailable is raised."""
        mock_download.side_effect = TranscriptNotAvailable("audio_download_failed: 404")

        with (
            patch("pipeline_youtube.transcript.whisper_fallback._BACKEND", "openai"),
            patch.dict("sys.modules", {"whisper": MagicMock()}),
            pytest.raises(TranscriptNotAvailable, match="audio_download_failed"),
        ):
            fetch_whisper("test_id", ["en"])

    @patch("pipeline_youtube.transcript.whisper_fallback._download_audio")
    @patch("pipeline_youtube.transcript.whisper_fallback._run_whisper")
    def test_empty_languages_auto_detects(self, mock_run, mock_download, tmp_path):
        """When languages list is empty, language hint is None (auto-detect)."""
        audio_file = tmp_path / "test.mp3"
        audio_file.write_text("fake")
        mock_download.return_value = audio_file
        mock_run.return_value = [{"start": 0, "end": 1, "text": "test"}]

        with (
            patch("pipeline_youtube.transcript.whisper_fallback._BACKEND", "openai"),
            patch.dict("sys.modules", {"whisper": MagicMock()}),
        ):
            result = fetch_whisper("test_id", [])

        assert result.language is None
        mock_run.assert_called_once_with(audio_file, language=None)


class _FakeYDL:
    """Writes one file at the requested output template, as yt-dlp would."""

    def __init__(self, opts):
        self.template = opts["outtmpl"]

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def download(self, _urls):
        Path(self.template.replace("%(ext)s", "mp3")).write_text("new audio", encoding="utf-8")


class TestAudioFolder:
    @pytest.fixture(autouse=True)
    def _runtime(self, monkeypatch, tmp_path):
        monkeypatch.setattr(whisper_mod, "_BACKEND", "openai")
        monkeypatch.setitem(sys.modules, "whisper", MagicMock())
        monkeypatch.setitem(sys.modules, "yt_dlp", SimpleNamespace(YoutubeDL=_FakeYDL))
        monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
        monkeypatch.setattr(whisper_mod, "_guard_audio_duration", lambda _id: None)

    def _fetch(self, monkeypatch, segments):
        seen: list[Path] = []

        def _run(path, language=None):
            assert path.read_text(encoding="utf-8") == "new audio"
            assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
            seen.append(path)
            return segments

        monkeypatch.setattr(whisper_mod, "_run_whisper", _run)
        return seen

    def test_each_download_has_a_private_folder_that_is_removed(self, monkeypatch, tmp_path):
        seen = self._fetch(monkeypatch, [{"start": 0, "end": 1, "text": "ok"}])
        fetch_whisper("x", ["ja"])
        fetch_whisper("x", ["ja"])
        assert seen[0].parent != seen[1].parent
        assert all(p.parent.parent == tmp_path for p in seen)
        assert list(tmp_path.iterdir()) == []

    def test_folder_is_removed_when_transcription_fails(self, monkeypatch, tmp_path):
        self._fetch(monkeypatch, [])
        with pytest.raises(TranscriptNotAvailable, match="whisper_produced_no_segments"):
            fetch_whisper("x", ["ja"])
        assert list(tmp_path.iterdir()) == []

    def test_the_transcript_is_kept_when_the_folder_cannot_be_removed(self, monkeypatch):
        self._fetch(monkeypatch, [{"start": 0, "end": 1, "text": "ok"}])
        unlink = os.unlink

        def _refuse(path, *args, **kwargs):
            if str(path).endswith("audio.mp3"):
                raise PermissionError
            unlink(path, *args, **kwargs)

        monkeypatch.setattr(os, "unlink", _refuse)
        assert [s.text for s in fetch_whisper("x", ["ja"]).snippets] == ["ok"]

    def test_local_media_file_is_kept(self, monkeypatch, tmp_path):
        media = tmp_path / "x.mp4"
        media.write_text("new audio", encoding="utf-8")
        media.parent.chmod(0o700)
        seen = self._fetch(monkeypatch, [{"start": 0, "end": 1, "text": "ok"}])
        fetch_whisper("x", ["ja"], media_path=media)
        assert seen == [media]
        assert list(tmp_path.iterdir()) == [media]
