"""Tests for YouTube URL validation and its canonical form (H1)."""

from __future__ import annotations

import pytest
from yt_dlp import YoutubeDL as RealYoutubeDL

import pipeline_youtube.playlist as playlist_mod
from pipeline_youtube.domain.video import is_youtube_video_id
from pipeline_youtube.playlist import fetch_metadata, validate_youtube_url
from pipeline_youtube.services.sanitize import configure_alert_sink

_ID = "dQw4w9WgXcQ"
_WATCH = f"https://www.youtube.com/watch?v={_ID}"


class TestValidateYouTubeUrlAccepted:
    """Each accepted form comes back as the one canonical URL for its IDs."""

    @pytest.mark.parametrize(
        "url",
        [
            _WATCH,
            f"http://www.youtube.com/watch?v={_ID}",
            f"https://m.youtube.com/watch?v={_ID}",
            f"https://youtube.com/watch/?v={_ID}",
            f"https://WWW.YouTube.com/watch?v={_ID}",
            f"https://youtu.be/{_ID}",
            f"https://youtu.be/{_ID}/?t=30",
            f"https://www.youtube.com/shorts/{_ID}",
            f"https://www.youtube.com/live/{_ID}?si=x",
            f"https://www.youtube.com/embed/{_ID}",
            f"https://www.youtube.com/?v={_ID}",
            f"https://www.youtube.com/watch?v={_ID}&t=30s&ab_channel=x%40y",
        ],
    )
    def test_video_forms(self, url: str):
        assert validate_youtube_url(url) == _WATCH

    @pytest.mark.parametrize(
        "url",
        [
            "https://www.youtube.com/playlist?list=PLabc",
            "https://m.youtube.com/playlist/?list=PLabc&si=x",
            "https://www.youtube.com/embed/videoseries?list=PLabc",
            f"https://www.youtube.com/playlist?v={_ID}&list=PLabc",
        ],
    )
    def test_playlist_forms(self, url: str):
        assert validate_youtube_url(url) == "https://www.youtube.com/playlist?list=PLabc"

    @pytest.mark.parametrize(
        "url",
        [
            f"https://www.youtube.com/watch?v={_ID}&list=RDx&index=2",
            f"https://youtu.be/{_ID}?list=RDx",
        ],
    )
    def test_video_inside_a_playlist_keeps_both_ids(self, url: str):
        assert validate_youtube_url(url) == f"{_WATCH}&list=RDx"


class TestValidateYouTubeUrlRejected:
    def test_file_scheme(self):
        with pytest.raises(ValueError, match="scheme"):
            validate_youtube_url("file:///etc/passwd")

    def test_internal_host(self):
        with pytest.raises(ValueError, match="host"):
            validate_youtube_url("http://localhost/watch?v=abc")

    def test_third_party_host(self):
        with pytest.raises(ValueError, match="host"):
            validate_youtube_url("https://evil.example.com/watch?v=abc")

    def test_ftp_scheme(self):
        with pytest.raises(ValueError, match="scheme"):
            validate_youtube_url("ftp://www.youtube.com/watch?v=abc")

    def test_empty(self):
        with pytest.raises(ValueError):
            validate_youtube_url("")

    def test_spoofed_subdomain(self):
        with pytest.raises(ValueError, match="host"):
            validate_youtube_url("https://www.youtube.com.evil.com/watch?v=abc")

    @pytest.mark.parametrize("before,after", [("x@", ""), ("x:y@", ""), ("x\\@", ""), ("", ":443")])
    def test_host_is_exactly_one_youtube_domain(self, before: str, after: str):
        with pytest.raises(ValueError, match="host"):
            validate_youtube_url(f"https://{before}www.youtube.com{after}/watch?v={_ID}")

    def test_too_long(self):
        long_url = "https://www.youtube.com/watch?v=abc&" + ("x=y&" * 200)
        with pytest.raises(ValueError, match="exceeds"):
            validate_youtube_url(long_url)

    def test_unknown_path_on_canonical_host(self):
        with pytest.raises(ValueError, match="path"):
            validate_youtube_url("https://www.youtube.com/api/redirect?url=http://evil")

    def test_account_path_rejected(self):
        with pytest.raises(ValueError, match="path"):
            validate_youtube_url("https://www.youtube.com/account")

    def test_youtu_be_with_unexpected_path(self):
        with pytest.raises(ValueError, match="youtu.be"):
            validate_youtube_url("https://youtu.be/admin/settings")

    @pytest.mark.parametrize(
        "url",
        [
            "https://www.youtube.com/watch?v=x",
            f"https://www.youtube.com/watch?v={_ID}x",
            "https://youtu.be/x",
            "https://www.youtube.com/shorts/x",
            f"https://www.youtube.com/embed/../{_ID}",
        ],
    )
    def test_video_id_has_eleven_characters(self, url: str):
        with pytest.raises(ValueError, match="video ID"):
            validate_youtube_url(url)

    def test_playlist_id_uses_the_youtube_alphabet(self):
        with pytest.raises(ValueError, match="playlist ID"):
            validate_youtube_url("https://www.youtube.com/playlist?list=xx/y")

    @pytest.mark.parametrize(
        "url",
        [
            "https://www.youtube.com/",
            "https://youtu.be/",
            "https://www.youtube.com/watch",
            "https://www.youtube.com/embed/videoseries",
            "https://www.youtube.com/embed/live_stream?channel=x",
            f"https://www.youtube.com/playlist?v={_ID}",
        ],
    )
    def test_url_names_a_video_or_a_playlist(self, url: str):
        with pytest.raises(ValueError, match="must name"):
            validate_youtube_url(url)


class TestIsYouTubeVideoId:
    @pytest.mark.parametrize("value", [_ID, "a-b_c-d_e-f", "00000000000"])
    def test_eleven_characters_of_the_alphabet(self, value: str):
        assert is_youtube_video_id(value)

    @pytest.mark.parametrize(
        "value", ["", "x", _ID + "x", _ID + "\n", "x/y/z/x/y/z", None, 12345678901]
    )
    def test_anything_else_is_not_an_id(self, value: object):
        assert not is_youtube_video_id(value)


class TestFetchMetadataBoundary:
    @pytest.fixture
    def fetched(self, monkeypatch: pytest.MonkeyPatch):
        """Run fetch_metadata over canned info; expose what reached yt-dlp."""
        seen: dict[str, object] = {}

        def run(url: str, info: dict[str, object]):
            class FakeYDL:
                def __enter__(self):
                    return self

                def __exit__(self, *exc: object) -> bool:
                    return False

                def extract_info(self, target: str, download: bool = False):
                    seen["url"] = target
                    return info

            def build(opts: dict[str, object]) -> FakeYDL:
                seen["opts"] = opts
                return FakeYDL()

            monkeypatch.setattr(playlist_mod.yt_dlp, "YoutubeDL", build)
            return fetch_metadata(url), seen

        yield run
        configure_alert_sink(None)

    def test_yt_dlp_gets_the_canonical_url(self, fetched):
        _, seen = fetched(f"http://youtu.be/{_ID}?si=x", {"id": _ID, "title": "x"})
        assert seen["url"] == _WATCH

    def test_only_youtube_extractors_are_enabled(self, fetched):
        _, seen = fetched(_WATCH, {"id": _ID, "title": "x"})
        opts = seen["opts"]
        assert isinstance(opts, dict)
        with RealYoutubeDL(opts) as ydl:
            names = {ie.IE_NAME for ie in ydl._ies.values()}
        assert "youtube" in names and "youtube:tab" in names
        assert all(name == "youtube" or name.startswith("youtube:") for name in names)

    def test_entries_without_a_video_id_shape_are_left_out(self, fetched, tmp_path):
        sink = tmp_path / "alerts.jsonl"
        configure_alert_sink(sink)
        info = {
            "_type": "playlist",
            "title": "x",
            "entries": [{"id": "x/y", "title": "x"}, {"id": _ID, "title": "y"}, None, {"id": ""}],
        }
        videos, _ = fetched("https://www.youtube.com/playlist?list=PLabc", info)
        assert [v.video_id for v in videos] == [_ID]
        text = sink.read_text(encoding="utf-8")
        assert text.count("playlist.fetch.video_id") == 1

    def test_video_url_is_built_from_the_id(self, fetched):
        videos, _ = fetched(_WATCH, {"id": _ID, "title": "x", "url": "https://x/y"})
        assert videos[0].url == _WATCH
