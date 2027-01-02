"""Tests for WS5: 3-phase separation via `--resume-reviewed`."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

import click
import pytest

from pipeline_youtube import video_processing as vp_mod
from pipeline_youtube.pipeline import LEARNING_BASE, UNIT_DIRS, NoteReservations
from pipeline_youtube.playlist import VideoMeta
from pipeline_youtube.providers.base import LLMResponse
from pipeline_youtube.resume import (
    _collect_existing_learning_bodies,
    _filter_to_reviewed,
    _find_existing_04_md,
    _find_reviewed_summary_md,
    _find_summary_md,
    _find_unit_md,
    _load_existing_04_body,
    _unit_folder_candidates,
)
from pipeline_youtube.services.cache import Cache


def _vid(video_id: str) -> VideoMeta:
    return VideoMeta(
        video_id=video_id,
        title=f"title {video_id}",
        url=f"https://www.youtube.com/watch?v={video_id}",
        duration=60,
        channel="ch",
        upload_date=None,
        playlist_title="testlist",
    )


def _write_summary(path: Path, video_id: str, reviewed: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f'---\ndate: 2026-04-18 08:00\ntitle: "x"\nplaylist: "testlist"\n'
        f'video_id: "{video_id}"\nreviewed: "{reviewed}"\n---\n\nbody\n',
        encoding="utf-8",
    )


def _write_capture(path: Path, video_id: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f'---\ndate: 2026-04-18 08:00\ntitle: "x"\nplaylist: "testlist"\n'
        f'video_id: "{video_id}"\n---\n\n[00:00 ~ 00:05]\n![[capture.webp]]\n',
        encoding="utf-8",
    )


def _write_learning(path: Path, video_id: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f'---\ndate: 2026-04-18 08:00\ntitle: "x"\nplaylist: "testlist"\n'
        f'video_id: "{video_id}"\n---\n\nlearning body\n',
        encoding="utf-8",
    )


# 11-char YouTube-shaped IDs (matches the M3 hardened extractor format).
_VID_A = "aaaaaaaaaaA"
_VID_B = "bbbbbbbbbbB"
_VID_C = "ccccccccccC"
_VID_1 = "vid1xxxxxxA"


class TestFindSummaryMd:
    def test_canonical_folder(self, tmp_path: Path):
        dt = datetime(2026, 4, 18, 8, 0)
        canonical = f"{LEARNING_BASE}/{UNIT_DIRS['summary']}/2026-04-18-0800 testlist"
        summary = tmp_path / canonical / "note.md"
        _write_summary(summary, _VID_1, "true")

        found = _find_summary_md(_VID_1, "testlist", dt, vault_root=tmp_path)
        assert found == summary

    def test_missing_returns_none(self, tmp_path: Path):
        assert (
            _find_summary_md("missingxxxx", "testlist", datetime(2026, 4, 18), vault_root=tmp_path)
            is None
        )


class TestFilterToReviewed:
    @pytest.fixture
    def vault(self, tmp_path: Path):
        dt = datetime(2026, 4, 18, 8, 0)
        folder = tmp_path / LEARNING_BASE / UNIT_DIRS["summary"] / "2026-04-18-0800 testlist"
        _write_summary(folder / "a.md", _VID_A, "true")
        _write_summary(folder / "b.md", _VID_B, "false")
        _write_summary(folder / "c.md", _VID_C, "true")
        return dt

    def test_keeps_only_reviewed_true(self, vault, tmp_path: Path):
        to_process = [(1, _vid(_VID_A)), (2, _vid(_VID_B)), (3, _vid(_VID_C))]
        kept = _filter_to_reviewed(to_process, "testlist", vault, vault_root=tmp_path)
        assert [v.video_id for _, v in kept] == [_VID_A, _VID_C]

    def test_videos_without_summary_are_skipped(self, vault, tmp_path: Path):
        to_process = [(1, _vid("unknownXXXX"))]
        kept = _filter_to_reviewed(to_process, "testlist", vault, vault_root=tmp_path)
        assert kept == []

    def test_case_insensitive_true(self, tmp_path: Path):
        dt = datetime(2026, 4, 18, 8, 0)
        folder = tmp_path / LEARNING_BASE / UNIT_DIRS["summary"] / "2026-04-18-0800 testlist"
        _write_summary(folder / "a.md", _VID_A, "TRUE")
        kept = _filter_to_reviewed([(1, _vid(_VID_A))], "testlist", dt, vault_root=tmp_path)
        assert len(kept) == 1

    def test_older_reviewed_summary_wins_over_newer_unreviewed(self, tmp_path: Path):
        # Same-day Phase 1 rerun leaves a newer folder with reviewed=false.
        # Phase 3 must still find the older summary the operator marked true.
        summary_base = tmp_path / LEARNING_BASE / UNIT_DIRS["summary"]
        older = summary_base / "2026-04-18-0800 testlist"
        newer = summary_base / "2026-04-18-1000 testlist"
        _write_summary(older / "a.md", _VID_A, "true")
        _write_summary(newer / "a.md", _VID_A, "false")
        resume_time = datetime(2026, 4, 18, 12, 0)

        found = _find_reviewed_summary_md(_VID_A, "testlist", resume_time, vault_root=tmp_path)
        kept = _filter_to_reviewed(
            [(1, _vid(_VID_A))], "testlist", resume_time, vault_root=tmp_path
        )

        assert found == older / "a.md"
        assert [v.video_id for _, v in kept] == [_VID_A]
        # Newest-any lookup still sees the unreviewed rerun first — that is why
        # Phase 3 must not use it as the reviewed gate.
        assert (
            _find_summary_md(_VID_A, "testlist", resume_time, vault_root=tmp_path) == newer / "a.md"
        )

    def test_reviewed_gate_survives_cjk_title_and_one_liner(self, tmp_path: Path):
        """``--resume-reviewed`` must not skip notes whose frontmatter exceeds 500 bytes.

        Stage 02 upserts ``one_liner`` into the summary frontmatter. With a long
        CJK title that push puts the closing ``---`` past the old 500-byte read
        window, and ``read_frontmatter_field(..., "reviewed")`` returned None —
        so Phase 3 treated an operator-approved note as unreviewed.
        """
        from pipeline_youtube.services.obsidian import build_frontmatter, upsert_frontmatter_field

        dt = datetime(2026, 4, 18, 8, 0)
        folder = tmp_path / LEARNING_BASE / UNIT_DIRS["summary"] / "2026-04-18-0800 testlist"
        summary = folder / "a.md"
        summary.parent.mkdir(parents=True, exist_ok=True)

        fm = build_frontmatter(
            dt=dt,
            title="あ" * 60,
            url=f"https://www.youtube.com/watch?v={_VID_A}",
            tags=["memo", "youtube"],
            extra={
                "playlist": "い" * 10,
                "video_id": _VID_A,
                "reviewed": "true",
            },
        )
        fm = upsert_frontmatter_field(fm, "one_liner", "う" * 40)
        assert len(fm.encode("utf-8")) > 500
        summary.write_text(fm + "\nbody\n", encoding="utf-8")

        found = _find_reviewed_summary_md(_VID_A, "testlist", dt, vault_root=tmp_path)
        kept = _filter_to_reviewed([(1, _vid(_VID_A))], "testlist", dt, vault_root=tmp_path)

        assert found == summary
        assert [v.video_id for _, v in kept] == [_VID_A]


def _write_capture(path: Path, video_id: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f'---\ndate: 2026-04-18 08:00\ntitle: "x"\nplaylist: "testlist"\n'
        f'video_id: "{video_id}"\n---\n\n[00:00 ~ 00:05]\n![[capture.webp]]\n',
        encoding="utf-8",
    )


def _write_learning(path: Path, video_id: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f'---\ndate: 2026-04-18 08:00\ntitle: "x"\nplaylist: "testlist"\n'
        f'video_id: "{video_id}"\n---\n\nlearning body\n',
        encoding="utf-8",
    )


@pytest.mark.parametrize(
    ("ages", "newest"),
    [
        ({"Talk.md": 0, "Talk-2.md": 100}, "Talk-2.md"),
        ({"Talk.md": 100, "Talk-2.md": 0}, "Talk.md"),
        ({"Talk.md": 0, "Talk-2.md": 0, "Talk-10.md": 0}, "Talk-10.md"),
    ],
)
class TestTwo04NotesOfOneVideo:
    """A rerun into the same folder leaves both; the newest one is the video's."""

    def _notes(self, vault: Path, ages: dict[str, int]) -> Path:
        folder = vault / LEARNING_BASE / UNIT_DIRS["learning"] / "2026-04-18-0800 testlist"
        for name, age in ages.items():
            _write_learning(folder / name, _VID_A)
            note = folder / name
            note.write_text(note.read_text(encoding="utf-8") + name, encoding="utf-8")
            os.utime(note, (1_700_000_000 + age, 1_700_000_000 + age))
        return folder

    def test_checkpoint_skip(self, tmp_path: Path, ages: dict[str, int], newest: str) -> None:
        folder = self._notes(tmp_path, ages)
        when = datetime(2026, 4, 18, 12, 0)

        found = _find_existing_04_md(_VID_A, "testlist", when, vault_root=tmp_path)
        body = _load_existing_04_body(_VID_A, "testlist", when, vault_root=tmp_path)

        assert found == folder / newest
        assert body is not None and body.endswith(newest)

    def test_synthesis_only(self, tmp_path: Path, ages: dict[str, int], newest: str) -> None:
        self._notes(tmp_path, ages)

        videos, bodies, _ = _collect_existing_learning_bodies(
            [_vid(_VID_A)], "testlist", datetime(2026, 4, 18, 8, 0), vault_root=tmp_path
        )

        assert [v.video_id for v in videos] == [_VID_A]
        assert [b.rsplit("\n", 1)[-1] for b in bodies] == [newest]


class TestResumeReviewedProcessing:
    """Phase 3 reuses the reviewed Phase 1 notes instead of regenerating them."""

    def test_existing_04_lookup_keeps_checkpoint_skips_in_original_folder(self, tmp_path: Path):
        dt = datetime(2026, 4, 18, 12, 0)
        phase1_folder = "2026-04-18-0800 testlist"
        learning = tmp_path / LEARNING_BASE / UNIT_DIRS["learning"] / phase1_folder / "a.md"
        _write_learning(learning, _VID_A)

        assert _find_existing_04_md(_VID_A, "testlist", dt, vault_root=tmp_path) == learning

    def test_runs_only_stage_04_against_existing_reviewed_notes(self, tmp_path: Path, monkeypatch):
        resume_time = datetime(2026, 4, 18, 12, 0)
        phase1_folder = "2026-04-18-0800 testlist"
        summary = tmp_path / LEARNING_BASE / UNIT_DIRS["summary"] / phase1_folder / "a.md"
        capture = tmp_path / LEARNING_BASE / UNIT_DIRS["capture"] / phase1_folder / "a.md"
        _write_summary(summary, _VID_A, "true")
        _write_capture(capture, _VID_A)

        def forbidden_stage(*args, **kwargs):
            raise AssertionError("stages 01-03 must be skipped during --resume-reviewed")

        monkeypatch.setattr(vp_mod, "run_stage_scripts", forbidden_stage)
        monkeypatch.setattr(vp_mod, "run_stage_summary", forbidden_stage)
        monkeypatch.setattr(vp_mod, "run_stage_capture", forbidden_stage)
        monkeypatch.setattr(vp_mod, "reserve_note_paths", forbidden_stage)

        def fake_learning(video, summary_md_path, capture_md_path, learning_md_path, **kwargs):
            assert summary_md_path == summary
            assert capture_md_path == capture
            assert kwargs["run_time"] == resume_time
            learning_md_path.parent.mkdir(parents=True, exist_ok=True)
            learning_md_path.write_text(
                f'---\nvideo_id: "{video.video_id}"\n---\n\nlearning body\n',
                encoding="utf-8",
            )
            return LLMResponse(
                text="learning body",
                model="sonnet",
                input_tokens=1,
                output_tokens=2,
                total_cost_usd=0.01,
            )

        monkeypatch.setattr(vp_mod, "run_stage_learning", fake_learning)

        result = vp_mod._process_video(
            _vid(_VID_A),
            resume_time,
            dry_run=False,
            capture_format="auto",
            models={"stage_02": "sonnet", "stage_04": "sonnet"},
            resume_reviewed=True,
            playlist_title="testlist",
            cache=Cache(None, enabled=False),
            vault_root=tmp_path,
            reservations=NoteReservations(),
        )

        assert result.ok
        assert result.learning_md_body and result.learning_md_body.strip() == "learning body"
        assert result.learning_md_path == (
            tmp_path / LEARNING_BASE / UNIT_DIRS["learning"] / phase1_folder / "a.md"
        )
        # Must not create a sibling Phase-3 folder from wall-clock run_time.
        assert not (
            tmp_path / LEARNING_BASE / UNIT_DIRS["summary"] / "2026-04-18-1200 testlist"
        ).exists()

    def test_uses_older_reviewed_summary_when_newer_unreviewed_exists(
        self, tmp_path: Path, monkeypatch
    ):
        resume_time = datetime(2026, 4, 18, 12, 0)
        older_folder = "2026-04-18-0800 testlist"
        newer_folder = "2026-04-18-1000 testlist"
        summary_base = tmp_path / LEARNING_BASE / UNIT_DIRS["summary"]
        capture_base = tmp_path / LEARNING_BASE / UNIT_DIRS["capture"]
        _write_summary(summary_base / older_folder / "a.md", _VID_A, "true")
        _write_summary(summary_base / newer_folder / "a.md", _VID_A, "false")
        _write_capture(capture_base / older_folder / "a.md", _VID_A)
        _write_capture(capture_base / newer_folder / "a.md", _VID_A)

        def fake_learning(video, summary_md_path, capture_md_path, learning_md_path, **kwargs):
            assert summary_md_path == summary_base / older_folder / "a.md"
            assert capture_md_path == capture_base / older_folder / "a.md"
            learning_md_path.parent.mkdir(parents=True, exist_ok=True)
            learning_md_path.write_text(
                f'---\nvideo_id: "{video.video_id}"\n---\n\nlearning body\n',
                encoding="utf-8",
            )
            return LLMResponse(
                text="learning body",
                model="sonnet",
                input_tokens=1,
                output_tokens=2,
                total_cost_usd=0.01,
            )

        monkeypatch.setattr(vp_mod, "run_stage_learning", fake_learning)

        result = vp_mod._process_video(
            _vid(_VID_A),
            resume_time,
            dry_run=False,
            capture_format="auto",
            models={"stage_02": "sonnet", "stage_04": "sonnet"},
            resume_reviewed=True,
            playlist_title="testlist",
            cache=Cache(None, enabled=False),
            vault_root=tmp_path,
            reservations=NoteReservations(),
        )

        assert result.ok
        assert result.learning_md_path == (
            tmp_path / LEARNING_BASE / UNIT_DIRS["learning"] / older_folder / "a.md"
        )

    def test_missing_playlist_title_reports_the_real_cause(self, tmp_path: Path):
        # Falling back to "" would search a folder name that cannot exist, so
        # every video would fail with the generic "summary not found".
        result = vp_mod._process_video(
            _vid(_VID_A),
            datetime(2026, 4, 18, 12, 0),
            dry_run=False,
            capture_format="auto",
            models={"stage_02": "sonnet", "stage_04": "sonnet"},
            resume_reviewed=True,
            playlist_title=None,
            cache=Cache(None, enabled=False),
            vault_root=tmp_path,
            reservations=NoteReservations(),
        )

        assert not result.ok
        assert result.error == "resume_reviewed_missing_playlist_title"

    def test_pinned_capture_lookup_does_not_fall_back_to_another_run(self, tmp_path: Path):
        # Two Phase 1 runs on one day. The reviewed summary lives in the 0800
        # run, whose capture note is missing. Returning the 1000 run's capture
        # would pair the reviewed summary with another run's images.
        reviewed_folder = "2026-04-18-0800 testlist"
        other_folder = "2026-04-18-1000 testlist"
        capture_base = tmp_path / LEARNING_BASE / UNIT_DIRS["capture"]
        _write_capture(capture_base / other_folder / "a.md", _VID_A)
        (capture_base / reviewed_folder).mkdir(parents=True, exist_ok=True)

        found = _find_unit_md(
            _VID_A,
            "testlist",
            datetime(2026, 4, 18, 12, 0),
            "capture",
            vault_root=tmp_path,
            preferred_folder_name=reviewed_folder,
        )

        assert found is None

    def test_pinned_capture_lookup_prefers_same_stem_sibling(self, tmp_path: Path):
        # Same-minute Phase 1 rerun: both a.md (stale) and a-2.md (reviewed run)
        # share video_id in one folder. Glob order is filesystem-dependent, so
        # an unpinned scan can return the stale capture. Stem pin must win.
        folder = "2026-04-18-0800 testlist"
        capture_base = tmp_path / LEARNING_BASE / UNIT_DIRS["capture"]
        stale = capture_base / folder / "a.md"
        sibling = capture_base / folder / "a-2.md"
        _write_capture(stale, _VID_A)
        _write_capture(sibling, _VID_A)

        found = _find_unit_md(
            _VID_A,
            "testlist",
            datetime(2026, 4, 18, 12, 0),
            "capture",
            vault_root=tmp_path,
            preferred_folder_name=folder,
            preferred_stem="a-2",
        )

        assert found == sibling

    def test_pinned_capture_lookup_does_not_use_differently_suffixed_sibling(self, tmp_path: Path):
        # Reviewed summary is a-2.md but only the stale a.md capture remains.
        # Falling back would silently feed Stage 04 the wrong images.
        folder = "2026-04-18-0800 testlist"
        capture_base = tmp_path / LEARNING_BASE / UNIT_DIRS["capture"]
        _write_capture(capture_base / folder / "a.md", _VID_A)

        found = _find_unit_md(
            _VID_A,
            "testlist",
            datetime(2026, 4, 18, 12, 0),
            "capture",
            vault_root=tmp_path,
            preferred_folder_name=folder,
            preferred_stem="a-2",
        )

        assert found is None

    def test_pinned_stem_capture_must_carry_the_same_video_id(self, tmp_path: Path):
        # A matching filename is not proof of ownership: a vault written before
        # the shared-suffix reservation (#184), or a hand-renamed note, can hold
        # another video's capture under the reviewed summary's stem. Accepting it
        # would feed Stage 04 that video's images; falling back to a.md would mix
        # in the stale run. Both must fail closed.
        folder = "2026-04-18-0800 testlist"
        capture_base = tmp_path / LEARNING_BASE / UNIT_DIRS["capture"]
        _write_capture(capture_base / folder / "a.md", _VID_A)
        _write_capture(capture_base / folder / "a-2.md", _VID_B)

        found = _find_unit_md(
            _VID_A,
            "testlist",
            datetime(2026, 4, 18, 12, 0),
            "capture",
            vault_root=tmp_path,
            preferred_folder_name=folder,
            preferred_stem="a-2",
        )

        assert found is None

    def test_resume_reviewed_pairs_capture_with_reviewed_summary_stem(
        self, tmp_path: Path, monkeypatch
    ):
        # End-to-end: reviewed a-2.md must consume capture a-2.md, not a.md.
        resume_time = datetime(2026, 4, 18, 12, 0)
        folder = "2026-04-18-0800 testlist"
        summary_base = tmp_path / LEARNING_BASE / UNIT_DIRS["summary"]
        capture_base = tmp_path / LEARNING_BASE / UNIT_DIRS["capture"]
        _write_summary(summary_base / folder / "a.md", _VID_A, "false")
        _write_summary(summary_base / folder / "a-2.md", _VID_A, "true")
        _write_capture(capture_base / folder / "a.md", _VID_A)
        _write_capture(capture_base / folder / "a-2.md", _VID_A)

        def fake_learning(video, summary_md_path, capture_md_path, learning_md_path, **kwargs):
            assert summary_md_path == summary_base / folder / "a-2.md"
            assert capture_md_path == capture_base / folder / "a-2.md"
            learning_md_path.parent.mkdir(parents=True, exist_ok=True)
            learning_md_path.write_text(
                f'---\nvideo_id: "{video.video_id}"\n---\n\nlearning body\n',
                encoding="utf-8",
            )
            return LLMResponse(
                text="learning body",
                model="sonnet",
                input_tokens=1,
                output_tokens=2,
                total_cost_usd=0.01,
            )

        monkeypatch.setattr(vp_mod, "run_stage_learning", fake_learning)

        result = vp_mod._process_video(
            _vid(_VID_A),
            resume_time,
            dry_run=False,
            capture_format="auto",
            models={"stage_02": "sonnet", "stage_04": "sonnet"},
            resume_reviewed=True,
            playlist_title="testlist",
            cache=Cache(None, enabled=False),
            vault_root=tmp_path,
            reservations=NoteReservations(),
        )

        assert result.ok
        assert result.learning_md_path == (
            tmp_path / LEARNING_BASE / UNIT_DIRS["learning"] / folder / "a-2.md"
        )

    @pytest.mark.parametrize("descending", [False, True], ids=["glob-asc", "glob-desc"])
    def test_resume_reviewed_capture_pairing_ignores_glob_order(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, descending: bool
    ):
        """Reviewed a-2.md must consume capture a-2.md whichever order glob lists.

        ``Path.glob`` order is filesystem-dependent. The end-to-end test above
        only goes red where the volume happens to list the stale ``a.md`` first,
        so a call site that stopped passing ``preferred_stem`` could pass CI on
        one machine and pair the wrong capture on another. Forcing both orders
        makes that regression fail everywhere.
        """
        resume_time = datetime(2026, 4, 18, 12, 0)
        folder = "2026-04-18-0800 testlist"
        summary_base = tmp_path / LEARNING_BASE / UNIT_DIRS["summary"]
        capture_base = tmp_path / LEARNING_BASE / UNIT_DIRS["capture"]
        _write_summary(summary_base / folder / "a.md", _VID_A, "false")
        _write_summary(summary_base / folder / "a-2.md", _VID_A, "true")
        _write_capture(capture_base / folder / "a.md", _VID_A)
        _write_capture(capture_base / folder / "a-2.md", _VID_A)

        real_glob = Path.glob

        def ordered_glob(self: Path, pattern: str, *args, **kwargs):
            found = real_glob(self, pattern, *args, **kwargs)
            return iter(sorted(found, key=lambda p: p.name, reverse=descending))

        monkeypatch.setattr(Path, "glob", ordered_glob)

        # Record instead of asserting inside the fake: _process_video turns any
        # exception into result.error, which would hide which path was wrong.
        seen: dict[str, Path] = {}

        def fake_learning(video, summary_md_path, capture_md_path, learning_md_path, **kwargs):
            seen["summary"] = summary_md_path
            seen["capture"] = capture_md_path
            learning_md_path.parent.mkdir(parents=True, exist_ok=True)
            learning_md_path.write_text(
                f'---\nvideo_id: "{video.video_id}"\n---\n\nlearning body\n',
                encoding="utf-8",
            )
            return LLMResponse(
                text="learning body",
                model="sonnet",
                input_tokens=1,
                output_tokens=2,
                total_cost_usd=0.01,
            )

        monkeypatch.setattr(vp_mod, "run_stage_learning", fake_learning)

        result = vp_mod._process_video(
            _vid(_VID_A),
            resume_time,
            dry_run=False,
            capture_format="auto",
            models={"stage_02": "sonnet", "stage_04": "sonnet"},
            resume_reviewed=True,
            playlist_title="testlist",
            cache=Cache(None, enabled=False),
            vault_root=tmp_path,
            reservations=NoteReservations(),
        )

        assert result.ok, result.error
        assert seen["summary"] == summary_base / folder / "a-2.md"
        assert seen["capture"] == capture_base / folder / "a-2.md"

    def test_same_day_folder_candidates_are_newest_first(self, tmp_path: Path):
        # iterdir() order is filesystem-dependent; the fallback must not depend
        # on it when two Phase 1 runs exist for the same playlist.
        base = tmp_path / LEARNING_BASE / UNIT_DIRS["summary"]
        for name in ("2026-04-18-0800 testlist", "2026-04-18-1000 testlist"):
            (base / name).mkdir(parents=True, exist_ok=True)

        candidates = list(_unit_folder_candidates(base, "testlist", datetime(2026, 4, 18, 12, 0)))

        # First entry is the canonical HHmm folder for run_date (may not exist).
        assert candidates[0].name == "2026-04-18-1200 testlist"
        assert [c.name for c in candidates[1:]] == [
            "2026-04-18-1000 testlist",
            "2026-04-18-0800 testlist",
        ]

    def test_earlier_day_folders_come_after_same_day(self, tmp_path: Path):
        # Phase 1 → human review → Phase 3 routinely crosses midnight, so
        # earlier days must be reachable. Today still wins when both exist.
        base = tmp_path / LEARNING_BASE / UNIT_DIRS["summary"]
        for name in (
            "2026-04-16-0900 testlist",
            "2026-04-17-2100 testlist",
            "2026-04-18-0800 testlist",
        ):
            (base / name).mkdir(parents=True, exist_ok=True)

        candidates = list(_unit_folder_candidates(base, "testlist", datetime(2026, 4, 18, 12, 0)))

        assert [c.name for c in candidates] == [
            "2026-04-18-1200 testlist",  # canonical (may not exist)
            "2026-04-18-0800 testlist",  # same day
            "2026-04-17-2100 testlist",  # then earlier days, newest first
            "2026-04-16-0900 testlist",
        ]

    def test_future_dated_and_undated_folders_are_ignored(self, tmp_path: Path):
        # A future folder (clock skew / hand-typed --run-timestamp) must never
        # outrank today's run, and widening past today must not start matching
        # directories that merely share a word with the title.
        base = tmp_path / LEARNING_BASE / UNIT_DIRS["summary"]
        for name in (
            "2026-04-19-0900 testlist",
            "2026-04-17-2100 testlist",
            "archive testlist",
        ):
            (base / name).mkdir(parents=True, exist_ok=True)

        candidates = list(_unit_folder_candidates(base, "testlist", datetime(2026, 4, 18, 12, 0)))

        assert [c.name for c in candidates] == [
            "2026-04-18-1200 testlist",
            "2026-04-17-2100 testlist",
        ]

    def test_folders_need_an_exact_title_on_every_day(self, tmp_path: Path):
        # A folder whose title merely contains this one belongs to a *different*
        # playlist — and if that run covered the same video, Phase 3 would
        # consume its notes and write into its folder.
        base = tmp_path / LEARNING_BASE / UNIT_DIRS["summary"]
        for name in (
            "2026-04-17-0900 testlist Advanced",
            "2026-04-17-2100 testlist",
            "2026-04-18-0800 testlist Advanced",
        ):
            (base / name).mkdir(parents=True, exist_ok=True)

        candidates = list(_unit_folder_candidates(base, "testlist", datetime(2026, 4, 18, 12, 0)))

        assert [c.name for c in candidates] == [
            "2026-04-18-1200 testlist",
            "2026-04-17-2100 testlist",
        ]

    def test_malformed_dated_folders_are_not_candidates(self, tmp_path: Path):
        # The date prefix is a guard, so it has to be strict. Without the
        # boundary lookahead `2026-04-17testlist` yields the title "testlist";
        # without parsing the capture, `2026-00-00` / `-2599` pass the shape
        # test and sort before today, so both reach the earlier-day tier.
        base = tmp_path / LEARNING_BASE / UNIT_DIRS["summary"]
        for name in (
            "2026-04-17testlist",
            "2026-00-00 testlist",
            "2026-04-17-2599 testlist",
        ):
            (base / name).mkdir(parents=True, exist_ok=True)

        candidates = list(_unit_folder_candidates(base, "testlist", datetime(2026, 4, 18, 12, 0)))

        assert [c.name for c in candidates] == ["2026-04-18-1200 testlist"]

    @pytest.mark.parametrize("title", ["???", "/", chr(0x200B)])
    def test_title_with_nothing_to_compare_gets_no_other_folder(self, tmp_path: Path, title: str):
        # Folders without a title, or without a date, also compare as "".
        base = tmp_path / LEARNING_BASE / UNIT_DIRS["summary"]
        for name in ("2026-04-18-0800", "2026-04-17-0800", "2026-04-18testlist"):
            (base / name).mkdir(parents=True, exist_ok=True)

        candidates = list(_unit_folder_candidates(base, title, datetime(2026, 4, 18, 12, 0)))

        assert [c.name for c in candidates] == ["2026-04-18-1200"]

    def test_legacy_folder_without_hhmm_still_matches_exactly(self, tmp_path: Path):
        base = tmp_path / LEARNING_BASE / UNIT_DIRS["summary"]
        (base / "2026-04-17 testlist").mkdir(parents=True, exist_ok=True)

        candidates = list(_unit_folder_candidates(base, "testlist", datetime(2026, 4, 18, 12, 0)))

        assert [c.name for c in candidates] == [
            "2026-04-18-1200 testlist",
            "2026-04-17 testlist",
        ]

    def test_legacy_folder_with_an_invisible_char_is_reachable(self, tmp_path: Path):
        # Folders written before the concealment defenses can hold a zero-width
        # char inside the title. `playlist_folder_title` sanitizes for this.
        zwsp = chr(0x200B)
        base = tmp_path / LEARNING_BASE / UNIT_DIRS["summary"]
        names = [f"2026-04-18-0800 test{zwsp}list", f"2026-04-17-2100 test{zwsp}list"]
        for name in names:
            (base / name).mkdir(parents=True, exist_ok=True)

        candidates = list(_unit_folder_candidates(base, "testlist", datetime(2026, 4, 18, 9, 0)))

        assert [c.name for c in candidates] == ["2026-04-18-0900 testlist", *names]

    @pytest.mark.parametrize("code", [0x0B, 0x1C, 0x85, 0x2028, 0x2029])
    def test_folder_named_when_hidden_whitespace_became_a_space(self, tmp_path: Path, code: int):
        # Such a character is deleted from names today; older runs wrote a space.
        base = tmp_path / LEARNING_BASE / UNIT_DIRS["summary"]
        names = [
            "2026-04-18-0800 Team Alpha",
            "2026-04-17-0900 TeamAlpha",
            "2026-04-17-0800 Team Alpha",
        ]
        for name in (*names, "2026-04-18-0900 Team Alpha 2"):
            (base / name).mkdir(parents=True, exist_ok=True)
        now = datetime(2026, 4, 18, 12, 0)

        found = list(_unit_folder_candidates(base, f"Team{chr(code)}Alpha", now))
        plain = list(_unit_folder_candidates(base, "TeamAlpha", now))

        assert [c.name for c in found] == ["2026-04-18-1200 TeamAlpha", *names]
        assert [c.name for c in plain] == ["2026-04-18-1200 TeamAlpha", names[1]]

    def test_reviewed_summary_from_a_previous_day_is_found(self, tmp_path: Path):
        base = tmp_path / LEARNING_BASE / UNIT_DIRS["summary"]
        yesterday = base / "2026-04-17-2100 testlist"
        _write_summary(yesterday / "a.md", _VID_A, "true")
        resume_time = datetime(2026, 4, 18, 9, 0)

        found = _find_reviewed_summary_md(_VID_A, "testlist", resume_time, vault_root=tmp_path)
        kept = _filter_to_reviewed(
            [(1, _vid(_VID_A))], "testlist", resume_time, vault_root=tmp_path
        )

        assert found == yesterday / "a.md"
        assert [v.video_id for _, v in kept] == [_VID_A]

    def test_today_unreviewed_does_not_hide_yesterday_reviewed(self, tmp_path: Path):
        base = tmp_path / LEARNING_BASE / UNIT_DIRS["summary"]
        yesterday = base / "2026-04-17-2100 testlist"
        today = base / "2026-04-18-0800 testlist"
        _write_summary(yesterday / "a.md", _VID_A, "true")
        _write_summary(today / "a.md", _VID_A, "false")

        found = _find_reviewed_summary_md(
            _VID_A, "testlist", datetime(2026, 4, 18, 9, 0), vault_root=tmp_path
        )
        assert found == yesterday / "a.md"


class TestSimilarPlaylistTitles:
    """ "testlist" must not use the notes of "testlist Advanced" from the same day."""

    NOW = datetime(2026, 4, 18, 12, 0)
    OTHER = "2026-04-18-1000 testlist Advanced"

    def test_reviewed_summary_of_the_other_playlist_is_not_used(self, tmp_path: Path):
        base = tmp_path / LEARNING_BASE / UNIT_DIRS["summary"]
        _write_summary(base / self.OTHER / "a.md", _VID_A, "true")
        own = base / "2026-04-18-0800 testlist" / "a.md"

        def find() -> Path | None:
            return _find_reviewed_summary_md(_VID_A, "testlist", self.NOW, vault_root=tmp_path)

        assert find() is None
        _write_summary(own, _VID_A, "false")
        assert find() is None
        _write_summary(own, _VID_A, "true")
        assert find() == own

    def test_synthesis_only_picks_its_own_older_folder(self, tmp_path: Path):
        base = tmp_path / LEARNING_BASE / UNIT_DIRS["learning"]
        own = base / "2026-04-18-0800 testlist"
        _write_learning(own / "a.md", _VID_A)
        _write_learning(base / self.OTHER / "a.md", _VID_A)
        os.utime(own, (1, 1))

        videos, _, folder_name = _collect_existing_learning_bodies(
            [_vid(_VID_A)], "testlist", self.NOW, vault_root=tmp_path
        )

        assert [v.video_id for v in videos] == [_VID_A]
        assert folder_name == own.name

    @pytest.mark.parametrize("title", ["testlist", "-", "0", "???", "/", chr(0x200B)])
    def test_synthesis_only_stops_when_only_the_other_exists(self, tmp_path: Path, title: str):
        base = tmp_path / LEARNING_BASE / UNIT_DIRS["learning"]
        _write_learning(base / self.OTHER / "a.md", _VID_A)

        with pytest.raises(click.UsageError, match="04 folder not found"):
            _collect_existing_learning_bodies([_vid(_VID_A)], title, self.NOW, vault_root=tmp_path)

    def test_synthesis_only_finds_a_category_title_and_the_newest_run(self, tmp_path: Path):
        base = tmp_path / LEARNING_BASE / UNIT_DIRS["learning"]
        for name in ("2026-04-18-0800 testlist", "2026-04-18-1000 testlist"):
            _write_learning(base / name / "a.md", _VID_A)

        *_, folder_name = _collect_existing_learning_bodies(
            [_vid(_VID_A)], "category/testlist", self.NOW, vault_root=tmp_path
        )

        assert folder_name == "2026-04-18-1000 testlist"

    def test_synthesis_only_stays_on_the_run_date(self, tmp_path: Path):
        base = tmp_path / LEARNING_BASE / UNIT_DIRS["learning"]
        _write_learning(base / "2026-04-17-1000 testlist" / "a.md", _VID_A)

        with pytest.raises(click.UsageError, match="04 folder not found"):
            _collect_existing_learning_bodies(
                [_vid(_VID_A)], "testlist", self.NOW, vault_root=tmp_path
            )
