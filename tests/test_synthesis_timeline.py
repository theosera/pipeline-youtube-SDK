"""The source-video sections that Stage 05 appends to the MOC without an LLM."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from pipeline_youtube import synthesis_runner as runner_mod
from pipeline_youtube.playlist import VideoMeta
from pipeline_youtube.resume import LEARNING_BASE, UNIT_DIRS
from pipeline_youtube.stages.capture import parse_summary_ranges
from pipeline_youtube.stages.learning import parse_capture_mapping
from pipeline_youtube.stages.summary import _RANGE_HEADING_RE
from pipeline_youtube.synthesis import timeline as timeline_mod
from pipeline_youtube.synthesis.body_validator import BodyValidationError, validate_chapter_body
from pipeline_youtube.synthesis.scoring import SynthesisChapterBody
from pipeline_youtube.synthesis.timeline import build_video_sections
from pipeline_youtube.synthesis_runner import _load_summary_ranges

VID = "z3jRXvvW95I"
OTHER = "aaaaaaaaaaa"
RUN_TIME = datetime(2026, 12, 26, 5, 0)
FOLDER = "2026-12-26-0500 PL"


def _video(video_id: str = VID, title: str = "T") -> VideoMeta:
    return VideoMeta(
        video_id=video_id,
        title=title,
        url="",
        duration=None,
        channel=None,
        upload_date=None,
        playlist_title="PL",
    )


def _chapter(index: int, label: str, *video_ids: str) -> SynthesisChapterBody:
    return SynthesisChapterBody(
        chapter_index=index,
        label=label,
        category="core",
        source_video_ids=list(video_ids),
        body_markdown="",
    )


class TestSections:
    @pytest.mark.parametrize(
        ("heading", "row"),
        [
            (
                "[04:19 ~ 05:36] A",
                f"| [04:19](https://www.youtube.com/watch?v={VID}&t=259)〜05:36 | A |",
            ),
            (
                "[75:30 ~ 80:00] A",
                f"| [75:30](https://www.youtube.com/watch?v={VID}&t=4530)〜80:00 | A |",
            ),
            (
                "[99:50 ~ 101:05] A",
                f"| [99:50](https://www.youtube.com/watch?v={VID}&t=5990)〜101:05 | A |",
            ),
        ],
    )
    def test_start_time_opens_the_video_there(self, heading: str, row: str) -> None:
        ranges = {VID: parse_summary_ranges(f"### {heading}\n")}
        assert row in build_video_sections([_video()], [], ranges).splitlines()

    def test_layout(self) -> None:
        videos = [_video(title="One"), _video(OTHER, "Two")]
        chapters = [_chapter(1, "CI/CD", VID, OTHER), _chapter(2, "B", VID)]
        ranges = {VID: parse_summary_ranges("### [00:00 ~ 00:10] A\n### [00:10 ~ 00:20] B\n")}
        one, two = (f"https://www.youtube.com/watch?v={v}" for v in (VID, OTHER))
        assert build_video_sections(videos, chapters, ranges) == (
            "## ソース動画一覧\n\n"
            "| 動画 | 主な貢献章 |\n|---|---|\n"
            f"| [One]({one}) | [[01_CI CD]]、[[02_B]] |\n"
            f"| [Two]({two}) | [[01_CI CD]] |\n\n"
            "## 動画の時間帯\n\n"
            f"### [One]({one})\n\n"
            "| 時間帯 | 解説 |\n|---|---|\n"
            f"| [00:00]({one}&t=0)〜00:10 | A |\n"
            f"| [00:10]({one}&t=10)〜00:20 | B |"
        )

    def test_without_ranges_only_the_list_is_written(self) -> None:
        body = build_video_sections([_video(title="")], [], {VID: []})
        assert "動画の時間帯" not in body
        assert f"| [{VID}](https://www.youtube.com/watch?v={VID}) | — |" in body

    @pytest.mark.parametrize(
        "text",
        [
            "a | b",
            "a](b) [c](d",
            "[[x|y]] ![[z.webp]]",
            "`=1` $x$ #tag",
            "a\\",
            "a\nb",
            "**a** _b_",
        ],
    )
    def test_text_stays_in_its_cell_and_stays_text(self, text: str) -> None:
        plain = build_video_sections(
            [_video(title="T")], [], {VID: parse_summary_ranges("### [00:00 ~ 00:10] H\n")}
        )
        ranges = {VID: parse_summary_ranges("### [00:00 ~ 00:10] " + " ".join(text.split()) + "\n")}
        body = validate_chapter_body(build_video_sections([_video(title=text)], [], ranges), set())
        assert len(body.splitlines()) == len(plain.splitlines())
        unescaped = body.replace("\\\\", "")
        for mark in ("|", "[", "]", "`", "$", "*", "_", "#", "~"):
            bare = unescaped.replace(f"\\{mark}", "").count(mark)
            assert bare == plain.count(mark) + (mark == "#") * unescaped.count("&#"), mark

    def test_entities_of_the_summary_stay_whole(self) -> None:
        ranges = {VID: parse_summary_ranges("### [00:00 ~ 00:10] 100&#37;% &lt;b> C#\n")}
        body = validate_chapter_body(build_video_sections([_video()], [], ranges), set())
        assert body.endswith("| 100&#37;% &lt;b> C\\# |")

    def test_a_title_cannot_open_a_fence(self) -> None:
        body = validate_chapter_body(
            build_video_sections([_video(title="~~~dataview")], [], {}), set()
        )
        assert f"](https://www.youtube.com/watch?v={VID})" in body

    @pytest.mark.parametrize("refused", ["TITLE", "HEADING"])
    def test_refused_text_costs_only_its_own_lines(
        self, monkeypatch: pytest.MonkeyPatch, refused: str
    ) -> None:
        def check(body: str, allowed: frozenset[str]) -> str:
            if refused in body:
                raise BodyValidationError("refused")
            return validate_chapter_body(body, allowed)

        monkeypatch.setattr(timeline_mod, "validate_chapter_body", check)
        ranges = parse_summary_ranges("### [04:19 ~ 05:36] HEADING\n\n### [05:36 ~ 06:00] B\n")
        sections = build_video_sections(
            [_video(title="TITLE"), _video(OTHER, "C")], [_chapter(1, "基本", VID)], {VID: ranges}
        )

        watch = "https://www.youtube.com/watch?v="
        name = VID if refused == "TITLE" else "TITLE"
        heading = "—" if refused == "HEADING" else "HEADING"
        assert refused not in sections
        assert f"| [{name}]({watch}{VID}) | [[01_基本]] |" in sections
        assert f"### [{name}]({watch}{VID})\n" in sections
        assert f"| [04:19]({watch}{VID}&t=259)〜05:36 | {heading} |" in sections
        assert f"| [05:36]({watch}{VID}&t=336)〜06:00 | B |" in sections
        assert f"| [C]({watch}{OTHER}) | — |" in sections

    def test_lines_are_checked_as_they_will_be_written(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        checked: list[str] = []

        def check(body: str, allowed: frozenset[str]) -> str:
            checked.append(body)
            return body

        monkeypatch.setattr(timeline_mod, "validate_chapter_body", check)
        build_video_sections([_video(title="p\u0430ypal")], [], {})  # a Cyrillic "a"

        assert checked and "[paypal]" in checked[0]


class TestLongVideos:
    """A minute count of three digits is a time like any other."""

    def test_summary_range(self) -> None:
        (item,) = parse_summary_ranges("### [100:05 ~ 121:00] A\n")
        assert (item.start_sec, item.end_sec, item.start_mmss) == (6005, 7260, "100:05")

    def test_summary_check(self) -> None:
        assert _RANGE_HEADING_RE.search("### [100:05 ~ 121:00] A\n")

    def test_capture_mapping(self) -> None:
        assert len(parse_capture_mapping("[100:05 ~ 121:00]\n![[f/pyt_x_01.webp]]\n")) == 1


class TestLoadSummaryRanges:
    def _note(
        self,
        vault: Path,
        folder: str,
        heading: str,
        *,
        stem: str = "T",
        age: int = 0,
        extra: str = "",
    ) -> Path:
        path = vault / LEARNING_BASE / UNIT_DIRS["summary"] / folder / f"{stem}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        body = f"### [00:00 ~ 00:10] {heading}\n" if heading else ""
        path.write_text(f'---\nvideo_id: "{VID}"\n{extra}---\n\n{body}', encoding="utf-8")
        os.utime(path, (1_000_000 - age, 1_000_000 - age))
        return path

    def _load(
        self,
        vault: Path,
        *,
        title: str = "PL",
        folder: str | None = None,
        reviewed_only: bool = False,
    ) -> list[str]:
        loaded = _load_summary_ranges(
            [_video(), _video(OTHER)],
            title,
            RUN_TIME,
            folder,
            reviewed_only=reviewed_only,
            vault_root=vault,
        )
        assert OTHER not in loaded
        return [item.heading for item in loaded.get(VID, [])]

    def test_note_of_this_run_comes_first(self, tmp_path: Path) -> None:
        self._note(tmp_path, "2026-12-26-0600 PL", "other run")
        self._note(tmp_path, FOLDER, "this run", age=60)
        assert self._load(tmp_path) == ["this run"]

    def test_resolved_folder_comes_first(self, tmp_path: Path) -> None:
        self._note(tmp_path, FOLDER, "same name")
        self._note(tmp_path, "2026-12-25-2300 PL", "resolved", age=60)
        assert self._load(tmp_path, folder="2026-12-25-2300 PL") == ["resolved"]

    def test_falls_back_to_another_folder(self, tmp_path: Path) -> None:
        self._note(tmp_path, "2026-12-26-0400 PL", "earlier run")
        assert self._load(tmp_path) == ["earlier run"]
        assert self._load(tmp_path, folder="2026-12-26-0500 gone") == ["earlier run"]

    def test_folder_named_without_the_resolved_title(self, tmp_path: Path) -> None:
        self._note(tmp_path, FOLDER, "single")
        assert self._load(tmp_path, title="title of the one video") == ["single"]

    @pytest.mark.parametrize(("old", "new"), [("T", "T-2"), ("T-2", "T"), ("a", "b"), ("b", "a")])
    def test_newest_note_of_a_folder_wins(self, tmp_path: Path, old: str, new: str) -> None:
        self._note(tmp_path, FOLDER, "old", stem=old, age=60)
        self._note(tmp_path, FOLDER, "new", stem=new)
        assert self._load(tmp_path) == ["new"]

    def test_note_without_ranges_is_passed_over(self, tmp_path: Path) -> None:
        self._note(tmp_path, FOLDER, "", stem="T-2")
        self._note(tmp_path, FOLDER, "written", age=60)
        assert self._load(tmp_path) == ["written"]

    def test_reviewed_note_wins_when_only_reviewed_ones_count(self, tmp_path: Path) -> None:
        self._note(tmp_path, FOLDER, "not reviewed", extra="reviewed: false\n")
        self._note(tmp_path, "2026-12-26-0400 PL", "reviewed", extra="reviewed: true\n")
        assert self._load(tmp_path, reviewed_only=True) == ["reviewed"]
        assert self._load(tmp_path) == ["not reviewed"]

    def test_no_note_is_no_error(self, tmp_path: Path) -> None:
        assert self._load(tmp_path) == []

    def test_unreadable_notes_are_no_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._note(tmp_path, FOLDER, "x")

        def refuse(*args: object, **kwargs: object) -> None:
            raise PermissionError

        monkeypatch.setattr(Path, "read_text", refuse)
        assert self._load(tmp_path) == []
        monkeypatch.undo()
        monkeypatch.setattr(Path, "glob", refuse)
        assert self._load(tmp_path) == []

    def test_undecodable_bytes_keep_the_ranges(self, tmp_path: Path) -> None:
        note = self._note(tmp_path, FOLDER, "x")
        note.write_bytes(note.read_bytes() + b"\xff\n")
        assert self._load(tmp_path) == ["x"]


@pytest.mark.parametrize("reviewed", [True, False])
def test_run_synthesis_passes_the_ranges_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reviewed: bool
) -> None:
    seen: dict[str, Any] = {}

    def load(*args: Any, **kwargs: Any) -> dict[str, list[Any]]:
        seen["load"] = (args, kwargs)
        return {VID: []}

    monkeypatch.setattr(runner_mod, "_load_summary_ranges", load)
    monkeypatch.setattr(runner_mod, "run_stage_synthesis", lambda *a, **kw: seen.update(kw))
    models = dict.fromkeys(("alpha", "beta", "leader", "reviewer"), "m")
    runner_mod.run_synthesis(
        MagicMock(resume_reviewed=reviewed),
        MagicMock(vault_root=tmp_path, synthesis_timeout=None, models=models),
        MagicMock(playlist_title="PL"),
        RUN_TIME,
        [_video()],
        ["body"],
        "folder",
        None,
    )
    assert seen["summary_ranges"] == {VID: []}
    assert seen["load"] == (
        ([_video()], "PL", RUN_TIME, "folder"),
        {"reviewed_only": reviewed, "vault_root": tmp_path},
    )
