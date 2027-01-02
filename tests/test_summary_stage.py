"""Tests for stage 02 (summary) with LLM provider mocked."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from pipeline_youtube import config
from pipeline_youtube.pipeline import create_placeholder_notes
from pipeline_youtube.playlist import VideoMeta
from pipeline_youtube.providers.base import LLMResponse as ClaudeResponse
from pipeline_youtube.services.cache import Cache
from pipeline_youtube.stages import summary as summary_stage
from pipeline_youtube.transcript.base import (
    TranscriptSnippet,
    TranscriptSource,
    build_result,
)

_NO_CACHE = Cache(None, enabled=False)


@pytest.fixture
def vault(tmp_path: Path):
    config.set_dry_run(False)
    yield tmp_path


def _video():
    return VideoMeta(
        video_id="_h3decBW12Q",
        title="Anthropicが公開したハーネス設計、全部解説します",
        url="https://www.youtube.com/watch?v=_h3decBW12Q",
        duration=932,
        channel="AI Channel",
        upload_date="20260414",
        playlist_title="Harness Engineering",
    )


def _transcript(snippets: list[TranscriptSnippet] | None = None):
    return build_result(
        video_id="_h3decBW12Q",
        source=TranscriptSource.OFFICIAL,
        language="ja",
        snippets=snippets or [],
    )


def _fake_claude_response(text: str) -> ClaudeResponse:
    return ClaudeResponse(
        text=text,
        model="sonnet",
        input_tokens=120,
        output_tokens=300,
        cache_creation_tokens=0,
        cache_read_tokens=19415,
        total_cost_usd=0.005,
        duration_ms=4500,
        session_id="fake-session",
        stop_reason="end_turn",
    )


SAMPLE_SUMMARY_OUTPUT = """## 全体サマリ
Anthropic が公開した長時間タスク向けハーネス設計の実験解説。GAN を参考にしたジェネレーター/エバリュエーター分離が中心概念。

## 要点タイムライン

### [00:00 ~ 01:30] 導入: ハーネスエンジニアリングとは
AI の能力を最大限引き出す環境整備の考え方。

### [01:56 ~ 03:32] 問題: コンテキスト不安
長時間タスクで文脈が埋まると AI が焦ってタスクを強引にまとめる。

### [04:04 ~ 04:55] 解決策: ジェネレーター/エバリュエーター分離
GAN を参考に生成と評価の役割を分離する。
"""


# =====================================================
# Happy path
# =====================================================


class TestRunStageSummary:
    def test_end_to_end_appends_body(self, vault, monkeypatch):
        video = _video()
        run_time = datetime(2026, 4, 14, 21, 41)
        paths = create_placeholder_notes(video, run_time, dry_run=False, vault_root=vault)
        summary_path = paths["summary"]

        transcript = _transcript(
            [
                TranscriptSnippet("ハーネスエンジニアリングの導入", 0.0, 30.0),
                TranscriptSnippet("コンテキスト不安の話", 116.0, 30.0),
                TranscriptSnippet("GAN方式の解決策", 244.0, 30.0),
            ]
        )

        monkeypatch.setattr(
            summary_stage,
            "invoke_claude",
            lambda **kw: _fake_claude_response(SAMPLE_SUMMARY_OUTPUT),
        )

        response = summary_stage.run_stage_summary(video, summary_path, transcript, cache=_NO_CACHE)

        assert response.text == SAMPLE_SUMMARY_OUTPUT
        assert response.input_tokens == 120
        assert response.cache_read_tokens == 19415

        post = summary_path.read_text(encoding="utf-8")
        assert post.startswith("---\n")
        assert "## 全体サマリ" in post
        assert "## 要点タイムライン" in post
        assert "[00:00 ~ 01:30]" in post
        assert "[01:56 ~ 03:32]" in post

    def test_empty_transcript_writes_placeholder(self, vault):
        video = _video()
        run_time = datetime(2026, 4, 14, 21, 41)
        paths = create_placeholder_notes(video, run_time, dry_run=False, vault_root=vault)
        summary_path = paths["summary"]
        transcript = _transcript([])

        response = summary_stage.run_stage_summary(video, summary_path, transcript, cache=_NO_CACHE)

        assert response.input_tokens is None  # synthetic, no API call
        post = summary_path.read_text(encoding="utf-8")
        assert "## 全体サマリ" in post
        assert "字幕を取得できませんでした" in post
        assert "(該当なし)" in post

    def test_dry_run_does_not_write_file(self, vault, monkeypatch):
        video = _video()
        run_time = datetime(2026, 4, 14, 21, 41)
        paths = create_placeholder_notes(video, run_time, dry_run=False, vault_root=vault)
        summary_path = paths["summary"]
        pre = summary_path.read_text(encoding="utf-8")

        transcript = _transcript([TranscriptSnippet("hi", 0.0, 5.0)])
        monkeypatch.setattr(
            summary_stage,
            "invoke_claude",
            lambda **kw: _fake_claude_response(SAMPLE_SUMMARY_OUTPUT),
        )

        summary_stage.run_stage_summary(
            video, summary_path, transcript, dry_run=True, cache=_NO_CACHE
        )

        assert summary_path.read_text(encoding="utf-8") == pre

    def test_missing_placeholder_raises(self, vault, monkeypatch):
        video = _video()
        ghost = vault / "ghost.md"
        transcript = _transcript([TranscriptSnippet("hi", 0.0, 5.0)])
        monkeypatch.setattr(
            summary_stage,
            "invoke_claude",
            lambda **kw: _fake_claude_response(SAMPLE_SUMMARY_OUTPUT),
        )

        with pytest.raises(FileNotFoundError):
            summary_stage.run_stage_summary(video, ghost, transcript, cache=_NO_CACHE)


# =====================================================
# Prompt construction
# =====================================================


_BAD_OUTPUT = "前置きの文章です。\n\nここに本文だけがあり必須見出しがありません。\n"


def _sequenced_invoke(texts: list[str]):
    """Return (fake_invoke, calls) yielding `texts` in order (last repeats)."""
    calls: dict = {"prompts": [], "n": 0}

    def fake(**kw):
        calls["prompts"].append(kw.get("prompt", ""))
        idx = min(calls["n"], len(texts) - 1)
        calls["n"] += 1
        return _fake_claude_response(texts[idx])

    return fake, calls


class TestRepairRetry:
    def test_repair_recovers_and_aggregates_cost(self, vault, monkeypatch):
        video = _video()
        run_time = datetime(2026, 4, 14, 21, 41)
        paths = create_placeholder_notes(video, run_time, dry_run=False, vault_root=vault)
        transcript = _transcript([TranscriptSnippet("本文", 0.0, 30.0)])

        fake, calls = _sequenced_invoke([_BAD_OUTPUT, SAMPLE_SUMMARY_OUTPUT])
        monkeypatch.setattr(summary_stage, "invoke_claude", fake)

        response = summary_stage.run_stage_summary(
            video, paths["summary"], transcript, cache=_NO_CACHE
        )

        assert calls["n"] == 2  # one repair attempt
        # The repair prompt names the defect and the required structure.
        assert "検出された問題" in calls["prompts"][1]
        assert "## 全体サマリ" in calls["prompts"][1]
        # Cost is aggregated across both attempts.
        assert response.input_tokens == 240
        assert response.total_cost_usd == pytest.approx(0.01)

        post = paths["summary"].read_text(encoding="utf-8")
        assert "[00:00 ~ 01:30]" in post
        assert "要約の自動生成に失敗しました" not in post

    def test_degraded_fallback_after_exhausting_retries(self, vault, monkeypatch):
        video = _video()
        run_time = datetime(2026, 4, 14, 21, 41)
        paths = create_placeholder_notes(video, run_time, dry_run=False, vault_root=vault)
        transcript = _transcript([TranscriptSnippet("本文", 0.0, 30.0)])

        fake, calls = _sequenced_invoke([_BAD_OUTPUT])
        monkeypatch.setattr(summary_stage, "invoke_claude", fake)

        response = summary_stage.run_stage_summary(
            video, paths["summary"], transcript, cache=_NO_CACHE
        )

        # Initial call + MAX_SUMMARY_REPAIR_RETRIES repairs.
        assert calls["n"] == summary_stage.MAX_SUMMARY_REPAIR_RETRIES + 1
        assert response.input_tokens == 120 * calls["n"]

        post = paths["summary"].read_text(encoding="utf-8")
        # Degraded body keeps the note alive with both required headings.
        assert "## 全体サマリ" in post
        assert "## 要点タイムライン" in post
        assert "要約の自動生成に失敗しました" in post

    def test_validation_error_is_logged_as_one_plain_line(self, vault, monkeypatch, caplog):
        def fail(body):
            raise summary_stage.SummaryOutputError("bad\x1b[31m\x9b2J\rok\nforged")

        video = _video()
        paths = create_placeholder_notes(
            video, datetime(2026, 4, 14, 21, 41), dry_run=False, vault_root=vault
        )
        transcript = _transcript([TranscriptSnippet("本文", 0.0, 30.0)])
        fake, _ = _sequenced_invoke([_BAD_OUTPUT])
        monkeypatch.setattr(summary_stage, "invoke_claude", fake)
        monkeypatch.setattr(summary_stage, "_validate_summary_output", fail)

        summary_stage.run_stage_summary(video, paths["summary"], transcript, cache=_NO_CACHE)

        assert len(caplog.messages) == summary_stage.MAX_SUMMARY_REPAIR_RETRIES + 1
        assert all("bad[31m2J ok forged" in m for m in caplog.messages)

    def test_empty_output_triggers_repair(self, vault, monkeypatch):
        video = _video()
        run_time = datetime(2026, 4, 14, 21, 41)
        paths = create_placeholder_notes(video, run_time, dry_run=False, vault_root=vault)
        transcript = _transcript([TranscriptSnippet("本文", 0.0, 30.0)])

        fake, calls = _sequenced_invoke(["", SAMPLE_SUMMARY_OUTPUT])
        monkeypatch.setattr(summary_stage, "invoke_claude", fake)

        summary_stage.run_stage_summary(video, paths["summary"], transcript, cache=_NO_CACHE)

        assert calls["n"] == 2
        post = paths["summary"].read_text(encoding="utf-8")
        assert "[00:00 ~ 01:30]" in post


class TestPromptBuilding:
    def test_prompt_wraps_in_untrusted_content(self, vault, monkeypatch):
        video = _video()
        run_time = datetime(2026, 4, 14, 21, 41)
        paths = create_placeholder_notes(video, run_time, dry_run=False, vault_root=vault)
        transcript = _transcript([TranscriptSnippet("本文テキスト", 0.0, 30.0)])

        captured: dict = {}

        def fake_invoke(**kw):
            captured.update(kw)
            return _fake_claude_response(
                "## 全体サマリ\n\ntest\n\n## 要点タイムライン\n\n### [00:00 ~ 00:30] intro\n本文\n"
            )

        monkeypatch.setattr(summary_stage, "invoke_claude", fake_invoke)

        summary_stage.run_stage_summary(video, paths["summary"], transcript, cache=_NO_CACHE)

        prompt = captured["prompt"]
        assert "<untrusted_content>" in prompt
        assert "</untrusted_content>" in prompt
        assert "本文テキスト" in prompt
        assert video.title in prompt

    def test_prompt_uses_chunk_timestamps(self, vault, monkeypatch):
        video = _video()
        run_time = datetime(2026, 4, 14, 21, 41)
        paths = create_placeholder_notes(video, run_time, dry_run=False, vault_root=vault)
        # Three snippets spread across ~90s so chunking produces 3 chunks at 30s window
        transcript = _transcript(
            [
                TranscriptSnippet("intro", 0.0, 5.0),
                TranscriptSnippet("middle", 35.0, 5.0),
                TranscriptSnippet("later", 70.0, 5.0),
            ]
        )
        captured: dict = {}
        monkeypatch.setattr(
            summary_stage,
            "invoke_claude",
            lambda **kw: (
                captured.update(kw),
                _fake_claude_response(
                    "## 全体サマリ\n\nok\n\n## 要点タイムライン\n\n### [00:00 ~ 00:30] intro\n本文\n"
                ),
            )[1],
        )

        summary_stage.run_stage_summary(video, paths["summary"], transcript, cache=_NO_CACHE)

        prompt = captured["prompt"]
        assert "[00:00]" in prompt
        assert "[00:35]" in prompt
        assert "[01:10]" in prompt

    def test_system_prompt_is_append_mode(self, vault, monkeypatch):
        video = _video()
        run_time = datetime(2026, 4, 14, 21, 41)
        paths = create_placeholder_notes(video, run_time, dry_run=False, vault_root=vault)
        transcript = _transcript([TranscriptSnippet("hi", 0.0, 5.0)])
        captured: dict = {}
        monkeypatch.setattr(
            summary_stage,
            "invoke_claude",
            lambda **kw: (
                captured.update(kw),
                _fake_claude_response(
                    "## 全体サマリ\n\nok\n\n## 要点タイムライン\n\n### [00:00 ~ 00:30] intro\n本文\n"
                ),
            )[1],
        )

        summary_stage.run_stage_summary(video, paths["summary"], transcript, cache=_NO_CACHE)

        # Append mode preserves Claude Code default context.
        # (--system-prompt replace mode gave no cache savings in live runs.)
        assert "append_system_prompt" in captured
        assert captured.get("system_prompt") is None
        assert "YouTube" in captured["append_system_prompt"]
        assert "全体サマリ" in captured["append_system_prompt"]

    def test_sanitizes_control_chars_in_transcript(self, vault, monkeypatch):
        video = _video()
        run_time = datetime(2026, 4, 14, 21, 41)
        paths = create_placeholder_notes(video, run_time, dry_run=False, vault_root=vault)
        # Transcript contains zero-width and control chars
        evil_text = "normal\u200btext\x01with\x08nasties"
        transcript = _transcript([TranscriptSnippet(evil_text, 0.0, 30.0)])
        captured: dict = {}
        monkeypatch.setattr(
            summary_stage,
            "invoke_claude",
            lambda **kw: (
                captured.update(kw),
                _fake_claude_response(
                    "## 全体サマリ\n\nok\n\n## 要点タイムライン\n\n### [00:00 ~ 00:30] intro\n本文\n"
                ),
            )[1],
        )

        summary_stage.run_stage_summary(video, paths["summary"], transcript, cache=_NO_CACHE)

        prompt = captured["prompt"]
        assert "\x01" not in prompt
        assert "\x08" not in prompt
        assert "\u200b" not in prompt
        assert "normaltextwithnasties" in prompt

    def test_description_chapters_and_confirmed_terms_in_meta_block(self, vault, monkeypatch):
        from dataclasses import replace

        from pipeline_youtube.transcript.base import VideoChapter

        video = _video()
        run_time = datetime(2026, 4, 14, 21, 41)
        paths = create_placeholder_notes(video, run_time, dry_run=False, vault_root=vault)
        transcript = replace(
            _transcript([TranscriptSnippet("\u672c\u6587", 0.0, 30.0)]),
            description="\u4eca\u56de\u306fAnthropic\u306eClaude Code\u306b\u3064\u3044\u3066\u89e3\u8aac\u3057\u307e\u3059",
            chapters=(VideoChapter(title="\u5c0e\u5165", start_seconds=0.0),),
            confirmed_terms=("Anthropic", "Claude Code"),
        )
        captured: dict = {}
        monkeypatch.setattr(
            summary_stage,
            "invoke_claude",
            lambda **kw: (
                captured.update(kw),
                _fake_claude_response(
                    "## \u5168\u4f53\u30b5\u30de\u30ea\n\nok\n\n## \u8981\u70b9\u30bf\u30a4\u30e0\u30e9\u30a4\u30f3\n\n### [00:00 ~ 00:30] intro\n\u672c\u6587\n"
                ),
            )[1],
        )

        summary_stage.run_stage_summary(video, paths["summary"], transcript, cache=_NO_CACHE)

        prompt = captured["prompt"]
        assert "Anthropic" in prompt
        assert "Claude Code" in prompt
        assert "\u5c0e\u5165" in prompt
        assert (
            "\u5b57\u5e55\u672c\u6587\u3068\u77db\u76fe\u3059\u308b\u5834\u5408\u306f\u672c\u6587\u3092\u512a\u5148"
            in prompt
        )

    def test_no_description_omits_meta_lines(self, vault, monkeypatch):
        video = _video()
        run_time = datetime(2026, 4, 14, 21, 41)
        paths = create_placeholder_notes(video, run_time, dry_run=False, vault_root=vault)
        transcript = _transcript([TranscriptSnippet("\u672c\u6587", 0.0, 30.0)])
        captured: dict = {}
        monkeypatch.setattr(
            summary_stage,
            "invoke_claude",
            lambda **kw: (
                captured.update(kw),
                _fake_claude_response(
                    "## \u5168\u4f53\u30b5\u30de\u30ea\n\nok\n\n## \u8981\u70b9\u30bf\u30a4\u30e0\u30e9\u30a4\u30f3\n\n### [00:00 ~ 00:30] intro\n\u672c\u6587\n"
                ),
            )[1],
        )

        summary_stage.run_stage_summary(video, paths["summary"], transcript, cache=_NO_CACHE)

        prompt = captured["prompt"]
        assert "\u6982\u8981\u6b04" not in prompt
        assert "\u30c1\u30e3\u30d7\u30bf\u30fc" not in prompt
        assert "\u78ba\u5b9a\u6e08\u307f\u56fa\u6709\u540d\u8a5e" not in prompt


class TestGlossaryNormalization:
    """Stage 02 applies deterministic proper-noun normalization when a
    glossary is provided; default (None) leaves output untouched."""

    _SUMMARY_WITH_VARIANT = (
        "ONE_LINER: \u30d3\u30d6\u30b3\u30fc\u30c7\u30a3\u30f3\u30b0\u5165\u9580\n\n"
        "## \u5168\u4f53\u30b5\u30de\u30ea\n\n"
        "\u672c\u52d5\u753b\u306f\u30d3\u30d6\u30b3\u30fc\u30c7\u30a3\u30f3\u30b0\u306e\u57fa\u790e\u3092\u89e3\u8aac\u3059\u308b\u3002\n\n"
        "## \u8981\u70b9\u30bf\u30a4\u30e0\u30e9\u30a4\u30f3\n\n"
        "### [00:00 ~ 01:30] \u30d3\u30d6\u30b3\u30fc\u30c7\u30a3\u30f3\u30b0\u3068\u306f\n"
        "\u30d3\u30d6\u30b3\u30fc\u30c7\u30a3\u30f3\u30b0\u306e\u5b9a\u7fa9\u3092\u8ff0\u3079\u308b\u3002\n"
    )

    def _run(self, vault, monkeypatch, glossary):
        video = _video()
        run_time = datetime(2026, 4, 14, 21, 41)
        paths = create_placeholder_notes(video, run_time, dry_run=False, vault_root=vault)
        transcript = _transcript(
            [
                TranscriptSnippet(
                    "\u30d3\u30d6\u30b3\u30fc\u30c7\u30a3\u30f3\u30b0\u306e\u5c0e\u5165", 0.0, 30.0
                )
            ]
        )
        monkeypatch.setattr(
            summary_stage,
            "invoke_claude",
            lambda **kw: _fake_claude_response(self._SUMMARY_WITH_VARIANT),
        )
        summary_stage.run_stage_summary(
            video, paths["summary"], transcript, glossary=glossary, cache=_NO_CACHE
        )
        return paths["summary"].read_text(encoding="utf-8")

    def test_glossary_normalizes_body_and_one_liner(self, vault, monkeypatch):
        from pipeline_youtube.glossary.schema import Glossary, GlossaryEntry

        glossary = Glossary(
            entries=(
                GlossaryEntry(
                    canonical="Vibe Coding",
                    aliases=["\u30d3\u30d6\u30b3\u30fc\u30c7\u30a3\u30f3\u30b0"],
                ),
            )
        )
        post = self._run(vault, monkeypatch, glossary)
        assert (
            "\u30d3\u30d6\u30b3\u30fc\u30c7\u30a3\u30f3\u30b0" not in post
        )  # variant fully rewritten
        assert "Vibe Coding" in post
        # one-liner (frontmatter) is normalized too
        assert "Vibe Coding\u5165\u9580" in post

    def test_no_glossary_leaves_variant_untouched(self, vault, monkeypatch):
        post = self._run(vault, monkeypatch, None)
        assert "\u30d3\u30d6\u30b3\u30fc\u30c7\u30a3\u30f3\u30b0" in post
        assert "Vibe Coding" not in post
