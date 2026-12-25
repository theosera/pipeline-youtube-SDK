"""Tests for #2: Stage 02 LLM output structural validation."""

from __future__ import annotations

import pytest

from pipeline_youtube.stages.summary import (
    SummaryOutputError,
    _validate_summary_output,
)

VALID = (
    "## 全体サマリ\nsummary body.\n\n"
    "## 要点タイムライン\n\n"
    "### [00:00 ~ 00:30] intro\n本文\n\n"
    "### [01:00 ~ 02:00] middle\n本文\n"
)


class TestValidatorAccepts:
    def test_minimal_valid(self):
        out = _validate_summary_output(VALID)
        assert "## 全体サマリ" in out
        assert "### [00:00 ~ 00:30]" in out

    def test_accepts_fullwidth_tilde(self):
        body = VALID.replace("~ 00:30", "〜 00:30", 1)
        _validate_summary_output(body)


class TestValidatorRejects:
    def test_missing_summary_section(self):
        body = "## 要点タイムライン\n\n### [00:00 ~ 00:30] h\n本文\n"
        with pytest.raises(SummaryOutputError, match="missing"):
            _validate_summary_output(body)

    def test_missing_timeline_section(self):
        body = "## 全体サマリ\n\n本文\n\n### [00:00 ~ 00:30] h\n本文\n"
        with pytest.raises(SummaryOutputError, match="missing"):
            _validate_summary_output(body)

    def test_no_range_heading(self):
        body = "## 全体サマリ\n\nbody\n\n## 要点タイムライン\n\nno ranges here\n"
        with pytest.raises(SummaryOutputError, match="no `### "):
            _validate_summary_output(body)

    def test_too_long(self):
        body = VALID + "x" * 50_001
        with pytest.raises(SummaryOutputError, match="exceeds"):
            _validate_summary_output(body)


class TestValidatorStripsUnsafe:
    def test_strips_script_tag(self):
        body = VALID + "\n<script>alert(1)</script>\n"
        out = _validate_summary_output(body)
        assert "<script>" not in out

    def test_templater_tokens_read_as_text(self):
        body = VALID + "\n<% tp.user.name %>\n"
        out = _validate_summary_output(body)
        assert "<%" not in out
        assert "&lt;% tp.user.name" in out

    def test_drops_unexpected_embeds(self):
        """Stage 02 never legitimately uses `![[...]]`; any occurrence is stripped."""
        body = VALID + "\n![[evil.webp]]\n"
        out = _validate_summary_output(body)
        assert "![[evil.webp]]" not in out
        assert "dropped embed" in out

    def test_preserves_flashcards(self):
        body = VALID + "\n## フラッシュカード\n#flashcards\nQ: what?\nA: this.\n"
        out = _validate_summary_output(body)
        assert "#flashcards" in out
        assert "Q: what?" in out


class TestValidatorFoldsHomoglyphs:
    def test_folds_body_homoglyph(self):
        # A Cyrillic IE (U+0435) inside a Latin word is folded to ASCII.
        body = VALID + f"\nVib{chr(0x435)} coding\n"
        out = _validate_summary_output(body)
        assert "Vibe coding" in out
        assert chr(0x435) not in out

    def test_preserves_wikilink_target_while_folding_prose(self):
        cyr_ie = chr(0x435)
        target = f"Vib{cyr_ie} Coding#^00-30"
        body = VALID + f"\nVib{cyr_ie} prose [[{target}]]\n"
        out = _validate_summary_output(body)
        assert "Vibe prose" in out
        assert f"[[{target}]]" in out

    def test_obfuscated_script_tag_is_stripped_not_reintroduced(self):
        # Regression: fold must run BEFORE the active-markup strip. A
        # Cyrillic-obfuscated `<sсript>` (U+0441) would slip past the strip and
        # only then fold into a live `<script>`; folding first means the strip
        # sees the canonical tag and removes it.
        cyr_es = chr(0x441)
        body = VALID + f"\n<s{cyr_es}ript>alert(1)</s{cyr_es}ript>\n"
        out = _validate_summary_output(body)
        assert "<script>" not in out
        assert cyr_es not in out
