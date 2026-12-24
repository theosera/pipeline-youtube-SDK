"""The evaluation summary is a note like any other: its text is validated."""

from __future__ import annotations

from pathlib import Path

from pipeline_youtube.evaluation.report import write_evaluation_summary
from pipeline_youtube.evaluation.schemas import EvaluationLoopResult


def test_summary_text_is_validated(tmp_path: Path):
    result = EvaluationLoopResult(iterations=[], error="E <%* x %> ![[other]] <script>U")
    text = write_evaluation_summary(result, tmp_path).read_text(encoding="utf-8")
    assert "# 評価サマリ" in text and "E " in text and "U" in text
    assert "<%" not in text and "![[" not in text and "<script" not in text
