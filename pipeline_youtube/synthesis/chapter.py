"""Write per-chapter md files for a Stage 05 synthesis result."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from ..obsidian import build_frontmatter, sanitize_title_for_filename
from ..path_safety import ensure_safe_path
from ..sanitize import sanitize_untrusted_text
from ..services.confusables import (
    fold_markdown_mixed_script_confusables,
    fold_mixed_script_confusables,
)
from .body_validator import validate_chapter_body
from .scoring import SynthesisChapterBody

_MAX_FILENAME_BYTES = 200
_EXT = ".md"


def chapter_filename(index: int, label: str) -> str:
    """Build a safe chapter md filename: `{NN}_{sanitized-label}.md`.

    Defense layers:
      1. `sanitize_untrusted_text` strips zero-width / control chars
         (e.g. U+202E right-to-left override used for Obsidian filename
         spoofing) and caps the raw label at 150 chars.
      2. `sanitize_title_for_filename` replaces OS-unsafe chars
         (`\\ / : * ? " < > |`).
      3. UTF-8 boundary-safe truncation keeps the total filename under
         200 bytes while preserving the `.md` suffix.
    """
    cleaned = sanitize_untrusted_text(label, 150, context="synthesis.chapter.filename")
    safe_label = sanitize_title_for_filename(cleaned) or f"chapter-{index}"

    prefix = f"{index:02d}_"
    prefix_bytes = len(prefix.encode("utf-8"))
    ext_bytes = len(_EXT.encode("utf-8"))
    max_label_bytes = _MAX_FILENAME_BYTES - prefix_bytes - ext_bytes
    truncated_label = (
        safe_label.encode("utf-8")[:max_label_bytes].decode("utf-8", errors="ignore")
        or f"chapter-{index}"
    )
    return f"{prefix}{truncated_label}{_EXT}"


def chapter_note_stem(index: int, label: str) -> str:
    """Return the on-disk note stem for a chapter (no ``.md``).

    Matches ``write_chapter``: fold mixed-script confusables on the label,
    then apply the same filename defenses as ``chapter_filename``. Callers that
    emit ``[[NN_<label>]]`` links (MOC 章構成) must rewrite targets to this stem
    or Obsidian links break when the label contains OS-unsafe chars, needs
    truncation, or carries homoglyphs.
    """
    folded = fold_mixed_script_confusables(label)
    return chapter_filename(index, folded).removesuffix(_EXT)


def write_chapter(
    chapter: SynthesisChapterBody,
    playlist_dir: Path,
    *,
    run_time: datetime,
    playlist_title: str,
    allowed_assets: frozenset[str] | set[str] = frozenset(),
) -> Path:
    """Write a single chapter md and return the absolute path.

    Filename is `{NN}_{label}.md` under `playlist_dir`. Body passes
    through `validate_chapter_body`, so disallowed embeds, HTML, and
    Templater tokens read as text. Pass `allowed_assets` (image filenames
    present in source 04 md) to permit their embeds.

    Homoglyphs are folded on both Leader-generated fields (label and body)
    UP FRONT — before the filename, frontmatter, and body sanitization are
    built from them. This keeps concealment out of the note's most visible
    identifiers (filename + `title`) and, critically, folds the body BEFORE
    ``validate_chapter_body`` strips active markup, so a Cyrillic-obfuscated
    ``<sсript>`` folds to ``<script>`` and is then stripped rather than
    written. Existing wikilink/embed targets stay unchanged so copied external
    filenames still resolve. ``playlist_title`` is external (YouTube) content
    and is left to the frontmatter's own invisible-char defense, not folded.
    """
    label = fold_mixed_script_confusables(chapter.label)
    body = fold_markdown_mixed_script_confusables(chapter.body_markdown)

    filename = chapter_filename(chapter.chapter_index, label)
    target = playlist_dir / filename

    fm = build_frontmatter(
        dt=run_time,
        title=label,
        url="",
        tags=["memo", "youtube", "synthesis"],
        extra={
            "playlist": playlist_title,
            "chapter": str(chapter.chapter_index),
            "category": chapter.category,
            "sources": ", ".join(chapter.source_video_ids),
        },
    )

    validated_body = validate_chapter_body(body, allowed_assets)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(fm + "\n" + validated_body.strip() + "\n", encoding="utf-8")
    return target


def validate_chapter_relative_path(relative_path: str, *, vault_root: Path) -> str:
    """Run a chapter output path through the 7-layer path-safety filter.

    ``vault_root`` is injected by the caller (``runtime.vault_root``).
    """
    return ensure_safe_path(relative_path, vault_root=vault_root)
