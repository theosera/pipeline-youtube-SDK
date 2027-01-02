"""Obsidian note naming, YAML frontmatter, and collision avoidance.

Ports the filename rules from Permanent Note/_Template/Template_Memo.md
(Templater script) so pipeline-generated notes are indistinguishable
from user-created ones.

Key rules from Template_Memo.md:
  - Unsafe chars `\\ / : * ? " < > |` and backticks are replaced with a space
  - Whitespace is collapsed to a single space and stripped
  - Base name: "YYYY-MM-DD-HHmm <title>" or "YYYY-MM-DD HHmm" when empty
  - On collision, suffix -2, -3, ... is appended
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

from .confusables import strip_invisibles

# The backtick is not unsafe on disk; inside a note it would open inline code.
_FILENAME_UNSAFE_RE = re.compile(r'[\\/:*?"<>|`]')
_WHITESPACE_RE = re.compile(r"\s+")
# Names end up inside ``![[…]]`` targets, where a doubled bracket is a delimiter.
# A single one (``[LLM] Talk``) is kept: there the name is followed by ``/file``.
# ``%%`` is a comment mark, and ``!`` belongs to a bracket only once.
_DOUBLED_MARK_RE = re.compile(r"([\[\]%])\1+|(!)!+(?=\[)")
# Kept apart, the two read as brackets of the title and not as a link.
_LINK_JOINT_RE = re.compile(r"\](?=\()")
# ``ensure_safe_path`` also checks the percent-decoded form of a path, so an
# encoded separator gets the same treatment as a literal one.
_ENCODED_SEPARATOR_RE = re.compile(r"%(?:2f|5c)", re.IGNORECASE)


def sanitize_title_for_filename(raw: str | None) -> str:
    """Strip invisibles, replace OS-unsafe chars with space, collapse, strip.

    Invisible / bidi / zero-width control chars (RLO override, zero-width
    joiners, BOM) are removed first via ``strip_invisibles`` so a crafted
    YouTube title can never plant a spoofed or bidi-reversed on-disk filename.
    Whitespace controls survive that pass and are collapsed to a single space
    below (preserving the ``\\t`` -> space behavior). Homoglyph *detection*
    (mixed-script) is intentionally not done here — it happens once at the
    fetch boundary (``playlist.fetch_metadata``) so this pure, widely-reused
    chokepoint never emits duplicate alerts on read/dedup scans.
    """
    if not raw:
        return ""
    cleaned, _ = strip_invisibles(raw)
    cleaned = _FILENAME_UNSAFE_RE.sub(" ", cleaned)
    cleaned = _ENCODED_SEPARATOR_RE.sub(" ", cleaned)
    cleaned = _DOUBLED_MARK_RE.sub(r"\1\2", cleaned)
    cleaned = _LINK_JOINT_RE.sub("] ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned)
    return cleaned.strip()


def format_video_note_base(dt: datetime, title: str | None) -> str:
    """Generate base filename for a video note.

    - With title:  'YYYY-MM-DD-HHmm <title>'
    - Without:     'YYYY-MM-DD HHmm'
    """
    safe_title = sanitize_title_for_filename(title)
    date_str = dt.strftime("%Y-%m-%d")
    time_str = dt.strftime("%H%M")
    if safe_title:
        return f"{date_str}-{time_str} {safe_title}"
    return f"{date_str} {time_str}"


def _strip_playlist_category_prefix(raw: str | None) -> str:
    """YouTube playlist titles sometimes encode a category as `<category>/<name>`.

    The `<category>` part is a user-defined grouping label, not the actual
    playlist name, so we drop it and keep only the last non-empty segment
    when splitting on ASCII `/`. Full-width `／` (U+FF0F) is left alone
    because it is commonly used inside Japanese titles as legitimate
    punctuation and must not be split on.

    Examples:
        "2026Agent Teams/AI駆動経営" -> "AI駆動経営"
        "A/B/C"                      -> "C"
        "plain title"                 -> "plain title"
        "Agent Teams／3 人編成"       -> "Agent Teams／3 人編成"  (full-width kept)
    """
    if not raw:
        return ""
    segments = [s.strip() for s in raw.split("/")]
    segments = [s for s in segments if s]
    if not segments:
        return ""
    return segments[-1]


def format_playlist_folder_name(dt: datetime, playlist_title: str | None) -> str:
    """Generate playlist folder name: 'YYYY-MM-DD-HHmm <playlist_title>'.

    Matches the per-video note naming convention in `format_video_note_base`
    (date-time joined by a hyphen, then a space before the title) so folders
    line up cleanly with the Obsidian memo template.

    When the raw playlist title contains ASCII `/`, only the last segment is
    used as the display title — see `_strip_playlist_category_prefix`.
    """
    display_title = _strip_playlist_category_prefix(playlist_title)
    safe_title = sanitize_title_for_filename(display_title)
    date_str = dt.strftime("%Y-%m-%d")
    time_str = dt.strftime("%H%M")
    if safe_title:
        return f"{date_str}-{time_str} {safe_title}"
    return f"{date_str}-{time_str}"


# Playlist folders are named "YYYY-MM-DD-HHmm <title>" (legacy runs omit HHmm).
# The match covers the date (and time when present); the rest is the title.
#
# The trailing lookahead is what makes this a *prefix* rather than a substring:
# without it `2026-04-18testlist` matches, and `playlist_folder_title` then reports
# "testlist" for a directory the pipeline never created.
_DATED_FOLDER_RE = re.compile(r"(\d{4}-\d{2}-\d{2})(?:-(\d{4}))?(?=\s|$)")


def _dated_folder_match(folder_name: str) -> re.Match[str] | None:
    """Match a pipeline-created folder prefix, or None when the name is not one.

    The regex only fixes the *shape*; a folder called ``2026-00-00 testlist``
    still matches it and sorts before today, so it would reach the earlier-day
    tier. Parsing the captured date and time is what rejects that.
    """
    match = _DATED_FOLDER_RE.match(folder_name)
    if match is None:
        return None
    try:
        datetime.strptime(match.group(1), "%Y-%m-%d")
        if match.group(2) is not None:
            datetime.strptime(match.group(2), "%H%M")
    except ValueError:
        return None
    return match


def playlist_folder_title(folder_name: str) -> str:
    """Return a playlist folder's sanitized title, without its date prefix.

    Folder names are ``YYYY-MM-DD-HHmm <title>``; runs from before the HHmm fix
    use ``YYYY-MM-DD <title>``. Anything else yields ``""``. Sanitizing keeps
    this comparable with ``playlist_title_needles`` even when the folder on disk
    predates the concealment defenses.
    """
    match = _dated_folder_match(folder_name)
    if match is None:
        return ""
    return sanitize_title_for_filename(folder_name[match.end() :])


def playlist_title_needles(playlist_title: str | None) -> frozenset[str]:
    """The ``playlist_folder_title`` values of this playlist's folders.

    A lookup must compare for equality. A folder whose title merely contains
    this one belongs to another playlist ("AI" and "AI Agents"), and using it
    overwrites that playlist's notes. An empty set means the title has nothing
    to compare: the lookup must then accept no folder.

    There is a second value only when the title holds whitespace that
    ``sanitize_title_for_filename`` deletes as invisible, such as U+2028. Runs
    from before the concealment defenses turned it into a space instead.
    """
    title = _strip_playlist_category_prefix(playlist_title)
    spaced = _WHITESPACE_RE.sub(" ", title)
    return frozenset({sanitize_title_for_filename(t) for t in (title, spaced)} - {""})


def resolve_unique_path(folder: Path, base_name: str, ext: str = ".md") -> Path:
    """Find an unused file path under `folder`; append -2, -3, ... on collision."""
    candidate = folder / f"{base_name}{ext}"
    if not candidate.exists():
        return candidate
    i = 2
    while True:
        candidate = folder / f"{base_name}-{i}{ext}"
        if not candidate.exists():
            return candidate
        i += 1


def _escape_yaml(s: str | None) -> str:
    """YAML-safe escape, based on pipeline/storage.ts escapeFrontmatter.

    Every frontmatter value goes through here, so a value stays plain text for
    whatever reads the note afterwards: template delimiters are separated with a
    space. Each half is handled on its own, because the note body follows in the
    same file, and last, because dropping ``\\r`` can bring two halves together.

    ``---`` is kept as is: it only closes the frontmatter at the start of a line,
    and a value never starts one (newlines become spaces, inside the quotes).
    """
    if not s:
        return ""
    return (
        s.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", " ")
        .replace("\r", "")
        .replace("<%", "< %")
        .replace("%>", "% >")
    )


# Allowlist of `extra` keys accepted by `build_frontmatter`. Every
# caller in this codebase uses only these keys; locking them down
# prevents future refactors from accidentally forwarding attacker-
# controlled keys (e.g. a hypothetical `extra[user_input] = ...`).
_ALLOWED_EXTRA_KEYS = frozenset(
    {
        "playlist",
        "video_id",
        "reviewed",
        "one_liner",
        "chapter",
        "category",
        "sources",
    }
)


def build_frontmatter(
    dt: datetime,
    title: str | None,
    url: str = "",
    tags: list[str] | None = None,
    extra: dict[str, str] | None = None,
) -> str:
    """Build YAML frontmatter matching Template_Memo.md output format.

    `extra` keys must be in `_ALLOWED_EXTRA_KEYS`; unknown keys raise
    ValueError so no caller can silently forward attacker-controlled
    keys into the YAML block.
    """
    tags = tags if tags is not None else ["memo", "youtube"]
    extra = extra or {}
    unknown = set(extra) - _ALLOWED_EXTRA_KEYS
    if unknown:
        raise ValueError(
            f"build_frontmatter: disallowed `extra` keys {sorted(unknown)!r}; "
            f"allowed: {sorted(_ALLOWED_EXTRA_KEYS)!r}"
        )
    date_str = dt.strftime("%Y-%m-%d %H:%M")

    # Strip invisibles from the visible title too: a zero-width / bidi char in
    # the YAML `title:` value is pure concealment (no display purpose) and would
    # otherwise ride along into the note's metadata. Legitimate visible
    # typography (dashes, curly quotes, CJK) is preserved.
    safe_title = strip_invisibles(title)[0] if title else title
    lines = [
        "---",
        f"date: {date_str}",
        f'title: "{_escape_yaml(safe_title)}"',
        f'URL: "{_escape_yaml(url)}"',
    ]
    for key, val in extra.items():
        # `extra` values (notably `playlist` = the raw playlist title) are also
        # attacker-controlled external text, so strip concealment chars before
        # serializing — otherwise they ride into the YAML via this loop even
        # though the `title` field above is cleaned.
        safe_val = strip_invisibles(str(val))[0]
        lines.append(f'{key}: "{_escape_yaml(safe_val)}"')
    if tags:
        lines.append(f"tags: [{', '.join(tags)}]")
    lines.append("---")
    lines.append("")  # trailing newline after the closing ---
    return "\n".join(lines)


_FRONTMATTER_FIELD_TEMPLATE = '{key}: "{value}"'

# Bound on how much of an md we read when looking for frontmatter fields.
# 500 was too small: a Stage 02 summary with a long CJK title + playlist + the
# `one_liner` upsert routinely lands the closing `---` past byte 500, and the
# reader then returned None for *every* field — including `reviewed`. Phase 3
# (`--resume-reviewed`) gates on that field, so those notes were silently
# skipped after the operator flipped `reviewed: true`. 8 KiB covers the
# worst-case title (YouTube 100 chars) + playlist + one_liner (60) with ample
# headroom while still bounding pathological files for batch scans.
_FRONTMATTER_READ_LIMIT = 8192


def read_frontmatter_field(md_path: Path, field_name: str) -> str | None:
    """Return the string value of `field_name` from the YAML frontmatter.

    Reads up to ``_FRONTMATTER_READ_LIMIT`` bytes (enough for any frontmatter
    this pipeline writes; see the constant). Matches both quoted
    (`key: "value"`) and bare (`key: value`) forms. Returns None when the
    field is absent, the closing ``---`` is beyond the limit, or the file is
    unreadable.
    """
    try:
        with md_path.open("rb") as f:
            head = f.read(_FRONTMATTER_READ_LIMIT).decode("utf-8", errors="ignore")
    except OSError:
        return None
    if not head.startswith("---"):
        return None
    end = head.find("\n---", 3)
    if end == -1:
        return None
    block = head[:end]
    pattern = re.compile(rf'^{re.escape(field_name)}:\s*(?:"([^"]*)"|(\S.*))\s*$', re.MULTILINE)
    m = pattern.search(block)
    if not m:
        return None
    return (m.group(1) if m.group(1) is not None else m.group(2)).strip()


def upsert_frontmatter_field(md_text: str, key: str, value: str) -> str:
    """Insert or update `key: "value"` inside the leading `---` frontmatter.

    If the text lacks a frontmatter block, the input is returned unchanged.
    """
    if not md_text.startswith("---"):
        return md_text
    end = md_text.find("\n---", 3)
    if end == -1:
        return md_text
    head = md_text[: end + 1]
    tail = md_text[end + 1 :]
    safe_value = strip_invisibles(value)[0]
    line = _FRONTMATTER_FIELD_TEMPLATE.format(key=key, value=_escape_yaml(safe_value))
    existing = re.compile(rf"^{re.escape(key)}:.*$", re.MULTILINE)
    if existing.search(head):
        head = existing.sub(lambda _match: line, head, count=1)
    else:
        head = head.rstrip("\n") + "\n" + line + "\n"
    return head + tail
