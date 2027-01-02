"""Prompt injection mitigation, ported from pipeline/classifier.ts:209-216.

Block-list regex patterns are easily bypassed, so the defense relies on:
  1. Structural sanitization (strip control chars, zero-width unicode)
  2. Strict length cap (reduce payload surface)
  3. XML delimiter wrapping (<untrusted_content>) + explicit prompt policy
  4. Downstream AI-output structural validation

This module handles (1), (2), (3). Downstream validation lives in the
AI provider modules.

Sanitization alerts
-------------------
When sanitization removes a non-trivial amount of content (potential
injection attempt), an entry is appended to the configured alert sink
(JSONL). The sink is opt-in: call `configure_alert_sink(path)` at
startup (e.g. from `main.py:cli()`). Tests that do not configure a
sink produce no I/O.
"""

from __future__ import annotations

import json
import re
import sys
import traceback
from datetime import datetime
from pathlib import Path

# Keep \t (\x09), \n (\x0a) and \r (\x0d) — these are legitimate content.
# \x80-\x9f are the 8-bit forms of the escape sequences (\x9b is CSI).
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")

# What sanitize_for_terminal turns into one space.
_LINE_BREAKS_RE = re.compile(r"[\t\n\r]+")

# Zero-width and invisible Unicode: ZWSP, ZWNJ, ZWJ, LRM, RLM, LS, PS,
# various directional marks and isolates, word joiner, BOM, interlinear
# annotations, and the tag characters, which spell ASCII text that is not shown.
_ZERO_WIDTH_RE = re.compile(
    r"[\u061c\u200b-\u200f\u2028-\u202f\u2060-\u206f\ufeff\ufff9-\ufffb\U000e0000-\U000e007f]"
)

UNTRUSTED_OPEN = "<untrusted_content>"
UNTRUSTED_CLOSE = "</untrusted_content>"

# Matches any <untrusted_content> / </untrusted_content> tag variant — case
# insensitive, tolerant of surrounding/internal whitespace and trailing
# attributes — so a fuzzed delimiter (</UNTRUSTED_CONTENT>, < / untrusted_content >,
# <untrusted_content x="1">) cannot break out of the data-channel wrapper the
# way an exact-string match would miss. The wrapper format itself is unchanged,
# so the prompt-side policy ("treat text inside <untrusted_content> as data")
# still matches the real tags.
_UNTRUSTED_DELIM_RE = re.compile(r"<\s*/?\s*untrusted_content\b[^>]*>", re.IGNORECASE)


# Alert when at least this many characters are stripped by the filter
# layers (not counting post-filter length capping).
_ALERT_REMOVED_THRESHOLD = 5

_alert_sink: Path | None = None


def configure_alert_sink(path: Path | None) -> None:
    """Set the JSONL file path for sanitization alerts. None disables."""
    global _alert_sink
    _alert_sink = path


def sanitize_untrusted_text(
    raw: str | None,
    max_length: int,
    *,
    context: str = "unknown",
) -> str:
    """Strip control / zero-width / null bytes and cap length.

    Preserves tabs and newlines (legitimate in transcripts/summaries).
    If the filtering stage removes ≥ 5 characters, an alert is recorded
    (no-op unless `configure_alert_sink()` was called).
    """
    if not raw or not isinstance(raw, str):
        return ""
    before_len = len(raw)
    cleaned = _strip_hidden_chars(raw)
    # Measure the removal metric from stripping only. Delimiter neutralization
    # below escapes (expands) text rather than removing it, so doing it first
    # would shrink — or negate — `removed` and mask the >=5-removed injection
    # signal (e.g. zero-width run followed by a literal <untrusted_content>).
    removed = before_len - len(cleaned)
    if removed >= _ALERT_REMOVED_THRESHOLD:
        _emit_alert(context, before_len, len(cleaned), raw[:64])
    cleaned = _neutralize_untrusted_delimiters(cleaned)
    return cleaned[:max_length]


def sanitize_for_terminal(raw: str | None, max_length: int = 1000, *, context: str) -> str:
    """Return text from outside as one line that is safe to print.

    ``sanitize_untrusted_text`` keeps line breaks, which a transcript needs.
    On a terminal, a carriage return overwrites the start of the line and a
    newline can forge a status line, so each run of them becomes a space here.
    """
    if not raw or not isinstance(raw, str):
        return ""
    return sanitize_untrusted_text(_LINE_BREAKS_RE.sub(" ", raw), max_length, context=context)


def print_exception_for_terminal() -> None:
    """``traceback.print_exc()`` for an error whose text may come from outside.

    Every line gets a mark, so that a line break in the error text cannot start
    a line that looks like the pipeline's own output. The text is written in one
    call, so that two videos failing at the same time do not mix their lines.
    """
    lines = traceback.format_exc().rstrip("\n").split("\n")
    text = "".join(f"| {sanitize_for_terminal(line, context='traceback')}\n" for line in lines)
    sys.stderr.write(text)


def wrap_untrusted(content: str) -> str:
    """Wrap content in <untrusted_content> delimiter for AI prompts.

    The prompt-side system policy must explicitly instruct the model to
    treat anything inside these tags as data, not instructions.

    Hidden characters are removed first, so that a delimiter split by one of
    them is still found and escaped. Callers that hold uploader text should
    run ``sanitize_untrusted_text`` as well: it caps the length and records
    the alert, which this function does not.
    """
    safe_content = _neutralize_untrusted_delimiters(_strip_hidden_chars(content))
    return f"{UNTRUSTED_OPEN}\n{safe_content}\n{UNTRUSTED_CLOSE}"


def _strip_hidden_chars(text: str) -> str:
    """Remove control and zero-width characters; keep tabs and newlines."""
    return _ZERO_WIDTH_RE.sub("", _CONTROL_CHARS_RE.sub("", text))


def _neutralize_untrusted_delimiters(content: str) -> str:
    """Keep user text visible without letting it close or open trust wrappers.

    Escapes the angle brackets of every <untrusted_content> tag variant (any
    case, optional whitespace, optional attributes) so the model can never read
    a piece of the wrapped data as a real delimiter. An exact-string replace
    would miss `</UNTRUSTED_CONTENT>` or `< /untrusted_content>`; this does not.
    """
    return _UNTRUSTED_DELIM_RE.sub(
        lambda m: m.group(0).replace("<", "&lt;").replace(">", "&gt;"), content
    )


def _redact(sample: str, max_len: int = 24) -> str:
    """Return a short, non-leaky fingerprint of `sample` for alert logs.

    Only a truncated SHA-256 digest is returned — no plaintext fragment of the
    sample is ever written to disk, so transcript/title content can't leak via
    shared log files (see top-10 #10). `max_len` caps the hex digest length.
    `usedforsecurity=False` documents that this is a non-cryptographic
    fingerprint, not a security control.
    """
    import hashlib

    if not sample:
        return ""
    digest = hashlib.sha256(
        sample.encode("utf-8", errors="replace"), usedforsecurity=False
    ).hexdigest()
    return f"[{digest[:max_len]}]"


def _emit_alert(context: str, before_len: int, after_len: int, sample: str) -> None:
    # Surface every detection on stderr so a stripped-injection signal is never
    # silent — the JSONL sink is persistence/audit, but operators watch stderr.
    # Redacted fingerprint only; the plaintext sample is never printed.
    print(
        f"⚠️  sanitize: potential injection in {context!r} — "
        f"removed {before_len - after_len} chars {_redact(sample)}",
        file=sys.stderr,
    )
    if _alert_sink is None:
        return
    try:
        _alert_sink.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "context": context,
            "before_len": before_len,
            "after_len": after_len,
            "removed": before_len - after_len,
            "sample": _redact(sample),
        }
        with _alert_sink.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        # Best-effort sink: a missing/unwritable alert path must never break the
        # pipeline, so a logging failure here is intentionally swallowed.
        pass


def record_alert(context: str, message: str, *, sample: str = "") -> None:
    """Emit a non-length sanitization alert to stderr and the JSONL sink.

    Shared trail for signals not measured in "chars removed" — currently the
    filename concealment filter (invisible chars, homoglyph tokens). `sample`
    is reduced to a redacted SHA-256 fingerprint before it is written, so
    title/transcript plaintext never lands in a shared log (same rule as
    `_emit_alert`). Best-effort: a missing/unwritable sink never raises.
    """
    print(
        f"⚠️  sanitize: {message} in {context!r} {_redact(sample)}",
        file=sys.stderr,
    )
    if _alert_sink is None:
        return
    try:
        _alert_sink.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "context": context,
            "message": message,
            "sample": _redact(sample),
        }
        with _alert_sink.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        # Best-effort sink: a missing/unwritable alert path must never break the
        # pipeline, so a logging failure here is intentionally swallowed.
        pass
