"""Post-validation for note bodies written verbatim to the vault.

Every generated or fetched body passes through ``validate_chapter_body`` as
the last step before disk. The body is Markdown text; anything a reader could
take as active content is rewritten so that it reads as the characters it is
made of:

- Raw HTML is text: ``<`` in front of a tag, comment or autolink becomes
  ``&lt;``. The bare line break ``<br>`` is the one tag that stays, and only
  behind other text: at the start of a line it would open an HTML block, in
  which the following lines are no longer Markdown.
- Images show only what this pipeline captured: an ``![[…]]`` embed stays when
  its target is allow-listed and plain, and every other image becomes a link.
- Links open web pages, mail and vault paths; a destination with any other
  scheme is text.
- The tags that load or run something by themselves (``script``, ``iframe``,
  ``object``, ``embed``, ``style``) are text everywhere, code included, so no
  reading of a code block can bring one back.
- Templater tokens and Dataview code are text everywhere, code included,
  because their plugins also read code. Dataview takes a fence by its language
  and any other code by its first characters (``=`` or ``$=``). ``%%`` comment
  marks are text outside code.

Fenced code and inline code keep their characters. That is only correct where
every Markdown reader agrees that the text is code, so code is recognised by
narrow rules (``_fence_end``, ``_code_spans``) and everything outside them is
handled as prose. The visible cost of a missed code block is a literal
``&lt;`` in it. A line is blank only when it holds nothing but spaces and tabs,
as in Markdown: an ideographic space is text.

Apart from the ``!`` of an image, text is rewritten in place and never deleted,
so characters that were apart stay apart. Callers trim a body before they pass
it in and write the result as it is: an indent decides what is code.
"""

from __future__ import annotations

import html
import re

# Allow a literal ``]`` inside the target that is not the ``]]`` terminator:
# embeds are path-qualified as ``![[{playlist_folder}/file.webp]]`` and playlist
# folders keep brackets (e.g. ``[LLM] Agent Teams``). A target never contains
# another ``![[``, which also keeps the scan linear.
_EMBED_BODY = r"!\[\[((?:(?!!\[\[)[^\]\n]|\](?!\]))+)\]\]"
_EMBED_RE = re.compile(_EMBED_BODY)
# Runs of `!` are reduced to one first, so each pattern looks at one `!` only.
_OPENER_RUN_RE = re.compile(r"(?<!!)!{2,}(?=\[!?\[)")
_EMBED_OR_OPENER_RE = re.compile(rf"{_EMBED_BODY}|!(?=\[!?\[)")

# Characters that could pair with something behind the embed.
_OPEN_ENDED_RE = re.compile(r"[`\\]|\]\((?![^()\s]*\))")

_TEMPLATER_OPEN = "<%"

_BLANK = " \t"

_FENCE_LANGUAGE_RE = re.compile(r"((?<!`)`{3,}|(?<!~)~{3,})((?:[^\S\n]|\ufeff)*)([^\s`~]+)")
_DATAVIEW_RE = re.compile(r"dataview(?:js)?\b", re.IGNORECASE)
# The first characters of a line or of inline code. Outside code the entity
# reads as the same `=`; `=>`, `==` and a lone inline `=` start no expression.
_CODE_HEAD = r"^(?:[\s\ufeff>]|[-+*][ \t]|\d{1,9}[.)][ \t])*|`[\s\ufeff]*"
_QUERY_HEAD_RE = re.compile(rf"({_CODE_HEAD})(?:(\$)=|=(?![=>]|[ \t]*`))")
_FENCED_QUERY_HEAD_RE = re.compile(r"([\s\ufeff>]*)(?:(\$)=|=(?![=>]))")
_LEADING_SPACE_RE = re.compile(r"[\s\ufeff>]*")

_ACTIVE_TAG_RE = re.compile(
    r"<(?=/?(?:script|iframe|object|embed|style)(?![^\s/>]))", re.IGNORECASE
)
_MARKUP_OPEN_RE = re.compile(r"<(?=[A-Za-z/!?])")
_MARKUP_OPEN_KEEP_BR_RE = re.compile(r"<(?!br ?/?>)(?=[A-Za-z/!?])", re.IGNORECASE)
# Behind any mark that may open a list item, quote, footnote or definition.
# The `!` of an image is no text either: it goes.
_LINE_STARTS_WITH_BR_RE = re.compile(
    r"(?:[ \t>*+:~!-]|\d{1,9}[.)][ \t]|\[[^\]\n]*\])*<br", re.IGNORECASE
)
_EMPTY_IMAGE_RE = re.compile(r"!\[\](?=\()")
_EMBED_OR_BANG_RE = re.compile(rf"{_EMBED_BODY}(?P<glued>(?=!?(?:\(|\[(?!\[))))?|!(?=\[)")
_BANG_RUN_RE = re.compile(r"(?<!!)!+(?=\[)")
_COMMENT_MARK_RE = re.compile(r"%(?=%)")
# Looks ahead only, so a destination that itself holds `](` is read as well.
# The head of a destination settles its scheme.
_DESTINATION_HEAD = 120
_DESTINATION_RE = re.compile(rf"\](\(|:)(?=[ \t]*([^\s)]{{0,{_DESTINATION_HEAD}}}))")

_SCHEME_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.\-]*")
_LINK_SCHEMES = frozenset({"http", "https", "mailto"})

# Quote marks stand at most one space apart, so no gap can be an indent.
_FENCE_OPEN_RE = re.compile(r"( {0,3}(?:> ?)+ {0,3}| *)(`{3,}|~{3,})(.*)")
_FENCE_CLOSE_RE = re.compile(r" {0,3}(`{3,}|~{3,})[ \t]*")
_FENCE_RUN_RE = re.compile(r"`{3,}|~{3,}")
_BACKTICKS_RE = re.compile(r"`+")
# The end of a link that is complete and holds nothing to pair up.
_PLAIN_LINK_TAIL_RE = re.compile(r"\]\([^\s()<>\"'`\\]*\)")
# Escaped backtick, math, reference definition, reference, footnote, inline footnote.
_TAKES_A_BACKTICK = ("\\`", "$", "]:", "][", "[^", "^[")


class BodyValidationError(ValueError):
    """Raised when a rewritten body still contains something to rewrite.

    Rewriting settles in one pass; a second pass that changes the text means
    the two passes read the body differently, and such a body is not written.
    Callers do not recover from it (``stages.summary`` turns it into its own
    error so the repair loop asks the model again).
    """


# --- code recognition ------------------------------------------------------


def _is_blank(line: str) -> bool:
    return line.strip(_BLANK) == ""


def _fence_end(lines: list[str], start: int) -> int | None:
    """Index of the line closing the fence opened at ``start``, or None.

    None also covers every fence whose extent depends on the surrounding
    structure: the caller then handles the lines as prose.
    """
    opened = _FENCE_OPEN_RE.fullmatch(lines[start])
    if opened is None:
        return None
    prefix, run, info = opened.groups()
    mark = run[0]
    # With a `|`, the line can also be the head of a table.
    if (mark == "`" and "`" in info) or "|" in info:
        return None

    quoted = ">" in prefix
    # An indent counts from what stands before it: from four columns on, a fence
    # right below a text line continues that paragraph.
    follows_text = start > 0 and not _is_blank(lines[start - 1])
    if prefix and not quoted and (start == 0 or (len(prefix) > 3 and follows_text)):
        return None

    for i in range(start + 1, len(lines)):
        line = lines[i]
        if not prefix:
            closing = _FENCE_CLOSE_RE.fullmatch(line)
            if closing and closing[1][0] == mark and len(closing[1]) >= len(run):
                return i
            bare = line.strip()
            if len(bare) >= len(run) and set(bare) == {mark}:
                return None  # a closing line to the eye, not to Markdown
            continue
        if not line.startswith(prefix):
            # A line outside the prefix ends the list item or quote that holds
            # the fence. Blank lines do not end a list item.
            if _is_blank(line) and not quoted:
                continue
            if quoted and line == prefix.rstrip():
                continue
            return None
        rest = line[len(prefix) :]
        if mark * 3 in rest:
            return i if rest.rstrip(_BLANK) == run else None
    return None


def _code_spans(line: str) -> list[tuple[int, int]] | None:
    """Inline code ranges of one line, or None when they are not certain.

    Certain means: every backtick run pairs up inside the line, and nothing on
    the line (table cell, wikilink, bare URL) can claim a backtick first.
    """
    runs = [m.span() for m in _BACKTICKS_RE.finditer(line)]
    spans: list[tuple[int, int]] = []
    i = 0
    while i < len(runs):
        start, end = runs[i]
        close = next(
            (j for j in range(i + 1, len(runs)) if runs[j][1] - runs[j][0] == end - start), None
        )
        if close is None:
            return None
        spans.append((start, runs[close][1]))
        i = close + 1

    pos = 0
    for start, end in spans:
        before = _BANG_RUN_RE.sub("", line[pos:start])  # as it will be written
        if "|" in line[start:end] or before.rfind("[[") > before.rfind("]]"):
            return None
        if before and before[-1] not in _BLANK:
            word = before.replace("\t", " ").rsplit(" ", 1)[-1]
            if "://" in word or "www." in word:
                return None
        pos = end
    return spans


def _block_code_spans(block: list[str]) -> list[list[tuple[int, int]]] | None:
    """Inline code ranges of each line of a block, or None when not certain.

    Links, their titles, footnotes and math can run over several lines and take
    a backtick before inline code does, so the lines are certain only together.
    """
    text = "\n".join(block)
    if "`" not in text:
        return [[] for _ in block]
    text = _BANG_RUN_RE.sub("", text)  # as it will be written
    if any(mark in text for mark in _TAKES_A_BACKTICK):
        return None
    if "](" in _PLAIN_LINK_TAIL_RE.sub("", text):
        return None
    found: list[list[tuple[int, int]]] = []
    for line in block:
        spans = _code_spans(line)
        if spans is None:
            return None
        found.append(spans)
    return found


# --- rewriting -------------------------------------------------------------


def _name_fence_language(match: re.Match[str]) -> str:
    """Name a Dataview fence ``text``; the name may be spelled with entities."""
    run, space, language = match.groups()
    if _DATAVIEW_RE.match(html.unescape(language)) is None:
        return match.group(0)
    return f"{run}{space}text"


def _escape_query_head(match: re.Match[str]) -> str:
    lead, script = match.groups()
    return f"{lead}$ =" if script else f"{lead}&#61;"


def _escape_fenced_query(lines: list[str]) -> list[str]:
    """Rewrite the first characters of a fenced block's content.

    ``lines`` runs from the opening fence to the closing one.
    """
    for i in range(1, len(lines) - 1):
        if _LEADING_SPACE_RE.fullmatch(lines[i]) is None:
            first = _FENCED_QUERY_HEAD_RE.match(lines[i])
            if first is None:
                return lines
            changed = _escape_query_head(first) + lines[i][first.end() :]
            return [*lines[:i], changed, *lines[i + 1 :]]
    return lines


def _is_plain_destination(raw: str) -> bool:
    """True when the head of a link destination names a web page, mail or path."""
    cut = len(raw) == _DESTINATION_HEAD
    if cut and "&" in raw[-40:]:  # do not read half an entity
        raw = raw[: raw.rindex("&")]
    destination = re.sub(r"[\x00-\x20\\]", "", html.unescape(raw))
    if not destination or destination.startswith("<"):
        return False
    word = _SCHEME_RE.match(destination)
    if word is None:
        return True
    if word.end() == len(destination):
        return not cut
    return destination[word.end()] != ":" or word[0].lower() in _LINK_SCHEMES


def _escape_destination(match: re.Match[str]) -> str:
    """Keep a link to a web page, mail or path; otherwise make it plain text."""
    opener, raw = match.groups()
    return match.group(0) if _is_plain_destination(raw) else f"]\\{opener}"


def _link_image(match: re.Match[str]) -> str:
    """Turn an image into a link by its `!`; only allow-listed embeds get here whole.

    A bracket glued to an embed would make both one Markdown image, so a space
    keeps them apart.
    """
    if match.group(1) is None:
        return ""
    return match.group(0) if match.group("glued") is None else f"{match.group(0)} "


def _escape_text(text: str, markup_open: re.Pattern[str]) -> str:
    """Rewrite one stretch of prose that lies on a single line."""
    text = markup_open.sub("&lt;", text)
    text = _BANG_RUN_RE.sub("!", text)
    text = _EMPTY_IMAGE_RE.sub("[image]", text)
    text = _EMBED_OR_BANG_RE.sub(_link_image, text)
    text = _COMMENT_MARK_RE.sub("&#37;", text)
    return _DESTINATION_RE.sub(_escape_destination, text)


def _escape_block(block: list[str]) -> list[str]:
    """Rewrite consecutive prose lines, keeping inline code when it is certain."""
    found = _block_code_spans(block)
    out: list[str] = []
    for n, line in enumerate(block):
        starts_with_br = _LINE_STARTS_WITH_BR_RE.match(line) is not None
        markup_open = _MARKUP_OPEN_RE if starts_with_br else _MARKUP_OPEN_KEEP_BR_RE
        parts: list[str] = []
        pos = 0
        for start, end in found[n] if found else []:
            parts += [_escape_text(line[pos:start], markup_open), line[start:end]]
            pos = end
        out.append("".join([*parts, _escape_text(line[pos:], markup_open)]))
    return out


def _drop_embed(match: re.Match[str], allowed: frozenset[str]) -> str:
    """Keep an allow-listed embed whose target is plain, else name it in text.

    An opener that starts no embed loses its `!`, so none can start later.
    """
    if match.group(1) is None:
        return ""
    target = match.group(1).strip()
    embed = match.group(0)
    if (
        target in allowed
        and _TEMPLATER_OPEN not in embed
        and _OPEN_ENDED_RE.search(target) is None
        and _escape_text(embed, _MARKUP_OPEN_RE) == embed
    ):
        return embed
    return f"(dropped embed: {re.sub(r'[][]', '', target)})"


def _rewrite(body: str, allowed: frozenset[str]) -> str:
    body = body.replace("\r\n", "\n").replace("\r", "\n")
    body = _OPENER_RUN_RE.sub("!", body)
    body = _EMBED_OR_OPENER_RE.sub(lambda match: _drop_embed(match, allowed), body)
    body = body.replace(_TEMPLATER_OPEN, "&lt;%")
    body = _ACTIVE_TAG_RE.sub("&lt;", body)
    body = _FENCE_LANGUAGE_RE.sub(_name_fence_language, body)

    lines = body.split("\n")
    out: list[str] = []
    block: list[str] = []
    # A fence is certain as long as nothing before it can still be open: a run
    # that did not read as a fence, or display math.
    fences_certain = True
    i = 0
    while i < len(lines):
        end = _fence_end(lines, i) if fences_certain else None
        if end is not None:
            out += _escape_block(block)
            block = []
            out += _escape_fenced_query(lines[i : end + 1])
            i = end + 1
            continue
        line = lines[i]
        if _FENCE_RUN_RE.search(line) or "$$" in line:
            fences_certain = False
        if _is_blank(line):
            out += _escape_block(block)
            block = []
            out.append(line)
        else:
            block.append(_QUERY_HEAD_RE.sub(_escape_query_head, line))
        i += 1
    out += _escape_block(block)
    return "\n".join(out)


def extract_allowed_embeds(md_bodies: list[str]) -> frozenset[str]:
    """Collect every `![[filename]]` embed target present in source md bodies.

    These are the only filenames that should survive validation in
    downstream synthesis output.
    """
    allowed: set[str] = set()
    for body in md_bodies:
        for match in _EMBED_RE.finditer(body):
            allowed.add(match.group(1).strip())
    return frozenset(allowed)


def validate_chapter_body(body: str, allowed_assets: frozenset[str] | set[str]) -> str:
    """Return ``body`` with everything but Markdown text made literal.

    See the module docstring for the rules. Plain Markdown (headings, lists,
    tables, Q:/A: flashcards, `#flashcards`, wiki links `[[...]]`, web links,
    code) comes back unchanged, apart from line endings, which are ``\\n``.

    Raises
    ------
    BodyValidationError
        If the rewritten body is not stable.
    """
    allowed = frozenset(allowed_assets)
    rewritten = _rewrite(body, allowed)
    if _rewrite(rewritten, allowed) != rewritten:
        # No body text in the message: it reaches logs.
        raise BodyValidationError(
            f"rewritten body is not stable ({len(body)} chars); refusing to emit it"
        )
    return rewritten
