"""Tests for H3: Leader body_markdown post-validation."""

from __future__ import annotations

import time

import pytest

from pipeline_youtube.synthesis import body_validator
from pipeline_youtube.synthesis.body_validator import (
    BodyValidationError,
    extract_allowed_embeds,
    validate_chapter_body,
)


class TestExtractAllowedEmbeds:
    def test_single_body(self):
        body = "intro\n![[foo.webp]]\noutro"
        assert extract_allowed_embeds([body]) == frozenset({"foo.webp"})

    def test_multiple_bodies(self):
        bodies = ["![[a.webp]]", "![[b.gif]] and ![[c.webp]]"]
        assert extract_allowed_embeds(bodies) == frozenset({"a.webp", "b.gif", "c.webp"})

    def test_no_embeds(self):
        assert extract_allowed_embeds(["plain text", "no embeds"]) == frozenset()

    def test_strips_whitespace(self):
        assert extract_allowed_embeds(["![[  spaced.webp  ]]"]) == frozenset({"spaced.webp"})

    def test_path_qualified_embed_under_bracketed_playlist_folder(self):
        # Stage 03 writes `![[{playlist_folder}/name.webp]]` and the folder keeps
        # brackets, so the target legitimately contains a lone `]`.
        target = "2026-06-14-1100 [LLM] Agent Teams/pyt_x_00.webp"
        assert extract_allowed_embeds([f"intro\n![[{target}]]\noutro"]) == frozenset({target})


class TestValidateChapterBody:
    def test_allowed_embed_preserved(self):
        out = validate_chapter_body("![[ok.webp]]", {"ok.webp"})
        assert "![[ok.webp]]" in out

    def test_disallowed_embed_dropped(self):
        out = validate_chapter_body("![[evil.webp]]", {"ok.webp"})
        assert "![[evil.webp]]" not in out
        assert "dropped embed" in out
        assert "evil.webp" in out

    def test_script_tag_is_text(self):
        out = validate_chapter_body("<script>alert(1)</script>hello", frozenset())
        assert "<script>" not in out
        assert "hello" in out

    def test_iframe_is_text(self):
        out = validate_chapter_body("<iframe src='x'></iframe>", frozenset())
        assert "<iframe" not in out

    def test_templater_is_text(self):
        out = validate_chapter_body("before <% tp.date.now() %> after", frozenset())
        assert "<%" not in out
        assert "before" in out
        assert "after" in out

    def test_flashcards_preserved(self):
        body = "## フラッシュカード\n#flashcards\nQ: what?\nA: this.\n"
        out = validate_chapter_body(body, frozenset())
        assert "#flashcards" in out
        assert "Q: what?" in out
        assert "A: this." in out

    def test_wiki_link_preserved(self):
        out = validate_chapter_body("see [[other_note]]", frozenset())
        assert "[[other_note]]" in out

    def test_mixed_threats(self):
        body = "intro\n![[good.webp]]\n![[evil.webp]]\n<script>x</script>\n<% bad %>\nplain text\n"
        out = validate_chapter_body(body, {"good.webp"})
        assert "![[good.webp]]" in out
        assert "![[evil.webp]]" not in out
        assert "<script>" not in out
        assert "<%" not in out
        assert "plain text" in out

    def test_bracketed_playlist_embed_preserved_when_allowed(self):
        target = "2026-06-14-1100 [LLM] Agent Teams/pyt_x_00.webp"
        assert f"![[{target}]]" in validate_chapter_body(f"![[{target}]]", {target})

    def test_bracketed_playlist_embed_dropped_when_not_allowed(self):
        # Security regression: stopping the target at the first `]` left this
        # embed unmatched, so the filter failed open and wrote it verbatim.
        target = "2026-06-14-1100 [LLM] Agent Teams/evil.webp"
        out = validate_chapter_body(f"![[{target}]]", frozenset())
        assert f"![[{target}]]" not in out
        assert "dropped embed" in out


def _escaped(text: str) -> str:
    return text.replace("<", "&lt;")


class TestMarkupReadsAsText:
    @pytest.mark.parametrize(
        "body",
        [
            "<x>y</x>",
            "<x y='z'>",
            "<x\ny>",
            "<x",
            "<!-- x",
            "<?x",
            "<https://x/y>",
            "x<x<x>y>",
            "| <x> | y |",
        ],
    )
    def test_markup_keeps_its_characters(self, body: str):
        assert validate_chapter_body(body, frozenset()) == _escaped(body)

    @pytest.mark.parametrize("body", ["a < b", "a <= b", "<3", "a <- b", "x > y", "a&lt;b"])
    def test_a_plain_comparison_is_unchanged(self, body: str):
        assert validate_chapter_body(body, frozenset()) == body

    @pytest.mark.parametrize("body", ["x<br>y", "x<br/>y", "| x<br />y | z |", "x<BR>"])
    def test_a_line_break_behind_text_is_unchanged(self, body: str):
        assert validate_chapter_body(body, frozenset()) == body

    @pytest.mark.parametrize(
        "body",
        [
            "<br>",
            "- <br>",
            "1. <br>",
            "> <br>x",
            "x\n  <br>",
            "[^1]: > <br>",
            ": <br>",
        ],
    )
    def test_a_line_break_that_starts_a_line_is_text(self, body: str):
        assert validate_chapter_body(body, frozenset()) == _escaped(body)

    def test_text_between_markup_stays_where_it_is(self):
        out = validate_chapter_body("<x<% y %>z>", frozenset())
        assert out == "&lt;x&lt;% y %>z>"


class TestTemplaterTokensReadAsText:
    @pytest.mark.parametrize(
        "token", ["<% x %>", "<%* 1 % 2; %>", "<%_ x _%>", "<%- x", "<<% x %>"]
    )
    @pytest.mark.parametrize("around", ["x {} y", "```x\n{}\n```", "`{}`"])
    def test_everywhere_including_code(self, token: str, around: str):
        out = validate_chapter_body(around.format(token), frozenset())
        assert "<%" not in out
        assert out == around.format(token.replace("<%", "&lt;%"))


class TestPluginSyntaxReadsAsText:
    @pytest.mark.parametrize("name", ["dataview", "dataviewjs", " DataviewJS"])
    @pytest.mark.parametrize("fence", ["```", "~~~~"])
    def test_a_dataview_fence_is_a_text_fence(self, fence: str, name: str):
        out = validate_chapter_body(f"{fence}{name}\nx\n{fence}", frozenset())
        assert "dataview" not in out.lower()
        assert "\nx\n" in out

    @pytest.mark.parametrize(
        "info", ["data&#118;iew", "data&#118;iew x", "\u3000dataview", "\ufeffdataview"]
    )
    def test_a_fence_language_is_read_as_markdown_reads_it(self, info: str):
        out = validate_chapter_body(f"```{info}\nx\n```", frozenset())
        assert "view" not in out
        assert "text" in out

    @pytest.mark.parametrize("info", ["python", "c++", "R&D", "js {1,3}", "x-dataview"])
    def test_another_fence_language_is_unchanged(self, info: str):
        body = f"```{info}\nx\n```"
        assert validate_chapter_body(body, frozenset()) == body

    @pytest.mark.parametrize(
        "body,expected",
        [
            ("x `$= y` z", "x `$ = y` z"),
            ("x `= y` z", "x `&#61; y` z"),
            ("x `=y` z", "x `&#61;y` z"),
            ("`` = y ``", "`` &#61; y ``"),
            ("`\u3000= y`", "`\u3000&#61; y`"),
            ("`\ufeff= y`", "`\ufeff&#61; y`"),
            ("`\n= y`", "`\n&#61; y`"),
            ("> `\n> = y`", "> `\n> &#61; y`"),
            ("```\n= y\n```", "```\n&#61; y\n```"),
            ("```x\n\n $= y\n```", "```x\n\n $ = y\n```"),
            ("```\n=\ny\n```", "```\n&#61;\ny\n```"),
            ("> ```\n> = y\n> ```", "> ```\n> &#61; y\n> ```"),
            ("```\n= y", "```\n&#61; y"),
            ("x\n\n    = y", "x\n\n    &#61; y"),
            ("-     = y", "-     &#61; y"),
            ("1.     = y", "1.     &#61; y"),
        ],
    )
    def test_code_does_not_start_as_an_expression(self, body: str, expected: str):
        assert validate_chapter_body(body, frozenset()) == expected

    @pytest.mark.parametrize(
        "body",
        ["`=>`", "`==`", "`===` と `=`", "`x = y`", "x = y", "x\n===", "```\nx\n= y\n```", "`$x`"],
    )
    def test_an_equals_sign_elsewhere_is_unchanged(self, body: str):
        assert validate_chapter_body(body, frozenset()) == body

    def test_comment_marks_are_text(self):
        out = validate_chapter_body("%%x%%\n%%%", frozenset())
        assert "%%" not in out
        assert "x" in out


class TestImagesAreLinks:
    @pytest.mark.parametrize(
        "body,expected",
        [
            ("![x](https://x/y)", "[x](https://x/y)"),
            ("![](x.md)", "[image](x.md)"),
            ("![x][y]", "[x][y]"),
            ("!![x](y)", "[x](y)"),
            ("[![x](y)](z)", "[[x](y)](z)"),
        ],
    )
    def test_an_image_becomes_a_link(self, body: str, expected: str):
        assert validate_chapter_body(body, {"ok.webp"}) == expected

    def test_an_exclamation_mark_in_text_is_unchanged(self):
        assert validate_chapter_body("x! (y) !z", frozenset()) == "x! (y) !z"

    @pytest.mark.parametrize("before", ["", "!", "x "])
    def test_an_allow_listed_embed_stays(self, before: str):
        assert "![[ok.webp]]" in validate_chapter_body(f"{before}![[ok.webp]]", {"ok.webp"})

    @pytest.mark.parametrize("target", ["x [y](z) 100%/a.webp", "x $y | z/a.webp"])
    def test_a_plain_target_stays(self, target: str):
        assert validate_chapter_body(f"![[{target}]]", {target}) == f"![[{target}]]"

    @pytest.mark.parametrize(
        "target",
        ["<% x %>/a.webp", "%%/a.webp", "<x>/a.webp", "[x]()/a.webp", "`/a.webp", "[x](/a.webp"],
    )
    def test_a_target_that_is_not_plain_is_named_in_text(self, target: str):
        out = validate_chapter_body(f"![[{target}]] y", {target})
        assert out.startswith("(dropped embed: ") and out.endswith(" y")

    def test_repeated_marks_go_with_the_embed(self):
        assert validate_chapter_body("!!![[x]]", frozenset()) == "(dropped embed: x)"

    @pytest.mark.parametrize("behind", ["(x)", "[x]", "![x](y)"])
    def test_an_embed_does_not_join_the_bracket_behind_it(self, behind: str):
        out = validate_chapter_body(f"![[ok.webp]]{behind}", {"ok.webp"})
        assert out.startswith("![[ok.webp]] ")

    @pytest.mark.parametrize(
        "body",
        ["![[x]]", "![[![[x]] y]]", "![[ok.webp![[x]]]]", "![![[x]]", "`![[x]]`", "![[x\n]]"],
    )
    def test_no_other_embed_is_left(self, body: str):
        out = validate_chapter_body(body, {"ok.webp"})
        assert "![[" not in out
        assert extract_allowed_embeds([out]) == frozenset()


class TestLinksOpenPagesMailAndPaths:
    @pytest.mark.parametrize(
        "body",
        [
            "[x](https://x/y?z=1&w=2#v)",
            "[x](HTTP://x/)",
            "[x](mailto:x@y.z)",
            "[x](../y/z.md)",
            "[x](y.md#z:w)",
            "[x](#y)",
            "[x](日本語.md)",
            "[x]: https://x/",
            "[00:05](https://x/y)",
            f"[x](https://x/{'y' * 300})",
        ],
    )
    def test_kept(self, body: str):
        assert validate_chapter_body(body, frozenset()) == body

    @pytest.mark.parametrize(
        "destination",
        [
            "x:y",
            "X:y",
            " x:y",
            "x&colon;y",
            "&#120;:y",
            "x\\:y",
            "< x:y>",
            "x&Tab;:y",
            "",
            "x" * 300,
            "x" * 117 + "&colon;y",
        ],
    )
    def test_other_destinations_are_text(self, destination: str):
        out = validate_chapter_body(f"[a]({destination}", frozenset())
        assert out.startswith("[a]\\(")

    def test_the_same_holds_for_reference_definitions(self):
        assert validate_chapter_body("[a]: x:y", frozenset()) == "[a]\\: x:y"

    def test_a_destination_inside_another_one_is_read_too(self):
        out = validate_chapter_body("[a]: [b](x:y)", frozenset())
        assert "](x:" not in out


_MARKUP = "<x> ![y](z) [a](x:y) %%"


class TestCodeKeepsItsCharacters:
    @pytest.mark.parametrize(
        "body",
        [
            f"```html\n{_MARKUP}\n```",
            f"~~~\n{_MARKUP}\n~~~",
            f"````\n```\n{_MARKUP}\n```\n````",
            f"x\n```\n{_MARKUP}\n\n{_MARKUP}\n```\ny",
            f"1. x\n   ```\n   {_MARKUP}\n\n   {_MARKUP}\n   ```",
            f"- x\n\n    ```\n    {_MARKUP}\n\n    {_MARKUP}\n    ```",
            f"10. x\n\n    ```\n    {_MARKUP}\n    ```",
            f"> > ```\n> > {_MARKUP}\n> > ```",
            f"```\n~~~\n{_MARKUP}\n```",
            f"> x\n> ```\n> {_MARKUP}\n>\n> {_MARKUP}\n> ```",
            f"```\n{_MARKUP}\n```\nx\n```\n{_MARKUP}\n```",
        ],
    )
    def test_fenced(self, body: str):
        assert validate_chapter_body(body, frozenset()) == body

    @pytest.mark.parametrize(
        "body",
        [
            "x `<x>` y",
            "`<x>` と `<y>`",
            "``a ` <x>``",
            "- `<x>`\n- `<y>`",
            "[[x]] `<x>`",
            "[x](https://x/y?z=1&w=2) `<x>`",
        ],
    )
    def test_inline(self, body: str):
        assert validate_chapter_body(body, frozenset()) == body

    @pytest.mark.parametrize("name", ["scripts", "object-x", "x-style", "objectId"])
    def test_a_name_that_only_resembles_an_active_tag(self, name: str):
        body = f"`<{name}>`\n\n```\n<{name}>\n```"
        assert validate_chapter_body(body, frozenset()) == body


# In each body `<x>` lies outside every code block of a Markdown reader.
_OUTSIDE_CODE = [
    "```\ny\n```\n<x>",
    "```\n<x>",
    "``` a`b\n<x>\n```",
    "- a\n  ```\n<x>\n  ```",
    "- ```\n  ```\n  <x>\n  ```",
    "> ```\n<x>\n> ```",
    "a\n    ~~~\n    <x>\n    ~~~",
    "a\n    ```\n    <x>\n\n    ```",
    "a\n    ```\n    <x>\n    \n    ```",
    "a\n    ```\n    b ``` <x>\n    ```",
    "$$\n```\n$$\n<x>\n```",
    "a ` b\n<x> ` c",
    "`\n` <x> `",
    "\\` <x> `",
    "| ` | <x> ` |",
    "$ ` $ <x> `",
    "[[`]] <x> `",
    "https://x/`<x>`",
    "`` ` <x>",
    "a ` b\n\u3000\n` <x> `",
    "a\n\u3000\n    ```\n    <x>\n\n    ```",
    "> a\n>     ~~~\n>     <x>\n>     ~~~",
    "```\n    ```\n```\n<x>\n```",
    "`<x>` $ y",
    "```x | y |\n|---|---|\n<x>\n```",
    "> ~~~ | x |\n> | --- |\n> <x>\n> ~~~",
    "```\n\t```\n```\n<x>\n```",
    "```\n```\u3000\n```\n<x>\n```",
    "    ```\n    a\n    ```\n```\n<x>\n```",
    "a ` b\n    ```\n    ` <x>\n    ```",
    "> a\n>     > ~~~\n>     > <x>\n>     > ~~~",
    "[a](b`) <x> `",
    "[a](b '`') <x> `",
    "[a](b '\n`') <x> `",
    "[a]: b '\n`' <x> `",
    "[a][`] <x> `",
    "[a]![`] <x> `",
    "[^`] <x> `",
    "^[`] <x> `",
    "a $ b\n` $ <x> `",
    "a](b$c) `d](e$f) <x>`",
    "a](b$c)\n`d](e$f) <x>`",
    "[c)`d]: e\n\na](b][c)`d] <x> `",
    "[^c)`d]: e\n\na](b[^c)`d]<x>`",
    "$$\n\n` $$ <x> `",
    "[^1]: > <br>\n    > `<x>`",
    "[](`a`) <x> `",
    "[](a\n'\n`') <x> `",
    ">a\n    ```\n    ><x>\n    ```",
    "`\n    ```\n    ```\n`<x>`",
    "[`<x>`\n    ```\n    ```\n    ```",
    "a\n    > ~~~\n    > <x>\n    > ~~~",
    "[x](y 'a) `') <x> `",
]
# Only spaces and tabs are blank, so an ideographic space leaves the code uncertain.
_UNCERTAIN_CODE = [
    "x\n\n  ```\n\u3000\n  <x>\n  ```",
    "https://x/\u3000`<x>`",
    "https://x/\u3000a`<x>`",
]
_IN_CODE = [
    "`<x>`",
    "```\n<x>\n```",
    "~~~x\n<x>\n~~~",
    "- a\n\n    ```\n    <x>\n    ```",
    "> ```\n> <x>\n> ```",
    "a\n\n    <x>",
]


class TestTextOutsideCodeIsText:
    @pytest.mark.parametrize("body", _OUTSIDE_CODE + _UNCERTAIN_CODE)
    def test_markup_there_is_escaped(self, body: str):
        assert "<x>" not in validate_chapter_body(body, frozenset())

    def test_a_line_that_only_looks_like_the_end_of_a_fence(self):
        body = "```\n    ```\n<x>\n```"
        assert validate_chapter_body(body, frozenset()) == _escaped(body)

    def test_a_carriage_return_ends_a_line(self):
        assert validate_chapter_body("a\r```\r<x>\r```\r<x>", frozenset()) == (
            "a\n```\n<x>\n```\n&lt;x>"
        )


class TestActiveTagsAreTextEverywhere:
    """Whatever a reader takes for code, a tag that loads or runs is text."""

    @pytest.mark.parametrize("body", _OUTSIDE_CODE + _UNCERTAIN_CODE + _IN_CODE)
    @pytest.mark.parametrize("name", ["script", "iframe", "object", "embed", "style", "Script"])
    @pytest.mark.parametrize("rest", ["", " y", "/", "\ty"])
    def test_in_every_layout(self, body: str, name: str, rest: str):
        out = validate_chapter_body(body.replace("<x>", f"<{name}{rest}>"), frozenset())
        assert f"<{name}" not in out
        assert f"&lt;{name}{rest}>" in out

    def test_the_closing_tag_reads_alike(self):
        assert validate_chapter_body("`<style>x</style>`", frozenset()) == (
            "`&lt;style>x&lt;/style>`"
        )


class TestRewriteIsStable:
    def test_a_second_pass_changes_nothing(self):
        body = f"<x> {_MARKUP} ![[y]] <% z %>\n```dataviewjs\n<x>\n```\n- `<x>` | ` <y>"
        once = validate_chapter_body(body, frozenset())
        assert validate_chapter_body(once, frozenset()) == once

    def test_a_line_break_behind_an_image_mark(self):
        assert validate_chapter_body("![x]<br>", frozenset()) == "[x]&lt;br>"

    def test_an_unstable_body_is_refused_without_quoting_it(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(body_validator, "_rewrite", lambda body, allowed: body + "x")
        with pytest.raises(BodyValidationError) as excinfo:
            validate_chapter_body("MARKER-MUST-NOT-BE-LOGGED", frozenset())
        assert "MARKER" not in str(excinfo.value)

    @pytest.mark.parametrize(
        "unit",
        [
            "<% ",
            "![[",
            "!",
            "<x",
            "](",
            "]:",
            "`",
            "` ",
            "``` ",
            "```\n",
            "[[`a`",
            "www.",
            "> ",
            "%",
            "&colon;",
            "- ",
            "`=",
            "```x&",
        ],
    )
    def test_time_grows_with_the_length_only(self, unit: str):
        body = (unit * (100_000 // len(unit) + 1))[:100_000]
        started = time.perf_counter()
        validate_chapter_body(body, frozenset())
        assert time.perf_counter() - started < 2.0


class TestNormalBodyUnchanged:
    def test_rich_markdown_passes_through_byte_identical(self):
        body = (
            "## 見出し\n\n"
            "- 箇条書き 1\n"
            "- 箇条書き 2\n\n"
            "| 列 A | 列 B |\n|---|---|\n| 1 | 2 |\n\n"
            "本文中の [[wikilink]] と ![[ok.webp]]\n\n"
            "#flashcards\nQ: 問\nA: 答\n"
        )
        assert validate_chapter_body(body, {"ok.webp"}) == body
