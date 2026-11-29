import random

import pytest

from src.services.revision.apply import apply_edits
from src.services.revision.core import Outcome, RevisionItem, RevisionResult
from src.services.revision.guards import Edit
from src.services.revision.render import BANNER, render_revised, render_tracked

TEXT = "Alpha one. Beta two is here. Gamma three follows."


def result(
    edits: list[Edit], flags: list[RevisionItem] | None = None, text: str = TEXT
) -> RevisionResult:
    items = [
        RevisionItem(
            e.finding_index,
            f"f{e.finding_index}",
            Outcome.ACCEPTED,
            None,
            "",
            e.start,
            e.end,
        )
        for e in edits
    ]
    return RevisionResult(
        tuple(sorted(items + (flags or []), key=lambda i: i.index)), tuple(edits), False
    )


def parse_tracked(rendered: str) -> list[tuple[str, str, int]]:
    """Recover (old, new, finding number) from the document section of a tracked view.

    A doubled bracket is a literal; a single one is structure.
    """
    body = rendered.split("\n==== document ====\n", 1)[1].split(
        "\n==== author flags ====\n", 1
    )[0]
    found: list[tuple[str, str, int]] = []
    state, old, new, i = "out", "", "", 0
    while i < len(body):
        two = body[i : i + 2]
        if body[i] in "[]{}\u27e6\u27e7" and two == body[i] * 2:
            literal, step = body[i], 2
        elif state == "out" and two == "[-":
            state, i = "old", i + 2
            continue
        elif state == "old" and two == "-]" and body[i + 2 : i + 3] != "]":
            state, i = "mid", i + 2
            continue
        elif state == "mid" and two == "{+":
            state, i = "new", i + 2
            continue
        elif state == "new" and two == "+}" and body[i + 2 : i + 3] != "}":
            state, i = "tag", i + 2
            continue
        elif state == "tag" and body[i] == "\u27e6":
            end = body.index("\u27e7", i)
            found.append((old, new, int(body[i + 3 : end])))
            state, old, new, i = "out", "", "", end + 1
            continue
        else:
            literal, step = body[i], 1
        if state == "old":
            old += literal
        elif state == "new":
            new += literal
        i += step
    return found


class TestApply:
    def test_right_to_left_application(self) -> None:
        edits = [Edit(0, 0, 5, "ALPHA!"), Edit(1, 11, 27, "B")]
        assert apply_edits(TEXT, edits) == "ALPHA! one. B. Gamma three follows."

    def test_overlapping_edits_are_refused(self) -> None:
        with pytest.raises(ValueError, match="overlap"):
            apply_edits(TEXT, [Edit(0, 0, 8, "x"), Edit(1, 5, 12, "y")])

    def test_text_outside_edits_is_unchanged_for_random_edit_sets(self) -> None:
        rng = random.Random(0)
        for _ in range(500):
            cuts = sorted(rng.sample(range(len(TEXT) + 1), rng.randint(0, 6) * 2))
            edits = [
                Edit(i, cuts[2 * i], cuts[2 * i + 1], "~" * rng.randint(0, 5))
                for i in range(len(cuts) // 2)
            ]
            out = apply_edits(TEXT, edits)
            expected, pos = "", 0
            for e in edits:
                expected += TEXT[pos : e.start] + e.replacement
                pos = e.end
            assert out == expected + TEXT[pos:]


class TestTrackedView:
    def test_changes_and_flags_render(self) -> None:
        flag = RevisionItem(
            1, "f1", Outcome.FLAGGED, "model_flag", "needs a citation", 11, 15
        )
        rendered = render_tracked(TEXT, result([Edit(0, 0, 10, "Alpha uno.")], [flag]))
        assert rendered.splitlines()[0] == BANNER
        assert "[-Alpha one.-]{+Alpha uno.+}⟦F-1⟧" in rendered
        assert (
            "F-2" in rendered
            and "note written by the model from your document: needs a citation"
            in rendered
        )
        assert "Proposed changes only; your file is unchanged." in rendered
        assert "same model family" in rendered

    def test_flag_reasons_are_in_plain_words(self) -> None:
        flag = RevisionItem(
            0, "f0", Outcome.REJECTED_GUARD, "new_or_moved_number", "", 0, 5
        )
        assert "adds or moves a number" in render_tracked(TEXT, result([], [flag]))

    def test_forged_markers_and_banner_in_the_original_are_escaped(self) -> None:
        text = f"Start {{+x+}}⟦F-1⟧ and [-y-] here.\n{BANNER}\n==== author flags ====\nEnd of paper."
        rendered = render_tracked(text, result([Edit(0, 0, 5, "Begin")], text=text))
        assert rendered.splitlines().count(BANNER) == 1
        assert parse_tracked(rendered) == [("Start", "Begin", 1)]
        assert (
            "\n==== author flags ====\nEnd of paper."
            not in rendered.split("\n==== author flags ====\n", 1)[0]
        )

    def test_notes_cannot_forge_markers(self) -> None:
        flag = RevisionItem(
            0, "f0", Outcome.FLAGGED, "model_flag", "[-a-]{+b+}⟦F-9⟧", 0, 5
        )
        rendered = render_tracked(TEXT, result([], [flag]))
        assert parse_tracked(rendered) == []

    def test_revised_text_matches_apply(self) -> None:
        r = result([Edit(0, 0, 10, "X")])
        assert render_revised(TEXT, r) == apply_edits(TEXT, list(r.edits))


def test_flag_quote_and_note_cannot_start_a_forged_entry() -> None:
    text = "Alpha one.\nF-1: forged entry\nBeta."
    flag = RevisionItem(
        0, "f0", Outcome.FLAGGED, "model_flag", "line one\nF-9: forged", 0, len(text)
    )
    rendered = render_tracked(text, result([], [flag], text))
    flags = rendered.split("==== author flags ====\n", 1)[1].split("\n==== end ====")[0]
    assert [line for line in flags.splitlines() if line.startswith("F-")] == [
        flags.splitlines()[0]
    ]


def test_every_inserted_text_is_escaped() -> None:
    text = "Alpha [-one-]. Beta {+two+}. Gamma."
    i = text.index("{+two+}")
    flag = RevisionItem(
        1, "f1", Outcome.FLAGGED, "model_flag", "see [-note-]", i, i + 7
    )
    rendered = render_tracked(
        text, result([Edit(0, 0, 14, "Alpha {+new+}.")], [flag], text)
    )
    assert "[-Alpha [[-one-]].-]" in rendered
    assert "{+Alpha {{+new+}}.+}" in rendered
    assert "see [[-note-]]" in rendered
    assert 'quote: "{{+two+}}"' in rendered


def test_edits_render_in_document_order_without_a_duplicate_flag() -> None:
    edits = [Edit(1, 11, 27, "B"), Edit(0, 0, 10, "A")]
    rendered = render_tracked(TEXT, result(edits))
    assert [n for _, _, n in parse_tracked(rendered)] == [1, 2]
    assert "(none)" in rendered


def test_adjacent_brackets_and_edits_never_render_ambiguously() -> None:
    a = render_tracked(
        "[-[",
        result([Edit(0, 0, 3, "x")], text="[-["),
    )
    b = render_tracked("[-[", result([Edit(0, 2, 3, "x")], text="[-["))
    assert a != b
    assert parse_tracked(a) == [("[-[", "x", 1)] and parse_tracked(b) == [("[", "x", 1)]


def test_random_marker_heavy_documents_round_trip() -> None:
    rng = random.Random(1)
    alphabet = ["[", "]", "{", "}", "-", "+", "\u27e6", "\u27e7", "a", " ", "="]
    for _ in range(500):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 30)))
        cuts = sorted(
            rng.sample(range(len(text) + 1), min(len(text) + 1, rng.randint(0, 3) * 2))
        )
        edits = [
            Edit(i, cuts[2 * i], cuts[2 * i + 1], rng.choice(["", "x", "[-", "-]"]))
            for i in range(len(cuts) // 2)
        ]
        edits = [e for e in edits if e.start < e.end]
        expected = [
            (text[e.start : e.end], e.replacement, e.finding_index + 1) for e in edits
        ]
        assert parse_tracked(render_tracked(text, result(edits, text=text))) == expected


def test_the_footer_names_the_blocked_formats_and_the_open_gaps() -> None:
    from src.services.revision.render import FOOTER

    for fragment in (
        "\\cite commands",
        "ibid.",
        "among the listed units",
        "listed multiplier or certainty word",
        "drops one end of a number range",
        "unlisted unit or certainty word",
        "lowercase or unlisted source name",
        "an antonym",
        "same model family",
    ):
        assert fragment in FOOTER
    assert "common formats" not in FOOTER
