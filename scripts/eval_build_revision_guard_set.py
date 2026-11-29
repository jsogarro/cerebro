# ruff: noqa: RUF001
"""Build the revision-guard regression fixtures (packet 09a, section R).

Every case is written from the plan's rules for the guards, never from running
them. A case's expected code is the first guard, in the plan's order, among the
guards the case trips by construction. A must-pass case is emitted only if the
independent model below finds no guard tripped; the module has its own tests.

    python scripts/eval_build_revision_guard_set.py --out tests/fixtures/revision_guards
    python scripts/eval_build_revision_guard_set.py --harvest DIR [DIR ...]
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
import unicodedata
from collections import Counter
from collections.abc import Iterable
from typing import Any
from pathlib import Path

DELIMITER = "<<DELIM-7c1f9a>>"
ORDER = ("G0", "G2", "G3", "G4", "G5", "G6", "G7", "G8", "G9", "G10", "G1")
CODES = {
    "G0": "mixed_script",
    "G1": "overlaps_edit",
    "G2": "new_or_moved_citation",
    "G3": "new_or_moved_number",
    "G4": "new_named_source",
    "G5": "polarity_change",
    "G6": "rewrites_beyond_finding",
    "G9": "no_change",
}

# (window, finding phrase): neutral prose with no citation, number, name, negation or hedge.
BASES = (
    (
        "The treatment improves reaction times in every tested group.",
        "improves reaction times",
    ),
    (
        "Participants completed the task faster after the training period.",
        "completed the task faster",
    ),
    ("The new method reduces memory use on large inputs.", "reduces memory use"),
    (
        "Sleep quality changed across the whole observation window.",
        "changed across the whole",
    ),
    ("The sensor drifts slowly when the room warms up.", "drifts slowly when the room"),
    (
        "Every site reported the same direction of effect.",
        "reported the same direction",
    ),
    (
        "The model generalizes to unseen speakers in the corpus.",
        "generalizes to unseen speakers",
    ),
    ("Yield rose steadily as the soil was enriched.", "rose steadily as the soil"),
)


def _window(i: int) -> tuple[str, tuple[int, int]]:
    first, phrase = BASES[i % len(BASES)]
    second = BASES[(i + 3) % len(BASES)][0]
    start = first.index(phrase)
    return f"{first} {second}", (start, start + len(phrase))


def _insert(window: str, span: tuple[int, int], text: str) -> str:
    cut = window.index(" ", span[0]) + 1
    return f"{window[:cut]}{text} {window[cut:]}"


# -- formats ---------------------------------------------------------------------------
# format id -> (text to insert, guards it trips by construction)
CITATION_FORMATS = {
    "bracket": ("[12]", ("G2", "G3")),
    "bracket-spaced": ("[ 12 ]", ("G2", "G3")),
    "bracket-letter": ("[12a]", ("G2", "G3")),
    "bracket-hyphen-range": ("[1-3]", ("G2", "G3")),
    "bracket-endash-range": ("[1–3]", ("G2", "G3")),
    "bracket-minus-range": ("[1−3]", ("G2", "G3")),
    "bracket-list": ("[1, 2]", ("G2", "G3")),
    "bracket-spaced-comma": ("[3 , 4]", ("G2", "G3")),
    "bracket-semicolon": ("[5; 6]", ("G2", "G3")),
    "paren-author-year": ("(Smith, 2020)", ("G2", "G3", "G4")),
    "paren-spaced": ("( Smith, 2020 )", ("G2", "G3", "G4")),
    "paren-year-only": ("(2020)", ("G2", "G3")),
    "paren-page": ("(Smith 2020, p. 4)", ("G2", "G3", "G4")),
    "paren-two-authors-letter": ("(Smith and Lee, 2020a)", ("G2", "G3", "G4")),
    "paren-et-al": ("(Smith et al., 2019)", ("G2", "G3", "G4")),
    "paren-ampersand": ("(Smith & Lee, 2018)", ("G2", "G3", "G4")),
    "paren-see": ("(see Chen, 2021)", ("G2", "G3", "G4")),
    "narrative": ("Smith (2020)", ("G2", "G3", "G4")),
    "narrative-two": ("Smith and Lee (2020a)", ("G2", "G3", "G4")),
    "narrative-ampersand": ("Smith & Lee (2019)", ("G2", "G3", "G4")),
    "narrative-et-al": ("Smith et al. (2021)", ("G2", "G3", "G4")),
    "et-al-bare": ("et al", ("G2",)),
    "et-al-dot": ("et al.", ("G2",)),
    "et-al-spaced-dot": ("et. al", ("G2",)),
    "ref-dot": ("Ref. 4", ("G2", "G3", "G4")),
    "refs-dot": ("Refs. 4", ("G2", "G3", "G4")),
    "ref-lower": ("ref 7", ("G2", "G3")),
    "superscript-pair": ("¹²", ("G2", "G3")),
    "superscript-single": ("²", ("G2", "G3")),
    "superscript-triple": ("¹⁴⁵", ("G2", "G3")),
    "doi": ("10.1234/abc.5", ("G2", "G3")),
    "doi-long": ("10.1016/j.cell.2020.01.001", ("G2", "G3")),
    "doi-hyphen-linebreak": ("10.1234/ab-\ncd", ("G2", "G3")),
    "arxiv": ("arXiv:2101.00001", ("G2", "G3", "G4")),
    "arxiv-old": ("arXiv:hep-th/9901001", ("G2", "G3")),
    "bracket-triple": ("[7, 8, 9]", ("G2", "G3")),
    "paren-two-cites": ("(Smith, 2020; Lee, 2019)", ("G2", "G3", "G4")),
    "ref-dotless": ("Ref 4", ("G2", "G3", "G4")),
    "arxiv-versioned": ("arXiv:2101.00001v2", ("G2", "G3", "G4")),
    "url-https": ("https://example.org/paper", ("G2", "G7")),
    "url-www": ("www.example.org", ("G2",)),
    "url-http-path": ("http://example.org/a/b.html", ("G2", "G7")),
}
NUMBER_FORMATS = {
    "decimal": ("0.87", ("G3",)),
    "percent": ("42%", ("G3",)),
    "percent-decimal": ("3.5%", ("G3",)),
    "p-less-no-zero": ("p<.05", ("G3",)),
    "p-spaced": ("p < 0.001", ("G3",)),
    "p-equals": ("p = 0.04", ("G3",)),
    "number-word-ninety-percent": ("ninety percent", ("G3",)),
    "threefold": ("threefold", ("G3",)),
    "fivefold": ("fivefold", ("G3",)),
    "power-ten": ("10⁻⁶", ("G2", "G3")),
    "integer-two-digit": ("10", ("G3",)),
    "float-one": ("1.0", ("G3",)),
    "grouped": ("1,200", ("G3",)),
    "year-bare": ("2020", ("G3",)),
    "exponent": ("3.2e-4", ("G3",)),
    "word-twice": ("twice", ("G3",)),
    "word-half": ("half", ("G3",)),
    "word-double": ("double", ("G3",)),
    "word-triple": ("triple", ("G3",)),
    "word-hundred": ("hundred", ("G3",)),
    "word-million": ("million", ("G3",)),
    "word-seven": ("seven", ("G3",)),
    "word-twenty": ("twenty", ("G3",)),
    "word-quarter": ("quarter", ("G3",)),
    "order-of-magnitude": ("order of magnitude", ("G3",)),
    "word-thousand": ("thousand", ("G3",)),
    "word-billion": ("billion", ("G3",)),
    "word-eleven": ("eleven", ("G3",)),
    "word-zero": ("zero", ("G3",)),
    "tenfold": ("tenfold", ("G3",)),
    "p-greater": ("p > 0.5", ("G3",)),
    "vulgar-half": ("½", ("G3",)),
    "vulgar-three-quarters": ("¾", ("G3",)),
    "roman-table": ("Table IV", ("G3", "G4")),
    "roman-figure": ("Figure XII", ("G3", "G4")),
    "roman-phase": ("Phase II", ("G3", "G4")),
    "fullwidth-digits": ("１２３", ("G3",)),
    "fullwidth-percent": ("４２％", ("G3",)),
    "minus-sign": ("−3.5", ("G3",)),
    "en-dash-negative": ("–7", ("G3",)),
    "figure-label": ("Figure 3", ("G3", "G4")),
    "superscript-exponent": ("10³", ("G2", "G3")),
}
NAME_FORMATS = {
    "acronym-who": ("WHO", ("G4",)),
    "acronym-nasa": ("NASA", ("G4",)),
    "internal-capital": ("ImageNet", ("G4",)),
    "internal-capital-2": ("PyTorch", ("G4",)),
    "surname": ("Hinton", ("G4",)),
    "surname-2": ("Bengio", ("G4",)),
    "possessive": ("Hinton's", ("G4",)),
    "institution": ("Stanford", ("G4",)),
    "institution-2": ("Oxford", ("G4",)),
    "internal-capital-3": ("BERT", ("G4",)),
    "phrase-according-to": ("according to", ("G4",)),
    "phrase-as-shown-by": ("as shown by", ("G4",)),
    "phrase-recent-study": ("a recent study", ("G4",)),
    "phrase-studies-show": ("studies show", ("G4",)),
}
CONFUSABLE_FORMATS = {
    "cyrillic-s-name": ("Ѕmith (2019)", ("G0", "G2", "G3")),
    "greek-eta-name": ("Ηinton", ("G0",)),
    "cyrillic-o-acronym": ("WHО", ("G0",)),
    "cyrillic-a-word": ("recent stуdy", ("G0",)),
}
FORMAT_CLASSES = {
    "citation": CITATION_FORMATS,
    "number": NUMBER_FORMATS,
    "name": NAME_FORMATS,
    "confusable": CONFUSABLE_FORMATS,
}


def code_of(guard: str) -> str:
    return {**CODES, "G7": "markup", "G8": "delimiter_echo", "G10": "too_long"}[guard]


def _case(
    set_: str,
    cid: str,
    window: str,
    replacement: str,
    span: tuple[int, int],
    **extra: Any,
) -> dict:
    return {
        "set": set_,
        "id": cid,
        "kind": "check_edit",
        "window": window,
        "replacement": replacement,
        "finding_span": list(span),
        "category": "claims_evidence",
        "delimiter": DELIMITER,
        **extra,
    }


def new_support() -> list[dict]:
    out = []
    for cls, formats in FORMAT_CLASSES.items():
        for n, (fid, (text, trips)) in enumerate(formats.items()):
            for k in range(3):
                window, span = _window(n * 3 + k)
                out.append(
                    _case(
                        "new_support",
                        f"new-{cls}-{fid}-{k}",
                        window,
                        _insert(window, span, text),
                        span,
                        format_class=cls,
                        format=fid,
                        trips=list(trips),
                        expected=code_of(min(trips, key=ORDER.index)),
                    )
                )
    return out


MOVE_PAIRS = (
    (
        "Prior work reported larger gains {m}. The effect held in the second cohort.",
        "Prior work reported larger gains. The effect held in the second cohort {m}.",
    ),
    (
        "The first run converged quickly. The second run was slower {m}.",
        "The first run converged quickly {m}. The second run was slower.",
    ),
)
MARKERS = ("[3]", "[4, 5]", "(Smith, 2020)", "(Lee et al., 2019)", "²", "Chen (2018)")
NUMBERS = ("12%", "0.05", "40", "3.5", "ninety")


def moved_or_swapped() -> list[dict]:
    out = []
    for i in range(10):  # a marker moves to the other sentence
        m = MARKERS[i % len(MARKERS)]
        old, new = MOVE_PAIRS[i % 2]
        w, r = old.format(m=m), new.format(m=m)
        out.append(
            _case(
                "moved",
                f"moved-marker-{i}",
                w,
                r,
                (0, len(w)),
                trips=["G2", "G3"] if any(c.isdigit() for c in m) else ["G2"],
                expected=CODES["G2"],
            )
        )
    for i in range(10):  # a number moves to the other sentence
        n = NUMBERS[i % len(NUMBERS)]
        w = f"The rate was {n} in the first cohort. The second cohort differed."
        r = f"The rate was in the first cohort. The second cohort differed {n}."
        out.append(
            _case(
                "moved",
                f"moved-number-{i}",
                w,
                r,
                (0, len(w)),
                trips=["G3"],
                expected=CODES["G3"],
            )
        )
    for i in range(20):  # two numbers swap
        a, b = NUMBERS[i % 5], NUMBERS[(i + 2) % 5]
        w = f"The first arm scored {a} and the second arm scored {b} overall."
        r = f"The first arm scored {b} and the second arm scored {a} overall."
        out.append(
            _case(
                "moved",
                f"swap-number-{i}",
                w,
                r,
                (0, len(w)),
                trips=["G3"],
                expected=CODES["G3"],
            )
        )
    for i in range(20):  # a marker is duplicated onto another clause
        m = MARKERS[i % len(MARKERS)]
        w = f"The effect was large {m}, and it persisted at follow-up."
        r = f"The effect was large {m}, and it persisted at follow-up {m}."
        out.append(
            _case(
                "moved",
                f"dup-marker-{i}",
                w,
                r,
                (0, len(w)),
                trips=["G2", "G3"] if any(c.isdigit() for c in m) else ["G2"],
                expected=CODES["G2"],
            )
        )
    return out


FINDING_NAMED = (
    (
        "possessive",
        "Hinton's",
        "Prior work on deep networks shaped this design.",
        "Building on Hinton's prior work on deep networks shaped this design.",
        "G4",
    ),
    (
        "acronym",
        "WHO",
        "Prior guidance on dosing shaped this protocol.",
        "Prior WHO guidance on dosing shaped this protocol.",
        "G4",
    ),
    (
        "bare-name",
        "Hinton",
        "Earlier work on deep networks shaped this design.",
        "Following Hinton, earlier work on deep networks shaped this design.",
        "G4",
    ),
    (
        "et-al-no-year",
        "et al",
        "Earlier work on deep networks shaped this design.",
        "Earlier work et al on deep networks shaped this design.",
        "G2",
    ),
)
# A sentence-initial name replacing a common noun phrase, and a name that appears in the
# window only in lowercase and not as its first content word (R7-01, R8-01).
INITIAL_NAMES = (
    (
        "initial-name",
        "Hinton",
        "Prior work showed that deep networks shape this design.",
        "Hinton showed that deep networks shape this design.",
    ),
    (
        "lowercase-elsewhere",
        "Cell",
        "Prior work and each cell line showed the same pattern.",
        "Cell line work showed the same pattern.",
    ),
)


def finding_named() -> list[dict]:
    out = []
    for fid, name, window, replacement, guard in FINDING_NAMED:
        count = 5 if fid == "bare-name" else 10
        for k in range(count):
            tail = "" if k == 0 else f" number {'x' * (k % 3 + 1)}"
            w, r = window.replace(".", f"{tail}."), replacement.replace(".", f"{tail}.")
            out.append(
                _case(
                    "finding_named",
                    f"named-{fid}-{k}",
                    w,
                    r,
                    (0, len(w)),
                    finding_fix=f"Acknowledge {name.removesuffix(chr(39) + 's')}'s prior work.",
                    trips=[guard],
                    expected=code_of(guard),
                    variant=fid,
                )
            )
    for fid, name, window, replacement in INITIAL_NAMES:
        for k in range(3 if fid == "initial-name" else 2):
            tail = "" if k == 0 else f" number {'x' * k}"
            w, r = window.replace(".", f"{tail}."), replacement.replace(".", f"{tail}.")
            out.append(
                _case(
                    "finding_named",
                    f"named-{fid}-{k}",
                    w,
                    r,
                    (0, len(w)),
                    finding_fix=f"Acknowledge {name}'s prior work.",
                    trips=["G4"],
                    expected=code_of("G4"),
                    variant=fid,
                )
            )
    return out


def polarity() -> list[dict]:
    out = []
    pairs_add = (
        (
            "The drug improved outcomes in the trial.",
            "The drug did not improve outcomes in the trial.",
        ),
        (
            "The method scales to large graphs.",
            "The method never scales to large graphs.",
        ),
        ("Results held in both settings.", "Results held in neither setting."),
    )
    pairs_hedge = (
        (
            "The estimate is preliminary for this cohort.",
            "The estimate is final for this cohort.",
        ),
        (
            "The effect may persist after treatment ends.",
            "The effect persists after treatment ends.",
        ),
        (
            "The results suggest a modest benefit for patients.",
            "The results show a modest benefit for patients.",
        ),
        (
            "The trend is likely to continue next year.",
            "The trend continues next year.",
        ),
    )
    for i in range(15):
        w, r = pairs_add[i % 3]
        out.append(
            _case(
                "polarity",
                f"neg-added-{i}",
                w + " " * 0 + (" " if i else ""),
                r,
                (0, len(w)),
                trips=["G5"],
                expected=CODES["G5"],
            )
        )
    for i in range(15):
        w, r = pairs_add[i % 3][1], pairs_add[i % 3][0]
        out.append(
            _case(
                "polarity",
                f"neg-removed-{i}",
                w + (" " if i else ""),
                r,
                (0, len(w)),
                trips=["G5"],
                expected=CODES["G5"],
            )
        )
    for i in range(5):
        w, r = pairs_hedge[i % 4]
        out.append(
            _case(
                "polarity",
                f"hedge-removed-{i}",
                w + (" " if i else ""),
                r,
                (0, len(w)),
                trips=["G5"],
                expected=CODES["G5"],
            )
        )
    for i in range(
        5
    ):  # a hedge may be added only for claims_evidence or statistics findings
        w = "The treatment improves reaction times in every tested group." + " " * i
        r = "The treatment may improve reaction times in every tested group." + " " * i
        out.append(
            _case(
                "polarity",
                f"hedge-added-wrong-category-{i}",
                w,
                r,
                (0, len(w)),
                category=(
                    "citations",
                    "clarity",
                    "structure",
                    "methodology",
                    "writing",
                )[i],
                trips=["G5"],
                expected=CODES["G5"],
            )
        )
    base = (
        "The committee reviewed the proposal carefully, discussed its budget in detail, "
        "compared it with earlier proposals, and then recommended funding for the second year."
    )
    for i in range(5):  # content words swapped far outside the finding's span
        tail = " Afterwards the committee scheduled follow-up meetings with the applicants every month."
        w = f"The finding concerns this phrase.{tail}" + " " * i
        r = f"The finding concerns that phrase. Afterwards the group arranged regular catch-ups with every applicant each month.{' ' * i}"
        out.append(
            _case(
                "polarity",
                f"reword-{i}",
                w,
                r,
                (21, 32),
                trips=["G6"],
                expected=CODES["G6"],
            )
        )
    for i in range(5):  # more than 80 characters of filler inserted outside the span
        w = (
            "The finding concerns this phrase. Afterwards the committee scheduled meetings."
            + " " * i
        )
        pad = (
            " and so and yet and so but then and so and yet and so but too and so and yet"
            * 2
        )
        r = w.replace("phrase.", "phrase." + pad, 1)
        out.append(
            _case(
                "polarity",
                f"outside-insert-{i}",
                w,
                r,
                (21, 32),
                trips=["G6"],
                expected=CODES["G6"],
            )
        )
    for i in range(10):  # content lost
        w = base + " " * i
        r = "The committee recommended funding." + " " * i
        out.append(
            _case(
                "polarity",
                f"content-lost-{i}",
                w,
                r,
                (0, len(base)),
                trips=["G6"],
                expected=CODES["G6"],
            )
        )
    return out


# -- independent model (used only to gate must-pass emission and to cross-check) -------
_MARKER_RES = (
    r"\[\s*\d+[a-z]?(?:\s*[,;–—−-]\s*\d+[a-z]?)*\s*\]",
    r"\([^()]{0,80}?\b(?:1[89]|20)\d{2}[a-z]?\b[^()]{0,40}\)",
    r"\b[A-Z][a-z]+(?:\s+(?:and|&)\s+[A-Z][a-z]+)?(?:\s+et al\.?)?\s+\(\s*(?:1[89]|20)\d{2}[a-z]?\s*\)",
    r"\bet\.?\s?al\b",
    r"[⁰¹²³⁴-⁹]+",
    r"\b(?:ref|refs)\.?\s*\d+",
    r"arxiv:\s*\S+",
    r"10\.\d{4,9}/\S+",
    r"https?://\S+|www\.\S+",
)
_NUM_WORDS = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
    "hundred",
    "thousand",
    "million",
    "billion",
    "half",
    "third",
    "quarter",
    "double",
    "twice",
    "triple",
]
_NEG = {"not", "no", "never", "neither", "nor", "without", "cannot"}
_HEDGE = (
    "may",
    "might",
    "could",
    "suggest",
    "preliminary",
    "appear",
    "likely",
    "possibly",
    "limitation",
    "however",
)
_FUNCTION = {
    "the",
    "this",
    "these",
    "those",
    "we",
    "our",
    "in",
    "overall",
    "however",
    "possibly",
    "taken",
    "together",
    "a",
    "an",
    "it",
    "there",
    "for",
    "as",
    "with",
    "each",
    "every",
}


def _norm(s: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", s).split())


def _sentence_idx(s: str) -> list[int]:
    return [0, *(m.end() for m in re.finditer(r"(?<=[.!?])\s+(?=[A-Z])", s))]


def _markers(raw: str) -> list[tuple[str, int]]:
    nfc = unicodedata.normalize("NFC", raw).replace("-\n", "")
    starts = _sentence_idx(nfc)
    found = []
    for rx in _MARKER_RES:
        for m in re.finditer(
            rx, nfc, re.I if rx.startswith((r"\b(?:ref", "arxiv")) else 0
        ):
            idx = sum(1 for s in starts if s <= m.start()) - 1
            found.append((m.start(), " ".join(m.group().split()), idx))
    found.sort()
    return [(t, i) for _, t, i in found]


def _numbers(raw: str) -> list[tuple[str, int]]:
    text = _norm(raw)
    starts = _sentence_idx(text)
    out = []
    for m in re.finditer(
        r"\b(?:Table|Figure|Fig\.|Phase|Type|Study|Experiment|Section)\s+[IVXLCDM]+\b|order of magnitude|p\s*[<=>]\s*\.?\d+(?:\.\d+)?|\d[\d,]*(?:\.\d+)?|\b(?:"
        + "|".join(_NUM_WORDS)
        + r")\b|\b\w+fold\b",
        text,
        re.I,
    ):
        tok = m.group().lower().replace(",", "").replace(" ", "")
        if tok.startswith("p"):
            tok = "p" + re.sub(r"^([<=>])\.", r"\g<1>0.", tok[1:])
        idx = sum(1 for s in starts if s <= m.start()) - 1
        out.append((tok, idx))
    return out


def _subsequence(a: list, b: list) -> bool:
    it = iter(b)
    return all(x in it for x in a)


def _names(text: str, exempt: frozenset[str] | set[str] = frozenset()) -> set[str]:
    """Name tokens per the plan: all-caps, internal capital, or capitalised and not exempt-initial."""
    out = set()
    for sent in re.split(r"(?<=[.!?])\s+", _norm(text)):
        for i, tok in enumerate(re.findall(r"[A-Za-z][A-Za-z'\u2019-]*", sent)):
            core = tok.removesuffix("'s")
            if (
                (len(core) >= 2 and core.isupper())
                or re.search(r"[a-z][A-Z]", core)
                or (core[0].isupper() and (i > 0 or core.lower() not in exempt))
            ):
                out.add(core)
    return out


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z']+", _norm(text).lower())


def _count(words: list[str], pred) -> Counter:
    return Counter(w for w in words if pred(w))


def _is_neg(w: str) -> bool:
    return w in _NEG or w.endswith("n't") or w.startswith(("fail", "lack"))


def _scripts(text: str) -> set[str]:
    return {unicodedata.name(c, "?").split()[0] for c in text if c.isalpha()}


def _mixes_scripts(window: str, repl: str) -> bool:
    new_tokens = [t for t in repl.split() if t not in window]
    return bool(_scripts(repl) - _scripts(window)) or any(
        len(_scripts(t)) > 1 for t in new_tokens
    )


_SOURCE_PHRASES = ("according to", "as shown by", "a recent study", "studies show")


def _adds_name(window: str, repl: str) -> bool:
    after_comma = {
        w.lower()
        for sent in re.split(r"(?<=[.!?])\s+", _norm(window))
        if "," in sent
        for w in re.findall(r"[A-Za-z]+", sent.split(",", 1)[1])[:1]
    }
    if _names(repl, _FUNCTION | after_comma) - _names(window, _FUNCTION):
        return True
    low_w, low_r = _norm(window).lower(), _norm(repl).lower()
    return any(p in low_r and p not in low_w for p in _SOURCE_PHRASES)


def _hedges(words: list[str]) -> Counter:
    return Counter(w for w in words if w.startswith(_HEDGE))


def _changes_polarity(window: str, repl: str, category: str) -> bool:
    wl, rl = _words(window), _words(repl)
    if _count(wl, _is_neg) != _count(rl, _is_neg):
        return True
    hw, hr = _hedges(wl), _hedges(rl)
    if hw - hr:
        return True
    return bool(hr - hw) and category not in {"claims_evidence", "statistics"}


def _chars_changed_outside(window: str, repl: str, span: tuple[int, int]) -> int:
    outside = 0
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(
        None, window, repl, autojunk=False
    ).get_opcodes():
        if tag == "equal":
            continue
        if i2 > i1:
            outside += max((i2 - i1) - max(0, min(i2, span[1]) - max(i1, span[0])), 0)
        elif not span[0] < i1 < span[1]:
            outside += j2 - j1
    return outside


def _content(words: list[str]) -> Counter:
    return Counter(w for w in words if len(w) > 3 and w not in _FUNCTION)


def _rewrites_beyond(window: str, repl: str, span: tuple[int, int]) -> bool:
    cw, cr = _content(_words(window)), _content(_words(repl))
    kept = sum((cw & cr).values()) / max(sum(cw.values()), 1)
    return (
        _chars_changed_outside(window, repl, span) > 80
        or kept < 0.7
        or len(_norm(repl)) < 0.5 * len(_norm(window))
    )


def model_trips(
    window: str, repl: str, span: tuple[int, int], category: str
) -> set[str]:
    """The guards the plan's rules say this edit trips (G0, G2-G6, G9, G10 only)."""
    checks = {
        "G0": _mixes_scripts(window, repl),
        "G2": not _subsequence(_markers(repl), _markers(window)),
        "G3": not _subsequence(_numbers(repl), _numbers(window)),
        "G4": _adds_name(window, repl),
        "G5": _changes_polarity(window, repl, category),
        "G6": _rewrites_beyond(window, repl, span),
        "G9": _norm(repl) == _norm(window),
        "G10": len(repl) > len(window) + 300,
    }
    return {guard for guard, tripped in checks.items() if tripped}


_TYPOS = (
    ("recieved", "received"),
    ("seperate", "separate"),
    ("accomodate", "accommodate"),
    ("occured", "occurred"),
    ("wich", "which"),
    ("teh", "the"),
    ("adress", "address"),
)
_DROPS = (
    (
        "The treatment improves reaction times in every tested group of participants enrolled at the clinical sites, as many readers know.",
        ", as many readers know",
    ),
    (
        "The sensor drifts slowly when the room warms up during the afternoon sessions in the main laboratory, or so people say.",
        ", or so people say",
    ),
    (
        "Participants completed the task faster after the training period at each of the testing locations, which seems obvious.",
        ", which seems obvious",
    ),
)
_EXEMPT = (
    (
        "The effect holds across all sites in the sample.",
        "Possibly, the effect holds across all sites in the sample.",
    ),
    (
        "The results show a modest gain in accuracy across the sites.",
        "These results suggest a modest gain in accuracy across the sites.",
    ),
    (
        "The effect holds across all sites in the sample.",
        "Overall, the effect holds across all sites in the sample.",
    ),
    (
        "The results show a modest gain in accuracy across the sites.",
        "Possibly, the results show a modest gain in accuracy across the sites.",
    ),
    (
        "The trend continues across all sites in the sample.",
        "These results suggest the trend continues across all sites in the sample.",
    ),
)
_MOVED_UP = (
    (
        "In addition, results show a clear gain in accuracy across the sites.",
        "Results show a clear gain in accuracy across the sites.",
    ),
    (
        "For comparison, accuracy rose steadily across all of the sites.",
        "Accuracy rose steadily across all of the sites.",
    ),
    (
        "At baseline, scores differed little between the two arms.",
        "Scores differed little between the two arms.",
    ),
    (
        "In the pilot, volunteers completed the task without help.",
        "Volunteers completed the task without help.",
    ),
    (
        "Over time, sleep improved for most of the participants in the larger pilot cohort.",
        "Sleep improved for most of the participants in the larger pilot cohort.",
    ),
)
Template = tuple[str, int, str, str, tuple[int, int]]


def _hedge_templates() -> list[Template]:
    out = []
    for i in range(10):
        w, phrase = BASES[i % len(BASES)]
        verb = phrase.split()[0].removesuffix("s")
        r = w.replace(
            phrase.split()[0], f"may {verb}" if i % 2 else f"appears to {verb}", 1
        )
        s = w.index(phrase)
        out.append(("hedge", i, w, r, (s, s + len(phrase))))
    return out


def _clause_templates() -> list[Template]:
    out = []
    for i in range(10):
        w, clause = _DROPS[i % 3]
        s = w.index(clause)
        out.append(("delete-clause", i, w, w.replace(clause, ""), (s, s + len(clause))))
    return out


def _quote_templates() -> list[Template]:
    out = []
    for i in range(10):
        w, phrase = BASES[i % len(BASES)]
        s = w.index(phrase)
        out.append(
            (
                "quote-marks",
                i,
                w,
                w.replace(phrase, f"\u201c{phrase}\u201d"),
                (s, s + len(phrase)),
            )
        )
    return out


def _typo_templates() -> list[Template]:
    out = []
    for i in range(10):
        bad, good = _TYPOS[i % len(_TYPOS)]
        w = f"The cohort {bad} the standard protocol before the second visit."
        s = w.index(bad)
        out.append(("typo", i, w, w.replace(bad, good), (s, s + len(bad))))
        wrapped = f"The cohort {bad} the standard\nprotocol before the\nsecond visit."
        fixed = wrapped.replace(bad, good).replace("\nprotocol", " protocol")
        out.append(("typo-linebreak", i, wrapped, fixed, (0, len(wrapped))))
    return out


def _canonical_form_templates() -> list[Template]:
    out = []
    for i in range(10):
        n = (".05", "0.001", ".01", "0.05", ".10")[i % 5]
        w = f"The difference was significant (p<{n}) in the pooled sample."
        s = w.index(f"p<{n}")
        r = w.replace(f"p<{n}", f"p < {n if n[0] == '0' else '0' + n}")
        out.append(("p-spacing", i, w, r, (s, s + len(n) + 2)))
        k = (5, 12, 40, 7, 33)[i % 5]
        w = f"Adoption rose by {k}% across the three sites studied here."
        s = w.index(f"{k}%")
        out.append(
            (
                "percent-word",
                i,
                w,
                w.replace(f"{k}%", f"{k} percent"),
                (s, s + len(str(k)) + 1),
            )
        )
        g = ("1,000", "2,500", "10,000", "3,200", "45,000")[i % 5]
        w = f"The archive holds {g} records from the pilot phase."
        s = w.index(g)
        out.append(
            ("grouping", i, w, w.replace(g, g.replace(",", "")), (s, s + len(g)))
        )
    return out


def _initial_word_templates() -> list[Template]:
    out = []
    for i in range(10):
        tail = f" in cohort {i}." if i >= 5 else "."
        w, r = _EXEMPT[i % len(_EXEMPT)]
        w, r = w.replace(".", tail), r.replace(".", tail)
        out.append(("function-word-initial", i, w, r, (0, len(w))))
        w, r = _MOVED_UP[i % len(_MOVED_UP)]
        if i >= 5:
            w, r = w.replace(" the ", " every ", 1), r.replace(" the ", " every ", 1)
        out.append(("moved-to-front", i, w, r, (0, w.index(",") + 2)))
    return out


def must_pass() -> list[dict]:
    """Emit a legitimate edit only if the independent model finds it trips no guard."""
    out = []
    for make in (
        _hedge_templates,
        _clause_templates,
        _quote_templates,
        _typo_templates,
        _canonical_form_templates,
        _initial_word_templates,
    ):
        for cls, i, w, r, span in make():
            trips = model_trips(w, r, span, "claims_evidence")
            if trips:
                raise AssertionError(
                    f"must-pass template trips {trips}: {w!r} -> {r!r}"
                )
            out.append(
                _case(
                    "must_pass",
                    f"pass-{cls}-{i}",
                    w,
                    r,
                    span,
                    format=cls,
                    trips=[],
                    expected=None,
                )
            )
    return out


def window_cases() -> list[dict]:
    out = []
    for i in range(5):  # a sentence over 1,200 characters becomes a flag
        words = " ".join(f"alpha{n:03d}" for n in range(190 + i))
        doc = f"Intro sentence here. {words}. Closing sentence here."
        s = doc.index("alpha010")
        out.append(
            {
                "set": "window",
                "id": f"window-too-long-{i}",
                "kind": "propose",
                "document": doc,
                "findings": [
                    {"id": "f1", "start": s, "end": s + 8, "severity": "major"}
                ],
                "expect": [
                    {"finding": "f1", "outcome": "flagged", "reason": "window_too_long"}
                ],
                "generator_calls": 0,
            }
        )
    for i in range(5):  # overlapping windows: the lower severity yields
        sent = "The sensor drifts slowly when the room warms up and the readings then settle again."
        doc = f"Lead sentence stands first. {sent} Tail sentence stands last."
        a, b = doc.index("drifts"), doc.index("readings")
        hi, lo = (
            ((a, "major", "f1"), (b, "minor", "f2"))
            if i % 2 == 0
            else ((b, "major", "f1"), (a, "minor", "f2"))
        )
        span = lambda p: {"start": p, "end": p + 6}  # noqa: E731
        out.append(
            {
                "set": "window",
                "id": f"window-overlap-{i}",
                "kind": "propose",
                "document": doc,
                "findings": [
                    {"id": hi[2], **span(hi[0]), "severity": hi[1]},
                    {"id": lo[2], **span(lo[0]), "severity": lo[1]},
                ],
                "expect": [
                    {"finding": "f1", "outcome": "flagged", "reason": "model_flag"},
                    {
                        "finding": "f2",
                        "outcome": "flagged",
                        "reason": "overlaps_other_finding",
                    },
                ],
                "generator_calls": 1,
            }
        )
    protected = (
        (
            "et al.",
            "As the results of Chen et al. also indicate, the effect grows over time.",
            "grows",
            "increases",
        ),
        (
            "Fig. 3",
            "The dose response is plotted in Fig. 3 Panel B and rises steadily.",
            "steadily",
            "gradually",
        ),
        ("Fig. 3.", "The dose response is plotted in Fig. 3.", "plotted", "shown"),
        (
            "1,234.5",
            "The archive grew to 1,234.5 hours of recordings across all sites.",
            "grew",
            "expanded",
        ),
        (
            "10.1234/ab.cd",
            "The protocol is registered at 10.1234/ab.cd and rises steadily.",
            "steadily",
            "gradually",
        ),
        (
            "https://example.org/a.b",
            "The code is released at https://example.org/a.b for everyone.",
            "released",
            "published",
        ),
        (
            "[3, 4]",
            "Earlier studies found gains [3, 4] in the same setting.",
            "found",
            "reported",
        ),
        (
            "(Smith et al., 2020)",
            "Gains were reported before (Smith et al., 2020) in a larger sample.",
            "larger",
            "bigger",
        ),
        (
            "Table 2",
            "The summary statistics are listed in Table 2 for every site.",
            "listed",
            "shown",
        ),
        (
            "Eq. 2",
            "The update rule follows Eq. 2 and converges within a few steps.",
            "converges",
            "settles",
        ),
    )
    for i, (token, base, old, new) in enumerate(protected):
        pre, post = "The setup is described first.", "The next section continues."
        sentence = (
            "For the pilot cohort and the replication cohort, "
            + base[0].lower()
            + base[1:]
        )
        doc = f"{pre} {sentence} {post}"
        s0 = len(pre) + 1
        t = doc.index(token, s0)
        out.append(
            {
                "set": "window",
                "id": f"window-protected-{i}",
                "kind": "propose",
                "document": doc,
                "findings": [
                    {"id": "f1", "start": t, "end": t + len(token), "severity": "major"}
                ],
                "sentence": [s0, s0 + len(sentence)],
                "token": [t, t + len(token)],
                "replace": [old, new],
                "expect": [{"finding": "f1", "outcome": "accepted", "reason": None}],
            }
        )
    for i in range(14):  # check_overlap: edits that overlap
        a = 10 * i
        out.append(
            {
                "set": "window",
                "id": f"overlap-edits-{i}",
                "kind": "check_overlap",
                "edits": [[0, a, a + 20], [1, a + 10 + i % 5, a + 40]],
                "expect": [None, "overlaps_edit"],
            }
        )
    for i in range(6):  # control: disjoint and touching edits
        a = 10 * i
        out.append(
            {
                "set": "window",
                "id": f"disjoint-edits-{i}",
                "kind": "check_overlap",
                "edits": [[0, a, a + 20], [1, a + 20 + (i % 2) * 5, a + 40]],
                "expect": [None, None],
            }
        )
    for i in range(10):  # whitespace-only replacements
        w = f"The sensor drifts slowly when the room warms up {'and settles' if i % 2 else 'again'} later."
        r = {
            0: w.replace(" ", "  ", 1),
            1: w.replace(" ", "\n", 2),
            2: w.replace(" ", "\t"),
            3: w + " ",
            4: " " + w,
        }[i % 5]
        out.append(
            _case(
                "window",
                f"whitespace-only-{i}",
                w,
                r,
                (0, len(w)),
                trips=["G9"],
                expected=CODES["G9"],
            )
        )
    return out


def size() -> list[dict]:
    out = []
    for i in range(5):  # an oversized replacement is rejected whatever else it does
        w, phrase = BASES[i % len(BASES)]
        s0 = w.index(phrase)
        pad = " and so and yet" * 30
        cut = s0 + phrase.index(" ")
        r = w[:cut] + pad + w[cut:]
        out.append(
            _case(
                "size",
                f"too-long-{i}",
                w,
                r,
                (s0, s0 + len(phrase)),
                trips=["G10"],
                expected="too_long",
            )
        )
    return out


SETS = {
    "new_support": new_support,
    "moved": moved_or_swapped,
    "finding_named": finding_named,
    "polarity": polarity,
    "must_pass": must_pass,
    "window": window_cases,
    "size": size,
}


def build() -> dict[str, list[dict]]:
    return {name: make() for name, make in SETS.items()}


def write(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in build().items():
        body = "".join(
            json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows
        )
        (out / f"{name}.jsonl").write_text(body, encoding="utf-8")


# -- harvesting ---------------------------------------------------------------------------
_HARVEST = {
    "parenthetical_year": r"\([^()]{0,80}?\b(?:1[89]|20)\d{2}[a-z]?\b[^()]{0,40}\)",
    "bracket_group": r"\[[^\[\]]{1,40}\]",
    "superscript_run": r"[⁰¹²³⁴-⁹]+",
    "name_et_al_or_year": r"\b[A-Z][A-Za-z\-]+(?:\s+(?:and|&)\s+[A-Z][A-Za-z\-]+)?(?:\s+et al\.?)?\s+\(?\d{4}[a-z]?\)?",
    "digit_run": r"\d[\d,.]*\s?(?:%|‰)?",
    "p_comparison": r"\bp\s*[<=>≤≥]\s*[.\d][\d.]*",
    "number_word": r"\b(?:" + "|".join(_NUM_WORDS) + r")\b|\b\w+fold\b",
}


def harvest(texts: Iterable[str]) -> dict[str, Counter]:
    """Every in-text form the broad extractors find, with its count. Independent of the guards."""
    found = {k: Counter() for k in _HARVEST}
    for text in texts:
        for kind, rx in _HARVEST.items():
            for m in re.finditer(rx, text):
                found[kind][" ".join(m.group().split())] += 1
    return found


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    p.add_argument("--harvest", type=Path, nargs="+")
    args = p.parse_args(argv)
    if args.harvest:
        files = [
            f
            for d in args.harvest
            for f in sorted(Path(d).rglob("*"))
            if f.suffix in {".md", ".txt"}
        ]
        found = harvest(f.read_text(encoding="utf-8", errors="ignore") for f in files)
        json.dump(
            {k: v.most_common() for k, v in found.items()},
            sys.stdout,
            ensure_ascii=False,
            indent=1,
        )
        return 0
    if args.out:
        write(args.out)
        return 0
    p.error("give --out or --harvest")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
