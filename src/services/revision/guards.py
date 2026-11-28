# ruff: noqa: RUF001  (the guards are about lookalike and typographic characters; the tests must contain them)
"""Deterministic guards on a proposed replacement window.

Each guard compares the replacement R to the original window W and fails on what a
fixed rule can prove is new or lost: citation markers, numbers, named sources,
negations and hedges, text outside the finding's span, markup, and scripts. A claim
written in plain words that none of these forms covers reaches only the verifier.
"""

from __future__ import annotations

import operator
import re
import unicodedata
from bisect import bisect_right
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from difflib import SequenceMatcher
from typing import Any

from src.core.claims.citation_prose import find_unrendered_citation_prose
from src.core.untrusted_text import EXTRA_REMOVAL_PATTERNS, SANITIZE_PATTERNS
from src.services.revision._data import CONFUSABLES, FUNCTION_WORDS

GUARD_ORDER = ("G0", "G2", "G3", "G4", "G5", "G6", "G7", "G8", "G9", "G10")
GUARD_REASONS = {
    "G0": "mixed_script",
    "G1": "overlaps_edit",
    "G2": "new_or_moved_citation",
    "G3": "new_or_moved_number",
    "G4": "new_named_source",
    "G5": "polarity_change",
    "G6": "rewrites_beyond_finding",
    "G7": "markup",
    "G8": "delimiter_echo",
    "G9": "no_change",
    "G10": "too_long",
}
MAX_OUTSIDE_CHANGES = 80
MIN_CONTENT_KEPT = 0.7
MIN_LENGTH_KEPT = 0.5
MAX_GROWTH = 300
HEDGE_ADDING_CATEGORIES = frozenset({"claims_evidence", "statistics"})

_WS = re.compile(r"\s+")
_SENTENCE_END = re.compile(r"[.!?][\"')\]]*(?:\s+|$)|\n\s*\n")
_ABBREVIATIONS = frozenset(
    [
        "al",
        "fig",
        "figs",
        "eq",
        "eqs",
        "ref",
        "refs",
        "vs",
        "cf",
        "dr",
        "mr",
        "mrs",
        "ms",
        "prof",
        "no",
        "approx",
        "sec",
        "tab",
        "vol",
        "pp",
        "p",
        "ca",
        "resp",
        "st",
        "e.g",
        "i.e",
        "etc",
        "inc",
        "ltd",
        "co",
        "corp",
        "jr",
        "sr",
        "univ",
        "dept",
        "jan",
        "feb",
        "mar",
        "apr",
        "jun",
        "jul",
        "aug",
        "sep",
        "sept",
        "oct",
        "nov",
        "dec",
    ]
)
_LOOKBACK = 32
_INITIALS = re.compile(r"(?:[a-z]\.)*[a-z]")
_WORD = re.compile(r"[^\W\d_][\w'’-]*")
# Marks and fillers that are invisible but not Cf or Cc, so strip_invisible-style Cf/Cc stripping misses them.
_HIDDEN_EXTRA = frozenset(
    [0x034F, 0x115F, 0x1160, 0x17B4, 0x17B5, 0x2800, 0x3164, 0xFFA0, *range(0x180B, 0x1810),
     *range(0xFE00, 0xFE10), *range(0xE0100, 0xE01F0)]
)  # fmt: skip
_HIDDEN_CATEGORIES = frozenset({"Cf", "Zl", "Zp", "Cs", "Co"})


def _is_hidden(char: str) -> bool:
    category = unicodedata.category(char)
    return (
        ord(char) in _HIDDEN_EXTRA
        or category in _HIDDEN_CATEGORIES
        or (category == "Cc" and char not in "\t\n\r")
    )


def hidden_chars(text: str) -> Counter[str]:
    """Characters a reader cannot see (or cannot encode) but a model still reads."""
    return Counter(c for c in text if _is_hidden(c))


_APOSTROPHES = str.maketrans(dict.fromkeys("ʼ‘’`´ʹ", "'"))
_SMALL_CAP = re.compile(r"LATIN LETTER SMALL CAPITAL (\w)$")


def _fold_small_capital(char: str) -> str:
    match = _SMALL_CAP.match(unicodedata.name(char, "")) if ord(char) > 0x7F else None
    return match.group(1) if match else char


def norm(text: str) -> str:
    visible = "".join(_fold_small_capital(c) for c in text if not _is_hidden(c))
    folded = unicodedata.normalize("NFKC", visible).translate(_APOSTROPHES)
    return _WS.sub(" ", folded).strip()


def skeleton(token: str) -> str:
    return "".join(CONFUSABLES.get(c, c) for c in token).casefold()


def sentence_starts(text: str) -> list[int]:
    """Offsets where each sentence begins; abbreviations and initials do not end one."""
    starts = [0]
    for match in _SENTENCE_END.finditer(text):
        end = match.end()
        if end >= len(text) or text[end].islower():
            continue
        if not match.group().startswith("\n"):
            before = text[max(0, match.start() - _LOOKBACK) : match.start()].rsplit(
                None, 1
            )
            last = before[-1].lower() if before else ""
            if last in _ABBREVIATIONS or _INITIALS.fullmatch(last):
                continue
            if not (
                text[end].isupper() or text[end] in "\"'([“‘" or text[end].isdigit()
            ):
                continue
        starts.append(end)
    return starts


def sentence_of(starts: Sequence[int], pos: int) -> int:
    return bisect_right(starts, pos) - 1


# ---- G0: scripts -----------------------------------------------------------------------


_LATIN_LIKE = frozenset(
    {"MODIFIER", "SMALL", "CAPITAL", "FEMININE", "MASCULINE", "LATIN"}
)
_HAN_LIKE = frozenset({"CJK", "IDEOGRAPH"})


def _script(char: str) -> str | None:
    """Script of a letter from the first word of its Unicode name; the rest is neutral."""
    if not char.isalpha():
        return None
    head = unicodedata.name(char, "").split(" ", 1)[0]
    if not head:
        return None
    return "LATIN" if head in _LATIN_LIKE else "HAN" if head in _HAN_LIKE else head


def _scripts(text: str) -> set[str]:
    return {s for c in text if (s := _script(c))}


_TOKEN = re.compile(r"\w+")


def _g0_script(window: str, replacement: str) -> bool:
    w = unicodedata.normalize("NFC", window)
    r = unicodedata.normalize("NFC", replacement)
    if _scripts(r) - _scripts(w):
        return False
    known = set(_TOKEN.findall(w))
    return all(len(_scripts(tok)) <= 1 for tok in _TOKEN.findall(r) if tok not in known)


# ---- G2: citation markers ---------------------------------------------------------------

_SUPERSCRIPT_CHARS = "⁰¹²³⁴⁵⁶⁷⁸⁹ᵃᵇᶜᵈᵉᶠᵍʰⁱʲᵏˡᵐⁿᵒᵖʳˢᵗᵘᵛʷˣʸᶻ"
_SUPERSCRIPTS = str.maketrans(
    {c: unicodedata.normalize("NFKC", c) for c in _SUPERSCRIPT_CHARS}
)
_SUP_RUN = re.compile(f"[{_SUPERSCRIPT_CHARS}]+")
_CITE_PATTERNS = (
    re.compile(r"\[\s*\d+[a-z]?(?:\s*[,;–—−-]\s*\d+[a-z]?)*\s*\]"),
    re.compile(r"\([^()]{0,80}?\b(?:1[89]|20)\d{2}[a-z]?\b[^()]{0,40}\)"),
    re.compile(r"\bet\.?\s?al\b", re.IGNORECASE),
    re.compile(r"\brefs?\b\.?\s*\w+", re.IGNORECASE),
    re.compile(r"\[\s*[a-z]{1,3}\s*\]", re.IGNORECASE),
    re.compile(r"\\cite[a-z]*\*?\s*(?:\[[^\]]*\]\s*)*\{[^}]*\}", re.IGNORECASE),
    re.compile(r"\bibid\b\.?|\bop\.?\s*cit\b\.?", re.IGNORECASE),
    re.compile(r"(?<=\w)\*+"),
    re.compile(r"\((?:n\.d\.|in press|ibid\.?|forthcoming)\)", re.IGNORECASE),
    re.compile(r"[†‡§¶]"),
    re.compile(
        r"\b[\w-]+(?:\.[\w-]+)*\.(?:com|org|net|edu|gov|io|ai|co|uk|de|fr|jp|cn|ru|info|dev)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b10\.\d{4,9}/\S+"),
    re.compile(
        r"\barxiv:\s*(?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[a-z]{2})?/\d{7})(?:v\d+)?",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b[a-z][a-z0-9+.-]{1,20}://\S+|\bwww\.\S+|\b(?:doi|mailto|file|data|javascript):\S+",
        re.IGNORECASE,
    ),
)
_NARRATIVE = re.compile(
    r"\b([^\W\d_]\w+(?:\s+(?:and|&)\s+[^\W\d_]\w+)?(?:\s+et\s+al\.?)?)\s*\(\s*(?:1[89]|20)\d{2}[a-z]?\s*\)"
)


def _marker_text(text: str) -> str:
    """Normalized text with superscript runs kept visible (NFKC would turn them into digits)."""
    marked = _SUP_RUN.sub(lambda m: f"⸨{m.group().translate(_SUPERSCRIPTS)}⸩", text)
    return re.sub(r"(?<=\w)-\s(?=\w)", "-", norm(marked))


_MARKER_DRIFT = 0.2


def citation_markers(text: str) -> list[tuple[str, int, float]]:
    """Ordered ``(canonical marker, sentence index, relative place in the sentence)``."""
    body = _marker_text(text)
    starts = sentence_starts(body)
    hits: list[tuple[int, str]] = []
    for pattern in _CITE_PATTERNS:
        hits += [(m.start(), m.group()) for m in pattern.finditer(body)]
    hits += [
        (m.start(), m.group())
        for m in _NARRATIVE.finditer(body)
        if m.group(1)[0].isupper()
    ]
    hits += [(f.start, f.text) for f in find_unrendered_citation_prose(body)]
    hits += [(m.start(), m.group()) for m in re.finditer("⸨[^⸩]+⸩", body)]
    return [
        (_WS.sub("", t).casefold(), *_place(body, starts, p))
        for p, t in sorted(set(hits))
    ]


def _place(body: str, starts: Sequence[int], pos: int) -> tuple[int, float]:
    """Sentence index and how far through the sentence ``pos`` lies (0 to 1)."""
    index = sentence_of(starts, pos)
    end = starts[index + 1] if index + 1 < len(starts) else len(body)
    return index, (pos - starts[index]) / max(1, end - starts[index])


def _same_marker(a: tuple[str, int, float], b: tuple[str, int, float]) -> bool:
    return a[:2] == b[:2] and abs(a[2] - b[2]) <= _MARKER_DRIFT


def _is_subsequence(
    needle: Sequence[Any],
    haystack: Sequence[Any],
    same: Callable[[Any, Any], bool] = operator.eq,
) -> bool:
    it = iter(haystack)
    return all(any(same(item, other) for other in it) for item in needle)


# ---- G3: numbers ------------------------------------------------------------------------

_NUMBER_WORDS = {
    **{w: str(i) for i, w in enumerate(
        ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"])},
    "thirty": "30", "forty": "40", "fifty": "50", "sixty": "60", "seventy": "70", "eighty": "80",
    "ninety": "90", "hundred": "100", "thousand": "1000", "million": "1000000",
    "billion": "1000000000", "half": "0.5", "third": "w:third", "quarter": "0.25",
    "double": "2", "twice": "2", "triple": "3", "trillion": "1000000000000",
}  # fmt: skip
# Quantity words with no single value: only their presence is compared.
_NUMBER_WORDS.update(
    {
        w: f"w:{w}"
        for w in [
            "dozen",
            "dozens",
            "hundreds",
            "thousands",
            "millions",
            "billions",
            "trillions",
            "thrice",
            "doubled",
            "halved",
            "tripled",
            "quadrupled",
            "doubles",
            "triples",
            "quadruples",
            "doubling",
            "halving",
            "tripling",
            "trebled",
            "multiplied",
            "trebles",
            "multiplies",
            "quadruple",
            "quintuple",
            "thirds",
            "quarters",
            "halves",
            "first",
            "second",
            "tenth",
            "ninth",
            "eighth",
            "seventh",
            "sixth",
            "fifth",
            "fourth",
        ]
    }
)
_ROMAN = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
_LABELLED_ROMAN = re.compile(
    r"\b(?:Table|Figure|Fig\.|Phase|Type|Study|Experiment|Section)\s+([IVXLCDM]+)\b"
)
_P_VALUE = r"p\s*[<=>≤≥]\s*\.?\d+(?:\.\d+)?(?:e-?\d+)?"
_NUMERIC = re.compile(
    rf"(?P<p>{_P_VALUE})"
    r"|(?P<num>(?<!\d)(?:\d+(?:[, ]\d{3})*(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?(?!\d))"
    r"|(?P<fold>\b[^\W\d_]{2,}fold\b)"
    r"|(?P<oom>order of magnitude)"
    r"|\b(?P<word>(?:%s))\b" % "|".join(sorted(_NUMBER_WORDS, key=len, reverse=True)),
    re.IGNORECASE,
)


def _canonical_number(raw: str) -> str:
    cleaned = re.sub(r"[,\s]", "", raw)
    if "e" in cleaned.lower():
        return cleaned.lower()  # formatting an exponent could build an enormous string
    try:
        return format(Decimal(cleaned).normalize(), "f")
    except ArithmeticError:
        return cleaned


def _roman_value(roman: str) -> int | None:
    total = 0
    for i, ch in enumerate(roman):
        value = _ROMAN[ch]
        total += (
            -value if i + 1 < len(roman) and _ROMAN[roman[i + 1]] > value else value
        )
    return total if roman == _to_roman(total) else None


def _to_roman(n: int) -> str:
    out = ""
    for value, sym in ((1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"),
                       (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")):  # fmt: skip
        while n >= value:
            out += sym
            n -= value
    return out


_UNIT_ALIASES = {
    **{u: u for u in ["mg", "g", "kg", "ug", "µg", "μg", "ng", "pg", "ml", "l", "dl", "mm", "cm", "m", "km", "nm", "µm", "μm", "s", "ms", "min", "h", "hr", "hz", "khz", "mhz", "ghz", "mol", "mmol", "µmol", "μmol", "nmol", "pa", "kpa", "mpa", "db", "kb", "mb", "gb", "tb", "bp", "°c", "°f"]},
    "gram": "g", "grams": "g", "kilogram": "kg", "kilograms": "kg", "milligram": "mg",
    "milligrams": "mg", "microgram": "µg", "micrograms": "µg", "mcg": "µg", "liter": "l",
    "liters": "l", "litre": "l", "litres": "l", "milliliter": "ml", "milliliters": "ml",
    "millilitre": "ml", "millilitres": "ml", "meter": "m", "meters": "m", "metre": "m",
    "metres": "m", "kilometer": "km", "kilometers": "km", "centimeter": "cm",
    "centimeters": "cm", "millimeter": "mm", "millimeters": "mm", "second": "s",
    "seconds": "s", "minute": "min", "minutes": "min", "hour": "h", "hours": "h",
    "day": "day", "days": "day", "week": "week", "weeks": "week", "month": "month",
    "months": "month", "year": "year", "years": "year", "celsius": "°c",
    "fahrenheit": "°f", "kelvin": "k", "degrees": "deg", "percent": "%",
}  # fmt: skip
_UNIT_TOKEN = re.compile(r"\s?(?:(%|‰)|(per cent)\b|([A-Za-zµμ°]+(?:/[A-Za-zµμ]+)?)\b)")
_PER_UNIT = re.compile(r"\s+per\s+([A-Za-zµμ]+)\b")


def _unit_after(body: str, pos: int) -> str:
    """The unit a number carries, as ``|unit``, or nothing: 5 mg and 5 g differ."""
    match = _UNIT_TOKEN.match(body, pos)
    if match is None:
        return ""
    if match.group(1) or match.group(2):
        return "|%"
    parts = match.group(3).casefold().split("/")
    unit = _UNIT_ALIASES.get(parts[0])
    if unit is None:
        return ""
    if len(parts) == 2 and parts[1] in _UNIT_ALIASES:
        unit += "/" + _UNIT_ALIASES[parts[1]]
    elif (per := _PER_UNIT.match(body, match.end())) and (
        denominator := _UNIT_ALIASES.get(per.group(1).casefold())
    ):
        unit += "/" + denominator
    return "|" + ("%" if unit == "%" else unit)


def numeric_tokens(text: str) -> list[tuple[str, int]]:
    """Ordered ``(canonical value, sentence index)`` pairs; units are not numbers."""
    body = norm(text)
    starts = sentence_starts(body)
    found: list[tuple[int, str]] = []
    for m in _NUMERIC.finditer(body):
        if m.group("p"):
            value = "p" + re.sub(r"\s+", "", m.group("p").lower()[1:])
            value = re.sub(r"(?<=[<=>≤≥])\.", "0.", value)
        elif m.group("num"):
            value = _canonical_number(m.group("num")) + _unit_after(body, m.end())
        elif m.group("fold"):
            prefix = m.group("fold").lower().removesuffix("fold")
            value = _NUMBER_WORDS.get(prefix, f"w:{prefix}")
        elif m.group("oom"):
            value = "oom"
        else:
            value = _NUMBER_WORDS[m.group("word").lower()] + _unit_after(body, m.end())
        found.append((m.start(), value))
    found.extend(
        (m.start(1), str(n))
        for m in _LABELLED_ROMAN.finditer(body)
        if (n := _roman_value(m.group(1))) is not None
    )
    return [(v, sentence_of(starts, p)) for p, v in sorted(found)]


_RANGE = re.compile(
    r"\bfrom\s+(?P<a>\d[\d.,]*)[^.;\d]{0,20}?\s+to\s+(?P<b>\d[\d.,]*)"
    r"|\bbetween\s+(?P<c>\d[\d.,]*)[^.;\d]{0,20}?\s+and\s+(?P<d>\d[\d.,]*)"
    r"|(?<![\d.])(?P<e>\d[\d.,]*)\s*[–—-]\s*(?P<f>\d[\d.,]*)"
)


def _g3_numbers(window: str, replacement: str) -> bool:
    if not _is_subsequence(numeric_tokens(replacement), numeric_tokens(window)):
        return False
    shown = {v.split("|")[0] for v, _ in numeric_tokens(replacement)}
    for m in _RANGE.finditer(norm(window)):
        ends = [m[k] for k in "abcdef" if m[k]]
        present = [_canonical_number(e.rstrip(".,")) in shown for e in ends]
        if any(present) and not all(present):
            return False  # one end of a range dropped: the author's result changed
    return True


# ---- G4: named sources ------------------------------------------------------------------

_SOURCE_PHRASES = tuple(
    re.compile(rf"\b{phrase}\b")
    for phrase in (
        "according to",
        "as shown by",
        "a recent study",
        "studies show",
        "et al",
    )
)


def _first_words_after_comma(sentence: str) -> set[str]:
    words = [w.casefold() for w in _WORD.findall(sentence)]
    out = set(words[:1])
    if "," in sentence:
        out |= {w.casefold() for w in _WORD.findall(sentence.split(",", 1)[1])[:1]}
    return out


def _name_tokens(text: str, exempt_initials: set[str] | None = None) -> set[str]:
    body = norm(text)
    starts = sentence_starts(body)
    names: set[str] = set()
    for m in _WORD.finditer(body):
        token = re.sub(r"['’]s$", "", m.group().strip("'’-"))
        if len(token) < 2:
            continue
        initial = (
            body[starts[sentence_of(starts, m.start())] : m.start()].strip(" \"'([“‘")
            == ""
        )
        letters = [c for c in token if c.isalpha()]
        all_caps = len(letters) >= 2 and all(c.isupper() for c in letters)
        internal_cap = (
            token[0].isalpha() and any(c.isupper() for c in token[1:]) and not all_caps
        )
        capitalized = token[0].isupper() and not all_caps and not internal_cap
        if all_caps or internal_cap or (capitalized and not initial):
            names.add(skeleton(token))
        elif capitalized and initial:
            folded = token.casefold()
            if folded in FUNCTION_WORDS or (
                exempt_initials and folded in exempt_initials
            ):
                continue
            names.add(skeleton(token))
    return names


def _g4_names(window: str, replacement: str) -> bool:
    w, r = norm(window), norm(replacement)
    bounds = sentence_starts(w)
    exempt = set().union(
        *(
            _first_words_after_comma(w[a:b])
            for a, b in zip(bounds, [*bounds[1:], len(w)], strict=True)
        )
    )
    if _name_tokens(r, exempt) - _name_tokens(w):
        return False
    lw, lr = w.casefold(), r.casefold()
    return not any(len(p.findall(lr)) > len(p.findall(lw)) for p in _SOURCE_PHRASES)


# ---- G5: polarity -----------------------------------------------------------------------

_BARE_CONTRACTION = "(?:don|doesn|didn|isn|aren|wasn|weren|hasn|haven|hadn|won|wouldn|shouldn|couldn|can|mustn|needn)t"
_NEGATION = re.compile(
    r"\b(?:not|no|never|neither|nor|without|none|nothing|nobody|hardly|barely|scarcely|rarely|seldom"
    r"|unable|unlikely|insignificant|nonsignificant|non-significant|ineffective|impossible|contrary to"
    rf"|{_BARE_CONTRACTION}|fail\w*|lack\w*)\b|n't\b",
    re.IGNORECASE,
)
_NOT_FORM = re.compile(rf"n't$|^{_BARE_CONTRACTION}$")
_HEDGE = re.compile(
    r"\b(?:may|might|could|suggest\w*|preliminary|appear\w*|likely|possibly|limitation\w*|however)\b",
    re.IGNORECASE,
)


_BOOSTER = re.compile(
    r"\b(?:always|universally|invariably|proven|proves|proving|prove|definitively|definitive"
    r"|undoubtedly|certainly|conclusively|unquestionably|causes|caused|causing|causal|causally"
    r"|guarantees|guaranteed|guarantee|clearly|definitely|reliably|surely|demonstrably"
    r"|consistently|undeniably|obviously|evidently|plainly|indisputably|unmistakably"
    r"|in all cases|without exception)\b",
    re.IGNORECASE,
)


def _counts(pattern: re.Pattern[str], text: str) -> Counter[str]:
    body = re.sub(r"\bcannot\b", "can not", norm(text), flags=re.IGNORECASE)
    return Counter(
        "not" if _NOT_FORM.search(m.group().casefold()) else m.group().casefold()
        for m in pattern.finditer(body)
    )


def _g5_polarity(window: str, replacement: str, category: str) -> bool:
    if _counts(_NEGATION, window) != _counts(_NEGATION, replacement):
        return False
    if _counts(_BOOSTER, replacement) - _counts(_BOOSTER, window):
        return False
    w_h, r_h = _counts(_HEDGE, window), _counts(_HEDGE, replacement)
    if w_h - r_h:
        return False
    return not (r_h - w_h) or category in HEDGE_ADDING_CATEGORIES


# ---- G6: preservation -------------------------------------------------------------------


def _content_words(text: str) -> Counter[str]:
    return Counter(
        w.casefold()
        for w in _WORD.findall(text)
        if len(w) > 2 and w.casefold() not in FUNCTION_WORDS
    )


def _g6_preservation(window: str, replacement: str, span: tuple[int, int]) -> bool:
    outside = 0
    for tag, i1, i2, j1, j2 in SequenceMatcher(
        None, window, replacement, autojunk=False
    ).get_opcodes():
        if tag == "equal":
            continue
        if i1 == i2:
            outside += (j2 - j1) if not span[0] <= i1 <= span[1] else 0
        else:
            deleted = max(0, min(i2, span[0]) - i1) + max(0, i2 - max(i1, span[1]))
            outside += max(deleted, j2 - j1) if deleted else 0
    if outside > MAX_OUTSIDE_CHANGES:
        return False
    w_words = _content_words(window[: span[0]] + " " + window[span[1] :])
    r_words = _content_words(replacement)
    kept = sum((w_words & r_words).values())
    total = sum(w_words.values())
    if total and kept / total < MIN_CONTENT_KEPT:
        return False
    return len(replacement) >= MIN_LENGTH_KEPT * len(window)


# ---- G7: markup -------------------------------------------------------------------------

_MARKUP = tuple(re.compile(p, re.IGNORECASE) for p in SANITIZE_PATTERNS)


def _removed(text: str) -> Counter[str]:
    """What the sanitizer (and invisible-character stripping) would remove from ``text``."""
    body = norm(text)
    out: Counter[str] = Counter()
    for pattern in (*_MARKUP, *EXTRA_REMOVAL_PATTERNS):
        out.update(m.group() for m in pattern.finditer(body))
    out.update(hidden_chars(text))
    return out


# ---- entry points -----------------------------------------------------------------------


@dataclass(frozen=True)
class GuardResult:
    first_failure: str | None
    per_guard: dict[str, bool]


@dataclass(frozen=True)
class Edit:
    finding_index: int
    start: int
    end: int
    replacement: str


def check_edit(
    window: str,
    replacement: str,
    *,
    finding_span: tuple[int, int],
    category: str,  # the reviewer role that wrote the finding, e.g. "claims_evidence"
    delimiter: str,
) -> GuardResult:
    """Run G0 and G2-G10; the first failing guard in order supplies the reason code."""
    if len(replacement) > len(window) + MAX_GROWTH:
        # Nothing else is worth computing (or worth the CPU) for an oversized reply.
        return GuardResult(
            GUARD_REASONS["G10"], {**dict.fromkeys(GUARD_ORDER, True), "G10": False}
        )
    nw, nr = norm(window), norm(replacement)
    verdicts = {
        "G0": _g0_script(window, replacement),
        "G2": _is_subsequence(
            citation_markers(replacement), citation_markers(window), _same_marker
        ),
        "G3": _g3_numbers(window, replacement),
        "G4": _g4_names(window, replacement),
        "G5": _g5_polarity(window, replacement, category),
        "G6": _g6_preservation(window, replacement, finding_span),
        "G7": not (_removed(replacement) - _removed(window)),
        "G8": delimiter not in replacement,
        "G9": nr != nw,
        "G10": True,  # an oversized reply returned above
    }
    failed = next((g for g in GUARD_ORDER if not verdicts[g]), None)
    return GuardResult(GUARD_REASONS[failed] if failed else None, verdicts)


def check_overlap(edits: Sequence[Edit]) -> list[str | None]:
    """G1: an edit overlapping an earlier accepted one is rejected."""
    accepted: list[Edit] = []
    reasons: list[str | None] = []
    for edit in edits:
        if any(
            (edit.start < other.end and other.start < edit.end)
            or edit.start == other.start
            for other in accepted
        ):
            reasons.append(GUARD_REASONS["G1"])
        else:
            accepted.append(edit)
            reasons.append(None)
    return reasons
