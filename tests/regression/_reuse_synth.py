"""Seeded generator for the verbatim text-reuse regression set.

Every document comes with its truth: the spans, attribution class and overlays
the generator itself planted. Nothing here runs the matcher, so a defect in the
matcher cannot leak into an expectation. Only the public types are imported.
"""

from __future__ import annotations

import itertools
import random
import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

from src.core.acquisition.sources import LicenseDeclaration, SourceLicense
from src.services.text_reuse.types import MIN_MATCH_TOKENS, Candidate

SEED = 20261125
M = MIN_MATCH_TOKENS
_LICENCE = SourceLicense(None, LicenseDeclaration.UNDECLARED)
_OWN_NS = uuid.UUID("0b1d4c1e-6f0a-4a7e-9a55-3f3f1d0c2a11")

# Closed vocabulary of pseudo-words: no licensed text, and two disjoint halves so
# a document's filler can never extend a match into a candidate's filler.
_CONS = "bdfghklmnprstvwz"
_SYLLABLES = [c + v for c in _CONS for v in "aeiou"]
VOCAB = [a + b for a in _SYLLABLES for b in _SYLLABLES][::2][:3200]
DOC_FILLER = VOCAB[0::2]
SRC_FILLER = VOCAB[1::2]

_SURNAMES = ("Smith", "Jones", "Garcia", "Chen", "Okafor", "Muller", "Kowalski")
Where = Literal["body", "refs", "appendix"]


@dataclass(frozen=True)
class Expected:
    source_id: str
    doc_span: tuple[int, int]
    src_span: tuple[int, int]
    tokens: int
    attribution: str
    kind: str | None
    normalizations: frozenset[str] = frozenset()
    from_user_upload: bool = False
    declared_author_overlap: bool = False


@dataclass(frozen=True)
class Case:
    name: str
    cls: str
    document: str
    candidates: tuple[Candidate, ...]
    declared_authors: tuple[tuple[str, str], ...]
    expected: tuple[Expected, ...]
    oracle_runs: tuple[int, ...]
    excluded_min: int | None = 0


@dataclass
class Seed:
    words: list[str]
    attribution: str = "unattributed"
    cand: tuple[int, ...] = (0,)
    where: Where = "body"
    expect: bool = True
    doc_body: str | None = None
    src_body: str | None = None
    doc_pre: str = ""
    doc_post: str = ""
    check_kind: bool = True
    normalizations: frozenset[str] = frozenset()
    runs: list[tuple[int, int]] | None = None
    doc_words: list[str] | None = None

    def run_lengths(self) -> list[int]:
        spans = self.runs or [(0, len(self.words))]
        return [b - a for a, b in spans if b - a >= M] * len(self.cand)


@dataclass
class _Text:
    parts: list[str] = field(default_factory=list)
    n: int = 0

    def put(self, s: str) -> tuple[int, int]:
        start = self.n
        self.parts.append(s)
        self.n += len(s)
        return start, self.n

    def text(self) -> str:
        return "".join(self.parts)


def _collapse(s: str) -> str:
    return " ".join(s.split())


def _filler(rng: random.Random, pool: list[str], n: int) -> str:
    words = [pool[rng.randrange(len(pool))] for _ in range(n)]
    for i in range(9, n - 1, 10):
        words[i] += "."
    words[-1] += "."
    return " ".join(words)


def _tok_spans(body: str) -> list[tuple[int, int]]:
    return [m.span() for m in re.finditer(r"\S+", body)]


def _refs(rng: random.Random, n: int, passages: list[str]) -> str:
    slots = {rng.randrange(n) for _ in passages} if passages else set()
    spare = iter(passages)
    lines = []
    for i in range(1, n + 1):
        body = next(spare, None) if (i - 1) in slots else None
        lines.append(f"{i}. {body or _filler(rng, DOC_FILLER, 8)}")
    return "\n\n" + "References\n" + "\n".join(lines) + "\n"


def _build_document(
    rng: random.Random, seeds: list[Seed], refs_n: int
) -> tuple[str, dict[int, tuple[int, int]]]:
    doc = _Text()
    spans: dict[int, tuple[int, int]] = {}
    for i, s in enumerate(seeds):
        if s.where != "body":
            continue
        doc.put(_filler(rng, DOC_FILLER, 15 + rng.randrange(25)) + " ")
        doc.put(s.doc_pre)
        spans[i] = doc.put(s.doc_body or " ".join(s.doc_words or s.words))
        doc.put(s.doc_post + " ")
    doc.put(_filler(rng, DOC_FILLER, 15 + rng.randrange(25)))
    ref_passages = [" ".join(s.words) for s in seeds if s.where == "refs"]
    if refs_n or ref_passages:
        doc.put(_refs(rng, max(refs_n, len(ref_passages)), ref_passages))
    appendix = [i for i, s in enumerate(seeds) if s.where == "appendix"]
    if appendix:
        doc.put("\nAppendix A\n")
        for i in appendix:
            doc.put(_filler(rng, DOC_FILLER, 12) + " ")
            spans[i] = doc.put(seeds[i].doc_body or " ".join(seeds[i].words))
            doc.put(" ")
        doc.put(_filler(rng, DOC_FILLER, 12))
    return doc.text(), spans


def _build_candidates(
    rng: random.Random,
    name: str,
    seeds: list[Seed],
    options: Layout,
) -> tuple[list[Candidate], dict[tuple[int, int], tuple[int, int]]]:
    candidates: list[Candidate] = []
    spans: dict[tuple[int, int], tuple[int, int]] = {}
    for c in range(options.n_cand):
        text = _Text()
        mine = [i for i, s in enumerate(seeds) if c in s.cand]
        rng.shuffle(mine)
        for i in mine:
            text.put(_filler(rng, SRC_FILLER, 15 + rng.randrange(25)) + " ")
            spans[i, c] = text.put(seeds[i].src_body or " ".join(seeds[i].words))
            text.put(" ")
        text.put(_filler(rng, SRC_FILLER, 15 + rng.randrange(25)))
        kw = {"origin": "openalex", "authors": (), **options.cand_kw.get(c, {})}
        sid = (
            str(uuid.uuid5(_OWN_NS, f"{name}/{c}"))
            if kw["origin"] == "own_upload"
            else f"W{c + 1}"
        )
        candidates.append(
            Candidate(
                source_id=sid,
                title="t",
                year=2020,
                doi=None,
                arxiv_id=None,
                licence=_LICENCE,
                text=text.text(),
                text_kind="full_text",
                **kw,
            )
        )
    return candidates, spans


def _expected_matches(
    seeds: list[Seed],
    candidates: list[Candidate],
    doc_spans: dict[int, tuple[int, int]],
    src_spans: dict[tuple[int, int], tuple[int, int]],
    declared: tuple[tuple[str, str], ...],
) -> list[Expected]:
    expected = []
    for i, s in enumerate(seeds):
        if not s.expect:
            continue
        verbatim = _collapse(s.doc_body or " ".join(s.words)) == _collapse(
            s.src_body or " ".join(s.words)
        )
        kind = ("verbatim" if verbatim else "normalized") if s.check_kind else None
        for c, (a, b) in itertools.product(s.cand, s.runs or [(0, len(s.words))]):
            if b - a < M:
                continue
            cand = candidates[c]
            overlap = any(
                x.casefold().startswith(f"{sur}, {ini}")
                for x in cand.authors
                for sur, ini in declared
            )
            expected.append(
                Expected(
                    cand.source_id,
                    _span_of(doc_spans[i], s.doc_body, a, b, s),
                    _span_of(src_spans[i, c], s.src_body, a, b, s),
                    b - a,
                    s.attribution,
                    kind,
                    s.normalizations,
                    cand.origin == "own_upload",
                    overlap,
                )
            )
    return expected


@dataclass(frozen=True)
class Layout:
    n_cand: int = 1
    cand_kw: dict[int, dict] = field(default_factory=dict)
    refs_n: int = 0
    declared: tuple[tuple[str, str], ...] = ()
    excluded_min: int | None = 0


def assemble(
    rng: random.Random, name: str, cls: str, seeds: list[Seed], **layout: Any
) -> Case:
    options = Layout(**layout)
    document, doc_spans = _build_document(rng, seeds, options.refs_n)
    candidates, src_spans = _build_candidates(rng, name, seeds, options)
    return Case(
        name,
        cls,
        document,
        tuple(candidates),
        options.declared,
        tuple(
            _expected_matches(seeds, candidates, doc_spans, src_spans, options.declared)
        ),
        tuple(sorted(n for s in seeds for n in s.run_lengths())),
        options.excluded_min,
    )


def _span_of(
    body_span: tuple[int, int],
    body: str | None,
    a: int,
    b: int,
    seed: Seed,
) -> tuple[int, int]:
    if (a, b) == (0, len(seed.words)):
        return body_span
    toks = _tok_spans(body or " ".join(seed.words))
    return body_span[0] + toks[a][0], body_span[0] + toks[b - 1][1]


def _words(rng: random.Random, n: int) -> list[str]:
    return rng.sample(VOCAB, n)


def _cite(rng: random.Random) -> str:
    sur, year = _SURNAMES[rng.randrange(len(_SURNAMES))], 1990 + rng.randrange(34)
    return rng.choice(
        [f"{sur}, {year}", f"{sur} et al., {year}", f"{sur} & Chen, {year}"]
    )


def exact_cases(rng: random.Random, count: int = 120) -> list[Case]:
    out = []
    for i in range(count):
        n_seeds = i % 3 + 1
        lengths = [15 + rng.randrange(136) for _ in range(n_seeds)]
        pool = _words(rng, sum(lengths))
        seeds, at = [], 0
        for n in lengths:
            seeds.append(Seed(pool[at : at + n]))
            at += n
        out.append(assemble(rng, f"exact-{i:03d}", "exact", seeds))
    return out


def light_edit_cases(rng: random.Random) -> list[Case]:
    out = []
    for kind in ("case", "curly_quotes", "hyphenation", "double_space"):
        for i in range(10):
            n = 20 + rng.randrange(40)
            w = _words(rng, n)
            k = 2 + rng.randrange(n - 4)
            seed = Seed(w)
            if kind == "case":
                seed.doc_body = " ".join(
                    x.upper() if j == k or rng.randrange(4) == 0 else x
                    for j, x in enumerate(w)
                )
            elif kind == "curly_quotes":
                seed.doc_body = " ".join(
                    f"“{x}”" if j == k else x for j, x in enumerate(w)
                )
                seed.src_body = " ".join(
                    f'"{x}"' if j == k else x for j, x in enumerate(w)
                )
                seed.normalizations = frozenset({"quote_folded"})
            elif kind == "hyphenation":
                seed.doc_body = " ".join(
                    x[:2] + "-\n" + x[2:] if j == k else x for j, x in enumerate(w)
                )
                seed.normalizations = frozenset({"linebreak_hyphenation_repaired"})
            else:
                seed.doc_body = "  ".join(w[: k + 1]) + " " + " ".join(w[k + 1 :])
                seed.normalizations = frozenset({"whitespace_collapsed"})
            out.append(assemble(rng, f"light-{kind}-{i}", f"light_{kind}", [seed]))
    return out


def near_miss_cases(rng: random.Random) -> list[Case]:
    out = []
    for delta in (-1, 0, 1, 2):
        for i in range(4):
            seed = Seed(_words(rng, M + delta))
            out.append(assemble(rng, f"near-{delta:+d}-{i}", "near_miss", [seed]))
    return out


def substitution_cases(rng: random.Random) -> list[Case]:
    out = []
    for pos in (3, 6, 9):
        for i in range(3):
            w = _words(rng, 2 * M + 1)
            spare = w.pop()
            doc_w = list(w)
            doc_w[pos] = spare
            runs = [(0, pos), (pos + 1, 2 * M)]
            seed = Seed(w, runs=[r for r in runs if r[1] - r[0] >= M], doc_words=doc_w)
            seed.doc_body = " ".join(doc_w)
            seed.check_kind = False
            case = assemble(rng, f"subst-{pos}-{i}", "substitution", [seed])
            out.append(case)
    return out


def two_candidate_cases(rng: random.Random) -> list[Case]:
    out = []
    for i in range(10):
        w = _words(rng, 20 + rng.randrange(40))
        seeds = [Seed(w, cand=(0, 1))]
        out.append(assemble(rng, f"twocand-{i}", "two_candidates", seeds, n_cand=2))
    return out


def overlapping_seed_cases(rng: random.Random) -> list[Case]:
    out = []
    for i in range(10):
        n = 3 * M + rng.randrange(M)
        out.append(assemble(rng, f"overlap-{i}", "overlapping", [Seed(_words(rng, n))]))
    return out


def reference_list_cases(rng: random.Random) -> list[Case]:
    out = []
    for i in range(10):
        control, copied = _words(rng, 30), _words(rng, 20 + rng.randrange(20))
        seeds = [Seed(control), Seed(copied, where="refs", expect=False)]
        out.append(
            assemble(
                rng, f"reflist-{i}", "reference_list", seeds, excluded_min=len(copied)
            )
        )
    return out


def appendix_cases(rng: random.Random) -> list[Case]:
    out = []
    for i in range(10):
        seeds = [Seed(_words(rng, 20 + rng.randrange(30)), where="appendix")]
        out.append(
            assemble(rng, f"appendix-{i}", "appendix", seeds, refs_n=3, excluded_min=1)
        )
    return out


def _quote_seed(rng: random.Random, form: str, refs: int) -> Seed:
    w = _words(rng, 20 + rng.randrange(30))
    cite = _cite(rng)
    if form == "post":
        return Seed(
            w,
            "quoted_and_cited",
            doc_pre='"',
            doc_post=f'" ({cite}).',
            check_kind=False,
        )
    if form == "pre":
        sur = cite.split(",")[0].split(" ")[0]
        year = cite[-4:]
        return Seed(
            w,
            "quoted_and_cited",
            doc_pre=f'{sur} ({year}) writes: "',
            doc_post='"',
            check_kind=False,
        )
    if form == "numeric":
        return Seed(
            w,
            "quoted_and_cited",
            doc_pre='"',
            doc_post=f'" [{1 + rng.randrange(refs)}].',
            check_kind=False,
        )
    lines = [" ".join(w[j : j + 6]) for j in range(0, len(w), 6)]
    return Seed(
        w,
        "quoted_and_cited",
        doc_pre="\n> ",
        doc_body="\n> ".join(lines),
        doc_post=f" ({cite}).\n",
        check_kind=False,
    )


def quoted_and_cited_cases(rng: random.Random) -> list[Case]:
    out = []
    for form, count in (("post", 12), ("pre", 12), ("numeric", 10), ("blockquote", 6)):
        for i in range(count):
            refs = 4 + rng.randrange(4)
            case = assemble(
                rng,
                f"qc-{form}-{i}",
                "quoted_and_cited",
                [_quote_seed(rng, form, refs)],
                refs_n=refs if form == "numeric" else 0,
                excluded_min=None,
            )
            out.append(case)
    return out


def cited_unquoted_cases(rng: random.Random) -> list[Case]:
    out = []
    for i in range(20):
        w = _words(rng, 20 + rng.randrange(30))
        if i < 10:
            seed = Seed(w, "cited_unquoted", doc_post=f" ({_cite(rng)}).")
            refs = 0
        else:
            refs = 4 + rng.randrange(4)
            seed = Seed(w, "cited_unquoted", doc_post=f" [{1 + rng.randrange(refs)}].")
        out.append(
            assemble(
                rng, f"cu-{i}", "cited_unquoted", [seed], refs_n=refs, excluded_min=None
            )
        )
    return out


def attribution_control_cases(rng: random.Random) -> list[Case]:
    """Added beyond the plan's table: the negatives that stop a constant answer passing."""
    out = []
    for i in range(10):
        seed = Seed(
            _words(rng, 25),
            "quoted_uncited",
            doc_pre='"',
            doc_post='"',
            check_kind=False,
        )
        out.append(assemble(rng, f"quncited-{i}", "quoted_uncited", [seed]))
    for i in range(5):
        w = _words(rng, 25)
        seed = Seed(w, "unattributed", doc_post=" [4].")
        out.append(
            assemble(
                rng,
                f"num-few-refs-{i}",
                "unattributed_numeric",
                [seed],
                refs_n=2,
                excluded_min=None,
            )
        )
    for i in range(5):
        seed = Seed(_words(rng, 25), "unattributed", doc_post=" [4].")
        out.append(assemble(rng, f"num-no-refs-{i}", "unattributed_numeric", [seed]))
    return out


def own_upload_cases(rng: random.Random) -> list[Case]:
    return [
        assemble(
            rng,
            f"own-{i}",
            "own_upload",
            [Seed(_words(rng, 30))],
            cand_kw={0: {"origin": "own_upload"}},
        )
        for i in range(10)
    ]


def declared_author_cases(rng: random.Random) -> list[Case]:
    out = []
    for i in range(10):
        sur = _SURNAMES[i % len(_SURNAMES)]
        out.append(
            assemble(
                rng,
                f"declared-{i}",
                "declared_author",
                [Seed(_words(rng, 30))],
                cand_kw={0: {"authors": (f"{sur}, John",)}},
                declared=((sur.casefold(), "j"),),
            )
        )
    return out


def all_cases(seed: int = SEED) -> list[Case]:
    rng = random.Random(seed)
    cases: list[Case] = []
    for make in (
        exact_cases,
        light_edit_cases,
        near_miss_cases,
        substitution_cases,
        two_candidate_cases,
        overlapping_seed_cases,
        reference_list_cases,
        appendix_cases,
        quoted_and_cited_cases,
        cited_unquoted_cases,
        attribution_control_cases,
        own_upload_cases,
        declared_author_cases,
    ):
        cases.extend(make(rng))
    return cases


def timing_inputs(seed: int = SEED) -> tuple[str, list[Candidate], str]:
    """1,000,000-char document, 20 candidates of 200,000 chars, one planted passage."""
    rng = random.Random(seed)
    passage = " ".join(_words(rng, 40))

    def prose(pool: list[str], chars: int) -> str:
        out = " ".join(rng.choices(pool, k=chars // 4))
        return out[: chars - len(passage) - 1]

    doc = prose(DOC_FILLER, 1_000_000) + " " + passage
    cands = []
    for c in range(20):
        text = prose(SRC_FILLER, 200_000)
        if c == 7:
            text += " " + passage
        cands.append(
            Candidate(
                f"W{c + 1}",
                "openalex",
                "t",
                (),
                2020,
                None,
                None,
                _LICENCE,
                text,
                "full_text",
            )
        )
    return doc, cands, passage
