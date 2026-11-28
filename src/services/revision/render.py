"""Plain-text tracked-changes view of a proposed revision.

The original text is escaped first, so a paper cannot forge a change marker, a flag
section or the banner. The view is a fixed template around that escaped text.
"""

from __future__ import annotations

import re

from src.services.revision.apply import apply_edits
from src.services.revision.core import Outcome, RevisionResult

BANNER = "==== cerebro-revision v1 ===="
_MARKERS = re.compile(r"[\[\]{}⟦⟧]|====")
FOOTER = (
    "Proposed changes only; your file is unchanged. Fixed rules reject a change that adds or "
    "moves a citation marker ([n], (Author, year), Author (year), \\cite commands, et al., "
    "ibid., DOIs, arXiv ids, URLs), adds a number, changes the unit of a number (among the "
    "listed units), drops one end of a number range, adds a listed multiplier or certainty "
    "word, flips a listed negation or removes a listed hedge, adds a capitalized or all-capital "
    "source name or a listed source phrase, or rewrites text outside the finding's sentence. "
    "They do not catch a lowercase or unlisted source name, an unlisted unit or certainty word, "
    "an antonym or other wording that changes the meaning; a model check (same model family) "
    "reviews those and can be misled by text in your paper. Claims that need support are "
    "listed for you; none was added."
)
_REASON_WORDS = {
    "mixed_script": "uses characters from a script not in your text",
    "overlaps_edit": "overlaps another proposed change",
    "new_or_moved_citation": "adds or moves a citation marker",
    "new_or_moved_number": "adds or moves a number, or changes its unit",
    "new_named_source": "adds a named source",
    "polarity_change": "changes a negation or hedge, or adds a certainty word",
    "rewrites_beyond_finding": "rewrites more than the finding requires",
    "markup": "adds a link or markup",
    "delimiter_echo": "echoes an internal marker",
    "no_change": "changes nothing",
    "too_long": "is much longer than the original",
    "verifier_revise": "was not approved by the model check",
    "repeated_replacement": "was proposed again after the model check rejected it",
    "model_flag": "needs something only you can supply",
    "window_too_long": "sits in a sentence too long to revise safely",
    "overlaps_other_finding": "overlaps a higher-priority finding or text a similarity check flagged",
    "similarity_flag": "matches an outside source",
    "generation_failed": "could not be revised automatically",
    "not_attempted_time_limit": "was not attempted before the time limit",
    "call_too_large": "was too large to revise automatically",
    "finding_cap": "was beyond the limit on findings revised in one request",
}


def _escape(text: str) -> str:
    return _MARKERS.sub(lambda m: m.group() * 2, text)


def _one_line(text: str) -> str:
    return _escape(" ".join(text.split()))


def render_tracked(original: str, result: RevisionResult) -> str:
    by_index = {e.finding_index: e for e in result.edits}
    body, pos = [], 0
    for edit in sorted(result.edits, key=lambda e: e.start):
        body.append(_escape(original[pos : edit.start]))
        body.append(
            f"[-{_escape(original[edit.start : edit.end])}-]"
            f"{{+{_escape(edit.replacement)}+}}⟦F-{edit.finding_index + 1}⟧"
        )
        pos = edit.end
    body.append(_escape(original[pos:]))
    flags = []
    for item in result.items:
        if item.outcome is Outcome.ACCEPTED and item.index in by_index:
            continue
        reason = _REASON_WORDS.get(item.reason or "", item.reason or "")
        lines = [
            f"F-{item.index + 1}: {reason}",
            f'  quote: "{_one_line(original[item.start : item.end])}"',
        ]
        if item.note:
            who = (
                "note"
                if item.reason == "similarity_flag"
                else "note written by the model from your document"
            )
            lines.append(f"  {who}: {_one_line(item.note)}")
        flags.append("\n".join(lines))
    return "\n".join(
        [
            BANNER,
            "Proposed changes to your paper, shown as [-old-]{+new+}⟦F-n⟧. Model-assisted and uncalibrated.",
            "==== document ====",
            "".join(body),
            "==== author flags ====",
            "\n".join(flags) or "(none)",
            "==== end ====",
            FOOTER,
        ]
    )


def render_revised(original: str, result: RevisionResult) -> str:
    return apply_edits(original, result.edits)
