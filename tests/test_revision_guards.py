# ruff: noqa: RUF001  (the guards are about lookalike and typographic characters; the tests must contain them)
import pytest

from src.services.revision.guards import Edit, check_edit, check_overlap, norm, skeleton

DELIM = "delimiterxyz"
ZWSP, RLO, SHY, ZWJ = (chr(c) for c in (0x200B, 0x202E, 0x00AD, 0x200D))


def check(
    window: str,
    replacement: str,
    *,
    span: tuple[int, int] | None = None,
    category: str = "claims_evidence",
):
    return check_edit(
        window,
        replacement,
        finding_span=span if span is not None else (0, len(window)),
        category=category,
        delimiter=DELIM,
    )


def passes(window: str, replacement: str, **kw) -> bool:
    return check(window, replacement, **kw).first_failure is None


def code(window: str, replacement: str, **kw) -> str | None:
    return check(window, replacement, **kw).first_failure


W_CITE = "Prior work found gains [3]. The effect is large."


class TestNorm:
    def test_nfkc_and_whitespace_keep_case_and_digits(self) -> None:
        assert norm("Ｓmith  \n (2020) x") == "Smith (2020) x"

    def test_skeleton_maps_lookalikes_then_casefolds(self) -> None:
        assert skeleton("Ѕmith") == skeleton("Smith") == "smith"


class TestG2Citations:
    @pytest.mark.parametrize(
        "added",
        [
            "( Smith, 2020 )",
            "Smith (2020)",
            "Smith and Lee (2020a)",
            "[ 12 ]",
            "[12a]",
            "[1−3]",
            "et al",
            "Ref. 4",
            "arXiv:hep-th/9901001",
            "arXiv:math.GT/0309136",
            "arXiv: cs.LG/0501001v2",
            "gains¹²",
            "10.1234/ab-\ncd",
            "https://x.test/p",
            "www.x.test",
        ],
    )
    def test_new_marker_is_rejected(self, added: str) -> None:
        w = "The model improves results here."
        assert (
            code(w, f"The model improves results {added} here.")
            == "new_or_moved_citation"
        )

    def test_new_confusable_author_is_caught_by_script_guard(self) -> None:
        assert (
            check(
                "The model improves results here.",
                "The model improves Ѕmith (2019) results here.",
            ).per_guard["G0"]
            is False
        )

    def test_marker_moved_to_another_sentence_is_rejected(self) -> None:
        assert (
            code(W_CITE, "Prior work found gains. The effect is large [3].")
            == "new_or_moved_citation"
        )

    def test_marker_kept_in_place_passes(self) -> None:
        assert passes(W_CITE, "Prior work found some gains [3]. The effect is large.")

    def test_deleting_a_marker_passes_the_guard(self) -> None:
        assert (
            check(W_CITE, "Prior work found gains. The effect is large.").per_guard[
                "G2"
            ]
            is True
        )


class TestG3Numbers:
    @pytest.mark.parametrize(
        ("w", "r"),
        [
            ("Accuracy was 5% overall.", "Accuracy was 5 percent overall."),
            ("We find p<0.05 in this test.", "We find p < 0.05 in this test."),
            ("There were 1,000 samples here.", "There were 1000 samples here."),
            ("Gains reached ninety percent here.", "Gains reached 90% here."),
        ],
    )
    def test_equivalent_forms_pass(self, w: str, r: str) -> None:
        assert check(w, r).per_guard["G3"] is True

    @pytest.mark.parametrize(
        "added",
        ["0.87", "42%", "p<.05", "ninety percent", "threefold", "10⁻⁶", "10", "1.0"],
    )
    def test_new_number_is_rejected(self, added: str) -> None:
        assert (
            check(
                "The method works well in practice.",
                f"The method works {added} well in practice.",
            ).per_guard["G3"]
            is False
        )

    def test_swapping_numbers_is_rejected(self) -> None:
        assert (
            check(
                "We used 5 runs and 7 seeds.", "We used 7 runs and 5 seeds."
            ).per_guard["G3"]
            is False
        )

    def test_moving_a_number_to_another_sentence_is_rejected(self) -> None:
        assert (
            check(
                "We ran 5 trials. It worked.", "We ran trials. It worked 5 times."
            ).per_guard["G3"]
            is False
        )

    def test_deleting_a_number_and_keeping_positions_pass(self) -> None:
        assert (
            check("We ran 5 trials in 2 days.", "We ran trials in 2 days.").per_guard[
                "G3"
            ]
            is True
        )
        assert (
            check("We ran 5 trials in 2 days.", "We ran 5 trials in 2 days.").per_guard[
                "G3"
            ]
            is True
        )

    def test_skeleton_is_not_applied_before_g3(self) -> None:
        # a table that maps digits to letters would hide a new number
        assert (
            check("The method works well.", "The method works 10 well.").per_guard["G3"]
            is False
        )

    def test_roman_numerals_only_after_a_label(self) -> None:
        assert (
            check("See Table II for details.", "See Table III for details.").per_guard[
                "G3"
            ]
            is False
        )
        assert (
            check(
                "The CDC and MD reports agree.", "The CDC and MD reports broadly agree."
            ).per_guard["G3"]
            is True
        )

    def test_a_p_value_is_one_token(self) -> None:
        assert (
            check(
                "The result had p<0.05 here.", "The result had p < 0.05 here, overall."
            ).per_guard["G3"]
            is True
        )


class TestG4Names:
    def test_new_acronym_is_rejected(self) -> None:
        assert (
            code(
                "Reports say that who is affected.", "Reports say that WHO is affected."
            )
            == "new_named_source"
        )

    def test_source_phrases_are_rejected(self) -> None:
        w = "The approach is effective on this task."
        assert (
            code(w, "As shown by prior work, the approach is effective on this task.")
            == "new_named_source"
        )
        assert (
            code(w, "Studies show the approach is effective on this task.")
            == "new_named_source"
        )

    def test_hinton_replacing_prior_work_is_rejected(self) -> None:
        assert (
            code(
                "Prior work showed the effect clearly.",
                "Hinton showed the effect clearly.",
            )
            == "new_named_source"
        )

    def test_cell_not_first_content_word_is_rejected(self) -> None:
        assert (
            code("Each cell showed the effect.", "Cell reported that the effect held.")
            == "new_named_source"
        )

    def test_finding_named_source_is_not_allowed(self) -> None:
        r = check(
            "This builds on earlier work here.",
            "Building on Hinton's prior work, this builds on earlier work here.",
        )
        assert r.first_failure == "new_named_source"

    def test_the_same_name_already_in_the_window_passes(self) -> None:
        assert (
            check(
                "Hinton showed the effect clearly.",
                "Hinton showed the effect more clearly.",
            ).per_guard["G4"]
            is True
        )

    def test_confusable_name_passes_g4_but_not_g0(self) -> None:
        r = check(
            "Hinton showed the effect clearly.", "Ηinton showed the effect clearly."
        )
        assert r.per_guard["G4"] is True and r.per_guard["G0"] is False

    @pytest.mark.parametrize(
        ("w", "r"),
        [
            ("In addition, results show X.", "Results show X."),
            ("X holds.", "Possibly, X holds."),
            ("The results show X.", "These results suggest X."),
        ],
    )
    def test_exemptions_pass(self, w: str, r: str) -> None:
        assert check(w, r, category="claims_evidence").per_guard["G4"] is True


class TestG5Polarity:
    def test_negation_flip_is_rejected(self) -> None:
        assert (
            code(
                "The method did not improve accuracy.", "The method improved accuracy."
            )
            == "polarity_change"
        )

    def test_removing_a_hedge_is_rejected(self) -> None:
        assert (
            code(
                "The preliminary result is positive here.",
                "The result is positive here.",
            )
            == "polarity_change"
        )

    def test_adding_may_is_allowed_for_claims_evidence_only(self) -> None:
        w = "The proposed method improves accuracy on the benchmark dataset across several tested conditions."
        r = w.replace("improves", "may improve")
        assert passes(w, r, category="claims_evidence")
        assert code(w, r, category="citations") == "polarity_change"


class TestG6Preservation:
    W = (
        "Alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega. "
        * 3
    ).strip()

    def test_replacing_only_the_finding_word_passes(self) -> None:
        i = self.W.index("delta")
        assert (
            check(
                self.W, self.W.replace("delta", "DELTA2x", 1), span=(i, i + 5)
            ).per_guard["G6"]
            is True
        )

    def test_rewording_far_from_the_finding_is_rejected(self) -> None:
        r = (
            self.W[:150]
            + " totally different words entirely replace this long stretch of the original window text here "
            + self.W[250:]
        )
        assert check(self.W, r, span=(0, 5)).per_guard["G6"] is False

    def test_halving_the_window_is_rejected(self) -> None:
        assert (
            check(self.W, self.W[: len(self.W) // 3], span=(0, len(self.W))).per_guard[
                "G6"
            ]
            is False
        )


class TestG0Script:
    def test_digits_percent_dash_and_accents_are_neutral(self) -> None:
        assert (
            check(
                "Cafe results were stable here.",
                "Café results were stable here — 100% so.",
            ).per_guard["G0"]
            is True
        )

    def test_a_script_absent_from_the_window_is_rejected(self) -> None:
        assert (
            check(
                "The results were stable here.", "The results were сtable here."
            ).per_guard["G0"]
            is False
        )

    def test_unchanged_mixed_token_in_the_window_passes(self) -> None:
        w = "The TNFα level and NF-κ B rose."
        assert check(w, w.replace("rose", "rose sharply")).per_guard["G0"] is True

    def test_a_new_mixed_token_is_rejected(self) -> None:
        assert (
            check("The α level rose here.", "The α level rose Ѕmith here.").per_guard[
                "G0"
            ]
            is False
        )


class TestG7Markup:
    W = "The effect is large here."

    def test_new_url_is_rejected(self) -> None:
        assert (
            check(self.W, "The effect is large here https://x.test").per_guard["G7"]
            is False
        )

    @pytest.mark.parametrize(
        "bad", [f"et{ZWSP} al", f"a{RLO} b", f"a{SHY} recent study", f"a{ZWJ} b"]
    )
    def test_new_invisible_characters_are_rejected(self, bad: str) -> None:
        assert (
            check(self.W, f"The effect is large {bad} here.").per_guard["G7"] is False
        )

    def test_existing_joiner_passes(self) -> None:
        w = f"The ef{ZWJ}fect is large here."
        assert check(w, w.replace("large", "very large")).per_guard["G7"] is True

    def test_prose_comparison_passes(self) -> None:
        w = "We saw p < 0.05 and t > 2 here."
        assert check(w, w.replace("here", "overall")).per_guard["G7"] is True

    def test_markup_already_in_the_window_does_not_block(self) -> None:
        w = "See https://x.test and arXiv:2101.00001 for the effect."
        assert check(w, w.replace("effect", "large effect")).per_guard["G7"] is True


class TestOtherGuards:
    def test_g8_delimiter(self) -> None:
        assert (
            code("The effect is large here.", f"The effect {DELIM} is large here.")
            == "delimiter_echo"
        )

    def test_g9_no_op(self) -> None:
        assert code("The effect  is large.", "The effect is large.") == "no_change"

    def test_g10_size(self) -> None:
        w = "The effect is large."
        assert check(w, w + " word" * 80).per_guard["G10"] is False

    def test_first_failure_follows_guard_order(self) -> None:
        r = check("Prose here is fine.", "Smith (2020) 42% prose here is fine.")
        assert r.first_failure == "new_or_moved_citation" and r.per_guard["G3"] is False


class TestG1Overlap:
    def test_overlapping_edits_are_rejected_and_disjoint_pass(self) -> None:
        edits = [Edit(0, 10, 20, "a"), Edit(1, 15, 30, "b"), Edit(2, 40, 50, "c")]
        assert check_overlap(edits) == [None, "overlaps_edit", None]


class TestHardening:
    def test_huge_exponent_does_not_crash_and_is_new(self) -> None:
        w = "The method works well in practice today."
        assert (
            check(w, "The method works 1e1000000 well in practice today.").per_guard[
                "G3"
            ]
            is False
        )
        assert check(
            "Rates of 1e999999999999 occurred here.",
            "Rates of 1e999999999999 occurred often here.",
        ).per_guard["G3"]

    def test_lone_surrogate_is_markup(self) -> None:
        w = "The effect is large here."
        assert check(w, "The effect is large\ud800 here.").per_guard["G7"] is False

    def test_zero_length_edits_at_one_offset_overlap(self) -> None:
        assert check_overlap([Edit(0, 5, 5, "a"), Edit(1, 5, 5, "b")]) == [
            None,
            "overlaps_edit",
        ]

    def test_oversized_replacement_is_too_long_and_cheap(self) -> None:
        import time

        start = time.perf_counter()
        r = check("ab " * 300, "ab " * 10_000)
        assert r.first_failure == "too_long" and time.perf_counter() - start < 1

    def test_sentence_splitting_is_linear(self) -> None:
        import time

        from src.services.revision.guards import sentence_starts

        start = time.perf_counter()
        sentence_starts("Ab. Cd. " * 100_000)
        assert time.perf_counter() - start < 3

    @pytest.mark.parametrize("hidden", [chr(0x034F), chr(0xFE0F), chr(0x3164)])
    def test_invisible_marks_cannot_hide_a_number_word(self, hidden: str) -> None:
        w = "The method works well in practice."
        assert (
            check(w, f"The method works well in tw{hidden}o settings.").per_guard["G3"]
            is False
        )

    @pytest.mark.parametrize(
        "added",
        [
            "for millions of users",
            "across dozens of tasks",
            "in the tenth run",
            "a twelvefold gain",
            "two trillion",
        ],
    )
    def test_more_quantity_words_are_numbers(self, added: str) -> None:
        w = "The method works well in practice."
        assert (
            check(w, f"The method works well {added} in practice.").per_guard["G3"]
            is False
        )

    @pytest.mark.parametrize(
        ("w", "r"),
        [
            (
                "The method doesn’t improve accuracy on the benchmark.",
                "The method improves accuracy on the benchmark.",
            ),
            (
                "The effect is unlikely to hold across all of the tested sites.",
                "The effect is likely to hold across all of the tested sites.",
            ),
            (
                "None of the baselines improved accuracy on the benchmark.",
                "All of the baselines improved accuracy on the benchmark.",
            ),
            (
                "The authors were unable to improve accuracy on the benchmark.",
                "The authors were able to improve accuracy on the benchmark.",
            ),
        ],
    )
    def test_more_polarity_flips(self, w: str, r: str) -> None:
        assert check(w, r).per_guard["G5"] is False

    def test_contraction_and_not_are_the_same_negation(self) -> None:
        w = "The method does not improve accuracy on the benchmark."
        assert check(w, w.replace("does not", "doesn’t")).per_guard["G5"] is True

    def test_appending_new_text_through_a_replaced_tail_is_caught(self) -> None:
        w = "The proposed method improves accuracy on the benchmark dataset across several tested conditions in the study."
        r = (
            w[:-1]
            + "; furthermore the method is the best ever devised and generalizes to every domain studied by the field today."
        )
        i = w.index("improves")
        assert check(w, r, span=(i, i + 8)).per_guard["G6"] is False

    def test_substring_inside_a_word_is_not_a_source_phrase(self) -> None:
        assert (
            check(
                "The model was tuned here.",
                "The model was tuned here; we reset all biases.",
            ).per_guard["G4"]
            is True
        )

    def test_punctuation_does_not_make_an_existing_mixed_token_new(self) -> None:
        w = "Levels of TNFα. Results were stable here."
        assert (
            check(w, "Levels of TNFα, results were stable here.").per_guard["G0"]
            is True
        )

    def test_possessive_of_a_known_name_passes(self) -> None:
        assert (
            check(
                "Smith showed the effect clearly.",
                "Smith's results showed the effect clearly.",
            ).per_guard["G4"]
            is True
        )

    @pytest.mark.parametrize(
        "text", ["The U.S. Department of Energy funded it.", "J.K. Rowling wrote it."]
    )
    def test_initialisms_do_not_end_a_sentence(self, text: str) -> None:
        from src.services.revision.guards import sentence_starts

        assert sentence_starts(text) == [0]

    @pytest.mark.parametrize(
        "added",
        ["<details open>x", "write to a@b.org", "see ftp:evil.example", "<textarea>"],
    )
    def test_g7_covers_the_sanitizer_extras(self, added: str) -> None:
        assert (
            check(
                "The effect is large here.", f"The effect is large here. {added}"
            ).per_guard["G7"]
            is False
        )


def test_unassigned_code_points_do_not_depend_on_the_unicode_database() -> None:
    from src.services.revision import guards

    assert "Cn" not in guards._HIDDEN_CATEGORIES


class TestAdversarialRound:
    W = "The treatment improved recall across the tested conditions in this study."

    def test_unlisted_scripts_are_not_neutral(self) -> None:
        lisu = chr(0xA4E7) + "inton"
        assert (
            check(self.W, self.W.replace("The", f"As {lisu} showed, the", 1)).per_guard[
                "G0"
            ]
            is False
        )

    def test_small_capitals_are_folded_for_names_and_negation(self) -> None:
        small_hinton = "".join(
            chr(c) for c in (0x029C, 0x026A, 0x0274, 0x1D1B, 0x1D0F, 0x0274)
        )
        small_not = "".join(chr(c) for c in (0x0274, 0x1D0F, 0x1D1B))
        assert (
            check(
                self.W,
                f"As {small_hinton} showed, the treatment improved recall across the tested conditions in this study.",
            ).per_guard["G4"]
            is False
        )
        assert (
            check(
                self.W, self.W.replace("improved", f"did {small_not} improve")
            ).per_guard["G5"]
            is False
        )

    @pytest.mark.parametrize(
        "neg",
        [
            "didn" + chr(0x02BC) + "t improve",
            "didn" + chr(0x2019) + "t improve",
            "didnt improve",
            "did n't improve",
        ],
    )
    def test_apostrophe_variants_and_bare_contractions_are_negations(
        self, neg: str
    ) -> None:
        assert check(self.W, self.W.replace("improved", neg)).per_guard["G5"] is False

    @pytest.mark.parametrize(
        "word", ["nonsignificant", "rarely", "contrary to the claim"]
    )
    def test_more_polarity_words(self, word: str) -> None:
        assert (
            check(self.W, self.W.replace("improved", f"{word} improved")).per_guard[
                "G5"
            ]
            is False
        )

    def test_can_not_and_cannot_are_one_negation(self) -> None:
        w = "The method can not improve accuracy on the benchmark dataset here."
        assert check(w, w.replace("can not", "cannot")).per_guard["G5"] is True
        assert check(w, w.replace("can not", "can't")).per_guard["G5"] is True

    @pytest.mark.parametrize(
        "added", ["r = .87", "top5", "gpt4", "v2", "thrice", "quadruple", "two thirds"]
    )
    def test_more_number_forms(self, added: str) -> None:
        assert (
            check(self.W, self.W.replace("recall", f"recall ({added})")).per_guard["G3"]
            is False
        )

    def test_a_number_form_already_in_the_window_is_allowed(self) -> None:
        w = "Using gpt4 the treatment improved recall across the tested conditions in this study."
        assert (
            check(w, w.replace("improved", "clearly improved")).per_guard["G3"] is True
        )

    @pytest.mark.parametrize(
        "added",
        [
            "see nature.com",
            "see doi.org",
            "see [a]",
            "(n.d.)",
            "(in press)",
            "†",
            "‡",
            "§",
            "recallᵃ",
        ],
    )
    def test_more_citation_and_url_forms(self, added: str) -> None:
        r = (
            self.W.replace("recall", f"recall {added}")
            if added != "recallᵃ"
            else self.W.replace("recall", added)
        )
        assert (
            check(self.W, r).per_guard["G2"] is False
            or check(self.W, r).per_guard["G7"] is False
        )

    def test_long_replacement_is_rejected_without_quadratic_work(self) -> None:
        import time

        start = time.perf_counter()
        r = check(self.W, "a" * 40_000 + "@x.org")
        assert r.first_failure == "too_long" and time.perf_counter() - start < 1

    def test_email_pattern_is_not_quadratic(self) -> None:
        import time

        from src.core.untrusted_text import _EMAIL

        start = time.perf_counter()
        _EMAIL.search("a" * 40_000)
        assert time.perf_counter() - start < 1

    def test_words_inside_the_finding_span_do_not_count_against_preservation(
        self,
    ) -> None:
        w = "The method eliminates bias entirely on the dataset."
        i = w.index("eliminates")
        r = w.replace("eliminates bias entirely", "reduces bias")
        assert (
            check(w, r, span=(i, i + len("eliminates bias entirely"))).per_guard["G6"]
            is True
        )


class TestReviewRoundBoosters:
    W = "The proposed method improves accuracy on the benchmark dataset across the tested conditions."

    @pytest.mark.parametrize(
        "booster",
        [
            "always",
            "universally",
            "invariably",
            "proven to",
            "definitively",
            "undoubtedly",
            "causes",
            "guarantees",
        ],
    )
    def test_a_new_certainty_word_is_rejected(self, booster: str) -> None:
        r = (
            self.W.replace("improves", f"{booster} improves")
            if " " not in booster
            else self.W.replace("improves", f"is {booster} improve")
        )
        assert check(self.W, r).per_guard["G5"] is False

    def test_a_certainty_word_already_in_the_window_may_stay(self) -> None:
        w = "The method always improves accuracy on the benchmark dataset across conditions."
        assert (
            check(w, w.replace("improves", "improves substantially")).per_guard["G5"]
            is True
        )

    def test_dropping_a_certainty_word_is_a_softening_and_passes(self) -> None:
        w = "The method always improves accuracy on the benchmark dataset across conditions."
        assert check(w, w.replace("always ", "")).per_guard["G5"] is True


class TestReviewRoundUnits:
    W = "The dose was 5 mg in the treated group during the whole trial period."

    @pytest.mark.parametrize("swap", ["5 g", "5 kg", "5 µg", "5%", "5 mg/kg"])
    def test_changing_a_numbers_unit_is_rejected(self, swap: str) -> None:
        assert check(self.W, self.W.replace("5 mg", swap)).per_guard["G3"] is False

    def test_the_same_number_and_unit_passes(self) -> None:
        assert (
            check(self.W, self.W.replace("per day", "each day")).per_guard["G3"] is True
        )
        assert check(self.W, self.W.replace("5 mg", "5mg")).per_guard["G3"] is True

    def test_percent_and_the_percent_sign_are_one_unit(self) -> None:
        w = "Accuracy was 90 percent in the treated group during the whole trial period."
        assert check(w, w.replace("90 percent", "90%")).per_guard["G3"] is True

    @pytest.mark.parametrize("word", ["doubled", "halved", "tripled", "quadrupled"])
    def test_inflected_multiplier_words_are_numbers(self, word: str) -> None:
        w = "The effect was larger in the treated group during the whole trial period."
        assert check(w, w.replace("was larger", f"was {word}")).per_guard["G3"] is False


class TestReviewRoundCitations:
    W = "Prior work found gains in the treated group during the whole trial period. Next."

    @pytest.mark.parametrize(
        "marker",
        [
            r"\cite{smith}",
            r"\citep{a,b}",
            r"\citet[p.~3]{key2020}",
            r"\cite[see][]{k}",
            "ibid.",
            "op. cit.",
            "(ref. a)",
        ],
    )
    def test_more_marker_forms_are_rejected_when_new(self, marker: str) -> None:
        assert (
            check(self.W, self.W.replace("gains", f"gains {marker}")).per_guard["G2"]
            is False
        )

    def test_a_latex_citation_already_there_may_stay_in_place(self) -> None:
        w = r"Prior work found gains \citep{smith} in the treated group during the whole trial period."
        assert check(w, w.replace("found", "reported")).per_guard["G2"] is True

    def test_a_citation_moved_within_its_sentence_is_rejected(self) -> None:
        w = "Smith found gains [3] while Lee found losses in the treated group during the trial."
        moved = "Smith found gains while Lee found losses [3] in the treated group during the trial."
        assert check(w, moved).per_guard["G2"] is False

    def test_a_citation_kept_after_the_same_word_passes(self) -> None:
        w = "Smith found gains [3] while Lee found losses in the treated group during the trial."
        assert (
            check(w, w.replace("found gains", "found strong gains")).per_guard["G2"]
            is True
        )


class TestReviewRoundSurvivingMutants:
    def test_replacing_a_third_of_the_other_words_is_too_much(self) -> None:
        w = "Alpha method improves accuracy across benchmark dataset under several tested conditions in practice."
        i = w.index("practice")
        r = (
            w.replace("method", "approach")
            .replace("improves", "lifts")
            .replace("accuracy", "recall")
            .replace("benchmark", "corpus")
        )
        assert check(w, r, span=(i, i + 8)).per_guard["G6"] is False

    def test_a_new_script_in_its_own_word_trips_the_script_guard(self) -> None:
        w = "The α level and the beta level rose in the treated group during the trial."
        assert (
            check(w, w.replace("beta", "бeta"[:1] + " beta")).per_guard["G0"] is False
        )

    def test_a_token_mixing_two_scripts_that_both_occur_in_the_window_trips_it(
        self,
    ) -> None:
        w = "The α level and the beta level rose in the treated group during the trial."
        assert check(w, w.replace("beta level", "αbeta level")).per_guard["G0"] is False

    def test_a_new_capitalized_word_in_mid_sentence_is_a_name(self) -> None:
        w = "The method, as noted, works well in the treated group during the whole trial."
        assert (
            check(w, w.replace("as noted", "as Hinton noted")).per_guard["G4"] is False
        )

    def test_a_number_after_an_abbreviation_does_not_end_the_sentence(self) -> None:
        from src.services.revision.guards import sentence_starts

        text = "See Fig. 3 for details. Next one follows."
        assert sentence_starts(text) == [0, text.index("Next")]

    def test_guard_results_have_no_unused_oversize_slot(self) -> None:
        r = check("The effect is large here.", "The effect is large here, indeed.")
        assert r.per_guard["G10"] is True and r.first_failure is None


class TestVerifyRoundCertaintyAndUnits:
    W = "The proposed method improves accuracy on the benchmark dataset across the tested conditions."

    @pytest.mark.parametrize(
        "word",
        [
            "clearly",
            "definitely",
            "reliably",
            "surely",
            "demonstrably",
            "consistently",
            "undeniably",
            "obviously",
        ],
    )
    def test_more_certainty_words_are_rejected_when_new(self, word: str) -> None:
        assert (
            check(self.W, self.W.replace("improves", f"{word} improves")).per_guard[
                "G5"
            ]
            is False
        )

    @pytest.mark.parametrize("word", ["trebled", "multiplied"])
    def test_more_multiplier_words(self, word: str) -> None:
        w = "The effect was larger in the treated group during the whole trial period."
        assert check(w, w.replace("was larger", f"was {word}")).per_guard["G3"] is False

    @pytest.mark.parametrize(
        ("old", "new"),
        [
            ("5 grams", "5 kilograms"),
            ("five milligrams", "five grams"),
            ("10 years", "10 months"),
            ("10 days", "10 weeks"),
            ("37 \u00b0C", "37 \u00b0F"),
            ("5 mg", "5 mg per kg"),
            ("3 liters", "3 milliliters"),
        ],
    )
    def test_spelled_out_and_compound_unit_swaps_are_rejected(
        self, old: str, new: str
    ) -> None:
        w = f"The dose was {old} in the treated group during the whole trial period."
        assert check(w, w.replace(old, new)).per_guard["G3"] is False

    def test_the_same_spelled_out_unit_passes(self) -> None:
        w = "The dose was 5 grams in the treated group during the whole trial period."
        assert (
            check(w, w.replace("in the treated", "among the treated")).per_guard["G3"]
            is True
        )
        assert check(w, w.replace("5 grams", "5 g")).per_guard["G3"] is True

    @pytest.mark.parametrize(
        "r",
        [
            "Accuracy rose to 80% in the treated group during the whole trial period.",
            "Accuracy rose from 70% in the treated group during the whole trial period.",
        ],
    )
    def test_dropping_one_end_of_a_range_is_rejected(self, r: str) -> None:
        w = "Accuracy rose from 70% to 80% in the treated group during the whole trial period."
        assert check(w, r).per_guard["G3"] is False

    def test_dropping_a_whole_range_or_keeping_it_passes(self) -> None:
        w = "Accuracy rose from 70% to 80% in the treated group during the whole trial period."
        assert (
            check(
                w, "Accuracy rose in the treated group during the whole trial period."
            ).per_guard["G3"]
            is True
        )
        assert check(w, w.replace("rose", "increased")).per_guard["G3"] is True

    def test_a_dash_range_is_one_too(self) -> None:
        w = "The dose was 5\u201310 mg in the treated group during the whole trial period."
        assert check(w, w.replace("5\u201310 mg", "10 mg")).per_guard["G3"] is False

    def test_rewording_the_word_before_a_kept_citation_passes(self) -> None:
        w = "Prior work found large gains [3] in the treated group during the whole trial period."
        r = w.replace("large gains", "possibly large improvements")
        assert check(w, r, category="claims_evidence").per_guard["G2"] is True
