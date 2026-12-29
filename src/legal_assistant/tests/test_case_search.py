"""Tests for case-level parsing and TF-IDF similarity search."""

from pathlib import Path

import pytest

from legal_assistant.core.exceptions import CaseSearchError
from legal_assistant.services.case_search import (
    CaseIndex,
    CaseSearchService,
    parse_cases_from_text,
)

SAMPLE = """Case 1: State vs. Molla (2013)
Court: International Crimes Tribunal
Case Number: ICT-BD-2
Date: February 5, 2013
Facts: A leader was charged with crimes against humanity and genocide.
Legal Issues: Genocide and war crimes.
Judgment: Convicted and sentenced to life imprisonment.

Case 2: State vs. Rahim (2015)
Court: Speedy Trial Tribunal
Case Number: STT-15-1
Date: March 2, 2015
Facts: The accused was involved in a murder during the liberation war.
Legal Issues: Murder and genocide.
Judgment: Acquitted for lack of evidence.

Case 3: State vs. Molla (2016)
Court: High Court Division
Case Number: CR-3
Date: April 4, 2016
Facts: Appeal against the earlier conviction.
Legal Issues: Double jeopardy.
Judgment: Conviction upheld.
"""


def _parse(text: str = SAMPLE) -> list:
    return parse_cases_from_text(text, "test.pdf")


class TestParseCases:
    def test_parses_fields_and_content(self):
        cases = _parse()
        assert len(cases) == 3

        first = cases[0]
        assert first.number == 1
        assert first.title == "State vs. Molla (2013)"
        assert first.court == "International Crimes Tribunal"
        assert first.case_number == "ICT-BD-2"
        assert first.date == "February 5, 2013"
        assert "Facts:" in first.content
        assert first.content.startswith("Court:")
        assert first.text.startswith("Case 1:")
        assert "genocide" in first.search_text

    def test_skips_duplicate_case_numbers(self):
        text = SAMPLE + "\nCase 1: Duplicate heading\nFacts: should be dropped.\n"
        cases = _parse(text)
        assert len(cases) == 3
        assert all(case.number != 1 for case in cases[1:])

    def test_removes_retry_artifact(self):
        text = SAMPLE.replace("genocide", "genocide RetryMMContinueEdit")
        cases = _parse(text)
        assert all("RetryMMContinueEdit" not in case.text for case in cases)

    def test_removes_inline_case_artifact(self):
        text = "Intro see Case 9: Fake Court: Hidden\nmore text\n\n" + SAMPLE
        cases = _parse(text)
        assert all("Fake" not in case.text and "Hidden" not in case.text for case in cases)

    def test_raises_without_cases(self):
        with pytest.raises(CaseSearchError):
            _parse("Just some prose with no case headings.")

    def test_search_text_includes_title(self):
        cases = _parse()
        assert "Molla" in cases[0].search_text
        assert "Molla" in cases[2].search_text


class TestCaseSearch:
    def test_search_ranks_matching_case_first(self):
        index = CaseIndex.from_text(SAMPLE, "test.pdf")
        results = index.search("genocide", 2)
        assert len(results) == 2
        assert results[0][0].number == 1
        assert results[0][1] > 0

    def test_search_matches_title_terms(self):
        index = CaseIndex.from_text(SAMPLE, "test.pdf")
        results = index.search("Molla", 1)
        assert results[0][0].number in (1, 3)

    def test_search_returns_empty_for_unknown_terms(self):
        index = CaseIndex.from_text(SAMPLE, "test.pdf")
        assert index.search("zzzznotawordzzzz", 5) == []

    def test_search_respects_top_k(self):
        index = CaseIndex.from_text(SAMPLE, "test.pdf")
        assert len(index.search("genocide", 2)) == 2

    def test_search_rejects_empty_query(self):
        index = CaseIndex.from_text(SAMPLE, "test.pdf")
        with pytest.raises(CaseSearchError):
            index.search("   ", 3)

    def test_result_metadata(self):
        service = CaseSearchService.from_text(SAMPLE, "test.pdf")
        result = service.find_similar_cases("genocide", 1)[0]
        assert result.metadata["title"] == "State vs. Molla (2013)"
        assert "Facts:" in result.case_text
        assert result.metadata["case_number"] == 1
        assert result.metadata["court"] == "International Crimes Tribunal"


class TestCaseSearchService:
    def test_missing_pdf_leaves_service_uninitialized(self):
        service = CaseSearchService(case_pdf_name="does_not_exist.pdf")
        service.initialize()
        assert service.is_initialized is False
        assert service.case_count == 0
        with pytest.raises(CaseSearchError):
            service.find_similar_cases("genocide")

    def test_save_and_load_index(self, tmp_path: Path):
        service = CaseSearchService.from_text(SAMPLE, "test.pdf")
        path = tmp_path / "case_index.pkl"
        service.save_index(path)

        loader = CaseSearchService()
        loader.load_index(path)
        assert loader.is_initialized is True
        assert loader.case_count == 3

        results = loader.find_similar_cases("genocide", 1)
        assert results[0].metadata["case_number"] == 1
        assert "Facts:" in results[0].case_text
