"""Conservative structure diagnostics must never masquerade as lyric alignment."""

from __future__ import annotations

from dataclasses import replace

import pytest
from cover_preflight import build_report

from schema import SongParameters

HEADER = """X:1
T:
M:4/4
L:1/32
Q:1/4=90
V: Vocal clef=treble name="Vocal Melody"
V: Ins clef=treble name="Ins Melody"
K:C
"""
PARAMS = SongParameters("pop", "", "full", 123, None, None, "test", lyrics_supplied=True)


def score(*labels: str) -> str:
    return HEADER + "".join(f"% {label}\nV: Vocal\nC8D8E8F8|\nV: Ins\nz32|\n" for label in labels)


def report(abc: str, lyrics: str) -> dict:
    return build_report(abc, lyrics, PARAMS, [])


def codes(result: dict) -> set[str]:
    return {warning["code"] for warning in result["warnings"]}


def test_section_match_never_claims_lyrics_or_pronunciation_verified() -> None:
    result = report(score("verse", "chorus"), "[Verse]\nHello world\n[Chorus]\nStay with me")
    assert result["section_comparison"] == "match"
    assert result["status"] == "needs_review"
    assert result["word_alignment"] == result["pronunciation"] == "not_checked"
    assert result["lyric_sections"][0]["words"] == 2
    assert result["scope"] == "section_structure_only"


def test_repeated_sections_are_not_deduplicated() -> None:
    result = report(score("verse", "chorus", "chorus"), "[Verse]\nHello\n[Chorus]\nStay")
    assert result["section_comparison"] == "mismatch"
    assert "section_order_mismatch" in codes(result)
    assert result["score_vocal_order"] == ["verse", "chorus", "chorus"]


def test_section_order_matters_even_when_counts_match() -> None:
    assert report(score("chorus", "verse"), "[Verse]\nHello\n[Chorus]\nStay")["section_comparison"] == "mismatch"


@pytest.mark.parametrize("label", ["Verse 1", "VERSE_2", "verse-3"])
def test_numbered_and_case_varied_tags_are_recognized(label: str) -> None:
    assert report(score("verse"), f"[{label}]\nHello")["section_comparison"] == "match"


@pytest.mark.parametrize("lyrics", ["Hello without tags", "Hello\n[Verse]\nMore words", "[Verse - whisper]\nHello"])
def test_missing_or_decorated_tags_stay_unknown(lyrics: str) -> None:
    result = report(score("verse"), lyrics)
    assert result["section_comparison"] == "unknown"
    assert codes(result)


def test_unknown_score_comment_does_not_get_silently_ignored() -> None:
    result = report(score("verse") + "% unfamiliar section\n", "[Verse]\nHello")
    assert result["section_comparison"] == "unknown"
    assert result["unrecognized_score_comments"] == ["unfamiliar section"]


def test_notes_before_first_section_make_comparison_unknown() -> None:
    abc = HEADER + "V: Vocal\nC32|\n" + score("verse").removeprefix(HEADER)
    assert report(abc, "[Verse]\nHello")["section_comparison"] == "unknown"


def test_comments_in_header_are_not_section_boundaries() -> None:
    abc = score("verse").replace("T:\n", "T:\n% chorus\n")
    assert report(abc, "[Verse]\nHello")["score_vocal_order"] == ["verse"]


def test_instrumental_section_is_not_assigned_sung_lyrics() -> None:
    abc = HEADER + "% intro\nV: Vocal\nz32|\nV: Ins\nC32|\n" + score("verse").removeprefix(HEADER)
    result = report(abc, "[Intro]\n\n[Verse]\nHello")
    assert result["section_comparison"] == "match"
    assert result["score_sections"][0]["has_vocal_notes"] is False
    assert result["score_vocal_order"] == ["verse"]


def test_score_without_sung_notes_cannot_match() -> None:
    result = report(score("verse").replace("C8D8E8F8|", "z32|"), "[Verse]\nHello")
    assert result["section_comparison"] == "unknown"


def test_unlabeled_score_is_unknown_not_an_error() -> None:
    result = report(HEADER + "V: Vocal\nC32|\nV: Ins\nz32|\n", "[Verse]\nHello")
    assert result["section_comparison"] == "unknown"
    assert "ambiguous_score_structure" in codes(result)


def test_inline_comment_text_is_not_parsed_as_vocal_notes() -> None:
    abc = HEADER + "% intro\nV: Vocal\nz32| % A C D E\nV: Ins\nC32|\n"
    assert report(abc, "[Intro]\nHello")["score_vocal_order"] == []


def test_report_records_requested_guidance_without_inventing_effective_default() -> None:
    result = report(score("verse"), "[Verse]\nHello")
    assert result["cfg_scale"] is None
    assert result["cfg_scale_source"] == "pipeline_default"
    p = replace(PARAMS, cfg_scale=1.2, lyrics_supplied=False)
    result = build_report(score("verse"), "[Verse]\nHello", p, ["check held notes"])
    assert result["cfg_scale"] == 1.2
    assert result["cfg_scale_source"] == "request"
    assert result["lyrics_source"] == "transcribed"
    assert result["transcription_warnings"] == ["check held notes"]
    assert "transcription_warnings" in codes(result)
