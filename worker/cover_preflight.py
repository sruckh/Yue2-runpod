"""Advisory cover structure checks, not musical or phonetic alignment.

Recognize only explicit native section comments and lyric tags. An ambiguous
structure stays unknown; even a match says nothing about syllables or singing.
This module uses no model, changes no input, and runs before audio generation.
"""

from __future__ import annotations

import re
from typing import Any

import abc_score

from schema import SongParameters

_SECTION = re.compile(
    r"(intro|verse|pre[ -]?chorus|chorus|bridge|interlude|instrumental|solo|outro)"
    r"(?:[ _-]*\d+)?",
    re.IGNORECASE,
)
_TAG = re.compile(r"\[([^\[\]]+)\]")


def _section_name(label: str) -> str | None:
    """Normalize only known labels; do not guess from free-form annotations."""
    match = _SECTION.fullmatch(label.strip())
    if match is None:
        return None
    return re.sub(r"[ -]", "", match.group(1).lower())


def _lyric_sections(lyrics: str) -> tuple[list[dict[str, Any]], bool]:
    sections: list[dict[str, Any]] = []
    unsectioned = False
    for line in lyrics.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        tag = _TAG.fullmatch(stripped)
        if tag:
            label = tag.group(1)
            sections.append({"label": label, "section": _section_name(label), "lines": 0, "words": 0})
        elif sections:
            sections[-1]["lines"] += 1
            sections[-1]["words"] += len(stripped.split())
        else:
            unsectioned = True
    return sections, unsectioned


def _score_sections(abc: str) -> tuple[list[dict[str, Any]], list[str], bool]:
    sections: list[dict[str, Any]] = []
    unknown_comments: list[str] = []
    voice = ""
    in_body = False
    unsectioned_vocals = False
    for line in abc.splitlines():
        stripped = line.strip()
        if stripped.startswith("K:"):
            in_body = True
        if not in_body:
            continue
        if stripped.startswith("V:"):
            fields = stripped[2:].split()
            voice = fields[0] if fields else ""
            continue
        if stripped.startswith("%") and not stripped.startswith("%%"):
            label = stripped[1:].strip()
            name = _section_name(label)
            if name:
                sections.append({"label": label, "section": name, "has_vocal_notes": False})
            elif label:
                # A comment could be an unfamiliar section boundary. Keeping it
                # visible and comparison unknown is safer than declaring a match.
                unknown_comments.append(label)
            continue
        if not stripped or re.match(r"^[A-Za-z]:", stripped):
            continue
        music = stripped.split("%", 1)[0]
        if voice == "Vocal" and any(
            event.group("note") not in (None, "z") for event in abc_score.TOKEN_RE.finditer(music)
        ):
            if sections:
                sections[-1]["has_vocal_notes"] = True
            else:
                unsectioned_vocals = True
    return sections, unknown_comments, unsectioned_vocals


def build_report(
    abc: str,
    lyrics: str,
    params: SongParameters,
    transcription_warnings: list[Any],
) -> dict[str, Any]:
    """Describe section compatibility without certifying or rewriting inputs."""
    lyric_sections, unsectioned_lyrics = _lyric_sections(lyrics)
    score_sections, unknown_comments, unsectioned_vocals = _score_sections(abc)
    lyric_order = [section["section"] for section in lyric_sections if section["lines"]]
    vocal_order = [section["section"] for section in score_sections if section["has_vocal_notes"]]
    warnings: list[dict[str, str]] = []
    if unsectioned_lyrics or not lyric_sections:
        warnings.append({"code": "missing_lyric_sections", "message": "Some or all lyrics lack section tags."})
    if any(section["section"] is None for section in lyric_sections):
        warnings.append({"code": "unknown_lyric_sections", "message": "Some lyric tags are not recognized."})
    if unknown_comments or unsectioned_vocals or not vocal_order:
        warnings.append(
            {"code": "ambiguous_score_structure", "message": "The score's vocal section order is not fully known."}
        )
    comparable = bool(lyric_order and vocal_order) and not warnings
    comparison = "unknown"
    if comparable:
        comparison = "match" if lyric_order == vocal_order else "mismatch"
        if comparison == "mismatch":
            warnings.append(
                {
                    "code": "section_order_mismatch",
                    "message": "Sung lyric sections and score sections differ in count or order; review before rendering.",
                }
            )
    if transcription_warnings:
        warnings.append({"code": "transcription_warnings", "message": "Review the SheetSage transcription warnings."})
    return {
        "version": 1,
        "status": "needs_review",
        "scope": "section_structure_only",
        "section_comparison": comparison,
        "lyrics_source": "supplied" if params.lyrics_supplied else "transcribed",
        "lyrics_chars": len(lyrics),
        "seed": params.seed,
        "cfg_scale": params.cfg_scale,
        "cfg_scale_source": "pipeline_default" if params.cfg_scale is None else "request",
        "cot": "melody",
        "lyric_sections": lyric_sections,
        "score_sections": score_sections,
        "lyric_vocal_order": lyric_order,
        "score_vocal_order": vocal_order,
        "unrecognized_score_comments": unknown_comments,
        "transcription_warnings": transcription_warnings,
        "warnings": warnings,
        "word_alignment": "not_checked",
        "pronunciation": "not_checked",
        "limitations": [
            "Matching sections does not establish phrase, syllable, stress, or note-to-word alignment.",
            "No lyrics or vocal rhythm were changed. No generated audio was evaluated.",
            "Review the melody and lyric phrasing before rendering; exact lyric adherence is not guaranteed.",
        ],
    }
