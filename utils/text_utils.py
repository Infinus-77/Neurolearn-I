"""
NeuroLearn AI — Plain-text helpers
==================================
LLM output occasionally contains Markdown decoration (``**bold**``, ``##``
headings, ``---`` dividers, fenced code, bullet markers).  Lesson narration and
summary cards are rendered as literal text, so those markers would otherwise be
shown (or read aloud by TTS) to the learner.

``strip_markdown`` removes presentation markup while keeping the words, and the
``sanitize_*`` helpers clean the fields used by the learn/results/chapters views.
"""

from __future__ import annotations

import html
import re
from typing import Any, Dict, List

_CODE_FENCE_RE = re.compile(r"```[^\n]*\n?(.*?)```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_HTML_TAG_RE = re.compile(r"</?[A-Za-z][^<>]*>")
_HR_RE = re.compile(
    r"^[ \t]{0,3}(?:(?:\*[ \t]*){3,}|(?:-[ \t]*){3,}|(?:_[ \t]*){3,}|(?:=[ \t]*){3,})$",
    re.MULTILINE,
)
_HEADING_RE = re.compile(r"^[ \t]{0,3}#{1,6}[ \t]*", re.MULTILINE)
_INLINE_HR_RE = re.compile(r"[ \t]*-{3,}[ \t]*")
_BLOCKQUOTE_RE = re.compile(r"^[ \t]{0,3}>[ \t]?", re.MULTILINE)
_BULLET_RE = re.compile(r"^[ \t]{0,3}[-*+][ \t]+", re.MULTILINE)
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*", re.DOTALL)
_BOLD_UNDER_RE = re.compile(r"__(.+?)__", re.DOTALL)
_STRIKE_RE = re.compile(r"~~(.+?)~~", re.DOTALL)
_ITALIC_STAR_RE = re.compile(r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)", re.DOTALL)
_ITALIC_UNDER_RE = re.compile(r"(?<!\w)_(?!\s)(.+?)(?<!\s)_(?!\w)", re.DOTALL)
_LEFTOVER_BOLD_RE = re.compile(r"\*{2,}")


def strip_markdown(value: Any) -> str:
    """Return *value* as clean prose with common Markdown markup removed."""
    if value is None:
        return ""
    if not isinstance(value, str):
        return str(value)

    text = value.replace("\r\n", "\n").replace("\r", "\n")

    # Fenced code blocks: keep the code content, drop the fence lines.
    text = _CODE_FENCE_RE.sub(lambda match: match.group(1), text)
    text = _IMAGE_RE.sub(r"\1", text)
    text = _LINK_RE.sub(r"\1", text)
    text = _HTML_TAG_RE.sub("", text)
    text = html.unescape(text)

    text = _HR_RE.sub("", text)
    text = _INLINE_HR_RE.sub(" ", text)
    text = _HEADING_RE.sub("", text)
    text = _BLOCKQUOTE_RE.sub("", text)
    text = _BULLET_RE.sub("", text)

    text = _BOLD_RE.sub(r"\1", text)
    text = _BOLD_UNDER_RE.sub(r"\1", text)
    text = _STRIKE_RE.sub(r"\1", text)
    text = _INLINE_CODE_RE.sub(r"\1", text)
    text = _ITALIC_STAR_RE.sub(r"\1", text)
    text = _ITALIC_UNDER_RE.sub(r"\1", text)

    # Remove unmatched bold markers and stray backticks/tildes.  Single `*` is
    # left alone so ordinary maths (for example "2 * 3") stays readable.
    text = _LEFTOVER_BOLD_RE.sub("", text)
    text = text.replace("`", "").replace("~~", "")

    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


_CHAPTER_TEXT_FIELDS = (
    "title",
    "subtitle",
    "topic_title",
    "subject_domain",
    "content_slice",
    "narration_script",
    "game_title",
    "game_instruction",
    "badge_name",
    "improvement_tip",
    "prerequisite_warning",
)
_CHAPTER_LIST_FIELDS = ("key_concepts", "prerequisites", "source_citations")


def sanitize_chapter_data(chapter: Any) -> Dict[str, Any]:
    """Clean the natural-language fields of a generated chapter payload."""
    if not isinstance(chapter, dict):
        return {}
    data = dict(chapter)

    for key in _CHAPTER_TEXT_FIELDS:
        if key in data and data[key] is not None:
            data[key] = strip_markdown(data[key])

    for key in _CHAPTER_LIST_FIELDS:
        if isinstance(data.get(key), list):
            data[key] = [strip_markdown(item) for item in data[key]]

    visualization = data.get("visualization")
    if isinstance(visualization, dict):
        visualization = dict(visualization)
        if visualization.get("title") is not None:
            visualization["title"] = strip_markdown(visualization["title"])
        data["visualization"] = visualization

    for key, fields in (
        ("game_items", ("text", "explanation")),
        ("quiz_questions", ("question", "explanation", "concept_tag")),
    ):
        cleaned_items: List[Any] = []
        for item in data.get(key) or []:
            if not isinstance(item, dict):
                cleaned_items.append(item)
                continue
            item = dict(item)
            for field in fields:
                if item.get(field) is not None:
                    item[field] = strip_markdown(item[field])
            if isinstance(item.get("options"), list):
                item["options"] = [strip_markdown(option) for option in item["options"]]
            cleaned_items.append(item)
        data[key] = cleaned_items

    return data


def sanitize_concept_mastery(mastery: Any) -> Dict[str, Any]:
    """Clean concept names while preserving mastery metadata."""
    if not isinstance(mastery, dict):
        return {}
    cleaned: Dict[str, Any] = {}
    for concept, details in mastery.items():
        name = strip_markdown(concept)
        if isinstance(details, dict):
            details = dict(details)
            if details.get("concept") is not None:
                details["concept"] = strip_markdown(details["concept"])
        cleaned[name] = details
    return cleaned


def sanitize_gap_report(report: Any) -> Dict[str, Any]:
    """Clean the lesson summary, explanations and revision cards."""
    if not isinstance(report, dict):
        return {}
    data = dict(report)

    if data.get("summary") is not None:
        data["summary"] = strip_markdown(data["summary"])

    for key in ("weak_concepts", "missing_prerequisites", "source_citations"):
        if isinstance(data.get(key), list):
            data[key] = [strip_markdown(item) for item in data[key]]

    data["concept_mastery"] = sanitize_concept_mastery(data.get("concept_mastery"))

    mistakes: List[Any] = []
    for item in data.get("mistake_explanations") or []:
        if not isinstance(item, dict):
            mistakes.append(item)
            continue
        item = dict(item)
        for field in ("concept", "question", "selected_text", "correct_text", "why_wrong", "correction", "citation", "next_step"):
            if item.get(field) is not None:
                item[field] = strip_markdown(item[field])
        mistakes.append(item)
    data["mistake_explanations"] = mistakes

    recommendations: List[Any] = []
    for rec in data.get("revision_recommendations") or []:
        if not isinstance(rec, dict):
            recommendations.append(rec)
            continue
        rec = dict(rec)
        for field in ("concept", "title", "explanation", "citation"):
            if rec.get(field) is not None:
                rec[field] = strip_markdown(rec[field])
        practice_items: List[Any] = []
        for question in rec.get("micro_practice") or []:
            if not isinstance(question, dict):
                practice_items.append(question)
                continue
            question = dict(question)
            for field in ("question", "explanation"):
                if question.get(field) is not None:
                    question[field] = strip_markdown(question[field])
            if isinstance(question.get("options"), list):
                question["options"] = [strip_markdown(option) for option in question["options"]]
            practice_items.append(question)
        rec["micro_practice"] = practice_items
        recommendations.append(rec)
    data["revision_recommendations"] = recommendations

    return data


def sanitize_syllabus(syllabus: Any) -> Dict[str, Any]:
    """Clean syllabus titles/summaries before rendering the chapter map."""
    if not isinstance(syllabus, dict):
        return {}
    data = dict(syllabus)
    for key in ("topic_title", "subject_domain", "prerequisite_warning"):
        if data.get(key) is not None:
            data[key] = strip_markdown(data[key])

    chapters: List[Any] = []
    for chapter in data.get("chapters") or []:
        if not isinstance(chapter, dict):
            chapters.append(chapter)
            continue
        chapter = dict(chapter)
        for key in ("title", "subtitle", "content_slice"):
            if chapter.get(key) is not None:
                chapter[key] = strip_markdown(chapter[key])
        for key in ("key_concepts", "prerequisites"):
            if isinstance(chapter.get(key), list):
                chapter[key] = [strip_markdown(item) for item in chapter[key]]
        chapters.append(chapter)
    data["chapters"] = chapters
    return data
