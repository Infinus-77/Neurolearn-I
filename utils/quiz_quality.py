"""
NeuroLearn AI — Quiz quality gates
==================================
LLM-generated multiple-choice questions occasionally contain placeholder
options ("A", "B", "Option C"), duplicate choices, missing/duplicate correct
answers, or meta questions such as "What is the main topic of this chapter?".

This module validates questions, discards weak items, and can build grounded
fallback questions directly from the lesson narration and key concepts.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, List, Sequence, Tuple

from utils.text_utils import strip_markdown

_PLACEHOLDER_OPTIONS = {
    "a", "b", "c", "d",
    "option a", "option b", "option c", "option d",
    "choice a", "choice b", "choice c", "choice d",
    "alternative a", "alternative b", "alternative c", "alternative d",
    "answer", "correct answer", "incorrect answer", "string", "text",
}
_GENERIC_QUESTION_PATTERNS = (
    re.compile(r"\bwhat is the main topic of (this|the) (chapter|lesson)\b", re.I),
    re.compile(r"\bwhat is this (chapter|lesson) about\b", re.I),
    re.compile(r"\bwhat did you learn\b", re.I),
    re.compile(r"\bwhich statement is (true|correct)\b", re.I),
)
_BANNED_OPTION_PATTERNS = (
    re.compile(r"^(all|none) of the above\b", re.I),
    re.compile(r"^both [a-d] and [a-d]$", re.I),
)
_STOPWORDS = {
    "about", "above", "after", "again", "against", "also", "among", "another",
    "because", "before", "being", "below", "between", "both", "could", "does",
    "doing", "down", "during", "each", "from", "further", "have", "having",
    "here", "into", "itself", "just", "more", "most", "only", "other", "over",
    "same", "should", "some", "such", "than", "that", "their", "them", "then",
    "there", "these", "they", "this", "those", "through", "under", "until",
    "very", "were", "what", "when", "where", "which", "while", "with", "would",
    "your", "yours", "chapter", "lesson", "concept", "following", "the", "and",
    "for", "but", "not", "you", "are", "was", "has", "had", "his", "her", "its",
    "our", "out", "who", "how", "why", "all", "any", "can", "may", "one", "two",
    "use", "used", "using", "make", "made", "also", "into", "onto", "than",
}


def _norm(value: Any) -> str:
    return re.sub(r"\s+", " ", strip_markdown(value)).strip()


def _option_key(value: Any) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", _norm(value).lower()).strip()


def _is_placeholder_option(value: Any) -> bool:
    key = _option_key(value)
    if not key:
        return True
    if key.isdigit():
        return False
    if len(key) < 2:
        return True
    if key in _PLACEHOLDER_OPTIONS:
        return True
    return any(pattern.search(key) for pattern in _BANNED_OPTION_PATTERNS)


def _is_generic_question(value: str) -> bool:
    return any(pattern.search(value) for pattern in _GENERIC_QUESTION_PATTERNS)


def _content_words(value: str) -> set[str]:
    words = re.findall(r"[A-Za-z][A-Za-z0-9'-]{3,}", _norm(value).lower())
    return {word for word in words if word not in _STOPWORDS}


def _normalise_question(raw: Any, key_concepts: Sequence[str]) -> dict | None:
    if not isinstance(raw, dict):
        return None
    question = _norm(raw.get("question") or "")
    if len(question) < 15 or "?" not in question or _is_generic_question(question):
        return None

    options = [_norm(option) for option in (raw.get("options") or []) if _norm(option)]
    if not 3 <= len(options) <= 5:
        return None
    if any(_is_placeholder_option(option) for option in options):
        return None
    if len({_option_key(option) for option in options}) != len(options):
        return None
    if any("?" in option for option in options):
        return None

    correct = raw.get("correct", raw.get("correct_index", 0))
    if isinstance(correct, bool):
        return None
    try:
        correct = int(correct)
    except Exception:
        return None
    if not 0 <= correct < len(options):
        return None

    explanation = _norm(raw.get("explanation") or "")
    if len(explanation) < 12:
        return None

    concept_tag = _norm(raw.get("concept_tag") or raw.get("concept") or "")
    if concept_tag and _is_placeholder_option(concept_tag):
        concept_tag = ""
    if key_concepts and concept_tag:
        known = {_option_key(item) for item in key_concepts}
        if _option_key(concept_tag) not in known:
            # Keep a valid tag even if the model phrased it slightly differently.
            matched = next(
                (item for item in key_concepts if _option_key(item) and _option_key(item) in _option_key(concept_tag)),
                "",
            )
            concept_tag = matched or concept_tag

    difficulty = _norm(raw.get("difficulty") or "medium").lower()
    if difficulty not in {"easy", "medium", "hard"}:
        difficulty = "medium"

    return {
        "question": question,
        "options": options,
        "correct": correct,
        "explanation": explanation,
        "concept_tag": concept_tag,
        "difficulty": difficulty,
    }


def validate_quiz_questions(
    questions: Any,
    key_concepts: Sequence[str] | None = None,
    min_options: int = 3,
) -> Tuple[List[dict], List[Any]]:
    """Return (valid_questions, rejected_questions) after quality checks."""
    valid: List[dict] = []
    rejected: List[Any] = []
    seen_questions = set()
    for raw in questions or []:
        question = _normalise_question(raw, key_concepts or [])
        if not question or len(question["options"]) < min_options:
            rejected.append(raw)
            continue
        key = _option_key(question["question"])
        if key in seen_questions:
            rejected.append(raw)
            continue
        seen_questions.add(key)
        valid.append(question)
    return valid, rejected


def merge_questions(groups: Iterable[Sequence[dict]], limit: int = 5) -> List[dict]:
    """Merge question groups, de-duplicating by question text."""
    merged: List[dict] = []
    seen = set()
    for group in groups:
        for question in group:
            key = _option_key(question.get("question", ""))
            if not key or key in seen:
                continue
            seen.add(key)
            merged.append(question)
            if len(merged) >= limit:
                return merged
    return merged


def balance_correct_positions(questions: Sequence[dict]) -> List[dict]:
    """Spread correct answers across option positions instead of always first."""
    balanced: List[dict] = []
    for index, question in enumerate(questions):
        item = dict(question)
        options = list(item.get("options") or [])
        if not options:
            continue
        correct = int(item.get("correct", 0))
        target = index % len(options)
        if correct != target and 0 <= correct < len(options):
            options[correct], options[target] = options[target], options[correct]
            item["options"] = options
            item["correct"] = target
        balanced.append(item)
    return balanced


def _sentences(narration: str) -> List[str]:
    clean = _norm(narration)
    pieces = re.split(r"(?<=[.!?])\s+", clean)
    return [piece.strip() for piece in pieces if 35 <= len(piece.strip()) <= 450]


def _candidate_terms(narration: str, exclude: Sequence[str], count: int = 4) -> List[str]:
    """Pull domain terms from the lesson itself for plausible distractors."""
    excluded = {_option_key(item) for item in exclude}
    candidates: List[str] = []
    seen = set()
    for match in re.finditer(
        r"\b(?:[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,}){0,2}|[a-z]{6,})\b",
        _norm(narration),
    ):
        term = match.group(0).strip()
        key = _option_key(term)
        if len(key) < 4 or key in excluded or key in seen:
            continue
        if key in _STOPWORDS or _is_placeholder_option(term):
            continue
        seen.add(key)
        candidates.append(term)
        if len(candidates) >= count:
            break
    return candidates


def _sentence_for_concept(sentences: Sequence[str], concept: str) -> str:
    key = _option_key(concept)
    if not key:
        return ""
    for sentence in sentences:
        if key in _option_key(sentence):
            return sentence
    concept_words = _content_words(concept)
    if concept_words:
        for sentence in sentences:
            overlap = concept_words & _content_words(sentence)
            if len(overlap) >= max(1, len(concept_words) // 2):
                return sentence
    return ""


def _blank_concept(sentence: str, concept: str) -> str:
    pattern = re.compile(r"\b" + re.escape(concept) + r"\b", re.I)
    blanked = pattern.sub("_____", sentence, count=1)
    return blanked if blanked != sentence else sentence


def build_fallback_quiz(
    narration: str,
    key_concepts: Sequence[str],
    chapter_title: str = "",
    difficulty: str = "medium",
    count: int = 5,
) -> List[dict]:
    """Build understandable, source-grounded MCQs without an LLM call."""
    concepts = []
    seen_concepts = set()
    for concept in key_concepts or []:
        concept = _norm(concept)
        key = _option_key(concept)
        if concept and key and key not in seen_concepts:
            seen_concepts.add(key)
            concepts.append(concept)

    sentences = _sentences(narration)
    pool = concepts + _candidate_terms(narration, exclude=concepts, count=max(8, count + 3))
    questions: List[dict] = []

    for concept in concepts:
        if len(questions) >= count:
            break
        sentence = _sentence_for_concept(sentences, concept)
        if not sentence:
            continue
        distractors = [
            item for item in pool
            if _option_key(item) != _option_key(concept)
        ][:3]
        if len(distractors) < 3:
            continue
        options = [concept] + distractors
        blanked = _blank_concept(sentence, concept)
        questions.append(
            {
                "question": f"Complete the statement from the lesson: {blanked}",
                "options": options,
                "correct": 0,
                "explanation": f"The lesson states: {sentence}",
                "concept_tag": concept,
                "difficulty": difficulty,
            }
        )

    # If cloze items could not be built, use recognition questions grounded in
    # the source rather than placeholder "Alternative A/B/C" choices.
    if not questions and concepts and sentences:
        for index, concept in enumerate(concepts):
            if len(questions) >= count:
                break
            sentence = sentences[index % len(sentences)]
            distractors = [item for item in pool if _option_key(item) != _option_key(concept)][:3]
            if len(distractors) < 3:
                continue
            questions.append(
                {
                    "question": f"Which key concept is described in this lesson statement: \"{sentence}\"",
                    "options": [concept] + distractors,
                    "correct": 0,
                    "explanation": f"The lesson discusses {concept}. It states: {sentence}",
                    "concept_tag": concept,
                    "difficulty": difficulty,
                }
            )

    if not questions and sentences:
        terms = _candidate_terms(narration, exclude=[], count=max(4, count + 1))
        if len(terms) >= 4:
            for index, term in enumerate(terms[:count]):
                distractors = [item for item in terms if item != term][:3]
                if len(distractors) < 3:
                    continue
                sentence = sentences[index % len(sentences)]
                questions.append(
                    {
                        "question": f"Which term from the lesson completes this statement: {_blank_concept(sentence, term)}",
                        "options": [term] + distractors,
                        "correct": 0,
                        "explanation": f"This term appears in the lesson: {sentence}",
                        "concept_tag": chapter_title or term,
                        "difficulty": difficulty,
                    }
                )

    return balance_correct_positions(questions[:count])
