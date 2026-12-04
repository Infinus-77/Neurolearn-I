"""
NeuroLearn AI — Concept-level knowledge-gap agent
=================================================
Turns quiz telemetry into an actionable, RAG-grounded learning plan.

Pipeline
--------
1. Deterministic per-concept mastery from `question_results` (no LLM needed).
2. Retrieve source chunks for every missed / weak concept.
3. Ask the LLM for mistake explanations, missing prerequisites, citation-backed
   revision recommendations and 1-2 micro-practice MCQs.
4. Return a schema that is safe to persist as JSON in Firestore and to render
   directly in `results.html` / `chapters.html`.
5. If the LLM or RAG store is unavailable, return a complete deterministic
   fallback plan so the learner is never blocked.

The agent respects every active neurodivergent profile flag through
`utils.profile_adapter`: short dyslexia-friendly sentences, anxiety-safe
language, literal autism wording, and MCQ / voice-first practice for
dysgraphia (never forced typed essays).
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from utils.ai_processor import call_llm, clean_ai_json
from utils.profile_adapter import language_instruction, profile_prompt_text
from utils.rag_engine import format_citation, format_context_with_citations, retrieve_context
from utils.text_utils import sanitize_gap_report, strip_markdown

MASTERY_ORDER = {"weak": 0, "developing": 1, "mastered": 2}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _as_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, (tuple, set)):
        return list(value)
    return [value]


def _clean_text(value: Any, limit: int = 1200) -> str:
    text = strip_markdown(value)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:limit]


def _concept_key(value: Any) -> str:
    key = re.sub(r"\s+", " ", str(value or "")).strip().lower()
    return key or "general concept"


def _canonical_concept(concept: str, known: Sequence[str]) -> str:
    """Map an LLM/tag concept back to the closest known syllabus concept."""
    key = _concept_key(concept)
    if not known:
        return _clean_text(concept, 120) or "General concept"
    if key in {_concept_key(k) for k in known}:
        for item in known:
            if _concept_key(item) == key:
                return _clean_text(item, 120)
    # Substring match either way (e.g. "photosynthesis light reactions" vs "light reactions")
    for item in known:
        item_key = _concept_key(item)
        if key and (key in item_key or item_key in key):
            return _clean_text(item, 120)
    return _clean_text(concept, 120) or "General concept"


def _mastery_from_score(score: float) -> str:
    if score >= 0.8:
        return "mastered"
    if score >= 0.5:
        return "developing"
    return "weak"


def _prior_numeric(prior_mastery: Any, concept: str) -> Optional[float]:
    if not isinstance(prior_mastery, dict):
        return None
    value = prior_mastery.get(concept)
    if value is None:
        # Case-insensitive lookup
        for key, candidate in prior_mastery.items():
            if _concept_key(key) == _concept_key(concept):
                value = candidate
                break
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return max(0.0, min(1.0, float(value)))
    if isinstance(value, str):
        return {"mastered": 0.92, "developing": 0.62, "weak": 0.25}.get(value.lower())
    if isinstance(value, dict):
        for key in ("score", "mastery_score", "accuracy", "ratio"):
            if isinstance(value.get(key), (int, float)):
                raw = float(value[key])
                return max(0.0, min(1.0, raw / 100.0 if raw > 1 else raw))
        return _prior_numeric({"v": value.get("mastery")}, "v")
    return None


def _fallback_difficulty(score_pct: float, chapter_difficulty: str = "intermediate") -> str:
    if score_pct >= 85:
        return "advanced"
    if score_pct >= 55:
        return "intermediate"
    if score_pct < 40:
        return "beginner"
    return (chapter_difficulty or "intermediate").lower()


# ---------------------------------------------------------------------------
# Deterministic analysis
# ---------------------------------------------------------------------------

def compute_concept_mastery(
    question_results: Sequence[Dict[str, Any]],
    prior_mastery: Optional[Dict[str, Any]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Deterministic per-concept mastery from question telemetry."""
    buckets: Dict[str, Dict[str, Any]] = {}

    for item in question_results or []:
        if not isinstance(item, dict):
            continue
        concept = _clean_text(item.get("concept_tag") or "General concept", 120)
        key = _concept_key(concept)
        bucket = buckets.setdefault(
            key,
            {
                "concept": concept,
                "attempts": 0,
                "correct": 0,
                "hints": 0,
                "time_spent_sec": 0.0,
                "difficulties": set(),
            },
        )
        bucket["attempts"] += 1
        is_correct = item.get("is_correct")
        if is_correct is None and item.get("selected_index") is not None:
            is_correct = item.get("selected_index") == item.get("correct_index")
        if bool(is_correct):
            bucket["correct"] += 1
        if item.get("hint_used"):
            bucket["hints"] += 1
        try:
            bucket["time_spent_sec"] += float(item.get("time_spent_sec") or 0)
        except Exception:
            pass
        if item.get("difficulty"):
            bucket["difficulties"].add(str(item["difficulty"]).lower())

    # Ensure prior concepts appear even if they were not quizzed this round.
    if isinstance(prior_mastery, dict):
        for concept in prior_mastery.keys():
            key = _concept_key(concept)
            if key not in buckets:
                buckets[key] = {
                    "concept": _clean_text(concept, 120),
                    "attempts": 0,
                    "correct": 0,
                    "hints": 0,
                    "time_spent_sec": 0.0,
                    "difficulties": set(),
                }

    mastery: Dict[str, Dict[str, Any]] = {}
    for key, bucket in buckets.items():
        attempts = bucket["attempts"]
        accuracy = (bucket["correct"] / attempts) if attempts else 0.0
        prior = _prior_numeric(prior_mastery, bucket["concept"])
        # New evidence dominates, but prior mastery smooths tiny samples.
        if attempts:
            score = 0.82 * accuracy + 0.18 * (prior if prior is not None else accuracy)
            if bucket["hints"]:
                score -= min(0.15, 0.04 * bucket["hints"])
        else:
            score = prior if prior is not None else 0.4
        score = max(0.0, min(1.0, score))
        status = _mastery_from_score(score)
        mastery[bucket["concept"]] = {
            "concept": bucket["concept"],
            "attempts": attempts,
            "correct": bucket["correct"],
            "accuracy": round(accuracy, 3),
            "score": round(score, 3),
            "status": status,
            "hints_used": bucket["hints"],
            "time_spent_sec": round(bucket["time_spent_sec"], 1),
            "quiz_difficulties": sorted(bucket["difficulties"]),
        }
    return mastery


def detect_missing_prerequisites(
    chapter: Dict[str, Any],
    syllabus: Optional[Dict[str, Any]],
    concept_mastery: Dict[str, Dict[str, Any]],
    weak_concepts: Sequence[str],
) -> List[str]:
    """Detect prerequisite gaps from syllabus metadata + weak concepts."""
    prerequisites: List[str] = []
    for key in ("prerequisites", "prerequisite_concepts", "prerequisite_knowledge"):
        prerequisites.extend(_as_list(chapter.get(key)))

    if not prerequisites and isinstance(syllabus, dict):
        for ch in syllabus.get("chapters", []) or []:
            if int(ch.get("id", -1)) == int(chapter.get("id", -2)):
                for key in ("prerequisites", "prerequisite_concepts", "prerequisite_knowledge"):
                    prerequisites.extend(_as_list(ch.get(key)))
                break

    missing = []
    weak_keys = {_concept_key(w) for w in weak_concepts}
    for prereq in prerequisites:
        text = _clean_text(prereq, 160)
        if not text:
            continue
        prereq_key = _concept_key(text)
        match = concept_mastery.get(text) or next(
            (v for k, v in concept_mastery.items() if _concept_key(k) == prereq_key), None
        )
        should_add = False
        if match and match.get("status") == "weak":
            should_add = True
        elif any(prereq_key in w or w in prereq_key for w in weak_keys):
            should_add = True
        if should_add and text not in missing:
            missing.append(text)

    # When the learner missed several concepts, surface unmastered prerequisites
    # even if they were not explicitly tagged on a wrong answer.
    if not missing and weak_concepts:
        for prereq in prerequisites[:3]:
            text = _clean_text(prereq, 160)
            if text and text not in missing:
                missing.append(text)
    return missing[:8]


def _mistake_explanations(
    question_results: Sequence[Dict[str, Any]],
    chapter: Dict[str, Any],
) -> List[Dict[str, Any]]:
    explanations = []
    for idx, item in enumerate(question_results or []):
        if not isinstance(item, dict):
            continue
        is_correct = item.get("is_correct")
        if is_correct is None and item.get("selected_index") is not None:
            is_correct = item.get("selected_index") == item.get("correct_index")
        if is_correct:
            continue
        concept = _clean_text(item.get("concept_tag") or "General concept", 120)
        selected = _clean_text(item.get("selected_text") or "no answer", 240)
        correct = _clean_text(item.get("correct_text") or "the correct option", 240)
        explanations.append(
            {
                "question_index": item.get("question_index", idx),
                "question": _clean_text(item.get("question") or f"Question {idx + 1}", 400),
                "concept": concept,
                "selected_text": selected,
                "correct_text": correct,
                "why_wrong": (
                    f"The idea you chose ('{selected}') does not match the source material "
                    f"for {concept}. The correct idea is '{correct}'."
                ),
                "next_step": f"Re-read the {concept} explanation, then try one short practice question.",
            }
        )
    return explanations[:12]


def _collect_gap_chunks(topic_id: Any, weak_concepts: Sequence[str], chapter: Dict[str, Any]) -> List[Dict[str, Any]]:
    queries: List[str] = []
    for concept in weak_concepts[:5]:
        queries.append(str(concept))
    if chapter.get("title"):
        queries.append(str(chapter.get("title")))
    key_concepts = chapter.get("key_concepts") or []
    if key_concepts:
        queries.append(" ".join(str(c) for c in key_concepts[:4]))

    collected: List[Dict[str, Any]] = []
    seen = set()
    for query in queries:
        for chunk in retrieve_context(topic_id, query, top_k=3):
            key = chunk.get("chunk_id") or (chunk.get("source_name"), chunk.get("page_or_slide"), chunk.get("text"))
            if key in seen:
                continue
            seen.add(key)
            collected.append(chunk)
    return collected[:8]


def _fallback_recommendations(
    weak_concepts: Sequence[str],
    missing_prerequisites: Sequence[str],
    chunks: Sequence[Dict[str, Any]],
    chapter: Dict[str, Any],
    learning_profile: Dict[str, Any],
) -> List[Dict[str, Any]]:
    recommendations: List[Dict[str, Any]] = []
    all_concepts = list(dict.fromkeys(list(weak_concepts) + list(missing_prerequisites)))
    if not all_concepts:
        all_concepts = list(chapter.get("key_concepts") or ["Core concept"])[:2]

    citation = format_citation(chunks[0]) if chunks else "Chapter material"
    source_text = _clean_text(chunks[0].get("text", ""), 600) if chunks else _clean_text(
        chapter.get("content_slice") or chapter.get("narration_script") or "", 600
    )

    for idx, concept in enumerate(all_concepts[:6], start=1):
        concept = _clean_text(concept, 140) or f"Concept {idx}"
        if chunks:
            related = next(
                (c for c in chunks if _concept_key(concept) in _concept_key(c.get("text", ""))),
                chunks[min(idx - 1, len(chunks) - 1)],
            )
            citation = format_citation(related)
            source_text = _clean_text(related.get("text", ""), 700)
        explanation = (
            f"Focus on {concept} in small steps. "
            + (f"From your material: {source_text}" if source_text else "Use the chapter summary to rebuild the idea.")
        )
        if learning_profile.get("has_dyslexia"):
            explanation = f"Short version: {concept}. " + ("Read the cited source, then say the idea aloud." )
        if learning_profile.get("has_anxiety"):
            explanation += " You can take your time. This is practice, not a test."

        recommendations.append(
            {
                "concept": concept,
                "title": f"Booster: {concept}",
                "explanation": _clean_text(explanation, 900),
                "citation": citation,
                "micro_practice": [
                    {
                        "question": f"Which topic should you revisit first to strengthen {concept}?",
                        "options": [concept, "An unrelated topic", "Skip this concept", "Only memorise the title"],
                        "correct_index": 0,
                        "explanation": f"Revisiting {concept} directly targets the missed idea.",
                    },
                    {
                        "question": f"What is the best way to practise {concept} right now?",
                        "options": [
                            "Explain it aloud in my own words",
                            "Read it once passively",
                            "Avoid all practice",
                            "Only highlight the heading",
                        ],
                        "correct_index": 0,
                        "explanation": "Active recall — saying or choosing the idea — strengthens memory.",
                    },
                ],
            }
        )
    return recommendations


# ---------------------------------------------------------------------------
# LLM refinement
# ---------------------------------------------------------------------------

def _sanitise_micro_practice(raw: Any, concept: str) -> List[Dict[str, Any]]:
    practice: List[Dict[str, Any]] = []
    for item in _as_list(raw)[:2]:
        if not isinstance(item, dict):
            continue
        options = [_clean_text(o, 220) for o in _as_list(item.get("options")) if _clean_text(o, 220)]
        correct = item.get("correct_index", item.get("correct", 0))
        try:
            correct = int(correct)
        except Exception:
            correct = 0
        if len(options) < 2:
            continue
        correct = max(0, min(correct, len(options) - 1))
        practice.append(
            {
                "question": _clean_text(item.get("question") or f"Quick check: {concept}", 400),
                "options": options[:4],
                "correct_index": correct,
                "explanation": _clean_text(item.get("explanation") or f"This checks {concept}.", 500),
            }
        )
    return practice


def _sanitise_recommendations(raw: Any, known_concepts: Sequence[str]) -> List[Dict[str, Any]]:
    recommendations: List[Dict[str, Any]] = []
    for item in _as_list(raw)[:8]:
        if not isinstance(item, dict):
            continue
        concept = _canonical_concept(
            item.get("concept") or item.get("concept_tag") or item.get("title") or "General concept",
            known_concepts,
        )
        practice = _sanitise_micro_practice(item.get("micro_practice"), concept)
        rec = {
            "concept": concept,
            "title": _clean_text(item.get("title") or f"Booster: {concept}", 180),
            "explanation": _clean_text(
                item.get("explanation") or item.get("targeted_explanation") or item.get("why") or "",
                1200,
            ),
            "citation": _clean_text(item.get("citation") or item.get("source_citation") or "Chapter material", 300),
            "micro_practice": practice,
        }
        if not rec["explanation"]:
            rec["explanation"] = f"Revisit {concept} using the cited source and try the practice question."
        recommendations.append(rec)
    return recommendations


def _llm_refine(
    topic_id: Any,
    chapter: Dict[str, Any],
    question_results: Sequence[Dict[str, Any]],
    syllabus: Optional[Dict[str, Any]],
    concept_mastery: Dict[str, Dict[str, Any]],
    weak_concepts: Sequence[str],
    missing_prerequisites: Sequence[str],
    chunks: Sequence[Dict[str, Any]],
    learning_profile: Dict[str, Any],
    cognitive_style: str,
    emotion: str,
) -> Optional[Dict[str, Any]]:
    profile_guidance = profile_prompt_text(learning_profile, cognitive_style, emotion)
    language = language_instruction(learning_profile.get("home_language") or "en")
    rag_context = format_context_with_citations(chunks) or _clean_text(
        chapter.get("content_slice") or chapter.get("narration_script") or "", 5000
    )

    system_prompt = (
        "You are NeuroLearn's Knowledge-Gap Agent. You analyse quiz mistakes and "
        "produce a precise, supportive revision plan grounded ONLY in the supplied "
        "source extracts. Return ONLY raw valid JSON, no markdown and no commentary. "
        "Every natural-language value must be plain prose: never use **bold**, ## headings, "
        "--- dividers, bullet markers, backticks, or Markdown tables. "
        "Every revision recommendation MUST cite a supplied source. "
        "All practice checks MUST be multiple-choice; never require typed essays."
    )

    user_prompt = f"""
Chapter: {chapter.get('title', 'Chapter')}
Key concepts: {", ".join(str(c) for c in (chapter.get('key_concepts') or [])[:8])}
Chapter prerequisites: {", ".join(str(c) for c in _as_list(chapter.get('prerequisites'))) or "none supplied"}
Deterministic weak concepts: {", ".join(weak_concepts) or "none"}
Deterministic missing prerequisites: {", ".join(missing_prerequisites) or "none"}

Concept mastery (deterministic):
{json.dumps(concept_mastery, ensure_ascii=False)[:6000]}

Question results:
{json.dumps(list(question_results or [])[:20], ensure_ascii=False)[:9000]}

Source extracts with citations:
{rag_context}

LEARNER PROFILE — adapt tone and output format:
{profile_guidance}
{language}

Return this exact JSON structure:
{{
  "summary": "2-3 supportive sentences about the pattern of mistakes",
  "weak_concepts": ["concept from the chapter"],
  "missing_prerequisites": ["prerequisite the learner needs before this chapter"],
  "mistake_explanations": [
    {{
      "concept": "string",
      "why_wrong": "string",
      "correction": "string",
      "citation": "exact source citation"
    }}
  ],
  "revision_recommendations": [
    {{
      "concept": "string",
      "title": "string",
      "explanation": "targeted explanation using the cited source",
      "citation": "exact source citation from the extracts",
      "micro_practice": [
        {{
          "question": "multiple-choice question",
          "options": ["A", "B", "C", "D"],
          "correct_index": 0,
          "explanation": "why this is correct"
        }}
      ]
    }}
  ],
  "recommended_next_difficulty": "beginner|intermediate|advanced",
  "needs_remedial_revision": true
}}

Rules:
- Be encouraging. Frame practice as practice, never as a test.
- If the learner has dysgraphia, voice-first/MCQ only.
- If the learner has dyslexia, use short sentences and simple words.
- If the learner has autism, use literal language and explicit structure.
- If the learner has anxiety, reassure and avoid pressure.
"""
    model = os.getenv("GAP_AGENT_MODEL", os.getenv("TUTOR_MODEL", "openai/gpt-oss-20b"))
    raw = call_llm(system_prompt, user_prompt, model=model, retries=2)
    parsed = json.loads(clean_ai_json(raw), strict=False)
    return parsed if isinstance(parsed, dict) else None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def analyze_quiz_performance(
    topic_id: Any,
    chapter: Dict[str, Any],
    question_results: Sequence[Dict[str, Any]],
    syllabus: Optional[Dict[str, Any]] = None,
    prior_mastery: Optional[Dict[str, Any]] = None,
    learning_profile: Optional[Dict[str, Any]] = None,
    cognitive_style: str = "focus",
    emotion: str = "okay",
) -> Dict[str, Any]:
    """Analyse a quiz submission and return a complete RAG-grounded gap report."""
    chapter = chapter or {}
    question_results = [q for q in (question_results or []) if isinstance(q, dict)]
    learning_profile = learning_profile or {}

    concept_mastery = compute_concept_mastery(question_results, prior_mastery)
    weak_concepts = [
        data["concept"]
        for data in sorted(
            concept_mastery.values(),
            key=lambda d: (d.get("score", 0), d.get("attempts", 0)),
        )
        if data.get("status") == "weak" or (data.get("status") == "developing" and data.get("accuracy", 0) < 0.5)
    ]
    weak_concepts = list(dict.fromkeys(weak_concepts))[:8]
    missing_prerequisites = detect_missing_prerequisites(
        chapter, syllabus, concept_mastery, weak_concepts
    )

    total = len(question_results)
    correct = sum(
        1
        for q in question_results
        if bool(q.get("is_correct"))
        or (
            q.get("is_correct") is None
            and q.get("selected_index") is not None
            and q.get("selected_index") == q.get("correct_index")
        )
    )
    score_pct = round((correct / total) * 100.0, 1) if total else 0.0
    recommended_next_difficulty = _fallback_difficulty(
        score_pct, chapter.get("difficulty", "intermediate")
    )
    needs_remedial_revision = bool(weak_concepts or missing_prerequisites or score_pct < 60)

    chunks = _collect_gap_chunks(topic_id, weak_concepts, chapter)
    llm_data: Optional[Dict[str, Any]] = None
    try:
        llm_data = _llm_refine(
            topic_id,
            chapter,
            question_results,
            syllabus,
            concept_mastery,
            weak_concepts,
            missing_prerequisites,
            chunks,
            learning_profile,
            cognitive_style,
            emotion,
        )
    except Exception as exc:
        print(f"[GAP-AGENT] LLM refinement unavailable, using deterministic plan ({exc})")

    known_concepts = list(
        dict.fromkeys(
            list(weak_concepts)
            + list(missing_prerequisites)
            + list(chapter.get("key_concepts") or [])
            + [d.get("concept") for d in concept_mastery.values()]
        )
    )

    if llm_data:
        llm_weak = [
            _canonical_concept(c, known_concepts)
            for c in _as_list(llm_data.get("weak_concepts"))
            if _clean_text(c, 120)
        ]
        weak_concepts = list(dict.fromkeys(weak_concepts + llm_weak))[:8]

        llm_missing = [
            _clean_text(c, 160)
            for c in _as_list(llm_data.get("missing_prerequisites"))
            if _clean_text(c, 160)
        ]
        missing_prerequisites = list(dict.fromkeys(missing_prerequisites + llm_missing))[:8]

        recommendations = _sanitise_recommendations(
            llm_data.get("revision_recommendations"), known_concepts
        )
        difficulty = _clean_text(llm_data.get("recommended_next_difficulty"), 40).lower()
        if difficulty in {"beginner", "intermediate", "advanced"}:
            recommended_next_difficulty = difficulty
        if isinstance(llm_data.get("needs_remedial_revision"), bool):
            needs_remedial_revision = llm_data["needs_remedial_revision"] or needs_remedial_revision

        llm_explanations = []
        for item in _as_list(llm_data.get("mistake_explanations"))[:12]:
            if not isinstance(item, dict):
                continue
            llm_explanations.append(
                {
                    "concept": _canonical_concept(item.get("concept") or "General concept", known_concepts),
                    "why_wrong": _clean_text(item.get("why_wrong") or item.get("explanation") or "", 700),
                    "correction": _clean_text(item.get("correction") or "", 500),
                    "citation": _clean_text(item.get("citation") or "", 300),
                }
            )
        summary = _clean_text(llm_data.get("summary") or "", 900)
    else:
        recommendations = []
        llm_explanations = []
        summary = ""

    if not recommendations:
        recommendations = _fallback_recommendations(
            weak_concepts, missing_prerequisites, chunks, chapter, learning_profile
        )
    if not summary:
        if weak_concepts:
            summary = (
                f"You are building the right habits. This round showed {len(weak_concepts)} "
                f"concept(s) to revisit: {', '.join(weak_concepts[:3])}. "
                "The booster cards below use your own source material, and the practice is private."
            )
        elif total:
            summary = "Strong work. Keep using active recall and short reviews to hold onto these ideas."
        else:
            summary = "No quiz telemetry was supplied yet. Complete a chapter quiz to unlock gap analysis."

    explanations = _mistake_explanations(question_results, chapter)
    if llm_explanations:
        explanations = llm_explanations + explanations
    # De-duplicate explanations by concept + why_wrong.
    deduped = []
    seen = set()
    for item in explanations:
        key = (_concept_key(item.get("concept")), _clean_text(item.get("why_wrong"), 200))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)

    result = {
        "success": True,
        "topic_id": str(topic_id) if topic_id is not None else None,
        "chapter_id": chapter.get("id") or chapter.get("chapter_id"),
        "score_pct": score_pct,
        "questions_analyzed": total,
        "concept_mastery": concept_mastery,
        "weak_concepts": weak_concepts,
        "missing_prerequisites": missing_prerequisites,
        "mistake_explanations": deduped[:12],
        "revision_recommendations": recommendations,
        "recommended_next_difficulty": recommended_next_difficulty,
        "needs_remedial_revision": bool(needs_remedial_revision),
        "summary": summary,
        "source_citations": [format_citation(c) for c in chunks[:8]],
        "generated_at": __import__("time").time(),
    }
    return sanitize_gap_report(result)


def generate_revision_plan(
    topic_id: Any,
    chapter: Dict[str, Any],
    weak_concepts: Sequence[str],
    missing_prerequisites: Sequence[str],
    learning_profile: Optional[Dict[str, Any]] = None,
    cognitive_style: str = "focus",
    emotion: str = "okay",
) -> Dict[str, Any]:
    """Generate (or regenerate) citation-backed booster cards for a topic."""
    chapter = chapter or {}
    learning_profile = learning_profile or {}
    weak_concepts = [_clean_text(c, 140) for c in weak_concepts if _clean_text(c, 140)][:8]
    missing_prerequisites = [
        _clean_text(c, 160) for c in missing_prerequisites if _clean_text(c, 160)
    ][:8]
    chunks = _collect_gap_chunks(topic_id, weak_concepts, chapter)

    recs: List[Dict[str, Any]] = []
    try:
        llm_data = _llm_refine(
            topic_id,
            chapter,
            [],
            None,
            {},
            weak_concepts,
            missing_prerequisites,
            chunks,
            learning_profile,
            cognitive_style,
            emotion,
        )
        if llm_data:
            recs = _sanitise_recommendations(
                llm_data.get("revision_recommendations"),
                list(weak_concepts) + list(missing_prerequisites) + list(chapter.get("key_concepts") or []),
            )
    except Exception as exc:
        print(f"[GAP-AGENT] Revision generation fallback ({exc})")

    if not recs:
        recs = _fallback_recommendations(
            weak_concepts, missing_prerequisites, chunks, chapter, learning_profile
        )

    return sanitize_gap_report({
        "success": True,
        "topic_id": str(topic_id) if topic_id is not None else None,
        "chapter_id": chapter.get("id") or chapter.get("chapter_id"),
        "weak_concepts": weak_concepts,
        "missing_prerequisites": missing_prerequisites,
        "revision_recommendations": recs,
        "source_citations": [format_citation(c) for c in chunks[:8]],
    })
