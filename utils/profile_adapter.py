"""
NeuroLearn AI — Learner Profile Adapter
=======================================
Builds natural-language prompt modifiers from the active neurodivergent
learning profile.  The core chapter pipeline (`utils/ai_processor.py`) keeps
its original, comprehensive modifier block untouched.  This module exists so
new surfaces — the Socratic tutor, the knowledge-gap agent and revision
recommendations — respect exactly the same accessible-learning contract.

Every modifier is *additive*: it changes tone, sentence length, output format
and reassurance, never the learner's ability to complete `learn → quiz → game
→ results`.
"""

from __future__ import annotations

from typing import Any, Dict, List

LANGUAGE_NAMES = {
    "hi": "Hindi",
    "mr": "Marathi",
    "ta": "Tamil",
    "te": "Telugu",
    "en": "English",
}


def build_profile_modifiers(
    learning_profile: Dict[str, Any] | None,
    cognitive_style: str = "focus",
    emotion: str = "okay",
    include_voice: bool = False,
) -> List[str]:
    """Return the list of active accessibility / neurodivergent modifiers."""
    profile = learning_profile or {}
    modifiers: List[str] = []

    # ------------------------------------------------------------------
    # Core learning needs
    # ------------------------------------------------------------------
    if profile.get("has_adhd"):
        modifiers.append(
            "ADHD ADAPTATION: Use very short paragraphs (2-3 sentences max), "
            "pattern-breaks and surprising facts every 3-4 sentences, bullet-style "
            "thinking, and frequent checkpoint summaries."
        )
    if profile.get("has_dyslexia"):
        modifiers.append(
            "DYSLEXIA ADAPTATION: Use simple, phonetically regular words. Keep "
            "sentences under 15 words. Avoid complex multi-syllable jargon. Use "
            "concrete examples and repeat key terms in slightly different ways."
        )
    if profile.get("has_autism"):
        modifiers.append(
            "AUTISM ADAPTATION: Use concrete, literal language. Avoid metaphors, "
            "idioms and sarcasm. Provide explicit transitions (First... Next... "
            "Finally...) and precise, predictable phrasing."
        )
    if profile.get("has_anxiety"):
        modifiers.append(
            "ANXIETY ADAPTATION: Use a calm, reassuring tone. Break ideas into very "
            "small steps. Include frequent encouragement. Never use alarming or "
            "pressuring language. Frame mistakes as positive learning opportunities."
        )
    if profile.get("slow_processing"):
        modifiers.append(
            "SLOW PROCESSING ADAPTATION: Use a measured, unhurried pace, shorter "
            "sentences, clear pauses, and repeat key points in different words."
        )
    if profile.get("working_memory"):
        modifiers.append(
            "WORKING MEMORY ADAPTATION: Use numbered lists, clear sequencing, "
            "frequent mini-summaries, mnemonics and explicit connections back to "
            "the main idea."
        )
    if profile.get("sensory_sensitive"):
        modifiers.append(
            "SENSORY SENSITIVITY ADAPTATION: Use a calm, even, predictable tone. "
            "Avoid exclamation marks, sudden energy shifts and overwhelming detail."
        )

    # ------------------------------------------------------------------
    # Confidence
    # ------------------------------------------------------------------
    confidence = profile.get("confidence_level", "medium")
    if confidence == "low":
        modifiers.append(
            "LOW CONFIDENCE: Be extra encouraging, celebrate small wins, start with "
            "the easiest concept, and never assume prior knowledge."
        )
    elif confidence == "high":
        modifiers.append(
            "HIGH CONFIDENCE: Offer deeper insights, extension questions and a "
            "slightly more advanced vocabulary without over-explaining basics."
        )

    # ------------------------------------------------------------------
    # ADHD subtypes / session length
    # ------------------------------------------------------------------
    adhd_subtype = profile.get("adhd_subtype", "typical")
    if adhd_subtype == "adhd_hyperfocus":
        interests = ", ".join(profile.get("special_interests", [])[:3]) or "technology"
        modifiers.append(
            f"ADHD HYPERFOCUS: Draw analogies and examples from these interests: "
            f"{interests}. Use them as entry points into abstract concepts."
        )
    elif adhd_subtype == "adhd_severe":
        modifiers.append(
            "ADHD SEVERE: Maximum pattern-breaking, one idea per 1-2 sentences, "
            "and frequent '⚡ QUICK CHECK' callouts."
        )
    session_length = profile.get("session_length_pref", 10)
    if isinstance(session_length, (int, float)) and session_length <= 5:
        modifiers.append(
            f"MICRO-SESSION MODE: Keep responses extremely short and prioritise "
            f"the 3 most critical concepts for a {session_length}-minute session."
        )

    # ------------------------------------------------------------------
    # Dyslexia / visual stress
    # ------------------------------------------------------------------
    if profile.get("dyslexia_tracking"):
        modifiers.append(
            "DYSLEXIA TRACKING: Use 2-3 sentence paragraphs, blank lines between "
            "ideas, and short lines that do not wrap."
        )
    if profile.get("irlen_syndrome"):
        modifiers.append(
            "IRLEN SYNDROME: Prefer audio-first delivery and short structured text; "
            "the UI applies a tinted overlay."
        )

    # ------------------------------------------------------------------
    # Dysgraphia — no forced typed answers / essays
    # ------------------------------------------------------------------
    if profile.get("has_dysgraphia") or profile.get("dysgraphia_motor"):
        modifiers.append(
            "DYSGRAPHIA: Never require typed essays or long written answers. All "
            "checks must be multiple-choice, true/false, drag/drop or voice-first. "
            "Use 'You can say your answer aloud' framing."
        )
    if profile.get("dysgraphia_organisation"):
        modifiers.append(
            "DYSGRAPHIA ORGANISATION: Model organised thinking with numbered lists "
            "and explicit 'First... The reason... This means...' transitions."
        )
    if profile.get("voice_first_input"):
        modifiers.append(
            "VOICE-FIRST INPUT: Offer spoken answering and keep any written response "
            "optional and tiny."
        )

    # ------------------------------------------------------------------
    # Dyscalculia
    # ------------------------------------------------------------------
    if profile.get("has_dyscalculia"):
        modifiers.append(
            "DYSCALCULIA: Replace numbers with concrete visual analogies, show "
            "sequences as 'first this, then this', and never use percentages "
            "without a visual metaphor."
        )

    # ------------------------------------------------------------------
    # Autism subtypes
    # ------------------------------------------------------------------
    if profile.get("autism_routine"):
        modifiers.append(
            "AUTISM ROUTINE: Begin with 'In this response we will: (1)... (2)...' "
            "and end with an explicit summary. Do not introduce unexpected topics."
        )
    if profile.get("autism_special_interest") and profile.get("special_interests"):
        interests = ", ".join(profile.get("special_interests", [])[:2])
        modifiers.append(
            f"AUTISM SPECIAL INTEREST: Connect abstract ideas to {interests} first."
        )
    if profile.get("autism_literal"):
        modifiers.append(
            "AUTISM LITERAL LANGUAGE: Use concrete literal language only. If an "
            "analogy is used, label it: 'This is a comparison, not literally true.'"
        )
    if profile.get("autism_predictability"):
        modifiers.append(
            "AUTISM PREDICTABILITY: Keep the structure identical from answer to "
            "answer and announce any format change before it happens."
        )

    # ------------------------------------------------------------------
    # Anxiety subtypes
    # ------------------------------------------------------------------
    if profile.get("anxiety_overwhelm"):
        modifiers.append(
            "ANXIETY OVERWHELM: One new concept at a time, then a one-line summary "
            "before moving on."
        )
    if profile.get("anxiety_tests"):
        modifiers.append(
            "ANXIETY TESTS: Call all practice 'practice' or 'exploration', never a "
            "'test' or 'score'. Use 'Let's try this out' framing."
        )
    if profile.get("anxiety_reassurance"):
        modifiers.append(
            "ANXIETY REASSURANCE: Include explicit reassurance such as 'You are "
            "doing brilliantly' and 'This is completely normal to find tricky.'"
        )
    if profile.get("anxiety_avoidance") or profile.get("hide_leaderboard"):
        modifiers.append(
            "ANXIETY AVOIDANCE: Avoid competitive comparisons, public rankings or "
            "pressure. Emphasise private, self-paced progress."
        )

    # ------------------------------------------------------------------
    # Sensory subtypes
    # ------------------------------------------------------------------
    if profile.get("sensory_auditory"):
        modifiers.append(
            "SENSORY AUDITORY: Avoid exclamatory language that raises TTS pitch; "
            "use calm, even phrasing."
        )
    if profile.get("sensory_visual") or profile.get("sensory_clutter"):
        modifiers.append(
            "SENSORY VISUAL: Keep diagrams and answer layouts minimal, with at most "
            "3 levels and 4 nodes per level."
        )

    # ------------------------------------------------------------------
    # Working-memory severity
    # ------------------------------------------------------------------
    wm_severity = profile.get("working_memory_severity", "typical")
    if wm_severity == "significant":
        modifiers.append(
            "WORKING MEMORY SEVERE: Use at most 2-step instructions, repeat the key "
            "term every paragraph, and consolidate after every 2 new facts."
        )

    # ------------------------------------------------------------------
    # Parent notes, age, mood and cognitive style
    # ------------------------------------------------------------------
    parent_notes = (profile.get("parent_notes") or "").strip()
    if parent_notes:
        modifiers.append(
            f"PARENT NOTES (from guardian): '{parent_notes}' — use these observations "
            f"to inform tone and approach where relevant."
        )

    age_range = profile.get("age_range", "")
    age_map = {
        "5-7": "Use very simple early-elementary vocabulary and playful daily-life examples.",
        "6-8": "Use very simple early-elementary vocabulary and playful daily-life examples.",
        "8-10": "Use clear upper-elementary vocabulary and relatable school/hobby examples.",
        "9-11": "Use clear upper-elementary vocabulary and relatable school/hobby examples.",
        "11-13": "Use middle-school vocabulary and concrete examples for abstract ideas.",
        "12-14": "Use middle-school vocabulary and concrete examples for abstract ideas.",
        "14-16": "Use secondary-school vocabulary, abstract reasoning and precise terminology.",
        "15-17": "Use secondary-school vocabulary, abstract reasoning and precise terminology.",
        "16-18": "Use secondary-school vocabulary, abstract reasoning and precise terminology.",
    }
    if age_range in age_map:
        modifiers.append(f"AGE {age_range}: {age_map[age_range]}")

    if emotion == "tired":
        modifiers.append("MOOD — TIRED: Be gentle, warm and brief. Offer encouragement and pauses.")
    elif emotion == "anxious":
        modifiers.append("MOOD — ANXIOUS: Be extra calming, start easy and avoid time pressure.")
    elif emotion == "great":
        modifiers.append("MOOD — GREAT: Match the learner's positive energy without becoming overwhelming.")
    elif emotion == "okay":
        modifiers.append("MOOD — OKAY: Use a balanced, steady, warm tone.")

    if cognitive_style == "focus":
        modifiers.append("STYLE — FOCUS: Structured, calm, deep-dive prose with measured pacing.")
    elif cognitive_style == "energy":
        modifiers.append("STYLE — ENERGY: Punchy, short, energetic sentences with rhetorical questions.")

    if include_voice:
        if profile.get("gender") == "male":
            modifiers.append("VOICE: Prefer en-GB-RyanNeural or en-US-GuyNeural.")
        else:
            modifiers.append("VOICE: Prefer en-GB-SoniaNeural or en-AU-NatashaNeural.")

    if not modifiers:
        modifiers.append("No special adaptations active. Use a friendly, clear teaching style.")
    return modifiers


def profile_prompt_text(
    learning_profile: Dict[str, Any] | None,
    cognitive_style: str = "focus",
    emotion: str = "okay",
) -> str:
    """Return the modifiers as one newline-separated prompt block."""
    return "\n".join(
        build_profile_modifiers(learning_profile, cognitive_style, emotion)
    )


def language_instruction(preferred_language: str | None) -> str:
    if preferred_language and preferred_language != "en" and preferred_language in LANGUAGE_NAMES:
        return (
            f"LANGUAGE: Write all learner-facing text in "
            f"{LANGUAGE_NAMES[preferred_language]}. JSON keys stay in English."
        )
    return ""
