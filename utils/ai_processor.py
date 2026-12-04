import os
import json
import requests
import re
from dotenv import load_dotenv
from utils.quiz_quality import (
    balance_correct_positions,
    build_fallback_quiz,
    merge_questions,
    validate_quiz_questions,
)
from utils.text_utils import sanitize_chapter_data, sanitize_syllabus

load_dotenv()

def get_ai_client():
    openrouter_key = os.getenv("OPENROUTER_API_KEY")
    groq_key = os.getenv("GROQ_API_KEY")
    return openrouter_key, groq_key


def get_gemini_key():
    return (os.getenv("GEMINI_API_KEY") or "").strip() or None

def clean_ai_json(raw_text):
    """Deep-clean AI responses for JSON parsing."""
    if not raw_text: 
        return "{}"
    
    # 1. Extract JSON block
    if "```json" in raw_text:
        raw_text = raw_text.split("```json")[-1].split("```")[0]
    elif "```" in raw_text:
        parts = raw_text.split("```")
        raw_text = parts[1] if len(parts) >= 3 else parts[-1]
    
    raw_text = raw_text.strip()
    
    # 2. Remove leading/trailing non-JSON characters
    raw_text = raw_text.lstrip('`\'"')
    raw_text = raw_text.rstrip('`\'"')
    
    # 3. Fix common JSON issues character by character
    result = []
    in_string = False
    prev_char = ''
    
    i = 0
    while i < len(raw_text):
        char = raw_text[i]
        
        # Handle escape sequences
        if char == '\\' and in_string:
            # Valid escape: check next char
            if i + 1 < len(raw_text):
                next_char = raw_text[i + 1]
                if next_char in ['"', '\\', '/', 'b', 'f', 'n', 'r', 't', 'u']:
                    result.append(char)
                    result.append(next_char)
                    i += 2
                    prev_char = next_char
                    continue
                elif next_char in ['\n', '\r']:
                    # Skip escape + newline (malformed)
                    i += 2
                    continue
            result.append(char)
            i += 1
        elif char == '"':
            # Check if it's escaped
            num_backslashes = 0
            for j in range(len(result) - 1, -1, -1):
                if result[j] == '\\':
                    num_backslashes += 1
                else:
                    break
            
            # If even number of backslashes, quote is not escaped
            if num_backslashes % 2 == 0:
                in_string = not in_string
            
            result.append(char)
            i += 1
        elif in_string:
            # Inside string: convert raw newlines
            if char == '\n':
                result.append('\\n')
            elif char == '\r':
                # Skip carriage returns
                if i + 1 < len(raw_text) and raw_text[i + 1] == '\n':
                    result.append('\\n')
                    i += 1
                else:
                    result.append('\\n')
            elif char == '\t':
                result.append('\\t')
            else:
                result.append(char)
            i += 1
            prev_char = char
        else:
            # Outside string
            if char in ['\n', '\r', '\t']:
                # Skip unless it's meaningful spacing
                i += 1
                continue
            result.append(char)
            i += 1
            prev_char = char
    
    cleaned = "".join(result).strip()
    
    # 4. Ensure it's valid JSON start/end
    if not cleaned.startswith('{') and not cleaned.startswith('['):
        cleaned = '{}'
    
    return cleaned

def call_llm(system_prompt, user_prompt, model=None, retries=5, image_data_url=None, force_openrouter=False, force_gemini=False, allow_fallback=True, _deadline=None):
    """
    Call an OpenAI-compatible chat endpoint.

    `image_data_url` enables optional vision OCR. When supplied we force the
    OpenRouter route so a vision-capable model can be selected with
    VISION_OCR_MODEL, while all existing text-only calls behave exactly as before.

    Fallback order for text-only calls:
        Groq -> Gemini -> OpenRouter
    `allow_fallback=False` prevents recursive fallback loops.
    """
    import time
    if _deadline is None:
        budget_sec = float(os.getenv("LLM_TOTAL_BUDGET_SEC", "75"))
        _deadline = time.monotonic() + max(15.0, budget_sec)
    openrouter_key, groq_key = get_ai_client()
    gemini_key = get_gemini_key()

    # 1. MODEL ROUTING LOGIC
    # Groq hosts bare models and namespaced models under known prefixes.
    GROQ_NAMESPACED_PREFIXES = ("meta-llama/", "openai/", "moonshotai/", "qwen/", "groq/", "canopylabs/")
    is_gemini = bool(force_gemini) or (bool(model) and model.lower().startswith(("gemini-", "models/gemini-")))
    is_groq = (
        not is_gemini
        and not force_openrouter
        and not image_data_url
        and bool(model)
        and ("/" not in model or model.startswith(GROQ_NAMESPACED_PREFIXES))
    )

    if image_data_url or force_openrouter:
        is_groq = False
        is_gemini = False

    if is_groq:
        url = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/") + "/chat/completions"
        headers = {"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"}
        api_name = "Groq"
    elif is_gemini:
        url = os.getenv("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai").rstrip("/") + "/chat/completions"
        headers = {"Authorization": f"Bearer {gemini_key}", "Content-Type": "application/json"}
        api_name = "Gemini"
        if not model:
            model = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite")
    else:
        url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/") + "/chat/completions"
        headers = {
            "Authorization": f"Bearer {openrouter_key}",
            "HTTP-Referer": "https://neurolearn.ai",
            "X-Title": "NeuroLearn AI",
            "Content-Type": "application/json"
        }
        api_name = "OpenRouter"
        if not model:
            # DYNAMIC FREE ROUTER: Automatically picks the best current FREE model
            model = os.getenv("PRIMARY_MODEL", "openrouter/free")

    user_content = user_prompt
    if image_data_url:
        user_content = [
            {"type": "text", "text": user_prompt},
            {"type": "image_url", "image_url": {"url": image_data_url}},
        ]

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content}
        ]
    }
    
    # Use strict JSON mode ONLY for text-only JSON requests. Vision OCR returns
    # plain text, so JSON mode stays off when an image is attached.
    if not image_data_url and ("json" in system_prompt.lower() or "json" in user_prompt.lower()):
        payload["response_format"] = {"type": "json_object"}

    last_error = None

    # Skip wasting retries if the active provider has no key configured, and cap primary
    # retries when fallbacks are available so Render's 100s proxy timeout is never hit.
    active_key = groq_key if is_groq else (gemini_key if is_gemini else openrouter_key)
    has_other_provider = bool(gemini_key or openrouter_key) if is_groq else bool(groq_key or openrouter_key or gemini_key)
    if not active_key and allow_fallback:
        effective_retries = 0
    elif allow_fallback and has_other_provider:
        effective_retries = min(retries, 2)
    else:
        effective_retries = retries

    # Exponential backoff retry loop (bounded by total wall-clock budget for Render's 100s proxy)
    for attempt in range(effective_retries):
        remaining = _deadline - time.monotonic()
        if remaining <= 4.0 and attempt > 0:
            break
        req_timeout = min(25.0, max(8.0, remaining - 2.0)) if remaining > 2.0 else 8.0
        try:
            print(f"Routing to {api_name} | Model: {model} | Attempt {attempt+1}/{effective_retries}")
            response = requests.post(url, headers=headers, json=payload, timeout=req_timeout)
            response.raise_for_status()
            data = response.json()
            content = data.get('choices', [{}])[0].get('message', {}).get('content', '')
            
            if not content or not content.strip():
                raise ValueError(f"Empty response from {api_name}")
            
            return content
            
        except requests.exceptions.HTTPError as e:
            last_error = e
            status_code = getattr(response, 'status_code', None) if 'response' in locals() else None
            print(f"⚠️ HTTP Error ({api_name} | {payload['model']}): {str(e)} | Status: {status_code}")
            
            # Retry on 429, 500, 502, 503
            if status_code in [429, 500, 502, 503, 529]:
                # Rotate among ACTIVE Groq models on Rate Limit (429) to avoid decommissioning
                if is_groq and status_code == 429:
                    # Rotate through confirmed LIVE Groq models (verified Sep 2026)
                    if payload["model"] == "openai/gpt-oss-20b":
                        payload["model"] = "openai/gpt-oss-120b"
                    elif payload["model"] == "openai/gpt-oss-120b":
                        payload["model"] = "qwen/qwen3.8-27b"
                    else:
                        payload["model"] = "openai/gpt-oss-20b"
                    print(f"🔄 Rotating to Groq backup model: {payload['model']}")
                if attempt + 1 < effective_retries:
                    delay = min(3.5, (2 ** attempt) + 0.5)
                    print(f"🔄 Retrying {api_name} in {delay}s...")
                    time.sleep(delay)
                continue
            break # Break on 400 Bad Request
            
        except Exception as e:
            last_error = e
            print(f"CRITICAL LLM ERROR ({api_name} | {payload['model']}): {str(e)}")
            if attempt + 1 < effective_retries:
                time.sleep(1)
            continue
            
    print(f"❌ LLM EXHAUSTED after {effective_retries} retries ({api_name} | {model})")

    if allow_fallback and not image_data_url:
        remaining = _deadline - time.monotonic()
        fallback_retries = 1 if remaining < 35.0 else 2
        gemini_model = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite")
        openrouter_model = (
            os.getenv("OPENROUTER_FALLBACK_MODEL")
            or os.getenv("PRIMARY_MODEL")
            or "openrouter/free"
        )
        groq_fallback_model = os.getenv("FALLBACK_MODEL", "openai/gpt-oss-20b")

        if is_groq:
            # Chain: Groq -> Gemini -> OpenRouter
            if gemini_key:
                try:
                    print(f"FALLING BACK TO GEMINI | Model: {gemini_model}")
                    return call_llm(
                        system_prompt,
                        user_prompt,
                        model=gemini_model,
                        retries=fallback_retries,
                        force_gemini=True,
                        allow_fallback=False,
                        _deadline=_deadline,
                    )
                except Exception as gem_exc:
                    last_error = gem_exc
                    print(f"⚠️ Gemini fallback failed: {gem_exc}")
            else:
                print("⚠️ Gemini fallback skipped: GEMINI_API_KEY is not configured")

            if openrouter_key:
                print(f"FALLING BACK TO OPENROUTER | Model: {openrouter_model}")
                return call_llm(
                    system_prompt,
                    user_prompt,
                    model=openrouter_model,
                    retries=fallback_retries,
                    force_openrouter=True,
                    allow_fallback=False,
                    _deadline=_deadline,
                )
            print("⚠️ OpenRouter fallback skipped: OPENROUTER_API_KEY is not configured")

        elif is_gemini:
            # Chain from Gemini: OpenRouter -> Groq
            if openrouter_key:
                try:
                    print(f"FALLING BACK TO OPENROUTER | Model: {openrouter_model}")
                    return call_llm(
                        system_prompt,
                        user_prompt,
                        model=openrouter_model,
                        retries=fallback_retries,
                        force_openrouter=True,
                        allow_fallback=False,
                        _deadline=_deadline,
                    )
                except Exception as or_exc:
                    last_error = or_exc
                    print(f"⚠️ OpenRouter fallback failed: {or_exc}")
            if groq_key:
                print(f"FALLING BACK TO GROQ | Model: {groq_fallback_model}")
                return call_llm(
                    system_prompt,
                    user_prompt,
                    model=groq_fallback_model,
                    retries=fallback_retries,
                    allow_fallback=False,
                    _deadline=_deadline,
                )
        else:
            # OpenRouter primary/direct: recover on Gemini -> Groq
            if gemini_key:
                try:
                    print(f"FALLING BACK TO GEMINI | Model: {gemini_model}")
                    return call_llm(
                        system_prompt,
                        user_prompt,
                        model=gemini_model,
                        retries=fallback_retries,
                        force_gemini=True,
                        allow_fallback=False,
                        _deadline=_deadline,
                    )
                except Exception as gem_exc:
                    last_error = gem_exc
            if groq_key:
                print(f"FALLING BACK TO GROQ | Model: {groq_fallback_model}")
                return call_llm(
                    system_prompt,
                    user_prompt,
                    model=groq_fallback_model,
                    retries=fallback_retries,
                    allow_fallback=False,
                    _deadline=_deadline,
                )

    if last_error is not None:
        raise last_error
    raise RuntimeError(f"LLM call failed after {retries} retries with no error captured ({api_name} | {model})")

def extract_text_from_pdf(pdf_file):
    from PyPDF2 import PdfReader
    try:
        reader = PdfReader(pdf_file)
        text = ""
        for page in reader.pages:
            content = page.extract_text()
            if content:
                text += content + " "
        return text.strip()
    except Exception as e:
        raise ValueError(f"Failed to extract PDF: {str(e)}")

def sample_text_distributed(text, max_chars=32000, parts=8):
    """
    Sample evenly across the *whole* document instead of truncating the first
    N characters.  This keeps syllabus generation representative when a learner
    uploads multiple long documents or a 200-page textbook.
    """
    text = text or ""
    if len(text) <= max_chars:
        return text
    parts = max(3, int(parts))
    window = max(1200, max_chars // parts)
    step = max(1, (len(text) - window) // max(1, parts - 1))
    pieces = []
    seen_ranges = []
    for i in range(parts):
        start = min(len(text) - window, i * step)
        end = min(len(text), start + window)
        # Avoid exact duplicate windows for short texts.
        if seen_ranges and start <= seen_ranges[-1][1]:
            continue
        seen_ranges.append((start, end))
        pieces.append(text[start:end].strip())
    return "\n\n[...]\n\n".join(p for p in pieces if p)


def generate_syllabus(raw_text, preferred_language="en", source_names=None):
    system_prompt = (
        "You are an expert curriculum designer. Return ONLY raw valid JSON with no markdown, "
        "no backticks, no explanation. Every natural-language value must be plain prose: never "
        "use **bold**, ## headings, --- dividers, bullet markers, or Markdown tables."
    )
    
    lang_instruction = ""
    if preferred_language and preferred_language != "en" and preferred_language in LANGUAGE_NAMES:
        lang_name = LANGUAGE_NAMES[preferred_language]
        lang_instruction = f"\nCRITICAL: You must generate all text fields (topic_title, title, subtitle, content_slice, etc) in {lang_name}. The JSON keys must strictly remain in English!"

    source_line = ""
    if source_names:
        source_line = "\nSOURCE DOCUMENTS: " + ", ".join(str(s) for s in source_names[:20])

    # Distributed sampling covers the full multi-document upload instead of
    # blindly truncating at 30k characters.
    sampled_content = sample_text_distributed(raw_text, max_chars=32000, parts=8)

    user_prompt = f"""
    Analyze the following content and create a structured learning syllabus.
    CRITICAL: You MUST create between 7-10 Chapters to provide comprehensive coverage of the content.
    {lang_instruction}
    {source_line}
    
    For EACH chapter, you MUST extract a targeted content_slice (approx 100-200 words) — this should be 
    a highly concentrated summary or excerpt from the source material covering that chapter's topic. 
    It must capture the most essential facts and concepts for that chapter.
    
    For EACH chapter, also list the prerequisite concepts a learner should already know
    BEFORE that chapter. Be honest: if a chapter assumes earlier vocabulary or skills,
    put them in `prerequisites`. Use [] when there are none.
    
    Content (sampled across the full upload):
    {sampled_content}
    
    Return this exact JSON format:
    {{
      "topic_title": "string — overall topic name",
      "subject_domain": "string — e.g. Biology, History, Mathematics",
      "total_chapters": 10,
      "overall_difficulty": "beginner|intermediate|advanced",
      "chapters": [
        {{
          "id": 1,
          "title": "string",
          "subtitle": "string",
          "key_concepts": ["concept1", "concept2", "concept3"],
          "prerequisites": ["prior concept or skill"],
          "estimated_minutes": 5,
          "difficulty": "beginner|intermediate|advanced",
          "content_slice": "string — MUST be a concise summary/excerpt of 100-200 words extracted directly from the source material covering this chapter's key facts."
        }}
      ],
      "prerequisite_warning": "string | null — overall warning if the upload assumes missing prior knowledge"
    }}
    """
    # openai/gpt-oss-20b: confirmed LIVE on this Groq account (verified Sep 2026)
    # Fast, high-quality, free tier. Falls back to gpt-oss-120b on 429.
    model = os.getenv("SYLLABUS_MODEL", "openai/gpt-oss-20b")
    raw_response = call_llm(system_prompt, user_prompt, model=model)
    cleaned = clean_ai_json(raw_response)
    
    try:
        result = json.loads(cleaned, strict=False)
        # Ensure prerequisite fields always exist for downstream gap analysis.
        for chapter in result.get("chapters", []) or []:
            if not isinstance(chapter.get("prerequisites"), list):
                chapter["prerequisites"] = []
        result.setdefault("prerequisite_warning", None)
        return sanitize_syllabus(result)
    except json.JSONDecodeError as e:
        print(f"JSON Parse Error in generate_syllabus: {str(e)}")
        print(f"Raw Response: {raw_response[:500]}")
        print(f"Cleaned: {cleaned[:500]}")
        # Return a minimal valid syllabus as fallback
        return {
            "topic_title": "Learning Module",
            "subject_domain": "General",
            "total_chapters": 1,
            "overall_difficulty": "beginner",
            "chapters": [{
                "id": 1,
                "title": "Introduction",
                "subtitle": "Getting Started",
                "key_concepts": ["basics"],
                "prerequisites": [],
                "estimated_minutes": 5,
                "difficulty": "beginner",
                "content_slice": raw_text[:1000]
            }],
            "prerequisite_warning": None
        }

LANGUAGE_NAMES = {"hi": "Hindi", "mr": "Marathi", "ta": "Tamil", "te": "Telugu", "en": "English"}

QUIZ_QUALITY_RULES = """
1. Write exactly 5 questions. Each question must test a DIFFERENT key concept.
2. Every question must be answerable using only the narration_script. Never test outside trivia.
3. Exactly one option is unambiguously correct. The other three must be plausible, mutually exclusive distractors from the same category.
4. Options must be real content, never placeholders such as "A", "B", "Option C", "Alternative A", "string", or "all/none of the above".
5. Keep all four options similar in length and grammar. Do not make the correct answer noticeably longer, shorter, or more technical.
6. Avoid joke choices, absurd choices, trick wording, double negatives, and meta questions like "What is the main topic of this chapter?".
7. Do not reveal the answer through wording. Make the learner compare real ideas.
8. Vary the correct answer position across 0, 1, 2, and 3. Never place every correct answer first.
9. explanation must state why the correct option is right AND why one likely distractor is wrong.
10. concept_tag must match one of the chapter's key concepts exactly.
"""


def _repair_quiz_questions(
    chapter,
    narration,
    key_concepts,
    difficulty,
    model,
):
    """Ask once for a focused replacement when the first quiz fails quality checks."""
    system_prompt = (
        "You write rigorous, fair multiple-choice checks for a learning app. "
        "Return ONLY JSON in the form {\"quiz_questions\": [...]}. "
        "Every text value must be plain prose with no Markdown."
    )
    user_prompt = f"""
Chapter: {chapter.get('title', 'Chapter')}
Key concepts: {", ".join(str(c) for c in (key_concepts or [])[:8]) or "infer from the lesson"}
Target difficulty: {difficulty}

=== LESSON NARRATION ===
{narration[:14000]}

=== QUIZ QUALITY RULES (MANDATORY) ===
{QUIZ_QUALITY_RULES}

Return exactly:
{{
  "quiz_questions": [
    {{
      "question": "specific question ending with ?",
      "options": ["correct answer", "plausible wrong answer", "plausible wrong answer", "plausible wrong answer"],
      "correct": 0,
      "explanation": "why the correct answer is right and a distractor is wrong",
      "concept_tag": "exact key concept",
      "difficulty": "{difficulty}"
    }}
  ]
}}
"""
    raw = call_llm(system_prompt, user_prompt, model=model, retries=2)
    parsed = json.loads(clean_ai_json(raw), strict=False)
    if isinstance(parsed, dict):
        return parsed.get("quiz_questions") or []
    if isinstance(parsed, list):
        return parsed
    return []


def process_chapter(chapter, cognitive_style, gender, emotion, learning_profile, raw_text="", assigned_game="true_false_blitz", preferred_language="en", topic_id=None, target_difficulty=None, weak_concepts=None):
    """Generate a fully personalized chapter using ALL profile data."""
    
    # === BUILD COMPREHENSIVE PROFILE MODIFIERS ===
    modifiers = []
    
    # Learning Needs
    if learning_profile.get("has_adhd"):
        modifiers.append("ADHD ADAPTATION: Use very short paragraphs (2-3 sentences max). Include pattern-breaks and surprising facts every 3-4 sentences. Use bullet-style thinking. Add 'checkpoint' summaries frequently. Keep energy varied — alternate between calm explanation and exciting reveals.")
    
    if learning_profile.get("has_dyslexia"):
        modifiers.append("DYSLEXIA ADAPTATION: Use simple, phonetically regular words. Keep sentences under 15 words. Avoid complex multi-syllable jargon. Use lots of concrete examples instead of abstract descriptions. Repeat key terms in slightly different ways to reinforce understanding.")
    
    if learning_profile.get("has_autism"):
        modifiers.append("AUTISM ADAPTATION: Use concrete, literal language — avoid metaphors, idioms, and sarcasm. Provide very clear structure with explicit transitions ('First... Next... Finally...'). Be precise and specific. Avoid ambiguous phrasing. Use factual, predictable language patterns.")
    
    if learning_profile.get("has_anxiety"):
        modifiers.append("ANXIETY ADAPTATION: Use a calming, reassuring tone throughout. Break complex ideas into very small, manageable steps. Include frequent encouragements like 'You're doing well' or 'This is completely normal to find challenging'. Never use alarming or pressuring language. Frame mistakes as positive learning opportunities.")
    
    if learning_profile.get("slow_processing"):
        modifiers.append("SLOW PROCESSING ADAPTATION: Speak at a measured, unhurried pace. Use shorter sentences with clear pauses between ideas. Repeat key points using different words. Give the listener time to absorb each concept before moving on. Summarize before introducing new material.")
    
    if learning_profile.get("working_memory"):
        modifiers.append("WORKING MEMORY ADAPTATION: Use numbered lists and clear sequencing. Repeat key terms frequently. Provide mini-summaries after every 2-3 new concepts. Use mnemonics and memory hooks. Keep the thread of the topic very explicit — always connect back to the main idea.")
    
    if learning_profile.get("sensory_sensitive"):
        modifiers.append("SENSORY SENSITIVITY ADAPTATION: Use a calm, even, predictable tone throughout. Avoid sudden shifts in energy or style. No exclamation marks or aggressive language. Keep descriptions gentle and measured. Avoid overwhelming lists of details.")
    
    # Confidence Level
    confidence = learning_profile.get("confidence_level", "medium")
    if confidence == "low":
        modifiers.append("LOW CONFIDENCE: Be extra encouraging and supportive. Celebrate small wins. Use phrases like 'You might already know this...' and 'Great job getting this far!'. Start with the easiest concepts first and build up gradually. Never assume prior knowledge.")
    elif confidence == "high":
        modifiers.append("HIGH CONFIDENCE: Challenge the learner with deeper insights and 'did you know?' facts. Use a slightly more advanced vocabulary. Include extension questions that provoke critical thinking. Be enthusiastic but don't over-explain basics.")
    
    # ADHD SUBTYPE-SPECIFIC MODIFIERS
    adhd_subtype = learning_profile.get("adhd_subtype", "typical")
    if adhd_subtype == "adhd_hyperfocus":
        interests = ", ".join(learning_profile.get("special_interests", [])[:3]) or "technology"
        modifiers.append(f"ADHD HYPERFOCUS: The student hyperfocuses on specific interests ({interests}). Where possible, draw analogies and examples from these interest areas. Build bridges: 'This is like how [interest] works...' Use these topics as entry points into abstract concepts.")

    if adhd_subtype == "adhd_severe":
        modifiers.append("ADHD SEVERE: Use maximum pattern-breaking. Every paragraph must start with a different structural form — question, fact-bomb, story hook, challenge. Include '⚡ QUICK CHECK' callouts every 2-3 paragraphs. Keep each idea to 1-2 sentences. Use dashes and line breaks aggressively.")

    session_length = learning_profile.get("session_length_pref", 10)
    if session_length <= 5:
        modifiers.append(f"MICRO-SESSION MODE: This learner prefers sessions of {session_length} minutes maximum. Make the narration ultra-dense but short. Use bullet-style thinking. Prioritise the 3 most critical concepts only.")

    # DYSLEXIA SUBTYPES
    if learning_profile.get("dyslexia_tracking"):
        modifiers.append("DYSLEXIA TRACKING: The student loses their place while reading. Use very short paragraphs (2-3 sentences max). Add blank lines between every paragraph. Start each new idea on a new line. Avoid long sentences that wrap. Never use more than 60 characters per sentence.")

    if learning_profile.get("irlen_syndrome"):
        modifiers.append("IRLEN SYNDROME: Student is sensitive to high-contrast black-on-white text. The UI will apply a tinted overlay. Narration should be structured to work with audio-first delivery — the visual display is secondary.")

    # DYSGRAPHIA
    if learning_profile.get("has_dysgraphia"):
        modifiers.append("DYSGRAPHIA: This student struggles with writing. ALL quiz questions must be multiple-choice — never open text. Game items must use drag/drop or true-false — never typed input. Use voice-first framing: 'You can say your answer aloud.'")

    if learning_profile.get("dysgraphia_organisation"):
        modifiers.append("DYSGRAPHIA ORGANISATION: Student struggles to organise written thoughts. The narration should model organised thinking explicitly: use numbered lists, clear transitions ('First... The reason for this is... This means that...'), and show how ideas connect.")

    # DYSCALCULIA
    if learning_profile.get("has_dyscalculia"):
        modifiers.append("DYSCALCULIA: Student has difficulty with numbers and sequences. Replace all numerical examples with concrete visual analogies (e.g. 'imagine 10 apples' not 'a quantity of 10'). Show sequences as 'first this happens, then this happens' with explicit ordering language. Never use percentages without a visual metaphor.")

    # AUTISM SUBTYPES
    if learning_profile.get("autism_routine"):
        modifiers.append("AUTISM ROUTINE: Begin every lecture with an explicit 'Today's plan' section listing exactly what will be covered, in order. Use this exact format: 'In this chapter, we will: (1) ... (2) ... (3) ...' Never introduce unexpected topics. Summarise at the end: 'We have now covered: (1) ... (2) ... (3)...'")

    if learning_profile.get("autism_special_interest") and learning_profile.get("special_interests"):
        interests = ", ".join(learning_profile.get("special_interests", [])[:2])
        modifiers.append(f"AUTISM SPECIAL INTEREST: Whenever introducing abstract concepts, connect them to {interests} first. This is highly motivating for this student. Lead with the familiar before the new.")

    if learning_profile.get("autism_literal"):
        modifiers.append("AUTISM LITERAL LANGUAGE: Use ONLY concrete, literal language. Avoid all idioms ('piece of cake', 'on the fence'), metaphors, sarcasm, and implied meanings. If an analogy must be used, explicitly flag it: 'This is a comparison, not literally true: [analogy].' Be precise with numbers, avoid approximations unless labeled as such.")

    # ANXIETY SUBTYPES
    if learning_profile.get("anxiety_overwhelm"):
        modifiers.append("ANXIETY OVERWHELM: Present information in the smallest possible chunks. Never introduce more than ONE new concept per paragraph. After each new concept, pause with a summary: 'So far, all you need to remember is: [one thing].' Before moving to the next concept, explicitly say 'You've got that. Now here's the next piece.'")

    if learning_profile.get("anxiety_tests"):
        modifiers.append("ANXIETY TESTS: Frame all quiz and game elements as 'practice' or 'exploration', never as 'test' or 'score'. Use language like 'Let's try this out' and 'There's no wrong answer here, just checking in.' Quiz questions should use past-tense framing: 'We just talked about...' to anchor the question in safe, known territory.")

    if learning_profile.get("anxiety_reassurance"):
        modifiers.append("ANXIETY REASSURANCE: Include explicit reassurance phrases every 3-4 paragraphs: phrases like 'You are doing brilliantly', 'This is completely normal to find tricky', 'Many people find this part interesting once it clicks.' Never use phrases that imply the student should already know something.")

    # SENSORY SUBTYPES
    if learning_profile.get("sensory_auditory"):
        modifiers.append("SENSORY AUDITORY: Adjust TTS to tts_rate: '-15%' and tts_pitch: '-3Hz' for a lower, calmer audio experience. Avoid exclamatory language that would cause the TTS to raise its inflection. No sound effects or musical stingers should play around this learner's content.")

    if learning_profile.get("sensory_visual"):
        modifiers.append("SENSORY VISUAL: The UI will apply a reduced-stimulation mode — no animations, muted palette. The narration visualization (mermaid diagram) should use minimal branching — no more than 3 levels deep, no more than 4 nodes per level. Simple mindmaps only.")

    # WORKING MEMORY SEVERITY
    wm_severity = learning_profile.get("working_memory_severity", "typical")
    if wm_severity == "significant":
        modifiers.append("WORKING MEMORY SEVERE: Use only 2-step instructions at most. Repeat the chapter's key term in every paragraph — do not assume the reader holds it in mind. After every 2 new pieces of information, add a consolidation line: 'Remember: [concept 1] and [concept 2] — that is all.' Use bold text markers for the single most important term per paragraph.")

    # PARENT NOTES
    parent_notes = learning_profile.get("parent_notes", "").strip()
    if parent_notes:
        modifiers.append(f"PARENT NOTES (from guardian): '{parent_notes}' — incorporate these observations to inform tone and approach where relevant.")

    # Age Range
    age_range = learning_profile.get("age_range", "")
    if age_range:
        if age_range in ["5-7", "6-8"]:
            modifiers.append(f"AGE {age_range}: Use very simple vocabulary suitable for early elementary. Use playful, story-like language. Relate everything to daily activities a young child would understand (school, home, playing, eating).")
        elif age_range in ["8-10", "9-11"]:
            modifiers.append(f"AGE {age_range}: Use clear, age-appropriate vocabulary for upper elementary. Include relatable examples from school life, hobbies, and popular culture appropriate for this age. Can introduce some subject-specific terms with explanation.")
        elif age_range in ["11-13", "12-14"]:
            modifiers.append(f"AGE {age_range}: Use middle-school level vocabulary. Can handle more abstract concepts with concrete examples. Include interesting facts and connections to real-world applications to maintain engagement.")
        elif age_range in ["14-16", "15-17", "16-18"]:
            modifiers.append(f"AGE {age_range}: Use secondary-school level vocabulary. Can handle complex ideas, abstract reasoning, and subject-specific terminology. Be direct and intellectually engaging.")
    
    # Emotional State
    if emotion == "great":
        modifiers.append("MOOD — GREAT: The learner is feeling fantastic! Match their energy with an enthusiastic, upbeat tone. Use exciting language, celebrate the joy of learning, and maintain high engagement. Include fun challenges.")
    elif emotion == "okay":
        modifiers.append("MOOD — OKAY: The learner is in a neutral mood. Use a balanced, steady, warm tone. Be engaging but not overwhelming. Maintain a comfortable pace.")
    elif emotion == "tired":
        modifiers.append("MOOD — TIRED: The learner is tired. Be gentle, supportive, and use a lower-energy but warm tone. Keep sections shorter. Include encouraging pauses like 'Take your time with this one.' Don't demand too much cognitive effort at once.")
    elif emotion == "anxious":
        modifiers.append("MOOD — ANXIOUS: The learner is feeling anxious. Be extra calming and reassuring. Start with something easy and familiar. Use phrases like 'Don't worry, we'll go through this step by step.' Avoid time pressure language. Create a safe learning space through words.")
    
    # Cognitive Style
    if cognitive_style == "focus":
        modifiers.append("STYLE — FOCUS MODE: Use structured, calm, deep-dive prose. Rich explanations with layered detail. Measured pacing. Think 'documentary narrator' style — thoughtful, wise, and clear.")
    elif cognitive_style == "energy":
        modifiers.append("STYLE — ENERGY MODE: Use punchy, fast-paced, energetic language! Short impactful sentences. Think 'hype coach' — exciting, dynamic, with rhythm and drive. Use rhetorical questions to maintain engagement.")
    
    active_modifiers_text = "\n".join(modifiers) if modifiers else "No special adaptations needed. Use a friendly, clear teaching style."

    # === MULTILINGUAL SUPPORT ===
    if preferred_language and preferred_language != "en" and preferred_language in LANGUAGE_NAMES:
        lang_name = LANGUAGE_NAMES[preferred_language]
        active_modifiers_text += f"\nLANGUAGE: Generate the entire narration_script in {lang_name}. All game item statements, quiz questions, options, and explanations must also be in {lang_name}. Only the JSON keys stay in English."
    
    # === VOICE SELECTION ===
    if gender == "male":
        voice_options = "en-GB-RyanNeural or en-US-GuyNeural"
    else:
        voice_options = "en-GB-SoniaNeural or en-AU-NatashaNeural"
    
    # === DETERMINE TTS PARAMETERS FROM PROFILE ===
    tts_guidance = ""
    if learning_profile.get("slow_processing") or emotion == "tired":
        tts_guidance = 'Use tts_rate: "-10%" for slower pace.'
    elif cognitive_style == "energy" and emotion == "great":
        tts_guidance = 'Use tts_rate: "+10%" for energetic pace.'
    else:
        tts_guidance = 'Use tts_rate: "+0%" for balanced pace.'
    
    # === RAG GROUNDING (topic knowledge base) ===
    # Retrieve the most relevant chunks for this chapter + any weak concepts.
    rag_chunks = []
    rag_context = ""
    try:
        if topic_id:
            from utils.rag_engine import format_context_with_citations, retrieve_context

            retrieval_query = " ".join(
                [str(chapter.get("title", ""))]
                + [str(c) for c in (chapter.get("key_concepts") or [])[:6]]
                + [str(c) for c in (weak_concepts or [])[:6]]
                + [str(chapter.get("subtitle", ""))]
            ).strip()
            rag_chunks = retrieve_context(topic_id, retrieval_query, top_k=6)
            rag_context = format_context_with_citations(rag_chunks, max_chars=16000)
    except Exception as rag_exc:
        print(f"⚠️ [PROCESS-CHAPTER] RAG retrieval unavailable: {rag_exc}")

    # === BUILD AI PROMPT ===
    # Use the comprehensive content_slice from syllabus, plus RAG context.
    content_context = chapter.get('content_slice', chapter.get('subtitle', chapter['title']))
    effective_difficulty = (target_difficulty or chapter.get('difficulty') or 'intermediate').lower()
    weak_concepts = [str(c) for c in (weak_concepts or []) if str(c).strip()]
    weak_concept_instruction = ""
    if weak_concepts:
        weak_concept_instruction = (
            "REMEDIATION FOCUS: The learner previously struggled with these concepts: "
            + ", ".join(weak_concepts[:6])
            + ". Re-teach each one explicitly with a fresh concrete example, check understanding, "
              "and connect it to the chapter's main idea. Do not shame or pressure the learner."
        )
    
    system_prompt = """You are an expert educational AI that creates deeply personalized, comprehensive learning content. 
You MUST create thorough, detailed lectures that fully cover the promised chapter topic—not just brief introductions.
Return ONLY raw valid JSON. No markdown, no backticks, no explanation.
Every natural-language value (narration_script, titles, instructions, explanations, tips) must be plain prose.
Never use **bold**, ## headings, --- dividers, bullet markers, backticks, or Markdown tables inside any text field."""

    if assigned_game == "true_false_blitz":
        game_items_prompt = '''"game_items": [
    {"text": "Statement 1 derived strictly from lecture", "is_target": true, "explanation": "Why this is true"},
    {"text": "Statement 2 derived strictly from lecture", "is_target": false, "explanation": "Why this is false"},
    {"text": "Statement 3 derived strictly from lecture", "is_target": true, "explanation": "Why this is true"}
  ]'''
    elif assigned_game == "concept_connect":
        game_items_prompt = '''"game_items": [
    {"left": "Key Concept 1", "right": "Matching Definition or Example 1"},
    {"left": "Key Concept 2", "right": "Matching Definition or Example 2"},
    {"left": "Key Concept 3", "right": "Matching Definition or Example 3"}
  ]'''
    elif assigned_game == "sequence_sort":
        game_items_prompt = '''"game_items": [
    {"step": 1, "text": "First chronological or logical step"},
    {"step": 2, "text": "Second step"},
    {"step": 3, "text": "Third step"}
  ]'''
    elif assigned_game == "label_match":
        game_items_prompt = '''"game_items": [
    {"text": "Item A", "category": "left"},
    {"text": "Item B", "category": "right"},
    {"text": "Item C", "category": "left"}
  ],
  "category_left": "Category A (e.g. Fact)",
  "category_right": "Category B (e.g. Myth)"'''
    elif assigned_game == "code_drop":
        game_items_prompt = '''"game_items": [
    {"prompt": "Fix this key logic or code gap", "target": "correct_piece", "options": ["correct_piece", "wrong_piece_1", "wrong_piece_2"]}
  ]'''
    elif assigned_game == "orbit_launcher":
        game_items_prompt = '''"game_items": [
    {
      "round_id": 1,
      "prompt": "Clear question here?",
      "max_shots": 3,
      "slingshot": { "x": 120, "y": 300 },
      "planets": [
        {"id": "p1", "label": "Correct Option", "is_correct": true, "x": 650, "y": 200, "radius": 45, "mass": 1200, "color": "#ff5722", "orbit_speed": 0.015, "orbit_radius": 30},
        {"id": "p2", "label": "Wrong Option 1", "is_correct": false, "x": 550, "y": 420, "radius": 55, "mass": 2200, "color": "#ffb300", "orbit_speed": -0.01, "orbit_radius": 20},
        {"id": "p3", "label": "Wrong Option 2", "is_correct": false, "x": 420, "y": 180, "radius": 40, "mass": 900, "color": "#81d4fa", "orbit_speed": 0.02, "orbit_radius": 15}
      ]
    }
  ]'''
    else:
        game_items_prompt = '''"game_items": []'''

    user_prompt = f"""Generate a COMPREHENSIVE, in-depth learning module for:
Chapter: "{chapter['title']}"
Key Concepts: {", ".join(chapter.get('key_concepts', [])[:5])}
Target Difficulty: {effective_difficulty}
{weak_concept_instruction}

SOURCE MATERIAL (Use this to build a DETAILED, THOROUGH lecture):
{rag_context if rag_context else sample_text_distributed(raw_text, max_chars=28000, parts=8) if raw_text else content_context[:5000]}

=== LEARNER PROFILE (YOU MUST FOLLOW THESE ADAPTATIONS) ===
{active_modifiers_text}

=== VOICE GUIDANCE ===
Select narrator_voice from: {voice_options}
{tts_guidance}

=== VISUALIZATION ===
Create a valid mermaid.js mindmap for this chapter.
CRITICAL MERMAID SYNTAX RULES:
1. The very first line MUST be exactly `mindmap` (no brackets, no parentheses).
2. The second line must be indented and use double parentheses for the root node, exactly like: `  root((Topic Name))`
3. Use strict 2-space nesting. Do not use colons or assignments.
Example format:
mindmap
  root((Machine Learning))
    Supervised
      Labeled Data
    Unsupervised
      Clustering

=== QUIZ QUALITY RULES (MANDATORY) ===
{QUIZ_QUALITY_RULES}

Return this exact JSON structure:
{{
  "chapter_id": {chapter['id']},
  "narration_script": "string — ⚠️ MANDATORY REQUIREMENT: Generate a COMPREHENSIVE, DETAILED lecture of MINIMUM 1500-2000 words. You MUST strictly adopt the vocabulary, tone, and complexity dictated by the AGE and cognitive modifiers in the LEARNER PROFILE. Provide 2-3 relatable real-world examples that match their age. Write in a conversational tone. Every statement should have supporting detail.",
  "narrator_voice": "exact voice ID from options above",
  "tts_rate": "rate string like -10% or +5% or +0%",
  "tts_pitch": "pitch string like -2Hz or +3Hz or +0Hz",
  "visualization": {{
    "type": "mindmap",
    "title": "string — descriptive title for the diagram",
    "mermaid_code": "string — valid mermaid mindmap code"
  }},
  "game_type": "{assigned_game}",
  "game_title": "string — engaging game title",
  "game_instruction": "string — clear instructions",
  "game_difficulty": "easy|medium|hard",
  "game_note": "CRITICAL: The game_items MUST explicitly test the unique content presented in the narration_script. The language and concepts MUST perfectly match the learner's AGE group.",
  {game_items_prompt},
  "quiz_questions_note": "CRITICAL: Generate 5 high-quality questions. All quiz questions & explanations MUST use vocabulary strictly appropriate for the learner's AGE. Each question MUST include a concept_tag from the chapter's key concepts and a difficulty (easy|medium|hard) matching the TARGET difficulty. If remediation concepts are listed above, include at least one question that checks each one. Follow every QUIZ QUALITY RULE above.",
  "quiz_questions": [
    {{
      "question": "string — MUST test specific knowledge taught in the narration_script",
      "options": ["actual correct answer text", "actual plausible distractor", "actual plausible distractor", "actual plausible distractor"],
      "correct": 0,
      "explanation": "string — reference the lecture",
      "concept_tag": "exact key concept name",
      "difficulty": "{effective_difficulty}"
    }},
    {{
      "question": "string — MUST test specific knowledge taught in the narration_script",
      "options": ["actual correct answer text", "actual plausible distractor", "actual plausible distractor", "actual plausible distractor"],
      "correct": 1,
      "explanation": "string — reference the lecture",
      "concept_tag": "exact key concept name",
      "difficulty": "{effective_difficulty}"
    }},
    {{
      "question": "string — MUST test specific knowledge taught in the narration_script",
      "options": ["actual correct answer text", "actual plausible distractor", "actual plausible distractor", "actual plausible distractor"],
      "correct": 2,
      "explanation": "string — reference the lecture",
      "concept_tag": "exact key concept name",
      "difficulty": "{effective_difficulty}"
    }},
    {{
      "question": "string — MUST test specific knowledge taught in the narration_script",
      "options": ["actual correct answer text", "actual plausible distractor", "actual plausible distractor", "actual plausible distractor"],
      "correct": 3,
      "explanation": "string — reference the lecture",
      "concept_tag": "exact key concept name",
      "difficulty": "{effective_difficulty}"
    }}
  ],
  "xp_reward": 250,
  "badge_name": "string — creative badge name",
  "badge_emoji": "string — single emoji",
  "improvement_tip": "string — personalized tip based on learner profile",
  "key_concepts": ["concept1", "concept2", "concept3"],
  "source_citations": ["exact citations from the supplied source extracts that support this chapter"]
}}"""

    print(f"\n📋 [PROCESS-CHAPTER] Chapter: {chapter['title']}")
    print(f"   Profile modifiers: {len(modifiers)} active")
    print(f"   Cognitive style: {cognitive_style}")
    print(f"   Emotion: {emotion}")
    print(f"   Gender: {gender}")
    
    # openai/gpt-oss-20b: confirmed LIVE on this Groq account (verified Sep 2026)
    model = os.getenv("CHAPTER_MODEL", "openai/gpt-oss-20b")
    
    # ⭐ VALIDATION LOOP: Ensure comprehensive content
    max_retries = 2
    retry_count = 0
    data = None
    
    while retry_count <= max_retries and data is None:
        print(f"🔄 [PROCESS-CHAPTER] Generation attempt {retry_count + 1}/{max_retries + 1}...")
        raw_response = call_llm(system_prompt, user_prompt, model=model)
        cleaned = clean_ai_json(raw_response)
        
        try:
            data = json.loads(cleaned, strict=False)
            
            # ⚠️ VALIDATION: Check minimum word count in narration
            narration = data.get("narration_script") or ""
            word_count = len(narration.split())
            
            if word_count < 400:  # Less than 400 words is too short
                print(f"⚠️ [PROCESS-CHAPTER] Narration too short ({word_count} words), retrying...")
                # Force a regeneration with emphasizing longer content
                enhanced_prompt = user_prompt.replace(
                    "MANDATORY REQUIREMENT: Generate a COMPREHENSIVE",
                    "⚠️ ABSOLUTE MUST: You MUST generate a VERY COMPREHENSIVE"
                )
                raw_response = call_llm(system_prompt, enhanced_prompt, model=model)
                cleaned = clean_ai_json(raw_response)
                data = json.loads(cleaned, strict=False)
                narration = data.get("narration_script") or ""
                word_count = len(narration.split())
                print(f"✓ [PROCESS-CHAPTER] Retried - Narration word count: {word_count}")
            else:
                print(f"✓ [PROCESS-CHAPTER] Narration word count: {word_count} (acceptable)")
            
        except json.JSONDecodeError as e:
            import time
            print(f"⚠️ [PROCESS-CHAPTER] JSON Parse Error, attempt {retry_count + 1}: {str(e)}")
            retry_count += 1
            if retry_count <= max_retries:
                print(f"🔄 [PROCESS-CHAPTER] Retrying in 2 seconds...")
                time.sleep(2)
                continue
            else:
                print(f"✗ [PROCESS-CHAPTER] Max retries reached, using fallback")
                data = None
                break
    
    if data is None:
        print("JSON Parse Error in process_chapter: using deterministic fallback")
        # Return a minimal valid chapter as fallback
        data = {
            "chapter_id": chapter.get('id', 1),
            "narration_script": chapter.get('content_slice', 'Chapter content'),
            "narrator_voice": "en-US-AriaNeural",
            "tts_rate": "0%",
            "tts_pitch": "0Hz",
            "visualization": {"type": "mindmap", "title": "Overview", "mermaid_code": f"mindmap\n  root(({chapter['title']}))\n    Key Concept 1\n    Key Concept 2"},
            "game_type": "true_false_blitz",
            "game_title": "Knowledge Check",
            "game_instruction": "Answer the questions",
            "game_difficulty": "medium",
            "game_items": [],
            "quiz_questions": [],
            "xp_reward": 250,
            "badge_name": "Learner",
            "badge_emoji": "📚",
            "improvement_tip": "Keep learning!",
            "key_concepts": [],
            "source_citations": []
        }
    
    # ROBUST FIELD SANITIZATION
    # 1. Voice ID: Extract "en-XX-Name"
    voice = data.get("narrator_voice", "en-US-AriaNeural")
    match_voice = re.search(r'[a-z]{2}-[A-Z]{2}-\w+Neural', voice)
    data["narrator_voice"] = match_voice.group(0) if match_voice else "en-US-AriaNeural"
    
    # 2. TTS Rate/Pitch: Extract numbers and units
    rate = data.get("tts_rate", "0%")
    match_rate = re.search(r'[-+]?\d+%', str(rate))
    data["tts_rate"] = match_rate.group(0) if match_rate else "0%"
    
    pitch = data.get("tts_pitch", "0Hz")
    match_pitch = re.search(r'[-+]?\d+Hz', str(pitch))
    data["tts_pitch"] = match_pitch.group(0) if match_pitch else "0Hz"
    
    # 3. Ensure visualization has valid mermaid_code
    viz = data.get("visualization", {})
    mermaid_code = viz.get("mermaid_code", "")
    
    # Validate mermaid code: must start with 'mindmap' and have valid structure
    if not mermaid_code or not mermaid_code.strip().startswith("mindmap"):
        print(f"⚠️ [PROCESS-CHAPTER] Invalid mermaid code detected, using fallback")
        title_safe = chapter.get('title', 'Learning Topic').replace('"', "'").replace('\n', ' ')
        mermaid_code = f"""mindmap
  root((Learning: {title_safe}))
    Core Concepts
      Main Idea 1
      Main Idea 2
    Key Understanding
      Principle A
      Principle B
    Application
      Practical Use
      Real World Example"""
    
    viz["mermaid_code"] = mermaid_code
    data["visualization"] = viz
    
    # 4. Ensure game_items and quiz_questions are lists
    if not isinstance(data.get("game_items"), list):
        data["game_items"] = []
    
    # FALLBACK: If game_items is empty, create demo items
    if not data["game_items"]:
        print(f"⚠️ [PROCESS-CHAPTER] game_items is empty, creating fallback demo items...")
        data["game_items"] = [
            {"text": f"This chapter covers {chapter.get('title', 'the topic')}.", "is_target": True, "explanation": "This is the main subject of this chapter."},
            {"text": "Understanding core concepts is important for learning.", "is_target": True, "explanation": "This is a fundamental principle of effective learning."},
            {"text": "Passive reading is more effective than active engagement.", "is_target": False, "explanation": "Active engagement leads to better retention and understanding."},
            {"text": f"This topic is part of {chapter.get('subject_domain', 'the curriculum')}.", "is_target": True, "explanation": "This chapter falls within this subject domain."},
            {"text": "Review and repetition help solidify learning.", "is_target": True, "explanation": "Spaced repetition is a proven learning technique."}
        ]
    
    if not isinstance(data.get("quiz_questions"), list):
        data["quiz_questions"] = []
    if not isinstance(data.get("key_concepts"), list):
        data["key_concepts"] = []

    key_concepts_for_tags = list(data.get("key_concepts") or chapter.get("key_concepts") or [])
    narration_for_quiz = data.get("narration_script") or chapter.get("content_slice") or ""

    # 5. Quiz quality gate. LLMs sometimes return placeholder options,
    # duplicate answers, or meta questions; keep only sound items and ask once
    # for a focused replacement before falling back to narration-grounded MCQs.
    valid_questions, rejected_questions = validate_quiz_questions(
        data.get("quiz_questions"), key_concepts_for_tags, min_options=4
    )
    if len(valid_questions) < 4:
        print(
            f"⚠️ [PROCESS-CHAPTER] Quiz quality gate: {len(valid_questions)} valid, "
            f"{len(rejected_questions)} rejected. Regenerating..."
        )
        try:
            repaired_questions = _repair_quiz_questions(
                chapter,
                narration_for_quiz,
                key_concepts_for_tags,
                effective_difficulty,
                model,
            )
            repaired_valid, _ = validate_quiz_questions(
                repaired_questions, key_concepts_for_tags, min_options=4
            )
            valid_questions = merge_questions([valid_questions, repaired_valid], limit=5)
        except Exception as quiz_exc:
            print(f"⚠️ [PROCESS-CHAPTER] Quiz repair unavailable: {quiz_exc}")

    if len(valid_questions) < 4:
        print("⚠️ [PROCESS-CHAPTER] Using narration-grounded fallback quiz items...")
        fallback_questions = build_fallback_quiz(
            narration_for_quiz,
            key_concepts_for_tags or [chapter.get("title", "the lesson")],
            chapter.get("title", ""),
            effective_difficulty,
            count=5,
        )
        valid_questions = merge_questions([valid_questions, fallback_questions], limit=5)

    data["quiz_questions"] = balance_correct_positions(valid_questions)

    # 6. Concept-level quiz telemetry tags (used by the gap agent).
    for idx, question in enumerate(data.get("quiz_questions") or []):
        if not isinstance(question, dict):
            continue
        if not question.get("concept_tag"):
            question["concept_tag"] = (
                key_concepts_for_tags[idx % len(key_concepts_for_tags)]
                if key_concepts_for_tags
                else f"Concept {idx + 1}"
            )
        if not question.get("difficulty"):
            question["difficulty"] = effective_difficulty

    # 6. Citations + adaptive metadata (deterministic, never LLM-dependent).
    detected_citations = data.get("source_citations")
    if not isinstance(detected_citations, list) or not detected_citations:
        detected_citations = [
            c.get("citation") or f"{c.get('source_name', 'Source')} (p.{c.get('page_or_slide', '?')})"
            for c in rag_chunks
        ]
    data["source_citations"] = [str(c) for c in detected_citations if str(c).strip()][:8]
    data["target_difficulty"] = effective_difficulty
    data["weak_concepts"] = weak_concepts
    data["prerequisites"] = chapter.get("prerequisites", []) if isinstance(chapter.get("prerequisites"), list) else []

    # Defence in depth: prompts forbid Markdown, but older/creative responses may
    # still include it. Keep narration and UI text plain for reading and TTS.
    data = sanitize_chapter_data(data)

    print(f"✓ [PROCESS-CHAPTER] Generated with {len(data.get('narration_script',''))} char narration, {len(data.get('game_items',[]))} game items, {len(data.get('quiz_questions',[]))} quiz questions")
    
    return data

def generate_orbit_launcher_game(chapter_text: str, learner_profile: dict) -> dict:
    """
    Generates Orbit Launcher physics game data based on chapter context.
    """
    system_prompt = """
    You are an AI game designer for NeuroLearn. Generate an 'orbit_launcher' game.
    Extract key concept associations and formulate 3 to 5 rounds.
    Each round must have:
    - prompt: A clear, single-concept question.
    - planets: 3 to 4 answer options (1 correct, 2-3 distractors).
    Output STRICT JSON matching the orbit_launcher schema.
    """
    
    user_prompt = f"Generate Orbit Launcher game for:\n{chapter_text}\n\nSchema:\n{{\"game_type\": \"orbit_launcher\", \"rounds\": [{{\"round_id\": 1, \"prompt\": \"...\", \"max_shots\": 3, \"slingshot\": {{\"x\": 120, \"y\": 300}}, \"planets\": [{{\"id\": \"p1\", \"label\": \"...\", \"is_correct\": true, \"x\": 650, \"y\": 200, \"radius\": 45, \"mass\": 1200, \"color\": \"#ff5722\", \"orbit_speed\": 0.015, \"orbit_radius\": 30}}]}}]}}"
    
    # Route through the shared LLM helper so Groq failures fall back to OpenRouter.
    import json

    model = os.getenv("FALLBACK_MODEL", "openai/gpt-oss-20b")

    try:
        content = call_llm(system_prompt, user_prompt, model=model, retries=2)
        return json.loads(clean_ai_json(content))
    except Exception as e:
        print(f"Error generating orbit launcher game: {e}")
        # Fallback data
        return {
          "game_type": "orbit_launcher",
          "rounds": [
            {
              "round_id": 1,
              "prompt": "Which planet is known as the Red Planet?",
              "max_shots": 3,
              "slingshot": { "x": 120, "y": 300 },
              "planets": [
                {
                  "id": "p1",
                  "label": "Mars",
                  "is_correct": True,
                  "x": 650,
                  "y": 200,
                  "radius": 45,
                  "mass": 1200,
                  "color": "#ff5722",
                  "orbit_speed": 0.015,
                  "orbit_radius": 30
                },
                {
                  "id": "p2",
                  "label": "Jupiter",
                  "is_correct": False,
                  "x": 550,
                  "y": 420,
                  "radius": 55,
                  "mass": 2200,
                  "color": "#ffb300",
                  "orbit_speed": -0.01,
                  "orbit_radius": 20
                },
                {
                  "id": "p3",
                  "label": "Venus",
                  "is_correct": False,
                  "x": 420,
                  "y": 180,
                  "radius": 40,
                  "mass": 900,
                  "color": "#81d4fa",
                  "orbit_speed": 0.02,
                  "orbit_radius": 15
                }
              ]
            }
          ]
        }
