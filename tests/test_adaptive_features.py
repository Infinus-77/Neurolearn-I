"""
NeuroLearn AI — Adaptive learning feature verification
=====================================================
Run with:

    python -m unittest discover -s tests -v

Covers:
(a) .txt / .pptx / digital PDF / scanned PDF (OCR) / handwritten image (OCR)
(b) RAG chunking, persistence, citations and append
(c) quiz telemetry -> weak concept + missing prerequisite -> revision -> difficulty
(d) existing endpoint smoke tests (/upload, /api/init-pipeline,
    /api/generate-chapter/1, /api/ask-tutor, /api/submit-quiz)
"""

from __future__ import annotations

import io
import json
import os
import shutil
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

# Force the dependency-light RAG backend so tests do not download PyTorch models.
os.environ.setdefault("RAG_USE_SENTENCE_TRANSFORMERS", "0")
os.environ.setdefault("RAG_ALLOW_MODEL_DOWNLOAD", "0")
os.environ.setdefault("NEUROLEARN_KB_DIR", tempfile.mkdtemp(prefix="neurolearn_test_kb_"))

from PIL import Image, ImageDraw, ImageFont  # noqa: E402
import fitz  # noqa: E402
from pptx import Presentation  # noqa: E402

from utils.document_loader import extract_segments  # noqa: E402
from utils import rag_engine  # noqa: E402
import utils.gap_agent as gap_agent  # noqa: E402
from utils.text_utils import (  # noqa: E402
    sanitize_chapter_data,
    sanitize_gap_report,
    strip_markdown,
)
from utils.quiz_quality import (  # noqa: E402
    balance_correct_positions,
    build_fallback_quiz,
    validate_quiz_questions,
)
import utils.ai_processor as ai_processor  # noqa: E402

FIXTURE_DIR = Path(tempfile.mkdtemp(prefix="neurolearn_test_assets_"))


def _fixture_font(size: int = 56):
    """A large TrueType font keeps OCR deterministic across machines."""
    windir = os.environ.get("WINDIR", r"C:\Windows")
    candidates = [
        Path(windir) / "Fonts" / "arial.ttf",
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size)
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except Exception:
        return ImageFont.load_default()


def build_fixtures():
    # Typed notes
    (FIXTURE_DIR / "notes.txt").write_text(
        "Photosynthesis converts light energy into chemical energy inside chloroplasts.",
        encoding="utf-8",
    )

    # PowerPoint with speaker notes
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Cell Biology"
    slide.placeholders[1].text = "Mitochondria produce ATP. The nucleus stores DNA."
    slide.notes_slide.notes_text_frame.text = "Speaker note: ribosomes build proteins."
    prs.save(FIXTURE_DIR / "deck.pptx")

    # Digital PDF
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text(
        (72, 72),
        "Digital PDF text about the water cycle, evaporation and condensation.",
        fontsize=14,
    )
    doc.save(FIXTURE_DIR / "digital.pdf")
    doc.close()

    # Clear handwritten-style note image
    image = Image.new("RGB", (1800, 500), "white")
    draw = ImageDraw.Draw(image)
    draw.text(
        (50, 190),
        "Handwritten note: osmosis moves water across a membrane",
        fill="black",
        font=_fixture_font(),
    )
    image.save(FIXTURE_DIR / "handwritten.png")

    # Scanned PDF: an image-only page, forcing the OCR fallback
    doc = fitz.open()
    page = doc.new_page(width=1800, height=500)
    page.insert_image(fitz.Rect(0, 0, 1800, 500), filename=str(FIXTURE_DIR / "handwritten.png"))
    doc.save(FIXTURE_DIR / "scanned.pdf")
    doc.close()


build_fixtures()


class TestDocumentIngestion(unittest.TestCase):
    def test_txt_extraction(self):
        segments = extract_segments(FIXTURE_DIR / "notes.txt", "notes.txt")
        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0]["source_type"], "text")
        self.assertIn("Photosynthesis", segments[0]["text"])
        self.assertFalse(segments[0]["ocr_used"])

    def test_pptx_slides_and_notes(self):
        segments = extract_segments(FIXTURE_DIR / "deck.pptx", "deck.pptx")
        self.assertGreaterEqual(len(segments), 1)
        joined = " ".join(s["text"] for s in segments)
        self.assertIn("Cell Biology", joined)
        self.assertIn("Mitochondria", joined)
        self.assertIn("ribosomes", joined)
        self.assertEqual(segments[0]["source_type"], "pptx")
        self.assertEqual(segments[0]["page_or_slide"], 1)

    def test_digital_pdf(self):
        segments = extract_segments(FIXTURE_DIR / "digital.pdf", "digital.pdf")
        self.assertEqual(len(segments), 1)
        self.assertIn("water cycle", segments[0]["text"])
        self.assertFalse(segments[0]["ocr_used"])
        self.assertEqual(segments[0]["page_or_slide"], 1)

    def test_scanned_pdf_uses_ocr(self):
        segments = extract_segments(FIXTURE_DIR / "scanned.pdf", "scanned.pdf")
        self.assertEqual(len(segments), 1)
        self.assertTrue(segments[0]["ocr_used"])
        self.assertGreaterEqual(segments[0]["confidence"], 0.0)
        self.assertTrue(segments[0]["text"].strip())
        self.assertIn("water", segments[0]["text"].lower())

    def test_handwritten_image_uses_ocr(self):
        segments = extract_segments(FIXTURE_DIR / "handwritten.png", "handwritten.png")
        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0]["source_type"], "image")
        self.assertTrue(segments[0]["ocr_used"])
        self.assertTrue(segments[0]["text"].strip())
        self.assertIn("water", segments[0]["text"].lower())

    def test_structured_segment_contract(self):
        segments = extract_segments(FIXTURE_DIR / "notes.txt", "notes.txt")
        required = {"source_name", "source_type", "page_or_slide", "text", "ocr_used", "confidence"}
        self.assertTrue(required.issubset(segments[0].keys()))


class TestMarkdownCleanup(unittest.TestCase):
    def test_strip_markdown_removes_lesson_decoration(self):
        raw = (
            "## Lesson Summary\n"
            "**Photosynthesis** turns light into *chemical* energy.\n"
            "---\n"
            "- Chlorophyll absorbs light.\n\n"
            "```\nATP stores energy.\n```\n"
            "[Read more](https://example.com)"
        )
        clean = strip_markdown(raw)
        for marker in ("##", "**", "---", "```", "]("):
            self.assertNotIn(marker, clean)
        self.assertIn("Photosynthesis", clean)
        self.assertIn("chemical", clean)
        self.assertIn("Chlorophyll absorbs light", clean)
        self.assertIn("ATP stores energy", clean)
        self.assertIn("Read more", clean)

    def test_snake_case_is_not_damaged(self):
        clean = strip_markdown("Track water_cycle and has_dyslexia next.")
        self.assertIn("water_cycle", clean)
        self.assertIn("has_dyslexia", clean)

    def test_chapter_sanitizer_keeps_mermaid_code(self):
        chapter = {
            "narration_script": "## Intro\n**Water** moves across the membrane.",
            "improvement_tip": "**Great** work!",
            "game_items": [{"text": "**ATP** is energy.", "explanation": "**Yes**"}],
            "quiz_questions": [
                {
                    "question": "**What** absorbs light?",
                    "options": ["**Chlorophyll**", "Mitochondria"],
                    "explanation": "## Chlorophyll is the pigment.",
                }
            ],
            "visualization": {
                "title": "**Overview**",
                "mermaid_code": "mindmap\n  root((**keep this syntax**))",
            },
        }
        clean = sanitize_chapter_data(chapter)
        self.assertNotIn("**", clean["narration_script"])
        self.assertNotIn("##", clean["narration_script"])
        self.assertEqual(clean["quiz_questions"][0]["options"][0], "Chlorophyll")
        self.assertEqual(clean["visualization"]["title"], "Overview")
        self.assertEqual(
            clean["visualization"]["mermaid_code"],
            "mindmap\n  root((**keep this syntax**))",
        )

    def test_gap_report_summary_and_cards_are_clean(self):
        report = {
            "summary": "## Pattern\n**You are close.** --- Keep going.",
            "weak_concepts": ["**Light reactions**"],
            "missing_prerequisites": ["`Chloroplast structure`"],
            "revision_recommendations": [
                {
                    "concept": "**Light reactions**",
                    "title": "## Booster",
                    "explanation": "**Chlorophyll** absorbs light.",
                    "micro_practice": [
                        {
                            "question": "**What absorbs light?**",
                            "options": ["**Chlorophyll**", "Mitochondria"],
                            "explanation": "## Pigment",
                        }
                    ],
                }
            ],
        }
        clean = sanitize_gap_report(report)
        self.assertEqual(clean["summary"], "Pattern\nYou are close. Keep going.")
        self.assertNotIn("---", clean["summary"])
        self.assertNotIn("##", clean["summary"])
        self.assertEqual(clean["weak_concepts"], ["Light reactions"])
        self.assertEqual(clean["revision_recommendations"][0]["title"], "Booster")
        self.assertEqual(
            clean["revision_recommendations"][0]["micro_practice"][0]["options"][0],
            "Chlorophyll",
        )


class TestQuizQuality(unittest.TestCase):
    def test_validator_rejects_placeholders_duplicates_and_meta_questions(self):
        questions = [
            {
                "question": "What is the main topic of this chapter?",
                "options": ["A", "B", "C", "D"],
                "correct": 0,
                "explanation": "This is generic.",
            },
            {
                "question": "Which pigment absorbs light energy in chloroplasts?",
                "options": ["Chlorophyll", "Chlorophyll", "Mitochondria", "Ribosome"],
                "correct": 0,
                "explanation": "Chlorophyll absorbs light energy.",
            },
            {
                "question": "Which cell structure releases energy from food?",
                "options": ["Mitochondria", "Nucleus", "Ribosome", "Cell wall"],
                "correct": 0,
                "explanation": "Mitochondria produce ATP through respiration.",
            },
        ]
        valid, rejected = validate_quiz_questions(questions, ["Mitochondria"], min_options=4)
        self.assertEqual(len(valid), 1)
        self.assertEqual(len(rejected), 2)
        self.assertEqual(valid[0]["options"][0], "Mitochondria")
        self.assertEqual(valid[0]["correct"], 0)

    def test_fallback_quiz_is_grounded_and_has_real_options(self):
        narration = (
            "Chlorophyll absorbs light energy in the thylakoid membrane. "
            "The Calvin cycle fixes carbon dioxide into glucose. "
            "Mitochondria produce ATP through cellular respiration. "
            "The nucleus stores DNA and controls cell activities."
        )
        concepts = ["Chlorophyll", "Calvin cycle", "Mitochondria", "Nucleus"]
        questions = build_fallback_quiz(narration, concepts, "Photosynthesis", "medium", count=5)
        self.assertGreaterEqual(len(questions), 4)
        for question in questions:
            self.assertEqual(len(question["options"]), 4)
            self.assertEqual(len({option.lower() for option in question["options"]}), 4)
            self.assertTrue(0 <= question["correct"] < 4)
            self.assertIn("lesson", question["explanation"].lower())
            self.assertNotIn("Alternative", " ".join(question["options"]))
            self.assertNotIn("Option A", " ".join(question["options"]))

    def test_correct_answer_positions_are_balanced(self):
        base = {
            "question": "Which statement is supported by the lesson?",
            "options": ["Correct", "Wrong one", "Wrong two", "Wrong three"],
            "correct": 0,
            "explanation": "The lesson states the correct option.",
        }
        balanced = balance_correct_positions([dict(base) for _ in range(4)])
        self.assertEqual([item["correct"] for item in balanced], [0, 1, 2, 3])
        self.assertEqual([item["options"][item["correct"]] for item in balanced], ["Correct"] * 4)


class TestProviderFallback(unittest.TestCase):
    class FakeResponse:
        def __init__(self, status_code, content="ok"):
            self.status_code = status_code
            self._content = content

        def raise_for_status(self):
            if self.status_code >= 400:
                import requests
                raise requests.exceptions.HTTPError(
                    f"HTTP {self.status_code}", response=self
                )

        def json(self):
            return {"choices": [{"message": {"content": self._content}}]}

    def test_groq_failure_falls_back_to_openrouter(self):
        responses = [self.FakeResponse(400), self.FakeResponse(200, "fallback answer")]
        with patch.object(
            ai_processor, "get_ai_client", return_value=("test-openrouter-key", "test-groq-key")
        ), patch.object(
            ai_processor, "get_gemini_key", return_value=None
        ), patch.object(ai_processor.requests, "post", side_effect=responses) as fake_post:
            result = ai_processor.call_llm(
                "Return JSON.", "Generate something.", model="openai/gpt-oss-20b", retries=1
            )

        self.assertEqual(result, "fallback answer")
        self.assertGreaterEqual(fake_post.call_count, 2)
        first_url = fake_post.call_args_list[0].args[0]
        second_url = fake_post.call_args_list[1].args[0]
        self.assertIn("api.groq.com", first_url)
        self.assertIn("openrouter.ai", second_url)

    def test_groq_failure_falls_back_to_gemini_first(self):
        responses = [self.FakeResponse(400), self.FakeResponse(200, "gemini answer")]
        with patch.object(
            ai_processor, "get_ai_client", return_value=("test-openrouter-key", "test-groq-key")
        ), patch.object(
            ai_processor, "get_gemini_key", return_value="test-gemini-key"
        ), patch.object(ai_processor.requests, "post", side_effect=responses) as fake_post:
            result = ai_processor.call_llm(
                "Return JSON.", "Generate something.", model="openai/gpt-oss-20b", retries=1
            )

        self.assertEqual(result, "gemini answer")
        self.assertEqual(fake_post.call_count, 2)
        self.assertIn("api.groq.com", fake_post.call_args_list[0].args[0])
        self.assertIn("generativelanguage.googleapis.com", fake_post.call_args_list[1].args[0])

    def test_groq_and_gemini_failure_falls_back_to_openrouter(self):
        responses = [
            self.FakeResponse(400),
            self.FakeResponse(400),
            self.FakeResponse(200, "openrouter answer"),
        ]
        with patch.object(
            ai_processor, "get_ai_client", return_value=("test-openrouter-key", "test-groq-key")
        ), patch.object(
            ai_processor, "get_gemini_key", return_value="test-gemini-key"
        ), patch.object(ai_processor.requests, "post", side_effect=responses) as fake_post:
            result = ai_processor.call_llm(
                "Return JSON.", "Generate something.", model="openai/gpt-oss-20b", retries=1
            )

        self.assertEqual(result, "openrouter answer")
        self.assertEqual(fake_post.call_count, 3)
        self.assertIn("api.groq.com", fake_post.call_args_list[0].args[0])
        self.assertIn("generativelanguage.googleapis.com", fake_post.call_args_list[1].args[0])
        self.assertIn("openrouter.ai", fake_post.call_args_list[2].args[0])


class TestRAGKnowledgeBase(unittest.TestCase):
    def setUp(self):
        self.topic_id = "rag-test-" + uuid.uuid4().hex[:8]
        self.segments = [
            {
                "source_name": "biology.pdf",
                "source_type": "pdf",
                "page_or_slide": 2,
                "text": " ".join(
                    ["Chlorophyll absorbs light energy during the light reactions of photosynthesis."] * 100
                ),
                "ocr_used": False,
                "confidence": 1.0,
            },
            {
                "source_name": "respiration-notes.txt",
                "source_type": "text",
                "page_or_slide": 1,
                "text": " ".join(
                    ["Mitochondria produce ATP through cellular respiration and the Krebs cycle."] * 90
                ),
                "ocr_used": False,
                "confidence": 1.0,
            },
        ]

    def test_chunking_persistence_citations_and_append(self):
        stats = rag_engine.index_topic_documents(self.topic_id, self.segments)
        self.assertGreater(stats["chunk_count"], 1)
        self.assertEqual(stats["source_count"], 2)
        self.assertTrue(Path(stats["store_path"], "chunks.json").exists())

        results = rag_engine.retrieve_context(self.topic_id, "Where is light energy absorbed?", top_k=3)
        self.assertTrue(results)
        self.assertEqual(results[0]["source_name"], "biology.pdf")
        self.assertIn("citation", results[0])
        self.assertEqual(results[0]["page_or_slide"], 2)

        context = rag_engine.format_context_with_citations(results)
        self.assertIn("SOURCE:", context)
        self.assertIn("biology.pdf", context)

        appended = rag_engine.append_topic_documents(
            self.topic_id,
            [
                {
                    "source_name": "new-note.png",
                    "source_type": "image",
                    "page_or_slide": 1,
                    "text": "The Calvin cycle fixes carbon dioxide into glucose.",
                    "ocr_used": True,
                    "confidence": 0.91,
                }
            ],
        )
        self.assertGreater(appended["chunk_count"], stats["chunk_count"])
        self.assertIn("new-note.png", appended["sources"])

        # A fresh instance reads the same persisted store.
        reloaded = rag_engine.TopicKnowledgeBase(self.topic_id)
        self.assertTrue(reloaded.exists())
        self.assertGreater(reloaded.get_stats()["chunk_count"], 0)


class TestKnowledgeGapAgent(unittest.TestCase):
    def setUp(self):
        self.topic_id = "gap-test-" + uuid.uuid4().hex[:8]
        rag_engine.index_topic_documents(
            self.topic_id,
            [
                {
                    "source_name": "photosynthesis.pdf",
                    "source_type": "pdf",
                    "page_or_slide": 3,
                    "text": (
                        "Chlorophyll absorbs light in the thylakoid membrane. The light reactions "
                        "produce ATP and NADPH. The Calvin cycle uses ATP and NADPH to fix carbon "
                        "dioxide into glucose."
                    ),
                    "ocr_used": False,
                    "confidence": 1.0,
                }
            ],
        )
        self.chapter = {
            "id": 1,
            "title": "Photosynthesis",
            "key_concepts": ["Light reactions", "Calvin cycle"],
            "prerequisites": ["Chloroplast structure"],
            "difficulty": "intermediate",
        }
        self.weak_results = [
            {
                "question_index": 0,
                "question": "Where is light absorbed?",
                "concept_tag": "Light reactions",
                "difficulty": "medium",
                "selected_index": 1,
                "selected_text": "Mitochondria",
                "correct_index": 0,
                "correct_text": "Chlorophyll",
                "is_correct": False,
                "time_spent_sec": 11,
                "hint_used": True,
            },
            {
                "question_index": 1,
                "question": "What does the Calvin cycle make?",
                "concept_tag": "Calvin cycle",
                "difficulty": "medium",
                "selected_index": 0,
                "selected_text": "Glucose",
                "correct_index": 0,
                "correct_text": "Glucose",
                "is_correct": True,
                "time_spent_sec": 4,
                "hint_used": False,
            },
        ]

    def test_deterministic_fallback_detects_gaps_and_revision(self):
        original = gap_agent.call_llm
        gap_agent.call_llm = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline"))
        try:
            report = gap_agent.analyze_quiz_performance(
                self.topic_id,
                self.chapter,
                self.weak_results,
                {"chapters": [self.chapter]},
                {},
                {"has_dyslexia": True, "has_anxiety": True},
            )
        finally:
            gap_agent.call_llm = original

        self.assertIn("Light reactions", report["weak_concepts"])
        self.assertIn("Chloroplast structure", report["missing_prerequisites"])
        self.assertTrue(report["needs_remedial_revision"])
        self.assertTrue(report["revision_recommendations"])
        rec = report["revision_recommendations"][0]
        self.assertTrue(rec["citation"])
        self.assertTrue(1 <= len(rec["micro_practice"]) <= 2)
        self.assertIn("correct_index", rec["micro_practice"][0])
        self.assertEqual(report["concept_mastery"]["Light reactions"]["status"], "weak")
        self.assertEqual(report["concept_mastery"]["Calvin cycle"]["status"], "mastered")

    def test_llm_json_is_parsed_and_sanitised(self):
        fake = {
            "summary": "You mixed up where light is absorbed.",
            "weak_concepts": ["Light reactions"],
            "missing_prerequisites": ["Chloroplast structure"],
            "mistake_explanations": [
                {
                    "concept": "Light reactions",
                    "why_wrong": "Mitochondria are for respiration.",
                    "correction": "Chlorophyll absorbs light.",
                    "citation": "photosynthesis.pdf (pdf, page/slide 3)",
                }
            ],
            "revision_recommendations": [
                {
                    "concept": "Light reactions",
                    "title": "Booster: Light reactions",
                    "explanation": "Chlorophyll absorbs light in the thylakoid membrane.",
                    "citation": "photosynthesis.pdf (pdf, page/slide 3)",
                    "micro_practice": [
                        {
                            "question": "What absorbs light?",
                            "options": ["Chlorophyll", "Mitochondria", "Ribosome", "Nucleus"],
                            "correct_index": 0,
                            "explanation": "Chlorophyll is the pigment.",
                        }
                    ],
                }
            ],
            "recommended_next_difficulty": "beginner",
            "needs_remedial_revision": True,
        }
        original = gap_agent.call_llm
        gap_agent.call_llm = lambda *a, **k: "```json\n" + json.dumps(fake) + "\n```"
        try:
            report = gap_agent.analyze_quiz_performance(
                self.topic_id, self.chapter, self.weak_results, {"chapters": [self.chapter]}, {}
            )
        finally:
            gap_agent.call_llm = original

        self.assertEqual(report["recommended_next_difficulty"], "beginner")
        self.assertEqual(report["revision_recommendations"][0]["concept"], "Light reactions")
        self.assertEqual(report["revision_recommendations"][0]["micro_practice"][0]["correct_index"], 0)
        self.assertTrue(report["mistake_explanations"])

    def test_difficulty_adapts_in_both_directions(self):
        original = gap_agent.call_llm
        gap_agent.call_llm = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline"))
        try:
            correct_results = [
                {**q, "selected_index": q["correct_index"], "is_correct": True, "hint_used": False}
                for q in self.weak_results
            ]
            high = gap_agent.analyze_quiz_performance(
                self.topic_id, self.chapter, correct_results, {"chapters": [self.chapter]}, {}
            )
            wrong_results = [
                {**q, "selected_index": 3, "selected_text": "wrong", "is_correct": False}
                for q in self.weak_results
            ]
            low = gap_agent.analyze_quiz_performance(
                self.topic_id, self.chapter, wrong_results, {"chapters": [self.chapter]}, {}
            )
        finally:
            gap_agent.call_llm = original

        self.assertEqual(high["recommended_next_difficulty"], "advanced")
        self.assertEqual(low["recommended_next_difficulty"], "beginner")
        self.assertFalse(high["needs_remedial_revision"])
        self.assertTrue(low["needs_remedial_revision"])

    def test_revision_plan_generation(self):
        original = gap_agent.call_llm
        gap_agent.call_llm = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline"))
        try:
            plan = gap_agent.generate_revision_plan(
                self.topic_id,
                self.chapter,
                ["Light reactions"],
                ["Chloroplast structure"],
                {"has_dysgraphia": True},
            )
        finally:
            gap_agent.call_llm = original
        self.assertTrue(plan["revision_recommendations"])
        self.assertTrue(plan["source_citations"])


# ---------------------------------------------------------------------------
# In-memory Firestore shim for endpoint tests (no network / no credentials)
# ---------------------------------------------------------------------------

class FakeDoc:
    def __init__(self, doc_id, data=None, store=None, collection_name=None):
        self.id = str(doc_id)
        self._data = data or {}
        self.exists = data is not None
        self._store = store
        self._collection_name = collection_name

    def to_dict(self):
        return dict(self._data)

    def get(self, key=None, default=None):
        # Real Firestore DocumentReference.get() takes no args and returns a
        # snapshot; this shim doubles as the snapshot, so mirror that contract.
        if key is None:
            return self
        return self._data.get(key, default)

    def set(self, data, merge=False):
        if merge:
            self._data = {**self._data, **data}
        else:
            self._data = dict(data)
        self.exists = True
        if self._store is not None:
            self._store[self._collection_name][self.id] = dict(self._data)

    def update(self, data):
        self.set(data, merge=True)

    def delete(self):
        if self._store is not None:
            self._store[self._collection_name].pop(self.id, None)
        self._data = {}
        self.exists = False


class FakeQuery:
    def __init__(self, docs):
        self._docs = list(docs)

    def where(self, field, op, val):
        self._docs = [
            d for d in self._docs
            if op in ("==", "equal") and (d.to_dict().get(field) == val or str(d.to_dict().get(field)) == str(val))
        ]
        return self

    def order_by(self, *args, **kwargs):
        return self

    def limit(self, count):
        self._docs = self._docs[:count]
        return self

    def get(self):
        return self._docs

    def __iter__(self):
        return iter(self._docs)


class FakeCollection:
    def __init__(self, store, name):
        self._store = store
        self.name = name
        self._store.setdefault(name, {})

    def document(self, doc_id=None):
        doc_id = str(doc_id or uuid.uuid4())
        data = self._store[self.name].get(doc_id)
        return FakeDoc(doc_id, data, self._store, self.name)

    def get(self):
        return [FakeDoc(k, v, self._store, self.name) for k, v in self._store[self.name].items()]

    def list_documents(self):
        return self.get()

    def where(self, field, op, val):
        return FakeQuery(self.get()).where(field, op, val)

    def add(self, data):
        doc_id = str(uuid.uuid4())
        ref = self.document(doc_id)
        ref.set(data)
        return ref


class FakeDB:
    def __init__(self):
        self._collections = {}

    def collection(self, name):
        return FakeCollection(self._collections, name)


class TestEndpointSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import app as app_module

        cls.app_module = app_module
        cls.original_db = app_module.db
        cls.original_generate_syllabus = app_module.generate_syllabus
        cls.original_process_chapter = app_module.process_chapter
        cls.original_call_llm = app_module.call_llm
        app_module.db = FakeDB()

        def fake_syllabus(raw_text, preferred_language="en", source_names=None):
            return {
                "topic_title": "Photosynthesis Basics",
                "subject_domain": "Biology",
                "total_chapters": 2,
                "overall_difficulty": "intermediate",
                "prerequisite_warning": "Know what a cell is first.",
                "chapters": [
                    {
                        "id": 1,
                        "title": "Light Reactions",
                        "subtitle": "Capturing energy",
                        "key_concepts": ["Light reactions", "Chlorophyll"],
                        "prerequisites": ["Chloroplast structure"],
                        "estimated_minutes": 5,
                        "difficulty": "intermediate",
                        "content_slice": "Chlorophyll absorbs light energy in chloroplasts.",
                    },
                    {
                        "id": 2,
                        "title": "Calvin Cycle",
                        "subtitle": "Making sugar",
                        "key_concepts": ["Calvin cycle", "Glucose"],
                        "prerequisites": ["Light reactions"],
                        "estimated_minutes": 5,
                        "difficulty": "intermediate",
                        "content_slice": "The Calvin cycle fixes carbon dioxide into glucose.",
                    },
                ],
            }

        def fake_process_chapter(chapter, cognitive_style, gender, emotion, learning_profile, raw_text="", assigned_game="true_false_blitz", preferred_language="en", topic_id=None, target_difficulty=None, weak_concepts=None):
            return {
                "chapter_id": chapter.get("id"),
                "narration_script": (
                    "Chlorophyll absorbs light energy. The light reactions produce ATP and NADPH. "
                    "The Calvin cycle fixes carbon dioxide into glucose. " * 30
                ),
                "narrator_voice": "en-US-AriaNeural",
                "tts_rate": "0%",
                "tts_pitch": "0Hz",
                "visualization": {"type": "mindmap", "title": "Overview", "mermaid_code": "mindmap\n  root((Photosynthesis))\n    Light\n    Calvin"},
                "game_type": assigned_game,
                "game_title": "Energy Challenge",
                "game_instruction": "Choose the best answer.",
                "game_difficulty": target_difficulty or "medium",
                "game_items": [
                    {"text": "Chlorophyll absorbs light.", "is_target": True, "explanation": "Yes"},
                    {"text": "Mitochondria absorb light.", "is_target": False, "explanation": "No"},
                ],
                "quiz_questions": [
                    {
                        "question": "What pigment absorbs light?",
                        "options": ["Chlorophyll", "Mitochondria", "Ribosome", "Nucleus"],
                        "correct": 0,
                        "explanation": "Chlorophyll absorbs light.",
                        "difficulty": "medium",
                        "concept_tag": "Light reactions",
                    },
                    {
                        "question": "What does the Calvin cycle make?",
                        "options": ["Glucose", "ATP only", "DNA", "Proteins"],
                        "correct": 0,
                        "explanation": "It fixes carbon into glucose.",
                        "difficulty": "medium",
                        "concept_tag": "Calvin cycle",
                    },
                ],
                "xp_reward": 250,
                "badge_name": "Energy Explorer",
                "badge_emoji": "🌱",
                "improvement_tip": "Keep tracing energy.",
                "key_concepts": chapter.get("key_concepts", []),
                "source_citations": ["notes.txt (text, page/slide 1)"],
                "target_difficulty": target_difficulty,
                "weak_concepts": weak_concepts or [],
            }

        app_module.generate_syllabus = fake_syllabus
        app_module.process_chapter = fake_process_chapter
        app_module.call_llm = lambda *a, **k: "Chlorophyll is the green pigment that absorbs light energy."
        cls.client = app_module.app.test_client()

        # Use the real gap agent with deterministic fallback during endpoint tests.
        cls.original_gap_llm = gap_agent.call_llm
        gap_agent.call_llm = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline"))

        # Seed a user so the dashboard route can be exercised.
        app_module.db.collection("users").document("u1").set({"display_name": "Aryan", "username": "aryan"})

    @classmethod
    def tearDownClass(cls):
        cls.app_module.db = cls.original_db
        cls.app_module.generate_syllabus = cls.original_generate_syllabus
        cls.app_module.process_chapter = cls.original_process_chapter
        cls.app_module.call_llm = cls.original_call_llm
        gap_agent.call_llm = cls.original_gap_llm

    def test_01_upload_txt_and_init_pipeline(self):
        response = self.client.post(
            "/upload",
            data={
                "user_type": "child",
                "content_type": "text",
                "text_input": (
                    "Chlorophyll absorbs light in chloroplasts. The light reactions make ATP and NADPH. "
                    "The Calvin cycle fixes carbon dioxide into glucose."
                ),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        payload = response.get_json()
        self.assertEqual(payload["redirect"], "/onboarding")
        self.assertGreater(payload["segments"], 0)

        with self.client.session_transaction() as sess:
            self.assertTrue(sess.get("raw_segments"))
            self.assertIn("Chlorophyll", sess.get("raw_content"))

        response = self.client.post("/api/init-pipeline")
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        payload = response.get_json()
        self.assertTrue(payload["success"])
        self.assertEqual(payload["chapters_count"], 2)
        self.assertGreater(payload["kb"]["chunk_count"], 0)
        with self.client.session_transaction() as sess:
            self.assertTrue(sess.get("active_topic_id"))

    def test_02_generate_chapter_tutor_quiz_revision(self):
        # Onboarding establishes a clean session/profile.
        response = self.client.post(
            "/onboarding",
            json={"name": "Aryan", "style": "focus", "voice": "standard_female", "emotion": "okay"},
        )
        self.assertEqual(response.status_code, 200)
        # Onboarding clears ai_data, so re-initialise the syllabus.
        self.assertEqual(self.client.post("/api/init-pipeline").status_code, 200)

        response = self.client.post("/api/generate-chapter/1")
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        self.assertEqual(response.get_json()["status"], "success")

        # Chapter renders learn page with tutor mount
        response = self.client.get("/learn/1")
        self.assertEqual(response.status_code, 200)
        self.assertIn("socratic-tutor-root", response.get_data(as_text=True))

        # Quiz page renders and carries the topic id
        response = self.client.get("/quiz/1")
        self.assertEqual(response.status_code, 200)
        self.assertIn("window.topicId", response.get_data(as_text=True))

        # RAG-grounded tutor
        response = self.client.post(
            "/api/ask-tutor",
            json={"question": "What absorbs light?", "chapter_id": "1"},
        )
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        tutor = response.get_json()
        self.assertTrue(tutor["success"])
        self.assertTrue(tutor["answer"])
        self.assertTrue(tutor.get("citations"))

        # Wrong answers should create a weak concept + missing prerequisite.
        question_results = [
            {
                "question_index": 0,
                "question": "What pigment absorbs light?",
                "concept_tag": "Light reactions",
                "difficulty": "medium",
                "selected_index": 1,
                "selected_text": "Mitochondria",
                "correct_index": 0,
                "correct_text": "Chlorophyll",
                "is_correct": False,
                "time_spent_sec": 12,
                "hint_used": True,
            },
            {
                "question_index": 1,
                "question": "What does the Calvin cycle make?",
                "concept_tag": "Calvin cycle",
                "difficulty": "medium",
                "selected_index": 0,
                "selected_text": "Glucose",
                "correct_index": 0,
                "correct_text": "Glucose",
                "is_correct": True,
                "time_spent_sec": 5,
                "hint_used": False,
            },
        ]
        response = self.client.post(
            "/api/submit-quiz",
            json={
                "chapter_id": "1",
                "score": 50,
                "xp_earned": 200,
                "question_results": question_results,
            },
        )
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        submitted = response.get_json()
        self.assertTrue(submitted["knowledge_gaps"])
        self.assertIn("Light reactions", submitted["knowledge_gaps"]["weak_concepts"])
        self.assertIn("Chloroplast structure", submitted["knowledge_gaps"]["missing_prerequisites"])
        self.assertTrue(submitted["needs_remedial_revision"])

        with self.client.session_transaction() as sess:
            topic_id = sess.get("active_topic_id")
            self.assertTrue(sess.get("concept_mastery"))
            self.assertTrue(sess.get("knowledge_gaps"))
            self.assertIn(sess.get("target_difficulty"), ("beginner", "intermediate", "advanced"))

        # Knowledge-gap persistence endpoint
        response = self.client.get(f"/api/knowledge-gaps/{topic_id}")
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        gaps = response.get_json()
        self.assertTrue(gaps["success"])
        self.assertIn("Light reactions", gaps["knowledge_gaps"]["weak_concepts"])

        # Revision endpoint returns citation + MCQ practice
        response = self.client.post("/api/generate-revision", json={"topic_id": topic_id, "force": True})
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        plan = response.get_json()
        self.assertTrue(plan["success"])
        self.assertTrue(plan["revision_recommendations"])
        self.assertTrue(plan["revision_recommendations"][0]["micro_practice"])

        # UI render checks
        response = self.client.get("/chapters")
        self.assertEqual(response.status_code, 200)
        chapters_html = response.get_data(as_text=True)
        self.assertIn("Add More Notes / Images", chapters_html)
        self.assertIn("Revision Booster", chapters_html)

        response = self.client.get("/results/1")
        self.assertEqual(response.status_code, 200)
        results_html = response.get_data(as_text=True)
        self.assertIn("Knowledge Gap Report", results_html)
        self.assertIn("Revision", results_html)

    def test_03_dashboard_gap_overview(self):
        with self.client.session_transaction() as sess:
            sess["user_id"] = "u1"
            sess["display_name"] = "Aryan"
        response = self.client.get("/dashboard")
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        html = response.get_data(as_text=True)
        self.assertIn("Knowledge Gaps & Concept Mastery", html)

    def test_04_strict_upload_validation(self):
        response = self.client.post(
            "/upload",
            data={"user_type": "child", "content_type": "file"},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("error", response.get_json())


if __name__ == "__main__":
    unittest.main(verbosity=2)
