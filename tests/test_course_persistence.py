"""Tests for durable course and attempted-lesson persistence."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("RAG_USE_SENTENCE_TRANSFORMERS", "0")
os.environ.setdefault("RAG_ALLOW_MODEL_DOWNLOAD", "0")
os.environ.setdefault("NEUROLEARN_KB_DIR", tempfile.mkdtemp(prefix="neurolearn_persist_kb_"))

import app as app_module  # noqa: E402
import utils.gap_agent as gap_agent  # noqa: E402


class TestCourseAndAttemptPersistence(unittest.TestCase):
    def test_resilient_store_persists_across_restarts(self):
        with tempfile.TemporaryDirectory(prefix="neurolearn_local_db_") as tmpdir:
            store_file = str(Path(tmpdir) / "store.json")
            with patch("app.requests.patch") as mock_patch, patch("app.requests.get") as mock_get:
                mock_patch.return_value.status_code = 403
                mock_get.return_value.status_code = 403

                db1 = app_module.ResilientRESTFirestore(store_path=store_file)
                db1.collection("user_topics").document("t_1").set({
                    "user_id": "u_1",
                    "topic_title": "Neural Networks",
                    "last_accessed": app_module.firestore.SERVER_TIMESTAMP,
                })
                db1.collection("course_chapters").document("t_1__1").set({
                    "topic_id": "t_1",
                    "chapter_id": "1",
                    "data_json": json.dumps({"title": "Perceptrons"}),
                })

                # Simulate server restart by creating a new store instance
                db2 = app_module.ResilientRESTFirestore(store_path=store_file)
                topic_doc = db2.collection("user_topics").document("t_1").get()
                self.assertTrue(topic_doc.exists)
                self.assertEqual(topic_doc.to_dict()["topic_title"], "Neural Networks")
                self.assertIsInstance(topic_doc.to_dict()["last_accessed"], (int, float))

                ch_docs = db2.collection("course_chapters").where("topic_id", "==", "t_1").get()
                self.assertEqual(len(ch_docs), 1)
                self.assertEqual(ch_docs[0].to_dict()["chapter_id"], "1")

    def test_save_course_and_attempted_lessons_end_to_end(self):
        with tempfile.TemporaryDirectory(prefix="neurolearn_e2e_db_") as tmpdir:
            store_file = str(Path(tmpdir) / "store.json")
            orig_db = app_module.db
            orig_gen_syl = app_module.generate_syllabus
            orig_proc_ch = app_module.process_chapter
            orig_gap_llm = gap_agent.call_llm

            with patch("app.requests.patch") as mock_patch, patch("app.requests.get") as mock_get:
                mock_patch.return_value.status_code = 403
                mock_get.return_value.status_code = 403

                app_module.db = app_module.ResilientRESTFirestore(store_path=store_file)
                app_module.db.collection("users").document("u_save").set({
                    "username": "saver",
                    "display_name": "Saver",
                })
                app_module.generate_syllabus = lambda *a, **k: {
                    "topic_title": "Cell Respiration",
                    "subject_domain": "Biology",
                    "total_chapters": 2,
                    "overall_difficulty": "intermediate",
                    "chapters": [
                        {"id": 1, "title": "Glycolysis", "key_concepts": ["ATP"], "difficulty": "intermediate", "content_slice": "Glycolysis splits glucose."},
                        {"id": 2, "title": "Krebs Cycle", "key_concepts": ["NADH"], "difficulty": "intermediate", "content_slice": "Krebs produces NADH."},
                    ],
                }
                app_module.process_chapter = lambda ch, *a, **k: {
                    "chapter_id": ch["id"],
                    "narration_script": "Glycolysis splits glucose into pyruvate and yields ATP. " * 20,
                    "narrator_voice": "en-US-AriaNeural",
                    "tts_rate": "0%",
                    "tts_pitch": "0Hz",
                    "visualization": {"type": "mindmap", "title": "Overview", "mermaid_code": "mindmap\n  root((Glycolysis))"},
                    "game_type": "true_false_blitz",
                    "game_title": "Quiz Blitz",
                    "game_instruction": "Answer fast",
                    "game_items": [{"text": "Glycolysis makes ATP.", "is_target": True, "explanation": "Yes"}],
                    "quiz_questions": [
                        {"question": "What does glycolysis split?", "options": ["Glucose", "DNA", "RNA", "Lipids"], "correct": 0, "explanation": "Glucose.", "difficulty": "easy", "concept_tag": "ATP"}
                    ],
                    "xp_reward": 250,
                    "badge_name": "ATP Pro",
                    "badge_emoji": "⚡",
                    "improvement_tip": "Keep going!",
                    "key_concepts": ["ATP"],
                }
                gap_agent.call_llm = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline"))

                try:
                    client = app_module.app.test_client()
                    resp = client.post(
                        "/upload",
                        data={"user_type": "child", "content_type": "text", "text_input": "Glycolysis splits glucose into pyruvate and makes ATP."},
                        content_type="multipart/form-data",
                    )
                    self.assertEqual(resp.status_code, 200)
                    self.assertEqual(client.post("/api/init-pipeline").status_code, 200)
                    self.assertEqual(client.post("/api/generate-chapter/1").status_code, 200)

                    # Attempt lesson: view learn, start quiz, submit quiz, finish game
                    self.assertEqual(client.get("/learn/1").status_code, 200)
                    self.assertEqual(client.get("/quiz/1").status_code, 200)
                    self.assertEqual(
                        client.post("/api/submit-quiz", json={"chapter_id": "1", "score": 100, "xp_earned": 250, "question_results": []}).status_code,
                        200,
                    )
                    self.assertEqual(
                        client.post("/api/game-complete", json={"chapter_id": "1", "score": 90}).status_code,
                        200,
                    )

                    # Save course explicitly
                    save_resp = client.post("/api/save-course")
                    self.assertEqual(save_resp.status_code, 200)
                    save_data = save_resp.get_json()
                    self.assertTrue(save_data["success"])
                    topic_id = save_data["topic_id"]
                    self.assertEqual(save_data["attempted_count"], 1)
                    self.assertGreaterEqual(save_data["saved_chapters"], 1)

                    # Verify chapters UI shows accurate attempted & completed counts
                    chapters_html = client.get("/chapters").get_data(as_text=True)
                    self.assertIn("1/2 Completed", chapters_html)
                    self.assertIn("1 Attempted", chapters_html)

                    # Verify export endpoint returns course + attempted lessons + generated chapters
                    export_resp = client.get(f"/api/export-course/{topic_id}")
                    self.assertEqual(export_resp.status_code, 200)
                    bundle = json.loads(export_resp.get_data(as_text=True))
                    self.assertEqual(bundle["topic_title"], "Cell Respiration")
                    self.assertEqual(len(bundle["attempted_lessons"]), 1)
                    self.assertEqual(bundle["attempted_lessons"][0]["quiz_attempt_count"], 1)
                    self.assertEqual(bundle["attempted_lessons"][0]["game_attempt_count"], 1)
                    self.assertIn("1", bundle["generated_chapters"])

                    # Simulate server restart & verify resume + dashboard
                    app_module.db = app_module.ResilientRESTFirestore(store_path=store_file)
                    saved_list = client.get("/api/saved-courses").get_json()
                    self.assertEqual(len(saved_list["courses"]), 1)
                    self.assertEqual(saved_list["courses"][0]["attempted_chapters"], 1)

                    with client.session_transaction() as sess:
                        sess["user_id"] = "u_save"
                        sess["display_name"] = "Saver"
                    dash_html = client.get("/dashboard").get_data(as_text=True)
                    self.assertIn("Cell Respiration", dash_html)
                    self.assertIn("Glycolysis", dash_html)
                    self.assertIn("1 attempted", dash_html)
                finally:
                    app_module.db = orig_db
                    app_module.generate_syllabus = orig_gen_syl
                    app_module.process_chapter = orig_proc_ch
                    gap_agent.call_llm = orig_gap_llm


if __name__ == "__main__":
    unittest.main(verbosity=2)
