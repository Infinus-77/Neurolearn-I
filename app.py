import os
import sys
import json
import time
import threading
import requests

# Fix Windows cp1252 encoding crashes when printing Unicode/emoji
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if sys.stderr.encoding != 'utf-8':
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')
from functools import wraps
from flask import Flask, render_template, request, redirect, url_for, session, jsonify, Response, send_from_directory, stream_with_context, flash, has_request_context
from flask_session import Session
from dotenv import load_dotenv
from werkzeug.security import generate_password_hash, check_password_hash
import firebase_admin
from firebase_admin import credentials, firestore, auth as fb_auth

from utils.ai_processor import extract_text_from_pdf, generate_syllabus, process_chapter, call_llm
from utils.tts_engine import generate_chapter_audio_stream, get_voice_for_language
from utils.story_generator import generate_manga_story, generate_manga_images_batch, generate_simplified_content
from utils.document_loader import extract_segments, summarize_segments
from utils import rag_engine
from utils.gap_agent import analyze_quiz_performance, generate_revision_plan
from utils.profile_adapter import profile_prompt_text
from utils.text_utils import (
    sanitize_chapter_data,
    sanitize_concept_mastery,
    sanitize_gap_report,
    sanitize_syllabus,
    strip_markdown,
)

load_dotenv(override=True)

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "neurolearn_super_secret_key_123")

# Session Config
app.config["SESSION_TYPE"] = "filesystem"
app.config["SESSION_PERMANENT"] = False
Session(app)

# --- FIREBASE ADMIN SDK INITIALIZATION ---
FIREBASE_PROJECT_ID = os.getenv("FIREBASE_PROJECT_ID", "neurolearn-d9491")
FIREBASE_API_KEY = os.getenv("FIREBASE_API_KEY", "AIzaSyA_82lrODFlAby8lfF2TXW45-9dGBt_ZUE")
REST_BASE_URL = f"https://firestore.googleapis.com/v1/projects/{FIREBASE_PROJECT_ID}/databases/(default)/documents"


@app.context_processor
def inject_firebase_config():
    """Provide Firebase client configuration from environment variables to all templates."""
    return {
        "firebase_config": {
            "apiKey": FIREBASE_API_KEY,
            "authDomain": os.getenv("FIREBASE_AUTH_DOMAIN", f"{FIREBASE_PROJECT_ID}.firebaseapp.com"),
            "projectId": FIREBASE_PROJECT_ID,
            "storageBucket": os.getenv("FIREBASE_STORAGE_BUCKET", f"{FIREBASE_PROJECT_ID}.firebasestorage.app"),
            "messagingSenderId": os.getenv("FIREBASE_MESSAGING_SENDER_ID", ""),
            "appId": os.getenv("FIREBASE_APP_ID", ""),
            "measurementId": os.getenv("FIREBASE_MEASUREMENT_ID", ""),
        }
    }

def _sanitize_store_value(val):
    """Convert Firestore sentinels and nested values into JSON-safe primitives."""
    if val is None or isinstance(val, (bool, int, float, str)):
        return val
    if type(val).__name__ == "Sentinel":
        return time.time()
    if isinstance(val, dict):
        return {str(k): _sanitize_store_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_sanitize_store_value(x) for x in val]
    if hasattr(val, "isoformat"):
        return val.isoformat()
    return str(val)


def py_to_firestore(val):
    val = _sanitize_store_value(val)
    if val is None: return {'nullValue': None}
    elif isinstance(val, bool): return {'booleanValue': val}
    elif isinstance(val, int): return {'integerValue': str(val)}
    elif isinstance(val, float): return {'doubleValue': val}
    elif isinstance(val, str): return {'stringValue': val}
    elif isinstance(val, list): return {'arrayValue': {'values': [py_to_firestore(x) for x in val]}}
    elif isinstance(val, dict): return {'mapValue': {'fields': {k: py_to_firestore(v) for k, v in val.items()}}}
    return {'stringValue': str(val)}

def firestore_to_py(val):
    if not isinstance(val, dict): return None
    if 'stringValue' in val: return val['stringValue']
    elif 'integerValue' in val: return int(val['integerValue'])
    elif 'doubleValue' in val: return float(val['doubleValue'])
    elif 'booleanValue' in val: return val['booleanValue']
    elif 'nullValue' in val: return None
    elif 'mapValue' in val: return {k: firestore_to_py(v) for k, v in val.get('mapValue', {}).get('fields', {}).items()}
    elif 'arrayValue' in val: return [firestore_to_py(x) for x in val.get('arrayValue', {}).get('values', [])]
    return None

class MemoryDoc:
    def __init__(self, doc_id, data):
        self.id = str(doc_id)
        self._data = data or {}
        self.exists = data is not None and bool(data)
    def to_dict(self):
        return dict(self._data)
    def get(self, key, default=None):
        return self._data.get(key, default)

class MemoryQuery:
    def __init__(self, items):
        self._items = items
    def order_by(self, field, direction=None):
        return self
    def limit(self, count):
        self._items = self._items[:count]
        return self
    def get(self):
        return self._items
    def __len__(self):
        return len(self._items)
    def __iter__(self):
        return iter(self._items)

class RESTDocumentRef:
    def __init__(self, store, collection_name, doc_id):
        self._store = store
        self.collection_name = collection_name
        self.id = str(doc_id)
        self.url = f"{REST_BASE_URL}/{self.collection_name}/{self.id}?key={FIREBASE_API_KEY}"

    def _headers(self):
        return self._store._auth_headers()

    def get(self):
        cached = self._store.get_cached(self.collection_name, self.id)
        if cached is not None:
            return MemoryDoc(self.id, cached)
        try:
            r = requests.get(self.url, headers=self._headers(), timeout=5)
            if r.status_code == 200:
                fields = r.json().get('fields', {})
                data = {k: firestore_to_py(v) for k, v in fields.items()}
                self._store.set_cached(self.collection_name, self.id, data, persist=True)
                return MemoryDoc(self.id, data)
        except Exception as e:
            print(f"⚠️ [FIRESTORE REST] Get error: {e}")
        return MemoryDoc(self.id, None)

    def set(self, data, merge=False):
        existing = self._store.get_cached(self.collection_name, self.id) or {}
        cleaned = _sanitize_store_value(data)
        new_data = {**existing, **cleaned} if merge else dict(cleaned)
        self._store.set_cached(self.collection_name, self.id, new_data, persist=True)
        try:
            fields = {k: py_to_firestore(v) for k, v in new_data.items()}
            r = requests.patch(self.url, headers=self._headers(), json={'fields': fields}, timeout=5)
            if r.status_code == 401 and self._store._refresh_id_token():
                r = requests.patch(self.url, headers=self._headers(), json={'fields': fields}, timeout=5)
            if r.status_code >= 400 and not self._store._remote_warned:
                self._store._remote_warned = True
                print(f"⚠️ [FIRESTORE REST] Remote sync returned HTTP {r.status_code} ({r.text[:160]}); keeping local durable store at {self._store._store_path}")
        except Exception as e:
            print(f"⚠️ [FIRESTORE REST] Set error (saved locally): {e}")

    def update(self, data):
        self.set(data, merge=True)

    def delete(self):
        self._store.delete_cached(self.collection_name, self.id, persist=True)
        try:
            requests.delete(self.url, headers=self._headers(), timeout=5)
        except Exception as e:
            print(f"⚠️ [FIRESTORE REST] Delete error (removed locally): {e}")

class RESTCollection:
    def __init__(self, store, name):
        self._store = store
        self.name = name

    def document(self, doc_id=None):
        if not doc_id:
            import uuid
            doc_id = str(uuid.uuid4())
        return RESTDocumentRef(self._store, self.name, str(doc_id))

    def where(self, field, op, val):
        docs = self.get()
        matches = []
        for d in docs:
            field_val = d.to_dict().get(field)
            if op in ('==', 'equal'):
                if field_val == val or str(field_val) == str(val):
                    matches.append(d)
        return MemoryQuery(matches)

    def add(self, data):
        import uuid
        doc_id = str(uuid.uuid4())
        ref = self.document(doc_id)
        ref.set(data)
        return ref

    def get(self):
        try:
            url = f"{REST_BASE_URL}/{self.name}?pageSize=200&key={FIREBASE_API_KEY}"
            r = requests.get(url, headers=self._store._auth_headers(), timeout=5)
            if r.status_code == 401 and self._store._refresh_id_token():
                r = requests.get(url, headers=self._store._auth_headers(), timeout=5)
            if r.status_code == 200:
                raw_docs = r.json().get('documents', [])
                docs = []
                remote_ids = set()
                for rd in raw_docs:
                    name_parts = rd.get('name', '').split('/')
                    d_id = name_parts[-1] if name_parts else 'unknown'
                    remote_ids.add(d_id)
                    fields = rd.get('fields', {})
                    data = {k: firestore_to_py(v) for k, v in fields.items()}
                    self._store.set_cached(self.name, d_id, data, persist=False)
                    docs.append(MemoryDoc(d_id, data))
                if not self._store._store_path:
                    # Remote Firestore succeeded and no local disk DB is enabled: return authoritative remote docs.
                    self._store.replace_collection_cache(self.name, {d.id: d.to_dict() for d in docs})
                    return docs
                if raw_docs:
                    self._store._flush()
        except Exception as e:
            print(f"⚠️ [FIRESTORE REST] List error: {e}")
        cached_coll = self._store.snapshot_collection(self.name)
        return [MemoryDoc(k, v) for k, v in cached_coll.items()]

    def list_documents(self):
        docs = self.get()
        return [RESTDocumentRef(self._store, self.name, d.id) for d in docs]

class ResilientRESTFirestore:
    """Firestore REST client with optional local JSON persistence (when NEUROLEARN_LOCAL_DB_PATH or store_path is set)."""
    def __init__(self, store_path=None):
        self._lock = threading.RLock()
        self._remote_warned = False
        env_path = (os.getenv("NEUROLEARN_LOCAL_DB_PATH") or "").strip()
        self._store_path = store_path or env_path or None
        self._cache = {}
        self._load()

    def _load(self):
        with self._lock:
            if not self._store_path or not os.path.exists(self._store_path):
                self._cache = {}
                return
            try:
                with open(self._store_path, "r", encoding="utf-8") as fh:
                    loaded = json.load(fh)
                self._cache = loaded if isinstance(loaded, dict) else {}
            except Exception as exc:
                print(f"⚠️ [LOCAL-DB] Could not load {self._store_path}: {exc}")
                self._cache = {}

    def _flush(self):
        if not self._store_path:
            return
        with self._lock:
            try:
                parent = os.path.dirname(self._store_path)
                if parent:
                    os.makedirs(parent, exist_ok=True)
                tmp_path = f"{self._store_path}.tmp"
                with open(tmp_path, "w", encoding="utf-8") as fh:
                    json.dump(self._cache, fh, ensure_ascii=False)
                os.replace(tmp_path, self._store_path)
            except Exception as exc:
                print(f"⚠️ [LOCAL-DB] Could not persist {self._store_path}: {exc}")

    def get_cached(self, collection, doc_id):
        with self._lock:
            item = self._cache.get(collection, {}).get(str(doc_id))
            return dict(item) if isinstance(item, dict) else None

    def snapshot_collection(self, collection):
        with self._lock:
            coll = self._cache.get(collection, {})
            return {k: dict(v) for k, v in coll.items() if isinstance(v, dict)}

    def replace_collection_cache(self, collection, items):
        with self._lock:
            self._cache[collection] = {str(k): _sanitize_store_value(v) for k, v in (items or {}).items()}

    def set_cached(self, collection, doc_id, data, persist=True):
        clean = _sanitize_store_value(data)
        with self._lock:
            if collection not in self._cache:
                self._cache[collection] = {}
            self._cache[collection][str(doc_id)] = clean
            if persist:
                self._flush()

    def delete_cached(self, collection, doc_id, persist=True):
        with self._lock:
            if collection in self._cache:
                self._cache[collection].pop(str(doc_id), None)
                if persist:
                    self._flush()

    def _auth_headers(self):
        if has_request_context():
            token = session.get("firebase_id_token")
            if token:
                return {"Authorization": f"Bearer {token}"}
        return {}

    def _refresh_id_token(self):
        if not has_request_context():
            return False
        refresh_tok = session.get("firebase_refresh_token")
        if not refresh_tok:
            return False
        try:
            r = requests.post(
                f"https://securetoken.googleapis.com/v1/token?key={FIREBASE_API_KEY}",
                data={"grant_type": "refresh_token", "refresh_token": refresh_tok},
                timeout=5,
            )
            if r.status_code == 200:
                data = r.json()
                session["firebase_id_token"] = data.get("id_token")
                session["firebase_refresh_token"] = data.get("refresh_token", refresh_tok)
                session.modified = True
                return True
        except Exception:
            pass
        return False

    def collection(self, name):
        return RESTCollection(self, name)

try:
    firebase_admin.get_app()
except ValueError:
    sa_path = os.getenv("FIREBASE_SERVICE_ACCOUNT_PATH")
    sa_json = (os.getenv("FIREBASE_SERVICE_ACCOUNT_JSON") or os.getenv("GOOGLE_APPLICATION_CREDENTIALS_JSON") or "").strip()
    if sa_json:
        cred = credentials.Certificate(json.loads(sa_json))
        firebase_admin.initialize_app(cred, {'projectId': FIREBASE_PROJECT_ID})
    elif sa_path and os.path.exists(sa_path):
        cred = credentials.Certificate(sa_path)
        firebase_admin.initialize_app(cred, {'projectId': FIREBASE_PROJECT_ID})
    else:
        try:
            cred = credentials.ApplicationDefault()
            firebase_admin.initialize_app(cred, {'projectId': FIREBASE_PROJECT_ID})
        except Exception:
            firebase_admin.initialize_app(options={'projectId': FIREBASE_PROJECT_ID})

try:
    db = firestore.client()
    print("[FIREBASE] Live Firestore Client connected!")
except Exception as e:
    print(f"[FIREBASE] Connecting to live Firestore REST API for project '{FIREBASE_PROJECT_ID}'...")
    db = ResilientRESTFirestore()

# --- AUTH HELPERS ---

def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not session.get("user_id"):
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated_function

def get_current_user():
    """Get current logged-in user dict or None from Firestore."""
    user_id = session.get("user_id")
    if not user_id:
        return None
    try:
        doc = db.collection('users').document(str(user_id)).get()
        if doc.exists:
            user_data = doc.to_dict()
            user_data['id'] = doc.id
            return user_data
    except Exception as e:
        print(f"⚠️ [FIRESTORE] Error getting user: {e}")
    return None

def _save_topic_progress():
    """Persist current session topic progress to Firestore user_topics collection."""
    topic_id = session.get("active_topic_id")
    if not topic_id:
        return
    user_id = session.get("user_id") or session.get("guest_id") or f"guest_{topic_id}"
    try:
        payload = {
            'user_id': user_id,
            'chapter_progress_json': json.dumps(session.get("chapter_progress", {})),
            'total_xp': session.get("total_xp", 0),
            'chapters_generated_json': json.dumps(session.get("ai_data", {}).get("chapters_generated", {})),
            'last_accessed': time.time()
        }
        # Only overwrite course metadata when this session actually holds a
        # syllabus (a direct /learn link must never blank the saved course).
        syllabus = session.get("ai_data", {}).get("syllabus") or {}
        if isinstance(syllabus, dict) and syllabus:
            payload['topic_title'] = syllabus.get("topic_title", "Learning Module")
            payload['subject_domain'] = syllabus.get("subject_domain", "General")
            payload['syllabus_json'] = json.dumps(syllabus)

        # Optional adaptive/RAG fields are only written when present so partial
        # sessions never clobber an existing knowledge base.
        optional_json_fields = {
            'concept_mastery_json': session.get("concept_mastery"),
            'knowledge_gaps_json': session.get("knowledge_gaps"),
            'raw_segments_json': session.get("raw_segments"),
            'kb_stats_json': session.get("kb_stats"),
        }
        for field, value in optional_json_fields.items():
            if value is not None:
                payload[field] = json.dumps(value)
        if session.get("target_difficulty"):
            payload['target_difficulty'] = session.get("target_difficulty")

        topic_ref = db.collection('user_topics').document(str(topic_id))
        topic_ref.set(payload, merge=True)
        print(f"🔥 [FIRESTORE] Saved topic progress for topic {topic_id}")
    except Exception as e:
        print(f"⚠️ [SAVE-PROGRESS] Error saving topic progress to Firestore: {e}")


# ---------------------------------------------------------------------------
# Durable per-course chapter storage
# ---------------------------------------------------------------------------
# `chapters` is a hot cache keyed only by the syllabus chapter number, so it can
# only hold one active course at a time. Every generated chapter is therefore
# also written to `course_chapters` under "<topic_id>__<chapter_id>" and restored
# into the hot cache when the learner resumes that course.

COURSE_CHAPTERS_COLLECTION = 'course_chapters'


def _course_chapter_doc_id(topic_id, chapter_id):
    return f"{topic_id}__{chapter_id}"


def _save_course_chapter(topic_id, chapter_id, chapter_data):
    """Persist a generated chapter to the hot cache and the durable course store."""
    if chapter_id is None:
        return False
    chapter_key = str(chapter_id)
    data_json = chapter_data if isinstance(chapter_data, str) else json.dumps(chapter_data)
    topic_key = str(topic_id or '')
    saved = False

    try:
        db.collection('chapters').document(chapter_key).set({
            'topic_id': topic_key or 'current',
            'chapter_id': chapter_key,
            'data_json': data_json,
            'updated_at': time.time(),
        })
        saved = True
    except Exception as exc:
        print(f"⚠️ [CHAPTER-SAVE] Hot cache write failed for chapter {chapter_key}: {exc}")

    if topic_key:
        try:
            db.collection(COURSE_CHAPTERS_COLLECTION).document(
                _course_chapter_doc_id(topic_key, chapter_key)
            ).set({
                'topic_id': topic_key,
                'chapter_id': chapter_key,
                'data_json': data_json,
                'updated_at': time.time(),
            })
            saved = True
            print(f"💾 [COURSE] Saved chapter {chapter_key} for topic {topic_key}")
        except Exception as exc:
            print(f"⚠️ [COURSE] Could not persist chapter {chapter_key} for topic {topic_key}: {exc}")

    return saved


def _restore_course_chapters(topic_id):
    """Restore every saved chapter for *topic_id* into the active chapter cache."""
    if not topic_id:
        return 0
    topic_key = str(topic_id)
    saved = {}

    # Preferred source: the durable per-course store.
    try:
        for doc in db.collection(COURSE_CHAPTERS_COLLECTION).where('topic_id', '==', topic_key).get():
            data = doc.to_dict()
            cid = str(data.get('chapter_id') or '')
            payload = data.get('data_json')
            if cid and payload:
                saved[cid] = payload
    except Exception as exc:
        print(f"⚠️ [COURSE] Could not read saved chapters for topic {topic_key}: {exc}")

    # Legacy fallback: chapters generated before this collection existed are
    # still sitting in the hot cache tagged with the topic id.
    try:
        for doc in db.collection('chapters').where('topic_id', '==', topic_key).get():
            payload = doc.to_dict().get('data_json')
            if payload:
                saved.setdefault(str(doc.id), payload)
    except Exception as exc:
        print(f"⚠️ [COURSE] Could not read cached chapters for topic {topic_key}: {exc}")

    _clear_old_chapters()

    restored = 0
    for cid, payload in saved.items():
        try:
            db.collection('chapters').document(cid).set({
                'topic_id': topic_key,
                'chapter_id': cid,
                'data_json': payload,
                'updated_at': time.time(),
            })
            restored += 1
        except Exception as exc:
            print(f"⚠️ [COURSE] Restore failed for chapter {cid}: {exc}")

    print(f"📚 [COURSE] Restored {restored} chapter(s) for topic {topic_key}")
    return restored


def _ensure_chapter_cached(chapter_id, topic_id=None):
    """Ensure a chapter is in the hot cache, restoring it from the course store."""
    chapter_key = str(chapter_id)
    try:
        if db.collection('chapters').document(chapter_key).get().exists:
            return True
    except Exception:
        pass

    topic_key = str(topic_id or session.get("active_topic_id") or '')
    if not topic_key:
        return False
    try:
        saved = db.collection(COURSE_CHAPTERS_COLLECTION).document(
            _course_chapter_doc_id(topic_key, chapter_key)
        ).get()
        if saved.exists:
            payload = saved.to_dict().get('data_json')
            if payload:
                db.collection('chapters').document(chapter_key).set({
                    'topic_id': topic_key,
                    'chapter_id': chapter_key,
                    'data_json': payload,
                    'updated_at': time.time(),
                })
                print(f"📚 [COURSE] Restored chapter {chapter_key} from topic {topic_key}")
                return True
    except Exception as exc:
        print(f"⚠️ [COURSE] Could not restore chapter {chapter_key}: {exc}")
    return False


def _delete_course_chapters(topic_id):
    """Remove every stored chapter belonging to *topic_id*."""
    if not topic_id:
        return 0
    topic_key = str(topic_id)
    deleted = 0
    try:
        for doc in db.collection(COURSE_CHAPTERS_COLLECTION).where('topic_id', '==', topic_key).get():
            db.collection(COURSE_CHAPTERS_COLLECTION).document(str(doc.id)).delete()
            deleted += 1
    except Exception as exc:
        print(f"⚠️ [COURSE] Could not delete chapters for topic {topic_key}: {exc}")
    return deleted


MAX_ATTEMPT_HISTORY = 10


def _get_progress_entry(chapter_id):
    """Return (and initialise) the progress dict for a chapter."""
    if "chapter_progress" not in session:
        session["chapter_progress"] = {}
    cid = str(chapter_id)
    entry = session["chapter_progress"].get(cid)
    if not isinstance(entry, dict):
        entry = {"completed": False, "game_score": 0, "quiz_score": 0, "xp_earned": 0}
        session["chapter_progress"][cid] = entry
    entry.setdefault("completed", False)
    return entry


def _result_was_correct(item):
    """Normalise quiz telemetry from older and newer frontends."""
    if not isinstance(item, dict):
        return False
    if item.get("is_correct") is not None:
        return bool(item.get("is_correct"))
    selected = item.get("selected_index")
    correct = item.get("correct_index")
    return selected is not None and correct is not None and selected == correct


def _append_attempt(entry, key, attempt):
    """Append a bounded attempt history entry (Firestore-friendly list)."""
    attempts = entry.get(key)
    if not isinstance(attempts, list):
        attempts = []
    attempts.append(attempt)
    entry[key] = attempts[-MAX_ATTEMPT_HISTORY:]


def _is_lesson_attempted(entry):
    """Return True when a chapter has real learner activity (not just pre-seeded)."""
    if not isinstance(entry, dict):
        return False
    return bool(
        entry.get("completed")
        or entry.get("attempted")
        or entry.get("lesson_viewed")
        or entry.get("quiz_started")
        or entry.get("quiz_attempts")
        or entry.get("game_attempts")
        or (entry.get("quiz_score") or 0) > 0
        or (entry.get("game_score") or 0) > 0
    )


def _format_timestamp(ts):
    """Format datetime, epoch float/int, or ISO string for dashboard display."""
    from datetime import datetime
    if hasattr(ts, "strftime"):
        return ts.strftime("%Y-%m-%d %H:%M")
    if isinstance(ts, (int, float)) and ts > 0:
        try:
            return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M")
        except Exception:
            return "Recently"
    if isinstance(ts, str) and ts.strip():
        return ts.strip()[:16]
    return "Recently"


def _build_attempted_lessons(syllabus, progress):
    """Build an ordered summary of attempted/completed lessons for a course."""
    syllabus = syllabus if isinstance(syllabus, dict) else {}
    progress = progress if isinstance(progress, dict) else {}
    titles = {}
    ordered_ids = []
    for ch in syllabus.get("chapters") or []:
        if isinstance(ch, dict) and ch.get("id") is not None:
            cid = str(ch["id"])
            titles[cid] = strip_markdown(ch.get("title") or f"Lesson {cid}")
            ordered_ids.append(cid)
    for cid in progress.keys():
        if str(cid) not in ordered_ids:
            ordered_ids.append(str(cid))

    attempted = []
    for cid in ordered_ids:
        entry = progress.get(cid)
        if not _is_lesson_attempted(entry):
            continue
        quiz_attempts = entry.get("quiz_attempts") or []
        game_attempts = entry.get("game_attempts") or []
        attempted.append({
            "chapter_id": cid,
            "title": titles.get(cid, f"Lesson {cid}"),
            "status": "completed" if entry.get("completed") else "attempted",
            "quiz_score": entry.get("quiz_score", 0) or 0,
            "best_quiz_score": entry.get("best_quiz_score", entry.get("quiz_score", 0)) or 0,
            "game_score": entry.get("game_score", 0) or 0,
            "quiz_attempt_count": len(quiz_attempts),
            "game_attempt_count": len(game_attempts),
            "lesson_view_count": int(entry.get("lesson_view_count") or (1 if entry.get("lesson_viewed") else 0)),
            "last_attempted": _format_timestamp(entry.get("last_attempted_at") or entry.get("last_viewed_at")),
        })
    return attempted


def _ensure_active_course_saved():
    """Ensure the currently active session course and generated chapters are stored durably."""
    syllabus = (session.get("ai_data") or {}).get("syllabus") or {}
    if not isinstance(syllabus, dict) or not syllabus:
        return None, 0

    topic_id = session.get("active_topic_id")
    if topic_id:
        existing = db.collection('user_topics').document(str(topic_id)).get()
        if not existing.exists:
            topic_id = None

    if not topic_id:
        topic_id = _create_topic_from_syllabus(syllabus)
    else:
        _save_topic_progress()

    saved_chapters = 0
    topic_key = str(topic_id)
    try:
        for doc in db.collection('chapters').get():
            data = doc.to_dict() or {}
            doc_topic = str(data.get('topic_id') or '')
            if doc_topic in ('', 'current', topic_key):
                payload = data.get('data_json')
                cid = str(data.get('chapter_id') or doc.id)
                if payload and cid:
                    if _save_course_chapter(topic_key, cid, payload):
                        saved_chapters += 1
    except Exception as exc:
        print(f"⚠️ [SAVE-COURSE] Chapter sync warning: {exc}")

    return topic_key, saved_chapters


def _transfer_guest_topics(user_id):
    """Associate guest-created topics, active topic, and their chapters with the logged-in user."""
    transferred_topic_ids = set()
    guest_id = session.get("guest_id")
    if guest_id:
        try:
            for doc in db.collection('user_topics').where('user_id', '==', guest_id).get():
                db.collection('user_topics').document(str(doc.id)).update({'user_id': user_id})
                transferred_topic_ids.add(str(doc.id))
        except Exception as exc:
            print(f"⚠️ [AUTH] Guest topic transfer warning: {exc}")
    if session.get("active_topic_id"):
        try:
            tid = str(session["active_topic_id"])
            db.collection('user_topics').document(tid).update({'user_id': user_id})
            transferred_topic_ids.add(tid)
        except Exception as exc:
            print(f"⚠️ [AUTH] Active topic transfer error: {exc}")

    # Re-sync saved chapters for transferred topics so they also land in Cloud Firestore
    # if they were generated while the user was still an unauthenticated guest.
    synced_chapters = 0
    for tid in transferred_topic_ids:
        try:
            for ch_doc in db.collection(COURSE_CHAPTERS_COLLECTION).where('topic_id', '==', tid).get():
                ch_data = ch_doc.to_dict() or {}
                if ch_data:
                    db.collection(COURSE_CHAPTERS_COLLECTION).document(str(ch_doc.id)).set(ch_data, merge=True)
                    synced_chapters += 1
        except Exception as exc:
            print(f"⚠️ [AUTH] Chapter sync warning for topic {tid}: {exc}")

    if transferred_topic_ids:
        print(f"🔥 [FIRESTORE AUTH] Associated {len(transferred_topic_ids)} topic(s) and {synced_chapters} chapter(s) with user {user_id}")


# ---------------------------------------------------------------------------
# Multi-format ingestion + RAG helpers
# ---------------------------------------------------------------------------

def _request_segments():
    """Extract every uploaded file plus typed text into structured segments."""
    files = []
    for key in ("files", "file"):
        files.extend(request.files.getlist(key))
    files = [f for f in files if f and getattr(f, "filename", "")]

    segments = []
    errors = []
    for file_storage in files:
        try:
            extracted = extract_segments(file_storage, file_storage.filename)
            segments.extend(extracted)
            print(f"📄 [INGEST] {file_storage.filename}: {len(extracted)} segment(s)")
        except Exception as exc:
            errors.append({"file": getattr(file_storage, "filename", "unknown"), "error": str(exc)})
            print(f"⚠️ [INGEST] {file_storage.filename} failed: {exc}")

    text_input = (request.form.get("text_input") or "").strip()
    if text_input:
        segments.append({
            "source_name": "Typed notes",
            "source_type": "text",
            "page_or_slide": 1,
            "text": text_input,
            "ocr_used": False,
            "confidence": 1.0,
        })

    return segments, errors


def _segments_from_session():
    segments = session.get("raw_segments")
    if isinstance(segments, list) and segments:
        return segments
    raw = session.get("raw_content", "")
    return rag_engine.segments_from_text(raw) if raw else []


def _index_topic_kb(topic_id, segments=None):
    """Build/replace the topic KB and cache its stats in the session."""
    if not topic_id:
        return {"backend": "empty", "chunk_count": 0, "source_count": 0, "sources": []}
    segments = segments if segments is not None else _segments_from_session()
    try:
        stats = rag_engine.index_topic_documents(topic_id, segments) if segments else rag_engine.get_kb_stats(topic_id)
        session["kb_stats"] = stats
        session.modified = True
        print(f"📚 [RAG] Topic {topic_id}: {stats.get('chunk_count', 0)} chunks via {stats.get('backend')}")
        return stats
    except Exception as exc:
        print(f"⚠️ [RAG] Indexing failed for topic {topic_id}: {exc}")
        return {"backend": "error", "chunk_count": 0, "source_count": 0, "sources": [], "error": str(exc)}


def _ensure_guest_id():
    if session.get("user_id"):
        return session.get("user_id")
    if not session.get("guest_id"):
        import uuid
        session["guest_id"] = "guest_" + str(uuid.uuid4())[:8]
    return session.get("guest_id")


def _create_topic_from_syllabus(syllabus):
    """Create a persistent user_topic for the active session (guest-safe)."""
    user_id = _ensure_guest_id()
    topic_ref = db.collection('user_topics').document()
    topic_data = {
        'user_id': user_id,
        'topic_title': syllabus.get("topic_title", "Learning Module"),
        'subject_domain': syllabus.get("subject_domain", "General"),
        'syllabus_json': json.dumps(syllabus),
        'raw_content': session.get("raw_content", ""),
        'raw_segments_json': json.dumps(session.get("raw_segments", [])),
        'learning_profile_json': json.dumps(session.get("learning_profile", {})),
        'cognitive_style': session.get("cognitive_style", "focus"),
        'gender': session.get("gender", "female"),
        'emotion': session.get("emotion", "okay"),
        'chapter_progress_json': json.dumps(session.get("chapter_progress", {})),
        'chapters_generated_json': json.dumps({}),
        'total_xp': session.get("total_xp", 0),
        'created_at': time.time(),
        'last_accessed': time.time()
    }
    topic_ref.set(topic_data)
    session["active_topic_id"] = str(topic_ref.id)
    session.modified = True
    print(f"🔥 [FIRESTORE] Created user_topic id={topic_ref.id} for user {user_id}")
    return str(topic_ref.id)


def _load_topic_dict(topic_id):
    if not topic_id:
        return {}
    try:
        doc = db.collection('user_topics').document(str(topic_id)).get()
        if doc.exists:
            data = doc.to_dict()
            if isinstance(data, dict):
                return data
    except Exception as exc:
        print(f"⚠️ [TOPIC] Could not load {topic_id}: {exc}")
    return {}


def _safe_json_load(value, default):
    if isinstance(value, (dict, list)):
        return value
    try:
        return json.loads(value or "")
    except Exception:
        return default


def _aggregate_gap_overview(topic_dicts):
    """Build the dashboard/parent-dashboard Knowledge Gaps overview."""
    weak, prereqs, mastered, developing = [], [], [], []
    levels = {"beginner": 0, "intermediate": 0, "advanced": 0}
    topics_with_gaps = 0
    for topic in topic_dicts or []:
        if not isinstance(topic, dict):
            continue
        gaps = _safe_json_load(topic.get("knowledge_gaps_json"), {})
        mastery = _safe_json_load(topic.get("concept_mastery_json"), {})
        difficulty = (topic.get("target_difficulty") or "").lower()
        if difficulty in levels:
            levels[difficulty] += 1
        if gaps.get("weak_concepts") or gaps.get("missing_prerequisites") or gaps.get("needs_remedial_revision"):
            topics_with_gaps += 1
        for concept in gaps.get("weak_concepts") or []:
            concept = strip_markdown(concept)
            if concept and concept not in weak:
                weak.append(concept)
        for concept in gaps.get("missing_prerequisites") or []:
            concept = strip_markdown(concept)
            if concept and concept not in prereqs:
                prereqs.append(concept)
        for concept, data in (mastery or {}).items():
            concept = strip_markdown(concept)
            status = data.get("status") if isinstance(data, dict) else data
            if status == "mastered" and concept not in mastered:
                mastered.append(concept)
            elif status == "developing" and concept not in developing:
                developing.append(concept)
    return {
        "topics_with_gaps": topics_with_gaps,
        "weak_concepts": weak[:20],
        "missing_prerequisites": prereqs[:20],
        "mastered_concepts": mastered[:20],
        "developing_concepts": developing[:20],
        "mastered_count": len(mastered),
        "developing_count": len(developing),
        "weak_count": len(weak),
        "prerequisite_count": len(prereqs),
        "difficulty_distribution": levels,
        "has_data": bool(weak or prereqs or mastered or developing),
    }


processing_status = {"message": "Idle", "progress": 0, "complete": False}

def _clear_old_chapters():
    """Purge all old chapter data from Firestore chapters collection."""
    try:
        docs = db.collection('chapters').list_documents()
        cnt = 0
        for doc in docs:
            doc.delete()
            cnt += 1
        print(f"🗑️ [CLEANUP] Cleared {cnt} old chapters from Firestore")
    except Exception as e:
        print(f"⚠️ [CLEANUP] Error clearing Firestore chapters: {str(e)}")

# --- FAVICON ROUTE ---
@app.route('/favicon.ico')
def favicon():
    return send_from_directory(os.path.join(app.root_path, 'static'), 'favicon.svg', mimetype='image/svg+xml')

# --- FIREBASE AUTH API HELPERS ---

def create_firebase_auth_user(email, password, display_name=None):
    """Registers user in Firebase Authentication panel so they appear in Firebase Console."""
    try:
        url = f"https://identitytoolkit.googleapis.com/v1/accounts:signUp?key={FIREBASE_API_KEY}"
        payload = {
            "email": email,
            "password": password,
            "returnSecureToken": True
        }
        if display_name:
            payload["displayName"] = display_name
        r = requests.post(url, json=payload, timeout=5)
        if r.status_code == 200:
            res_data = r.json()
            local_id = res_data.get("localId")
            if has_request_context():
                session["firebase_id_token"] = res_data.get("idToken")
                session["firebase_refresh_token"] = res_data.get("refreshToken")
                session.modified = True
            print(f"🔥 [FIREBASE AUTH] Registered user in Firebase Auth Panel: email={email}, localId={local_id}")
            return local_id
        else:
            print(f"⚠️ [FIREBASE AUTH] SignUp response ({r.status_code}): {r.text}")
    except Exception as e:
        print(f"⚠️ [FIREBASE AUTH] Error creating user: {e}")
    return None

def verify_firebase_auth_user(email, password):
    """Authenticates user with Firebase Auth REST API."""
    try:
        url = f"https://identitytoolkit.googleapis.com/v1/accounts:signInWithPassword?key={FIREBASE_API_KEY}"
        payload = {
            "email": email,
            "password": password,
            "returnSecureToken": True
        }
        r = requests.post(url, json=payload, timeout=5)
        if r.status_code == 200:
            res_data = r.json()
            local_id = res_data.get("localId")
            if has_request_context():
                session["firebase_id_token"] = res_data.get("idToken")
                session["firebase_refresh_token"] = res_data.get("refreshToken")
                session.modified = True
            print(f"🔥 [FIREBASE AUTH] Verified login in Firebase Auth Panel: email={email}, localId={local_id}")
            return local_id
    except Exception as e:
        print(f"⚠️ [FIREBASE AUTH] Error verifying login: {e}")
    return None

# --- AUTH ROUTES ---

@app.route("/signup", methods=["GET", "POST"])
def signup():
    if session.get("user_id"):
        return redirect(url_for("dashboard"))
    
    role = request.args.get("role", "child")
    if role not in ("child", "parent"):
        role = "child"
    
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm = request.form.get("confirm_password", "")
        display_name = request.form.get("display_name", "").strip() or username
        role = request.form.get("user_type", role)
        age_range = request.form.get("age_range", "11-13")

        errors = []
        if not username or len(username) < 3:
            errors.append("Username must be at least 3 characters.")
        if not email or "@" not in email:
            errors.append("Please enter a valid email address.")
        if not password or len(password) < 6:
            errors.append("Password must be at least 6 characters.")
        if password != confirm:
            errors.append("Passwords do not match.")

        if errors:
            return render_template("signup.html", errors=errors, username=username, email=email, display_name=display_name, role=role)

        # Check existing users in Firestore
        username_query = db.collection('users').where('username', '==', username).limit(1).get()
        if len(username_query) > 0:
            errors.append("Username already taken.")
        email_query = db.collection('users').where('email', '==', email).limit(1).get()
        if len(email_query) > 0:
            errors.append("Email already registered.")
            
        if errors:
            return render_template("signup.html", errors=errors, username=username, email=email, display_name=display_name, role=role)

        # 1. Create in Firebase Authentication Panel
        fb_local_id = create_firebase_auth_user(email, password, display_name=display_name)

        # 2. Store in Firestore Database
        pw_hash = generate_password_hash(password)
        user_ref = db.collection('users').document(fb_local_id) if fb_local_id else db.collection('users').document()
        user_data = {
            'username': username,
            'email': email,
            'password_hash': pw_hash,
            'display_name': display_name,
            'user_type': role,
            'age_range': age_range,
            'firebase_uid': fb_local_id or user_ref.id,
            'created_at': time.time()
        }
        user_ref.set(user_data)
        user_id = user_ref.id

        session["user_id"] = user_id
        session["username"] = username
        session["display_name"] = display_name
        session["user_type"] = role
        session["age_range"] = age_range
        session["student_name"] = display_name
        
        # Transfer guest & active topics to new user
        _transfer_guest_topics(user_id)

        print(f"🔥 [FIRESTORE AUTH] New user registered: {username} (id={user_id})")
        return redirect(url_for("dashboard"))

    return render_template("signup.html", errors=[], username="", email="", display_name="", role=role)

@app.route("/login", methods=["GET", "POST"])
def login():
    if session.get("user_id"):
        return redirect(url_for("dashboard"))
    if request.method == "POST":
        login_id = request.form.get("login_id", "").strip()
        password = request.form.get("password", "")

        # Query by username or email in Firestore
        users_ref = db.collection('users')
        user_doc = None
        
        by_username = users_ref.where('username', '==', login_id).limit(1).get()
        if len(by_username) > 0:
            user_doc = by_username[0]
        else:
            by_email = users_ref.where('email', '==', login_id.lower()).limit(1).get()
            if len(by_email) > 0:
                user_doc = by_email[0]

        if not user_doc:
            # Try Firebase Auth direct login if email was used
            if "@" in login_id:
                fb_uid = verify_firebase_auth_user(login_id.lower(), password)
                if fb_uid:
                    user_doc = db.collection('users').document(fb_uid).get()
                    if not user_doc.exists:
                        # Auto-create user profile doc if user existed in Firebase Auth only
                        email_lower = login_id.lower()
                        fallback_username = email_lower.split("@")[0]
                        seed_user = {
                            'username': fallback_username,
                            'email': email_lower,
                            'password_hash': generate_password_hash(password),
                            'display_name': fallback_username,
                            'user_type': 'child',
                            'age_range': '11-13',
                            'firebase_uid': fb_uid,
                            'created_at': time.time(),
                        }
                        db.collection('users').document(fb_uid).set(seed_user)
                        user_doc = db.collection('users').document(fb_uid).get()

        if not user_doc or not user_doc.exists:
            return render_template("login.html", error="Invalid username/email or password.", login_id=login_id)

        user_data = user_doc.to_dict()
        if not check_password_hash(user_data.get("password_hash", ""), password):
            # Verify via Firebase Auth API as secondary check
            if user_data.get("email"):
                fb_uid = verify_firebase_auth_user(user_data.get("email"), password)
                if not fb_uid:
                    return render_template("login.html", error="Invalid username/email or password.", login_id=login_id)

        # Also ensure a Firebase Auth ID token is obtained when logging in via username
        if user_data.get("email") and not session.get("firebase_id_token"):
            verify_firebase_auth_user(user_data.get("email"), password)

        user_id = user_doc.id
        session["user_id"] = user_id
        session["username"] = user_data.get("username")
        session["display_name"] = user_data.get("display_name")
        session["user_type"] = user_data.get("user_type", "child")
        session["age_range"] = user_data.get("age_range", "11-13")
        session["student_name"] = user_data.get("student_name") or user_data.get("display_name")
        
        # Restore learning profile if available
        if user_data.get("learning_profile_json"):
            try:
                session["learning_profile"] = json.loads(user_data.get("learning_profile_json"))
                if session["learning_profile"].get("student_name"):
                    session["student_name"] = session["learning_profile"]["student_name"]
            except Exception as e:
                print(f"⚠️ [LOGIN] Error parsing learning_profile_json: {e}")
        
        # Transfer guest & active topics to logged in user
        _transfer_guest_topics(user_id)

        print(f"🔥 [FIRESTORE AUTH] User logged in: {user_data.get('username')} (id={user_id})")
        return redirect(url_for("dashboard"))

    return render_template("login.html", error=None, login_id="")

@app.route("/logout")
def logout():
    _save_topic_progress()
    session.clear()
    return redirect(url_for("index"))

# --- DASHBOARD ---

@app.route("/dashboard")
@login_required
def dashboard():
    _ensure_active_course_saved()
    user_id = session["user_id"]
    user_doc = db.collection('users').document(str(user_id)).get()
    user_data = user_doc.to_dict() if user_doc.exists else {}

    if not user_data.get("display_name"):
        user_data["display_name"] = session.get("display_name") or session.get("student_name") or session.get("username") or "Learner"
    if not user_data.get("username"):
        user_data["username"] = session.get("username") or "learner"

    created = user_data.get("created_at")
    if hasattr(created, "strftime"):
        user_data["created_at"] = created.strftime("%Y-%m-%d")
    elif isinstance(created, (int, float)) and created > 0:
        user_data["created_at"] = _format_timestamp(created)[:10]
    elif isinstance(created, str):
        user_data["created_at"] = created[:10]
    else:
        user_data["created_at"] = "today"

    user_ids_to_query = [user_id]
    if session.get("guest_id"):
        user_ids_to_query.append(session.get("guest_id"))
        
    topics_docs = []
    seen_ids = set()
    for uid in user_ids_to_query:
        found = db.collection('user_topics').where('user_id', '==', uid).get()
        for f in found:
            if f.id not in seen_ids:
                seen_ids.add(f.id)
                topics_docs.append(f)
        
    if session.get("active_topic_id"):
        active_doc = db.collection('user_topics').document(str(session["active_topic_id"])).get()
        if active_doc.exists and active_doc.id not in seen_ids:
            topics_docs.append(active_doc)
            seen_ids.add(active_doc.id)

    topic_list = []
    total_xp_all = 0
    for doc in topics_docs:
        t = doc.to_dict()
        t_id = doc.id
        syllabus = json.loads(t.get("syllabus_json") or "{}")
        progress = json.loads(t.get("chapter_progress_json") or "{}")
        total_chapters = len(syllabus.get("chapters", []))
        completed_chapters = sum(1 for v in progress.values() if isinstance(v, dict) and v.get("completed"))
        attempted_lessons = _build_attempted_lessons(syllabus, progress)
        attempted_chapters = len(attempted_lessons)
        t_xp = t.get("total_xp", 0) or 0
        total_xp_all += t_xp
        
        last_acc_str = _format_timestamp(t.get("last_accessed"))

        topic_list.append({
            "id": t_id,
            "topic_title": strip_markdown(t.get("topic_title") or "Untitled Topic"),
            "subject_domain": strip_markdown(t.get("subject_domain") or "General"),
            "total_chapters": total_chapters,
            "completed_chapters": completed_chapters,
            "attempted_chapters": attempted_chapters,
            "attempted_lessons": attempted_lessons,
            "total_xp": t_xp,
            "last_accessed": last_acc_str,
            "created_at": _format_timestamp(t.get("created_at")),
            "progress_pct": int((completed_chapters / total_chapters * 100) if total_chapters > 0 else 0),
            "target_difficulty": t.get("target_difficulty") or "intermediate",
            "weak_concepts": [
                strip_markdown(concept)
                for concept in (_safe_json_load(t.get("knowledge_gaps_json"), {}).get("weak_concepts") or [])
            ],
            "mastered_count": sum(
                1 for v in (_safe_json_load(t.get("concept_mastery_json"), {}) or {}).values()
                if isinstance(v, dict) and v.get("status") == "mastered"
            ),
            "gap_topic": dict(t),
        })

    gap_overview = _aggregate_gap_overview([row.pop("gap_topic", {}) for row in topic_list])

    return render_template("dashboard.html",
                           user=user_data,
                           topics=topic_list,
                           total_xp_all=total_xp_all,
                           gap_overview=gap_overview)

@app.route("/api/continue-topic/<topic_id>", methods=["POST"])
@login_required
def continue_topic(topic_id):
    try:
        user_id = session["user_id"]
        doc = db.collection('user_topics').document(str(topic_id)).get()
        if not doc.exists:
            return jsonify({"error": "Topic not found"}), 404

        topic = doc.to_dict()
        allowed_ids = [user_id]
        if session.get("guest_id"):
            allowed_ids.append(session.get("guest_id"))
            
        if topic.get("user_id") not in allowed_ids:
            return jsonify({"error": "Unauthorized"}), 403

        restored_chapters = _restore_course_chapters(topic_id)

        syllabus = json.loads(topic.get("syllabus_json") or "{}")
        session["raw_content"] = topic.get("raw_content") or ""
        session["ai_data"] = {
            "syllabus": syllabus,
            "chapters_generated": json.loads(topic.get("chapters_generated_json") or "{}")
        }
        session["chapter_progress"] = json.loads(topic.get("chapter_progress_json") or "{}")
        session["total_xp"] = topic.get("total_xp", 0) or 0
        session["learning_profile"] = json.loads(topic.get("learning_profile_json") or "{}")
        session["cognitive_style"] = topic.get("cognitive_style") or "focus"
        session["gender"] = topic.get("gender") or "female"
        session["emotion"] = topic.get("emotion") or "okay"
        session["student_name"] = session.get("display_name", "Learner")
        session["active_topic_id"] = str(doc.id)
        session["user_type"] = "child"
        session["raw_segments"] = json.loads(topic.get("raw_segments_json") or "[]") if topic.get("raw_segments_json") else []
        session["concept_mastery"] = json.loads(topic.get("concept_mastery_json") or "{}") if topic.get("concept_mastery_json") else {}
        session["knowledge_gaps"] = json.loads(topic.get("knowledge_gaps_json") or "{}") if topic.get("knowledge_gaps_json") else {}
        session["target_difficulty"] = topic.get("target_difficulty") or "intermediate"
        session["kb_stats"] = json.loads(topic.get("kb_stats_json") or "{}") if topic.get("kb_stats_json") else {}
        session.modified = True

        db.collection('user_topics').document(str(topic_id)).update({
            'last_accessed': time.time()
        })

        print(f"🔥 [CONTINUE-TOPIC] Restored topic {topic_id} from Firestore ({restored_chapters} chapter(s))")
        return jsonify({"redirect": url_for("chapters"), "restored_chapters": restored_chapters})
    except Exception as e:
        import traceback
        with open("continue_error_log.txt", "w", encoding="utf-8") as f:
            f.write(traceback.format_exc())
        return jsonify({"error": str(e)}), 500


@app.route("/api/save-course", methods=["POST"])
def api_save_course():
    """Persist the currently active generated course, chapters, and attempted lessons."""
    topic_id, saved_chapters = _ensure_active_course_saved()
    if not topic_id:
        return jsonify({"success": False, "error": "No active course in session to save."}), 400
    syllabus = (session.get("ai_data") or {}).get("syllabus") or {}
    progress = session.get("chapter_progress") or {}
    attempted_lessons = _build_attempted_lessons(syllabus, progress)
    return jsonify({
        "success": True,
        "topic_id": topic_id,
        "topic_title": syllabus.get("topic_title", "Learning Module"),
        "saved_chapters": saved_chapters,
        "attempted_count": len(attempted_lessons),
        "attempted_lessons": attempted_lessons,
        "is_guest": not bool(session.get("user_id")),
    })


@app.route("/api/saved-courses", methods=["GET"])
def api_saved_courses():
    """List saved courses and attempted lessons for the current user or guest."""
    _ensure_active_course_saved()
    candidate_ids = []
    if session.get("user_id"):
        candidate_ids.append(session["user_id"])
    if session.get("guest_id"):
        candidate_ids.append(session["guest_id"])

    docs = []
    seen = set()
    for uid in candidate_ids:
        for doc in db.collection('user_topics').where('user_id', '==', uid).get():
            if doc.id not in seen:
                seen.add(doc.id)
                docs.append(doc)
    if session.get("active_topic_id"):
        active_doc = db.collection('user_topics').document(str(session["active_topic_id"])).get()
        if active_doc.exists and active_doc.id not in seen:
            docs.append(active_doc)

    courses = []
    for doc in docs:
        t = doc.to_dict() or {}
        syllabus = _safe_json_load(t.get("syllabus_json"), {})
        progress = _safe_json_load(t.get("chapter_progress_json"), {})
        attempted = _build_attempted_lessons(syllabus, progress)
        courses.append({
            "topic_id": doc.id,
            "topic_title": strip_markdown(t.get("topic_title") or "Untitled Topic"),
            "subject_domain": strip_markdown(t.get("subject_domain") or "General"),
            "total_chapters": len(syllabus.get("chapters") or []),
            "completed_chapters": sum(1 for v in progress.values() if isinstance(v, dict) and v.get("completed")),
            "attempted_chapters": len(attempted),
            "attempted_lessons": attempted,
            "total_xp": t.get("total_xp", 0) or 0,
            "last_accessed": _format_timestamp(t.get("last_accessed")),
        })
    return jsonify({"success": True, "courses": courses})


@app.route("/api/resume-course/<topic_id>", methods=["POST"])
def api_resume_course(topic_id):
    """Resume a saved course (works for both logged-in users and guests)."""
    doc = db.collection('user_topics').document(str(topic_id)).get()
    if not doc.exists:
        return jsonify({"success": False, "error": "Course not found"}), 404
    topic = doc.to_dict() or {}
    allowed_ids = [x for x in (session.get("user_id"), session.get("guest_id")) if x]
    if str(session.get("active_topic_id") or "") != str(topic_id) and topic.get("user_id") not in allowed_ids:
        return jsonify({"success": False, "error": "Unauthorized"}), 403

    restored_chapters = _restore_course_chapters(topic_id)
    syllabus = _safe_json_load(topic.get("syllabus_json"), {})
    session["raw_content"] = topic.get("raw_content") or ""
    session["ai_data"] = {
        "syllabus": syllabus,
        "chapters_generated": _safe_json_load(topic.get("chapters_generated_json"), {}),
    }
    session["chapter_progress"] = _safe_json_load(topic.get("chapter_progress_json"), {})
    session["total_xp"] = topic.get("total_xp", 0) or 0
    session["learning_profile"] = _safe_json_load(topic.get("learning_profile_json"), {})
    session["cognitive_style"] = topic.get("cognitive_style") or "focus"
    session["gender"] = topic.get("gender") or "female"
    session["emotion"] = topic.get("emotion") or "okay"
    session["active_topic_id"] = str(doc.id)
    session["raw_segments"] = _safe_json_load(topic.get("raw_segments_json"), [])
    session["concept_mastery"] = _safe_json_load(topic.get("concept_mastery_json"), {})
    session["knowledge_gaps"] = _safe_json_load(topic.get("knowledge_gaps_json"), {})
    session["target_difficulty"] = topic.get("target_difficulty") or "intermediate"
    session["kb_stats"] = _safe_json_load(topic.get("kb_stats_json"), {})
    session.modified = True

    db.collection('user_topics').document(str(topic_id)).update({'last_accessed': time.time()})
    return jsonify({"success": True, "redirect": url_for("chapters"), "restored_chapters": restored_chapters})


@app.route("/api/export-course/<topic_id>", methods=["GET"])
def api_export_course(topic_id):
    """Download a JSON snapshot of a saved course, its generated chapters, and attempted lessons."""
    _ensure_active_course_saved()
    doc = db.collection('user_topics').document(str(topic_id)).get()
    if not doc.exists:
        return jsonify({"error": "Course not found"}), 404
    topic = doc.to_dict() or {}
    allowed_ids = [x for x in (session.get("user_id"), session.get("guest_id")) if x]
    if str(session.get("active_topic_id") or "") != str(topic_id) and topic.get("user_id") not in allowed_ids:
        return jsonify({"error": "Unauthorized"}), 403

    chapters_payload = {}
    for ch_doc in db.collection(COURSE_CHAPTERS_COLLECTION).where('topic_id', '==', str(topic_id)).get():
        data = ch_doc.to_dict() or {}
        cid = str(data.get("chapter_id") or "")
        if cid:
            chapters_payload[cid] = _safe_json_load(data.get("data_json"), {})

    syllabus = _safe_json_load(topic.get("syllabus_json"), {})
    progress = _safe_json_load(topic.get("chapter_progress_json"), {})
    export_bundle = {
        "topic_id": str(topic_id),
        "topic_title": topic.get("topic_title", "Learning Module"),
        "subject_domain": topic.get("subject_domain", "General"),
        "exported_at": _format_timestamp(time.time()),
        "total_xp": topic.get("total_xp", 0) or 0,
        "syllabus": syllabus,
        "chapter_progress": progress,
        "attempted_lessons": _build_attempted_lessons(syllabus, progress),
        "generated_chapters": chapters_payload,
        "concept_mastery": _safe_json_load(topic.get("concept_mastery_json"), {}),
        "knowledge_gaps": _safe_json_load(topic.get("knowledge_gaps_json"), {}),
    }
    safe_title = "".join(c if c.isalnum() or c in "-_" else "_" for c in (topic.get("topic_title") or "course"))[:40]
    return Response(
        json.dumps(export_bundle, indent=2, ensure_ascii=False),
        mimetype="application/json",
        headers={"Content-Disposition": f'attachment; filename="{safe_title or "neurolearn_course"}.json"'},
    )

@app.route("/api/delete-topic/<topic_id>", methods=["POST"])
@login_required
def delete_topic(topic_id):
    user_id = session["user_id"]
    doc_ref = db.collection('user_topics').document(str(topic_id))
    doc = doc_ref.get()
    allowed_ids = [user_id]
    if session.get("guest_id"):
        allowed_ids.append(session.get("guest_id"))
        
    if doc.exists and doc.to_dict().get("user_id") in allowed_ids:
        doc_ref.delete()
        removed = _delete_course_chapters(topic_id)
        print(f"🗑️ [DELETE-TOPIC] Removed topic {topic_id} and {removed} stored chapter(s)")
        if str(session.get("active_topic_id")) == str(topic_id):
            for key in ("active_topic_id", "ai_data", "chapter_progress",
                        "concept_mastery", "knowledge_gaps", "target_difficulty"):
                session.pop(key, None)
            session.modified = True
    return jsonify({"status": "deleted"})

# --- MAIN ROUTES ---

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload():
    try:
        user_type = request.form.get("user_type")
        content_type = request.form.get("content_type")  # 'file' or 'text' (legacy compatible)
        
        # Multi-file ingestion: accepts `files` (preferred), legacy `file`, and typed notes.
        segments, errors = _request_segments()
        if not segments:
            message = "No readable content provided."
            if errors:
                message = "; ".join(e["error"] for e in errors[:3])
            return jsonify({"error": message, "file_errors": errors}), 400

        raw_text = "\n\n".join(seg["text"] for seg in segments if seg.get("text")).strip()
        if not raw_text:
            return jsonify({"error": "Files were read but contained no extractable text.", "file_errors": errors}), 400

        session["user_type"] = user_type
        session["raw_content"] = raw_text
        session["raw_segments"] = segments
        session["upload_summary"] = summarize_segments(segments)
        session["word_count"] = len(raw_text.split())
        session["ai_data"] = {"syllabus": None}  # Initialize ai_data dictionary
        session["chapter_progress"] = {}  # Initialize chapter progress tracking
        # A new upload starts a brand-new course. Detach from the previous topic so
        # its saved syllabus, chapters, and attempt history are never overwritten.
        session.pop("active_topic_id", None)
        # A new upload starts a fresh adaptive state.
        session.pop("knowledge_gaps", None)
        session.pop("concept_mastery", None)
        session.pop("target_difficulty", None)
        session.pop("kb_stats", None)
        session.modified = True

        print(
            f"📥 [UPLOAD] {len(segments)} segment(s), {session['word_count']} words, "
            f"OCR segments={sum(1 for s in segments if s.get('ocr_used'))}"
        )

        if user_type == "parent":
            return jsonify({
                "redirect": url_for("parent_form"),
                "files": session["upload_summary"],
                "segments": len(segments),
                "word_count": session["word_count"],
                "ocr_used": any(s.get("ocr_used") for s in segments),
                "errors": errors,
            })
        else:
            # Default profile for child
            session["learning_profile"] = {
                "student_name": "Learner",
                "age_range": session.get("age_range", "11-13"),
                "has_adhd": False, "has_dyslexia": False, "has_autism": False,
                "has_anxiety": False, "slow_processing": False, 
                "working_memory": False, "sensory_sensitive": False,
                "confidence_level": "medium"
            }
            return jsonify({
                "redirect": url_for("onboarding"),
                "files": session["upload_summary"],
                "segments": len(segments),
                "word_count": session["word_count"],
                "ocr_used": any(s.get("ocr_used") for s in segments),
                "errors": errors,
            })
    except Exception as exc:
        print(f"✗ [UPLOAD] Error: {exc}")
        import traceback
        traceback.print_exc()
        return jsonify({"error": f"Upload processing error: {exc}"}), 500


@app.route("/api/add-material", methods=["POST"])
def add_material():
    """Append extra notes/images to an active topic's persistent Knowledge Base."""
    try:
        json_payload = request.get_json(silent=True) or {}
        topic_id = request.form.get("topic_id") or json_payload.get("topic_id") or session.get("active_topic_id")
        segments, errors = _request_segments()

        if not segments:
            return jsonify({"success": False, "error": "No readable material supplied.", "file_errors": errors}), 400
        if not topic_id:
            return jsonify({"success": False, "error": "No active topic. Start a learning path first."}), 400

        topic = _load_topic_dict(topic_id)
        if not topic:
            # Guest/in-memory sessions can still append to the active session topic.
            if str(topic_id) != str(session.get("active_topic_id")):
                return jsonify({"success": False, "error": "Topic not found."}), 404

        combined = (session.get("raw_content", "") + "\n\n" + "\n\n".join(
            s["text"] for s in segments if s.get("text")
        )).strip()
        saved_segments = session.get("raw_segments") or []
        saved_segments.extend(segments)
        session["raw_content"] = combined
        session["raw_segments"] = saved_segments
        session["upload_summary"] = summarize_segments(saved_segments)
        session.modified = True

        stats = rag_engine.append_topic_documents(topic_id, segments)
        session["kb_stats"] = stats
        session.modified = True

        try:
            db.collection('user_topics').document(str(topic_id)).set({
                'raw_content': combined,
                'raw_segments_json': json.dumps(saved_segments),
                'kb_stats_json': json.dumps(stats),
                'last_accessed': time.time(),
            }, merge=True)
        except Exception as exc:
            print(f"⚠️ [ADD-MATERIAL] Firestore persistence skipped: {exc}")

        print(f"➕ [ADD-MATERIAL] Topic {topic_id}: +{len(segments)} segment(s), {stats.get('chunk_count')} total chunks")
        return jsonify({
            "success": True,
            "topic_id": str(topic_id),
            "added_segments": len(segments),
            "files": summarize_segments(segments),
            "kb": stats,
            "errors": errors,
        })
    except Exception as exc:
        print(f"✗ [ADD-MATERIAL] Error: {exc}")
        import traceback
        traceback.print_exc()
        return jsonify({"success": False, "error": str(exc)}), 500

@app.route("/parent-form", methods=["GET", "POST"])
def parent_form():
    if request.method == "POST":
        data = request.form
        needs = data.getlist("needs")
        
        # Determine ADHD profile
        focus_type = data.get("focus_type", "typical")
        has_adhd = focus_type in ["adhd_mild", "adhd_severe", "adhd_hyperfocus"] or data.get("adhd_diagnosis") == "yes"
        adhd_subtype = focus_type
        
        # Parse special interests
        special_interests = data.getlist("special_interests")
        other_interest = data.get("special_interest_other", "").strip()
        if other_interest:
            special_interests.append(other_interest)
        
        # Parse processing speed to numeric multiplier
        proc_speed_map = {"typical": 1.0, "slight": 1.25, "noticeable": 1.5, "very_slow": 2.0}
        processing_speed_raw = data.get("processing_speed", "typical")
        quiz_time_multiplier = proc_speed_map.get(processing_speed_raw, 1.0)
        
        # TTS rate from processing speed
        tts_rate_map = {"typical": "+0%", "slight": "-10%", "noticeable": "-20%", "very_slow": "-30%"}
        
        # Parse confidence level from slider
        confidence_raw = int(data.get("confidence_level", "3"))
        confidence_level = "low" if confidence_raw <= 2 else ("high" if confidence_raw >= 4 else "medium")
        
        session["learning_profile"] = {
            # Identity
            "student_name": data.get("student_name", "Learner"),
            "age_range": data.get("age_range", "11-13"),
            "gender": data.get("gender", "no_preference"),
            "home_language": data.get("home_language", "en"),
            
            # ADHD
            "has_adhd": has_adhd,
            "adhd_subtype": adhd_subtype,
            "session_length_pref": int(data.get("session_length", "10")),
            "special_interests": special_interests,
            
            # Reading/Dyslexia
            "has_dyslexia": any(x in needs for x in ["dyslexia_decoding", "dyslexia_tracking", "dyslexia_spelling"]),
            "dyslexia_decoding": "dyslexia_decoding" in needs,
            "dyslexia_tracking": "dyslexia_tracking" in needs,
            "irlen_syndrome": "irlen_syndrome" in needs,
            
            # Writing/Dysgraphia
            "has_dysgraphia": any(x in needs for x in ["dysgraphia_motor", "dysgraphia_organisation", "dysgraphia_preference"]),
            "dysgraphia_motor": "dysgraphia_motor" in needs,
            "dysgraphia_organisation": "dysgraphia_organisation" in needs,
            "voice_first_input": "dysgraphia_preference" in needs or data.get("input_mode") == "voice",
            
            # Math/Dyscalculia
            "has_dyscalculia": any(x in needs for x in ["dyscalculia_quantity", "dyscalculia_sequence"]),
            "dyscalculia_visual_numbers": "dyscalculia_quantity" in needs,
            
            # Processing
            "slow_processing": processing_speed_raw in ["noticeable", "very_slow"],
            "processing_speed_raw": processing_speed_raw,
            "quiz_time_multiplier": quiz_time_multiplier,
            "default_tts_rate": tts_rate_map.get(processing_speed_raw, "+0%"),
            
            # Memory
            "working_memory": data.get("working_memory", "typical") != "typical",
            "working_memory_severity": data.get("working_memory", "typical"),
            
            # Autism
            "has_autism": any(x in needs for x in ["autism_literal", "autism_routine", "autism_predictability", "autism_sensory"]),
            "autism_literal": "autism_literal" in needs,
            "autism_routine": "autism_routine" in needs,
            "autism_predictability": "autism_predictability" in needs,
            "autism_special_interest": "autism_special_interest" in needs,
            
            # Anxiety
            "has_anxiety": any(x in needs for x in ["anxiety_tests", "anxiety_overwhelm", "anxiety_reassurance", "anxiety_avoidance"]),
            "anxiety_tests": "anxiety_tests" in needs,
            "anxiety_overwhelm": "anxiety_overwhelm" in needs,
            "anxiety_reassurance": "anxiety_reassurance" in needs,
            "hide_leaderboard": "anxiety_tests" in needs or "anxiety_avoidance" in needs,
            
            # Sensory
            "sensory_sensitive": any(x in needs for x in ["sensory_visual", "sensory_auditory", "sensory_clutter", "autism_sensory"]),
            "sensory_visual": "sensory_visual" in needs,
            "sensory_auditory": "sensory_auditory" in needs,
            "sensory_clutter": "sensory_clutter" in needs,
            
            # Confidence & notes
            "confidence_level": confidence_level,
            "confidence_raw": confidence_raw,
            "parent_notes": data.get("parent_notes", "")[:200],
        }
        
        session["student_name"] = session["learning_profile"]["student_name"]
        
        # Persist profile to Firestore user document if logged in
        user_id = session.get("user_id")
        if user_id:
            try:
                db.collection('users').document(str(user_id)).update({
                    'learning_profile_json': json.dumps(session["learning_profile"]),
                    'student_name': session["student_name"]
                })
                print(f"🔥 [FIRESTORE] Saved parent learning_profile for user {user_id}")
            except Exception as e:
                print(f"⚠️ [PARENT-FORM] Error saving profile to user doc: {e}")

        # Persist profile to Firestore topic document if active topic exists
        topic_id = session.get("active_topic_id")
        if topic_id:
            try:
                db.collection('user_topics').document(str(topic_id)).update({
                    'learning_profile_json': json.dumps(session["learning_profile"])
                })
                print(f"🔥 [FIRESTORE] Saved parent learning_profile for topic {topic_id}")
            except Exception as e:
                print(f"⚠️ [PARENT-FORM] Error saving profile to topic doc: {e}")

        return redirect(url_for("onboarding"))
    
    return render_template("parent_form.html")

@app.route("/onboarding", methods=["GET", "POST"])
def onboarding():
    if request.method == "POST":
        data = request.json
        session["student_name"] = data.get("name", session.get("student_name", "Learner"))
        session["cognitive_style"] = data.get("style", "focus")
        session["gender"] = data.get("voice", "standard_female")
        session["emotion"] = data.get("emotion", "okay")
        session["preferred_language"] = data.get("preferred_language", "en")
        
        # Trigger Pipeline Reset — clear stale DB data
        _clear_old_chapters()
        session["ai_data"] = {"chapters": {}, "syllabus": None}
        session["chapter_progress"] = {}
        session["total_xp"] = 0
        
        return jsonify({"redirect": url_for("loading_page")})
    
    return render_template("onboarding.html", 
                           name=session.get("student_name", ""),
                           user_type=session.get("user_type"))

@app.route("/loading")
def loading_page():
    return render_template("loading.html")

@app.route("/api/init-pipeline", methods=["POST"])
def init_pipeline():
    """
    Synchronous endpoint to initialize pipeline.
    Generates syllabus and saves to session.
    Called from loading page via fetch, not as streaming.
    """
    try:
        raw_text = session.get("raw_content", "")
        
        print(f"DEBUG: init_pipeline called")
        print(f"DEBUG: raw_content exists: {bool(raw_text)}")
        
        if not raw_text:
            return jsonify({
                "success": False,
                "error": "No content detected. Please go back and upload a document."
            }), 400
        
        # Clear old chapters before generating new syllabus
        _clear_old_chapters()
        
        # Generate syllabus
        print("DEBUG: Generating syllabus...")
        preferred_language = session.get("preferred_language", "en")
        syllabus = generate_syllabus(raw_text, preferred_language=preferred_language)
        print(f"DEBUG: Syllabus generated with {len(syllabus.get('chapters', []))} chapters")
        
        # Initialize ai_data if needed
        if "ai_data" not in session:
            session["ai_data"] = {}
        if "chapter_progress" not in session:
            session["chapter_progress"] = {}
        
        # Save syllabus to session
        session["ai_data"]["syllabus"] = syllabus
        session["ai_data"]["chapters_generated"] = {}
        
        # Initialize chapter_progress
        chapters = syllabus.get("chapters", [])
        for chapter in chapters:
            c_id = str(chapter["id"])
            if c_id not in session["chapter_progress"]:
                session["chapter_progress"][c_id] = {
                    "completed": False,
                    "game_score": 0,
                    "quiz_score": 0,
                    "xp_earned": 0
                }
        
        session.modified = True
        print(f"DEBUG: Session saved with syllabus")
        
        # Persist topic document to Firestore for both logged-in and guest users
        topic_id = _create_topic_from_syllabus(syllabus)
        kb_stats = _index_topic_kb(topic_id)
        try:
            db.collection('user_topics').document(str(topic_id)).set({
                'kb_stats_json': json.dumps(kb_stats),
                'raw_segments_json': json.dumps(session.get("raw_segments", [])),
            }, merge=True)
        except Exception as kb_exc:
            print(f"⚠️ [INIT-PIPELINE] Could not persist KB stats: {kb_exc}")
        
        return jsonify({
            "success": True,
            "chapters_count": len(chapters),
            "topic_id": topic_id,
            "kb": kb_stats,
            "message": f"Syllabus ready with {len(chapters)} chapters"
        })
    
    except Exception as e:
        print(f"ERROR in init_pipeline: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route("/api/pipeline-status")
def pipeline_status():
    raw_text = session.get("raw_content", "")
    learning_profile = session.get("learning_profile", {})
    
    @stream_with_context
    def generate():
        if not raw_text:
            error_msg = "No content detected. Please go back and upload a document."
            yield f"data: {json.dumps({'error': error_msg, 'complete': True})}\n\n"
            return

        try:
            yield f"data: {json.dumps({'message': 'Building your personalized syllabus...', 'progress': 30, 'complete': False})}\n\n"
            time.sleep(1)
            
            _clear_old_chapters()
            
            preferred_language = session.get("preferred_language", "en")
            syllabus = generate_syllabus(raw_text, preferred_language=preferred_language)
            
            session["ai_data"]["syllabus"] = syllabus
            session["ai_data"]["chapters_generated"] = {}
            
            chapters = syllabus.get("chapters", [])
            for chapter in chapters:
                c_id = str(chapter["id"])
                if c_id not in session["chapter_progress"]:
                    session["chapter_progress"][c_id] = {
                        "completed": False, 
                        "game_score": 0, 
                        "quiz_score": 0, 
                        "xp_earned": 0
                    }
            
            session.modified = True

            # Ensure a persistent topic exists and build the RAG KB even when
            # this streaming endpoint (rather than /api/init-pipeline) is used.
            try:
                topic_id = session.get("active_topic_id") or _create_topic_from_syllabus(syllabus)
                kb_stats = _index_topic_kb(topic_id)
                db.collection('user_topics').document(str(topic_id)).set({
                    'kb_stats_json': json.dumps(kb_stats),
                    'raw_segments_json': json.dumps(session.get("raw_segments", [])),
                }, merge=True)
                kb_message = "Knowledge base ready ({} chunks).".format(kb_stats.get("chunk_count", 0))
                yield f"data: {json.dumps({'message': kb_message, 'progress': 70, 'complete': False})}\n\n"
            except Exception as kb_exc:
                print(f"⚠️ [PIPELINE-STATUS] KB indexing skipped: {kb_exc}")
            
            yield f"data: {json.dumps({'message': f'Syllabus ready! {len(chapters)} chapters available.', 'progress': 80, 'complete': False})}\n\n"
            time.sleep(1)
            
            yield f"data: {json.dumps({'message': 'Launching learning experience...', 'progress': 100, 'complete': True})}\n\n"
            
        except Exception as e:
            yield f"data: {json.dumps({'error': f'Syllabus generation failed: {str(e)}', 'complete': True})}\n\n"

    return Response(generate(), mimetype="text/event-stream", headers={
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no"
    })

@app.route("/api/generate-chapter/<int:chapter_id>", methods=["POST"])
def generate_chapter(chapter_id):
    try:
        print(f"\n🚀 [GENERATE-CHAPTER] Starting for chapter {chapter_id}")
        
        # Check if chapter is already cached. The hot cache is shared between
        # courses, so only reuse it when it belongs to the active course.
        active_topic = str(session.get("active_topic_id") or '')
        ch_doc = db.collection('chapters').document(str(chapter_id)).get()
        if ch_doc.exists:
            cached_chapter = ch_doc.to_dict()
            cached_topic = str(cached_chapter.get('topic_id') or '')
            if not active_topic or not cached_topic or cached_topic in ('current', active_topic):
                print(f"✓ [GENERATE-CHAPTER] Chapter {chapter_id} already cached in Firestore")
                return jsonify({"status": "cached", "message": "Chapter already generated"})
            print(
                f"♻️ [GENERATE-CHAPTER] Cache belongs to topic {cached_topic}, "
                f"regenerating for topic {active_topic}"
            )
        
        syllabus = session.get("ai_data", {}).get("syllabus")
        if not syllabus:
            return jsonify({"error": "Syllabus not found"}), 400
        
        target_chapter = None
        for ch in syllabus.get("chapters", []):
            if int(ch["id"]) == chapter_id:
                target_chapter = ch
                break
        
        if not target_chapter:
            return jsonify({"error": f"Chapter {chapter_id} not found in syllabus"}), 404
        
        cognitive_style = session.get("cognitive_style", "focus")
        gender = session.get("gender", "female")
        emotion = session.get("emotion", "okay")
        learning_profile = session.get("learning_profile", {})
        raw_text = session.get("raw_content", "")
        topic_id = session.get("active_topic_id")
        target_difficulty = (
            session.get("target_difficulty")
            or target_chapter.get("difficulty")
            or syllabus.get("overall_difficulty")
            or "intermediate"
        )
        weak_concepts = (session.get("knowledge_gaps") or {}).get("weak_concepts", []) or []
        
        game_types = ["orbit_launcher", "true_false_blitz", "concept_connect", "sequence_sort", "label_match"]
        subject_domain = syllabus.get("subject_domain", "").lower()
        if any(w in subject_domain for w in ["coding", "programming", "computer", "development", "software"]):
            game_types.append("code_drop")
            
        import random
        assigned_game = random.choice(game_types)
        
        preferred_language = session.get("preferred_language", "en")
        full_chapter = process_chapter(
            target_chapter,
            cognitive_style,
            gender,
            emotion,
            learning_profile,
            raw_text,
            assigned_game,
            preferred_language=preferred_language,
            topic_id=topic_id,
            target_difficulty=target_difficulty,
            weak_concepts=weak_concepts,
        )
        
        full_chapter["audio_url"] = "placeholder.mp3"
        full_chapter["chapter_id"] = str(chapter_id)
        full_chapter["title"] = target_chapter.get("title", "Chapter")
        full_chapter["subject_domain"] = syllabus.get("subject_domain", "General")
        full_chapter["topic_title"] = syllabus.get("topic_title", "Learning Module")
        full_chapter["prerequisites"] = target_chapter.get("prerequisites", [])
        full_chapter["target_difficulty"] = target_difficulty

        # Keep persisted narration/UI text free of Markdown decoration so every
        # renderer (learn, quiz, game, TTS) shows plain prose.
        full_chapter = sanitize_chapter_data(full_chapter)

        # Save to the hot cache and to the durable per-course store.
        print(f"🔥 [FIRESTORE] Saving chapter {chapter_id}...")
        _save_course_chapter(topic_id, chapter_id, full_chapter)
        print(f"✓ [GENERATE-CHAPTER] Saved to Firestore successfully")
        
        if "ai_data" not in session:
            session["ai_data"] = {}
        if "chapters_generated" not in session["ai_data"]:
            session["ai_data"]["chapters_generated"] = {}
        session["ai_data"]["chapters_generated"][str(chapter_id)] = True
        session.modified = True
        _save_topic_progress()
        
        return jsonify({
            "status": "success",
            "message": f"Chapter {chapter_id} generated successfully",
            "audio_ready": True
        })
    
    except Exception as e:
        print(f"✗ [GENERATE-CHAPTER] Chapter Generation Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route("/chapters")
def chapters():
    print("DEBUG: /chapters called")
    print(f"DEBUG: session keys: {list(session.keys())}")
    print(f"DEBUG: ai_data present: {bool(session.get('ai_data'))}")
    
    
    if not session.get("ai_data"):
        print("DEBUG: ai_data not in session, redirecting to index")
        return redirect(url_for("index"))
    
    syllabus = session.get("ai_data", {}).get("syllabus")
    if not syllabus:
        print("DEBUG: syllabus not in ai_data, redirecting to index")
        return redirect(url_for("index"))
    
    # Ensure current course is saved and chapter_progress exists
    _ensure_active_course_saved()
    if "chapter_progress" not in session:
        session["chapter_progress"] = {}
    
    print(f"DEBUG: /chapters rendering with {len(syllabus.get('chapters', []))} chapters")

    syllabus = sanitize_syllabus(syllabus)
    progress = session.get("chapter_progress", {})
    attempted_lessons = _build_attempted_lessons(syllabus, progress)
    completed_count = sum(1 for v in progress.values() if isinstance(v, dict) and v.get("completed"))

    return render_template("chapters.html", 
                           syllabus=syllabus,
                           progress=progress,
                           completed_count=completed_count,
                           attempted_count=len(attempted_lessons),
                           attempted_lessons=attempted_lessons,
                           total_xp=session.get("total_xp", 0),
                           knowledge_gaps=sanitize_gap_report(session.get("knowledge_gaps", {}) or {}),
                           concept_mastery=sanitize_concept_mastery(session.get("concept_mastery", {}) or {}),
                           target_difficulty=session.get("target_difficulty") or syllabus.get("overall_difficulty", "intermediate"),
                           kb_stats=session.get("kb_stats", {}) or {},
                           topic_id=session.get("active_topic_id", ""))

@app.route("/learn/<int:chapter_id>")
def learn(chapter_id):
    """
    Display learning content for a chapter.
    Documented chapter should already be generated by /api/generate-chapter.
    """
    _ensure_chapter_cached(chapter_id)
    doc = db.collection('chapters').document(str(chapter_id)).get()
    if not doc.exists:
        print(f"⚠️ Chapter {chapter_id} not found in Firestore, redirecting to chapters")
        return redirect(url_for("chapters"))
    
    try:
        data = doc.to_dict()
        chapter = json.loads(data.get("data_json", "{}"))
    except Exception as e:
        print(f"⚠️ Failed to parse chapter {chapter_id} JSON: {str(e)}")
        return redirect(url_for("chapters"))
    
    # Ensure chapter has all required fields
    chapter.setdefault("chapter_id", chapter_id)
    chapter.setdefault("subject_domain", "General")
    chapter.setdefault("title", "Chapter")
    chapter.setdefault("narration_script", "No narration provided.")
    chapter.setdefault("topic_title", "Learning Module")
    chapter.setdefault("key_concepts", [])

    chapter = sanitize_chapter_data(chapter)

    # Auto-save lesson engagement so "attempted lessons" survive a refresh/restart.
    progress_entry = _get_progress_entry(chapter_id)
    progress_entry["attempted"] = True
    progress_entry["lesson_viewed"] = True
    progress_entry["lesson_view_count"] = int(progress_entry.get("lesson_view_count") or 0) + 1
    now_ts = time.time()
    progress_entry["last_viewed_at"] = now_ts
    progress_entry["last_attempted_at"] = now_ts
    session.modified = True
    _ensure_active_course_saved()
    
    return render_template("learn.html", 
                           chapter=chapter,
                           style=session.get("cognitive_style", "focus"),
                           user_voice=session.get("gender", "standard_female"),
                           topic_id=session.get("active_topic_id", 0),
                           preferred_language=session.get("preferred_language", "en"))

@app.route("/api/debug-chapter/<int:chapter_id>")
def debug_chapter(chapter_id):
    """Debug endpoint to see what's in the database and what files exist"""
    import os
    
    print(f"\n🔍 [DEBUG] Checking chapter {chapter_id}...")
    
    # Check database
    doc = db.collection('chapters').document(str(chapter_id)).get()
    if not doc.exists:
        return jsonify({"error": "Chapter not in database"}), 404
    
    chapter = json.loads(doc.to_dict().get("data_json", "{}"))
    audio_url = chapter.get("audio_url")
    
    print(f"✓ Found in database")
    print(f"  - audio_url field: {audio_url}")
    print(f"  - narration_script length: {len(chapter.get('narration_script', ''))}")
    
    # Check files
    audio_dir = "static/audio"
    if os.path.exists(audio_dir):
        files = os.listdir(audio_dir)
        print(f"✓ Audio directory exists with {len(files)} files:")
        for f in files[:5]:  # Show first 5
            size = os.path.getsize(os.path.join(audio_dir, f))
            print(f"    - {f} ({size} bytes)")
    else:
        print(f"✗ Audio directory doesn't exist")
    
    # Check if audio file exists
    return jsonify({
        "chapter_id": chapter_id,
        "narration_length": len(chapter.get('narration_script', ''))
    })

@app.route("/api/tts/speak", methods=["POST"])
def tts_speak():
    """Stream TTS audio for arbitrary text — used by Story Mode Read Aloud."""
    try:
        data = request.get_json(force=True)
        text = (data.get("text") or "").strip()
        lang = data.get("lang", session.get("preferred_language", "en"))
        voice_key = data.get("voice", session.get("voice", "standard_female"))

        if not text:
            return jsonify({"error": "No text provided"}), 400

        # Resolve the correct neural voice for the language
        lang_voice = get_voice_for_language(lang, voice_key)
        voice = lang_voice if lang_voice else "en-US-AriaNeural"

        print(f"🔊 [TTS-SPEAK] lang={lang}, voice={voice}, chars={len(text)}")
        audio_stream = generate_chapter_audio_stream(text, voice_id=voice)
        return Response(stream_with_context(audio_stream), mimetype="audio/mpeg", direct_passthrough=True)

    except Exception as e:
        print(f"✗ [TTS-SPEAK] Error: {str(e)}")
        return jsonify({"error": str(e)}), 500


@app.route("/api/audio/stream/<int:chapter_id>")
def stream_audio(chapter_id):
    """Generates audio dynamically on the fly without saving"""
    print(f"\n🔊 [STREAM-AUDIO] Request for chapter {chapter_id}")
    
    voice = request.args.get('voice', 'standard_female')
    
    doc = db.collection('chapters').document(str(chapter_id)).get()
    if not doc.exists:
        return jsonify({"error": "Chapter not found"}), 404
        
    try:
        data = doc.to_dict()
        chapter = sanitize_chapter_data(json.loads(data.get("data_json", "{}")))
        text = chapter.get('narration_script', '')
        if not text:
            return jsonify({"error": "No text"}), 400
            
        rate = chapter.get("tts_rate", "+0%")
        pitch = chapter.get("tts_pitch", "+0Hz")
        
        # Multilingual voice override
        preferred_language = session.get("preferred_language", "en")
        lang_voice = get_voice_for_language(preferred_language, voice)
        if lang_voice:
            voice = lang_voice  # Override with regional voice
            print(f"🌐 [STREAM-AUDIO] Using multilingual voice: {voice} for language: {preferred_language}")
        
        # Stream audio via True Chunked Generator (0 latency!)
        audio_stream = generate_chapter_audio_stream(text, voice_id=voice, rate=rate, pitch=pitch)
        return Response(stream_with_context(audio_stream), mimetype="audio/mpeg", direct_passthrough=True)
        
    except Exception as e:
        print(f"✗ [STREAM-AUDIO] Failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route("/game/<int:chapter_id>")
def game(chapter_id):
    print(f"\n[GAME] Loading game for chapter {chapter_id}")
    doc = db.collection('chapters').document(str(chapter_id)).get()
    if not doc.exists:
        print(f"[GAME] Chapter {chapter_id} not found")
        return redirect(url_for("chapters"))
    
    try:
        data = doc.to_dict()
        chapter = sanitize_chapter_data(json.loads(data.get("data_json", "{}")))
    except Exception as e:
        print(f"✗ [GAME] Failed to parse chapter: {str(e)}")
        return redirect(url_for("chapters"))
    
    # Ensure required fields
    if "chapter_id" not in chapter:
        chapter["chapter_id"] = chapter_id
    
    if "game_items" not in chapter or not chapter["game_items"]:
        print(f"[GAME] No game_items for chapter {chapter_id}, using empty array")
        chapter["game_items"] = []
    else:
        print(f"[GAME] Found {len(chapter.get('game_items', []))} game items")
    
    if "game_type" not in chapter:
        chapter["game_type"] = "true_false_blitz"
    if "game_title" not in chapter:
        chapter["game_title"] = "Knowledge Challenge"
    if "game_instruction" not in chapter:
        chapter["game_instruction"] = "Analyze and execute the task below."
    if "xp_reward" not in chapter:
        chapter["xp_reward"] = 250
    
    print(f"   - Game Type: {chapter.get('game_type')}")
    print(f"   - XP Reward: {chapter.get('xp_reward')}")
    print(f"   - Game Items: {len(chapter.get('game_items', []))}")
    
    return render_template("game.html", chapter=chapter)

@app.route("/api/game-data/<int:chapter_id>")
def game_data(chapter_id):
    doc = db.collection('chapters').document(str(chapter_id)).get()
    if not doc.exists: return jsonify({"error": "No data"}), 404
    
    data = doc.to_dict()
    chapter = sanitize_chapter_data(json.loads(data.get("data_json", "{}")))
    return jsonify({
        "game_type": chapter.get("game_type"),
        "game_title": chapter.get("game_title"),
        "game_instruction": chapter.get("game_instruction"),
        "game_items": chapter.get("game_items", []),
        "xp_reward": chapter.get("xp_reward", 250)
    })

@app.route("/api/game-complete", methods=["POST"])
def game_complete():
    data = request.get_json(silent=True) or {}
    c_id = str(data.get("chapter_id"))
    score = data.get("score", 0)
    
    entry = _get_progress_entry(c_id)
    now_ts = time.time()
    entry["attempted"] = True
    entry["game_score"] = score
    entry["best_game_score"] = max(int(entry.get("best_game_score") or 0), int(score or 0))
    entry["last_attempted_at"] = now_ts
    _append_attempt(entry, "game_attempts", {
        "score": score,
        "timestamp": now_ts,
    })
    session.modified = True
    _ensure_active_course_saved()
    
    return jsonify({"status": "saved", "chapter_id": c_id, "score": score})

@app.route("/quiz/<int:chapter_id>")
def quiz(chapter_id):
    print(f"\n📝 [QUIZ] Loading quiz for chapter {chapter_id}")
    _ensure_chapter_cached(chapter_id)
    doc = db.collection('chapters').document(str(chapter_id)).get()
    if not doc.exists:
        print(f"✗ [QUIZ] Chapter {chapter_id} not found")
        return redirect(url_for("chapters"))
    
    try:
        data = doc.to_dict()
        chapter = sanitize_chapter_data(json.loads(data.get("data_json", "{}")))
    except Exception as e:
        print(f"✗ [QUIZ] Failed to parse chapter: {str(e)}")
        return redirect(url_for("chapters"))

    entry = _get_progress_entry(chapter_id)
    entry["attempted"] = True
    entry["quiz_started"] = True
    entry["last_attempted_at"] = time.time()
    session.modified = True
    _ensure_active_course_saved()
    
    # Ensure required fields
    if "chapter_id" not in chapter:
        chapter["chapter_id"] = chapter_id
    if "quiz_questions" not in chapter or not chapter["quiz_questions"]:
        print(f"⚠️ [QUIZ] No quiz_questions for chapter {chapter_id}, using empty array")
        chapter["quiz_questions"] = []
    else:
        print(f"✓ [QUIZ] Found {len(chapter.get('quiz_questions', []))} quiz questions")
        # Log first question for debugging
        first_q = chapter["quiz_questions"][0]
        print(f"   - First Q: {first_q.get('question', 'N/A')[:50]}")
        print(f"   - Has difficulty: {'difficulty' in first_q}")
    
    if "key_concepts" not in chapter:
        chapter["key_concepts"] = []
    if "improvement_tip" not in chapter:
        chapter["improvement_tip"] = "Keep practicing to master this topic!"
    if "xp_reward" not in chapter:
        chapter["xp_reward"] = 250
    
    return render_template("quiz.html", chapter=chapter, topic_id=session.get("active_topic_id", ""))

@app.route("/api/quiz-data/<int:chapter_id>")
def quiz_data(chapter_id):
    print(f"📝 [API-QUIZ-DATA] Request for chapter {chapter_id}")
    doc = db.collection('chapters').document(str(chapter_id)).get()
    if not doc.exists:
        print(f"✗ [API-QUIZ-DATA] Chapter not found")
        return jsonify({"error": "No data"}), 404
    
    try:
        data = doc.to_dict()
        chapter = sanitize_chapter_data(json.loads(data.get("data_json", "{}")))
    except Exception as e:
        print(f"✗ [API-QUIZ-DATA] Failed to parse chapter: {str(e)}")
        return jsonify({"error": "Parse error"}), 500
    
    questions = chapter.get("quiz_questions", [])
    print(f"✓ [API-QUIZ-DATA] Returning {len(questions)} questions")
    
    # Validate questions have required fields
    for q in questions:
        q.setdefault("difficulty", "medium")
        q.setdefault("concept_tag", "Concept")
    
    return jsonify({"questions": questions})

@app.route("/api/submit-quiz", methods=["POST"])
def submit_quiz():
    data = request.get_json(silent=True) or {}
    c_id = str(data.get("chapter_id"))
    score = data.get("score", 0)
    xp_earned = data.get("xp_earned", 0)
    question_results = data.get("question_results") or []
    
    print(f"\n🎯 [SUBMIT-QUIZ] Chapter {c_id} submitted")
    print(f"   - Quiz score: {score}%")
    print(f"   - XP earned (from quiz): {xp_earned}")
    print(f"   - Question telemetry: {len(question_results)} result(s)")
    
    # Ensure chapter_progress exists
    if "chapter_progress" not in session:
        session["chapter_progress"] = {}
    if c_id not in session["chapter_progress"]:
        session["chapter_progress"][c_id] = {}
    
    # Calculate XP reward based on score (bonus system)
    base_xp = 250
    if score >= 90:
        bonus_xp = base_xp + 100  # 350 XP for mastery
        achievement = "Master 🏆"
    elif score >= 70:
        bonus_xp = base_xp + 50   # 300 XP for good performance
        achievement = "Good 👍"
    elif score >= 50:
        bonus_xp = base_xp        # 250 XP for passing
        achievement = "Passed ✓"
    else:
        bonus_xp = max(50, int(base_xp * (score / 100)))  # Scaled down for low scores
        achievement = "Learning 📚"
    
    print(f"   - Final XP reward: {bonus_xp} ({achievement})")
    
    now_ts = time.time()
    entry = _get_progress_entry(c_id)
    entry.update({
        "attempted": True,
        "quiz_score": score,
        "best_quiz_score": max(int(entry.get("best_quiz_score") or 0), int(score or 0)),
        "xp_earned": bonus_xp,
        "completed": True,
        "last_attempted_at": now_ts,
    })
    _append_attempt(entry, "quiz_attempts", {
        "score": score,
        "xp_earned": bonus_xp,
        "question_count": len(question_results),
        "timestamp": now_ts,
    })
    
    total_before = session.get("total_xp", 0)
    session["total_xp"] = total_before + bonus_xp
    session.modified = True

    # === CONCEPT-LEVEL KNOWLEDGE-GAP ANALYSIS ===
    gap_report = None
    try:
        chapter_doc = db.collection('chapters').document(c_id).get()
        chapter_data = {}
        if chapter_doc.exists:
            chapter_data = json.loads(chapter_doc.to_dict().get("data_json", "{}") or "{}")

        syllabus = session.get("ai_data", {}).get("syllabus", {}) or {}
        if not chapter_data:
            for ch in syllabus.get("chapters", []) or []:
                if str(ch.get("id")) == c_id:
                    chapter_data = dict(ch)
                    break
        chapter_data.setdefault("id", c_id)
        chapter_data.setdefault("title", f"Chapter {c_id}")

        if question_results:
            gap_report = analyze_quiz_performance(
                topic_id=session.get("active_topic_id"),
                chapter=chapter_data,
                question_results=question_results,
                syllabus=syllabus,
                prior_mastery=session.get("concept_mastery", {}),
                learning_profile=session.get("learning_profile", {}),
                cognitive_style=session.get("cognitive_style", "focus"),
                emotion=session.get("emotion", "okay"),
            )
            gap_report = sanitize_gap_report(gap_report)
            session["concept_mastery"] = gap_report.get("concept_mastery", {})
            session["knowledge_gaps"] = gap_report
            session["target_difficulty"] = gap_report.get("recommended_next_difficulty", "intermediate")
            session["chapter_progress"][c_id]["concept_mastery"] = gap_report.get("concept_mastery", {})
            session["chapter_progress"][c_id]["weak_concepts"] = gap_report.get("weak_concepts", [])
            session["chapter_progress"][c_id]["needs_remedial_revision"] = gap_report.get("needs_remedial_revision", False)
            session.modified = True

            # Persist adaptive state. JSON strings keep Firestore REST compatible.
            topic_id = session.get("active_topic_id")
            if topic_id:
                try:
                    db.collection('user_topics').document(str(topic_id)).set({
                        'concept_mastery_json': json.dumps(session.get("concept_mastery", {})),
                        'knowledge_gaps_json': json.dumps(session.get("knowledge_gaps", {})),
                        'target_difficulty': session.get("target_difficulty", "intermediate"),
                        'chapter_progress_json': json.dumps(session.get("chapter_progress", {})),
                        'last_accessed': time.time(),
                    }, merge=True)
                except Exception as persist_exc:
                    print(f"⚠️ [SUBMIT-QUIZ] Could not persist gap data: {persist_exc}")
            print(
                f"   - Gap analysis: weak={gap_report.get('weak_concepts', [])[:3]} "
                f"prereqs={gap_report.get('missing_prerequisites', [])[:3]} "
                f"next={gap_report.get('recommended_next_difficulty')}"
            )
        else:
            print("   - No question_results supplied; skipping concept-gap analysis")
    except Exception as gap_exc:
        print(f"⚠️ [SUBMIT-QUIZ] Gap analysis skipped: {gap_exc}")
        import traceback
        traceback.print_exc()
    
    # Persist progress to database for logged-in users
    _save_topic_progress()
    
    print(f"   ✓ Total XP: {total_before} → {session['total_xp']}")
    print(f"✓ [SUBMIT-QUIZ] Chapter {c_id} marked as completed\n")
    
    return jsonify({
        "status": "success", 
        "redirect": url_for("game", chapter_id=c_id),
        "score": score,
        "xp_earned": bonus_xp,
        "achievement": achievement,
        "knowledge_gaps": gap_report,
        "target_difficulty": session.get("target_difficulty", "intermediate"),
        "needs_remedial_revision": bool(gap_report and gap_report.get("needs_remedial_revision")),
    })

@app.route("/results/<int:chapter_id>")
def results(chapter_id):
    doc = db.collection('chapters').document(str(chapter_id)).get()
    if not doc.exists: return redirect(url_for("chapters"))
    
    chapter = sanitize_chapter_data(json.loads(doc.to_dict().get("data_json", "{}")))
    progress = session.get("chapter_progress", {}).get(str(chapter_id), {})
    
    # Ensure required fields
    if "chapter_id" not in chapter:
        chapter["chapter_id"] = chapter_id
    if "badge_emoji" not in chapter:
        chapter["badge_emoji"] = "🏆"
    if "badge_name" not in chapter:
        chapter["badge_name"] = "Learner"
    if "topic_title" not in chapter:
        # Try to get from syllabus
        syllabus = session.get("ai_data", {}).get("syllabus", {})
        chapter["topic_title"] = syllabus.get("topic_title", "Learning Module")
    
    return render_template("results.html", 
                           chapter=chapter, 
                           progress=progress,
                           student_name=session.get("student_name", "Explorer"),
                           topic_id=session.get("active_topic_id", 0),
                           knowledge_gaps=sanitize_gap_report(session.get("knowledge_gaps", {}) or {}),
                           concept_mastery=sanitize_concept_mastery(session.get("concept_mastery", {}) or {}),
                           target_difficulty=session.get("target_difficulty", "intermediate"))

@app.route("/api/leaderboard", methods=["GET", "POST"])
def leaderboard():
    if request.method == "POST":
        data = request.json
        db.collection('leaderboard').add({
            'name': data["name"],
            'topic': data["topic"],
            'score': data["score"],
            'xp': data["xp"],
            'badge': data["badge"],
            'created_at': firestore.SERVER_TIMESTAMP
        })
        return jsonify({"status": "success"})
    
    docs = db.collection('leaderboard').order_by('xp', direction=firestore.Query.DESCENDING).limit(10).get()
    return jsonify([d.to_dict() for d in docs])

def _build_learning_report_context():
    """Gather the shared analytics used by the parent and student report views."""
    user_id = session.get("user_id")
    progress = session.get("chapter_progress") or {}
    syllabus = (session.get("ai_data") or {}).get("syllabus") or {}
    profile = session.get("learning_profile") or {}
    student_name = session.get("student_name") or session.get("display_name") or "Learner"

    # If no topic is active in the session, fall back to the most recently
    # accessed saved topic so the report still has real progress to show.
    if user_id and not syllabus:
        try:
            topic_docs = db.collection('user_topics').where('user_id', '==', user_id).get()
            latest = None
            latest_stamp = ""
            for doc in topic_docs:
                topic = doc.to_dict()
                stamp = _format_timestamp(topic.get("last_accessed") or topic.get("created_at"))
                if latest is None or stamp >= latest_stamp:
                    latest = topic
                    latest_stamp = stamp
            if latest:
                syllabus = _safe_json_load(latest.get("syllabus_json"), {}) or {}
                progress = _safe_json_load(latest.get("chapter_progress_json"), {}) or {}
                profile = _safe_json_load(latest.get("learning_profile_json"), {}) or profile
                student_name = latest.get("student_name") or student_name
        except Exception as topic_exc:
            print(f"⚠️ [REPORT] Topic fallback skipped: {topic_exc}")

    # Fetch emotion analytics for this user's topics.
    emotion_data = []
    if user_id:
        docs = db.collection('emotion_logs').where('user_id', '==', user_id).limit(200).get()
        emotion_data = [d.to_dict() for d in docs]

    # Compute emotion summary.
    emotion_summary = {"focused": 0, "bored": 0, "distracted": 0, "stressed": 0, "anxious": 0}
    for e in emotion_data:
        state = e.get("emotion_state", "focused")
        if state in emotion_summary:
            emotion_summary[state] += 1
    total_readings = sum(emotion_summary.values()) or 1
    emotion_percentages = {k: round(v / total_readings * 100) for k, v in emotion_summary.items()}

    # Disorder level indicators.
    disorder_levels = {
        "anxiety_level": min(100, emotion_percentages.get("anxious", 0) + emotion_percentages.get("stressed", 0)),
        "attention_score": max(0, 100 - emotion_percentages.get("distracted", 0) - emotion_percentages.get("bored", 0)),
        "stress_level": emotion_percentages.get("stressed", 0),
        "engagement_score": emotion_percentages.get("focused", 0)
    }

    # Knowledge-gap overview across the learner's topics.
    gap_topics = []
    try:
        if user_id:
            gap_topics = [d.to_dict() for d in db.collection('user_topics').where('user_id', '==', user_id).get()]
    except Exception as gap_exc:
        print(f"⚠️ [REPORT] Gap overview skipped: {gap_exc}")
    if session.get("knowledge_gaps"):
        current_gap_topic = {
            "knowledge_gaps_json": json.dumps(session.get("knowledge_gaps", {})),
            "concept_mastery_json": json.dumps(session.get("concept_mastery", {})),
            "target_difficulty": session.get("target_difficulty", "intermediate"),
        }
        gap_topics.append(current_gap_topic)
    gap_overview = _aggregate_gap_overview(gap_topics)

    return {
        "student_name": student_name,
        "progress": progress,
        "profile": profile,
        "syllabus": syllabus,
        "emotion_data": emotion_data,
        "emotion_summary": emotion_summary,
        "emotion_percentages": emotion_percentages,
        "disorder_levels": disorder_levels,
        "gap_overview": gap_overview,
    }


@app.route("/parent-dashboard")
def parent_dashboard():
    if session.get("user_type") != "parent":
        return redirect(url_for("index"))

    return render_template(
        "parent_dashboard.html",
        report_view="parent",
        section_name="Parental Oversight",
        **_build_learning_report_context()
    )


@app.route("/my-progress")
@login_required
def my_progress():
    """Student-facing version of the learning report and analytics."""
    if session.get("user_type") == "parent":
        return redirect(url_for("parent_dashboard"))

    return render_template(
        "parent_dashboard.html",
        report_view="student",
        section_name="My Progress",
        **_build_learning_report_context()
    )


# --- EMOTION & ADAPTIVE MODE ENDPOINTS ---

@app.route("/api/emotion-log", methods=["POST"])
def emotion_log():
    """Record an emotion reading from the webcam detector."""
    try:
        data = request.json
        user_id = session.get("user_id")
        topic_id = session.get("active_topic_id")
        
        emotion_state = data.get("emotion_state", "unknown")
        confidence = data.get("confidence", 0)
        chapter_id = data.get("chapter_id")
        
        if user_id:
            db.collection('emotion_logs').add({
                'user_id': user_id,
                'topic_id': topic_id,
                'chapter_id': chapter_id,
                'emotion_state': emotion_state,
                'confidence': confidence,
                'timestamp': firestore.SERVER_TIMESTAMP
            })
        
        return jsonify({"status": "logged", "state": emotion_state})
    except Exception as e:
        print(f"⚠️ [EMOTION-LOG] Error: {str(e)}")
        return jsonify({"status": "error"}), 500


@app.route("/api/emotion-analytics/<topic_id>")
@login_required
def emotion_analytics(topic_id):
    """Get emotion analytics for a specific topic (for parent dashboard)."""
    try:
        user_id = session.get("user_id")
        
        docs = db.collection('emotion_logs').where('user_id', '==', user_id).where('topic_id', '==', topic_id).get()
        data = [d.to_dict() for d in docs]
        
        # Compute summary
        summary = {}
        for row in data:
            state = row.get("emotion_state", "unknown")
            summary[state] = summary.get(state, 0) + 1
        
        return jsonify({"readings": data, "summary": summary, "total": len(data)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/generate-story", methods=["POST"])
def api_generate_story():
    """Generate manga-style story panels for Story Mode."""
    try:
        data = request.json
        chapter_id = data.get("chapter_id")
        
        if not chapter_id:
            return jsonify({"error": "No chapter_id provided"}), 400
        
        doc_ref = db.collection('chapters').document(str(chapter_id))
        doc = doc_ref.get()
        if not doc.exists:
            return jsonify({"error": "Chapter not found"}), 404
        
        chapter = json.loads(doc.to_dict().get("data_json", "{}"))
        
        # --- CACHE CHECK ---
        if "story_data" in chapter and chapter["story_data"]:
            print(f"📖 [STORY-API] Returning CACHED manga story for chapter {chapter_id}")
            return jsonify(chapter["story_data"])
            
        narration = chapter.get("narration_script", "")
        title = chapter.get("title", "Chapter")
        key_concepts = chapter.get("key_concepts", [])
        
        print(f"📖 [STORY-API] Generating manga story for chapter {chapter_id}: {title}")
        
        # Generate story text via Groq
        story_data = generate_manga_story(narration, title, key_concepts)
        
        # Generate manga images via Hugging Face
        panels = story_data.get("panels", [])
        panels = generate_manga_images_batch(panels)
        story_data["panels"] = panels
        
        print(f"✓ [STORY-API] Story generated with {len(panels)} panels")
        
        # --- SAVE TO CACHE ---
        chapter["story_data"] = story_data
        doc_ref.update({'data_json': json.dumps(chapter)})
        
        return jsonify(story_data)
        
    except Exception as e:
        print(f"✗ [STORY-API] Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/generate-simple", methods=["POST"])
def api_generate_simple():
    """Generate simplified content for Simple Mode."""
    try:
        data = request.json
        chapter_id = data.get("chapter_id")
        
        if not chapter_id:
            return jsonify({"error": "No chapter_id provided"}), 400
        
        doc_ref = db.collection('chapters').document(str(chapter_id))
        doc = doc_ref.get()
        if not doc.exists:
            return jsonify({"error": "Chapter not found"}), 404
        
        chapter = json.loads(doc.to_dict().get("data_json", "{}"))
        
        # --- CACHE CHECK ---
        if "simple_data" in chapter and chapter["simple_data"]:
            print(f"📋 [SIMPLE-API] Returning CACHED simplified content for chapter {chapter_id}")
            return jsonify(chapter["simple_data"])
            
        narration = chapter.get("narration_script", "")
        title = chapter.get("title", "Chapter")
        key_concepts = chapter.get("key_concepts", [])
        
        print(f"📋 [SIMPLE-API] Generating simplified content for chapter {chapter_id}: {title}")
        
        simple_data = generate_simplified_content(narration, title, key_concepts)
        
        print(f"✓ [SIMPLE-API] Simplified content generated with {len(simple_data.get('cards', []))} cards")
        
        # --- SAVE TO CACHE ---
        chapter["simple_data"] = simple_data
        doc_ref.update({'data_json': json.dumps(chapter)})
        
        return jsonify(simple_data)
        
    except Exception as e:
        print(f"✗ [SIMPLE-API] Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


# === FEATURE 1: SOCRATIC AI TUTOR ===

@app.route("/api/ask-tutor", methods=["POST"])
def ask_tutor():
    """Socratic AI Tutor — RAG-grounded in the topic KB + chapter narration."""
    try:
        data = request.get_json(silent=True) or {}
        question = (data.get("question") or "").strip()
        chapter_id = data.get("chapter_id")
        topic_id = data.get("topic_id") or session.get("active_topic_id")

        if not question:
            return jsonify({"success": False, "error": "No question provided"}), 400

        # Retrieve chapter narration from DB
        narration = ""
        chapter_title = "Chapter"
        if chapter_id:
            doc = db.collection('chapters').document(str(chapter_id)).get()
            if doc.exists:
                chapter_data = json.loads(doc.to_dict().get("data_json", "{}"))
                narration = chapter_data.get("narration_script", "")
                chapter_title = chapter_data.get("title") or chapter_title

        # Fallback: try session
        if not narration:
            chapters_gen = session.get("ai_data", {}).get("chapters_generated", {})
            ch_data = chapters_gen.get(str(chapter_id), {})
            if isinstance(ch_data, dict):
                narration = ch_data.get("narration_script", "")

        # Persistent RAG retrieval (preferred) + narration fallback.
        chunks = rag_engine.retrieve_context(topic_id, question, top_k=5) if topic_id else []
        rag_context = rag_engine.format_context_with_citations(chunks, max_chars=12000) if chunks else ""

        if not rag_context and not narration:
            return jsonify({"success": False, "error": "Chapter content not found"}), 404

        age_range = session.get("age_range", session.get("learning_profile", {}).get("age_range", "11-13"))
        learning_profile = session.get("learning_profile", {})
        profile_context = profile_prompt_text(
            learning_profile,
            session.get("cognitive_style", "focus"),
            session.get("emotion", "okay"),
        )
        profile_context += f"\nStudent age range: {age_range}."

        context_block = rag_context if rag_context else narration[:5000]
        system_prompt = (
            f"You are Socrates — a calm, encouraging tutor. Answer the student's question using ONLY the following "
            f"source material. Do not introduce knowledge outside this material. If the answer isn't in the material, "
            f"say 'That's a great question for after this chapter!' Keep the answer to 2-4 short sentences, adapted to "
            f"the learner profile. Write plain prose only: never use Markdown symbols such as **, ##, ---, backticks, "
            f"or bullet markers. When you rely on a source, mention its citation in square brackets, e.g. "
            f"[source.pdf (pdf, page/slide 2)].\n\n"
            f"=== LEARNER PROFILE ===\n{profile_context}\n\n"
            f"=== SOURCE MATERIAL ===\n{context_block}"
        )

        user_prompt = f"Student's question: {question}"

        # Call LLM — openai/gpt-oss-20b is confirmed live (verified Sep 2026)
        import os
        model = os.getenv("TUTOR_MODEL", "openai/gpt-oss-20b")
        answer = call_llm(system_prompt, user_prompt, model=model)

        # Clean up the answer (remove JSON/Markdown formatting if present)
        answer = strip_markdown(answer.strip().strip('"').strip())

        citations = []
        for chunk in chunks:
            citation = chunk.get("citation") or rag_engine.format_citation(chunk)
            if citation not in citations:
                citations.append(citation)

        print(f"💬 [TUTOR] Q: {question[:50]}... A: {answer[:80]}... citations={len(citations)}")
        return jsonify({
            "success": True,
            "answer": answer,
            "citations": citations,
            "grounded": bool(chunks),
            "chapter_title": chapter_title,
        })

    except Exception as e:
        print(f"✗ [TUTOR] Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/knowledge-gaps/<topic_id>")
def knowledge_gaps_api(topic_id):
    """Return persisted concept mastery + gap analysis for a topic."""
    try:
        topic = _load_topic_dict(topic_id)
        is_current = str(topic_id) == str(session.get("active_topic_id"))
        gaps = _safe_json_load(topic.get("knowledge_gaps_json"), None) if topic else None
        mastery = _safe_json_load(topic.get("concept_mastery_json"), None) if topic else None
        if gaps is None and is_current:
            gaps = session.get("knowledge_gaps", {})
        if mastery is None and is_current:
            mastery = session.get("concept_mastery", {})
        if not topic and not is_current:
            return jsonify({"success": False, "error": "Topic not found"}), 404
        return jsonify({
            "success": True,
            "topic_id": str(topic_id),
            "concept_mastery": sanitize_concept_mastery(mastery or {}),
            "knowledge_gaps": sanitize_gap_report(gaps or {}),
            "target_difficulty": (topic.get("target_difficulty") if topic else None)
            or session.get("target_difficulty", "intermediate"),
            "kb_stats": _safe_json_load(topic.get("kb_stats_json"), {}) if topic else session.get("kb_stats", {}),
        })
    except Exception as exc:
        print(f"✗ [KNOWLEDGE-GAPS] Error: {exc}")
        return jsonify({"success": False, "error": str(exc)}), 500


@app.route("/api/generate-revision", methods=["POST"])
def generate_revision_api():
    """Generate (or refresh) RAG-grounded booster cards for a topic."""
    try:
        data = request.get_json(silent=True) or {}
        topic_id = data.get("topic_id") or session.get("active_topic_id")
        if not topic_id:
            return jsonify({"success": False, "error": "No active topic"}), 400

        topic = _load_topic_dict(topic_id)
        gaps = _safe_json_load(topic.get("knowledge_gaps_json"), {}) if topic else {}
        if not gaps and str(topic_id) == str(session.get("active_topic_id")):
            gaps = session.get("knowledge_gaps", {}) or {}

        chapter_id = data.get("chapter_id") or gaps.get("chapter_id")
        chapter = {}
        if chapter_id:
            ch_doc = db.collection('chapters').document(str(chapter_id)).get()
            if ch_doc.exists:
                chapter = json.loads(ch_doc.to_dict().get("data_json", "{}") or "{}")
        if not chapter:
            syllabus = session.get("ai_data", {}).get("syllabus", {}) or {}
            for ch in syllabus.get("chapters", []) or []:
                if str(ch.get("id")) == str(chapter_id):
                    chapter = dict(ch)
                    break
        if not chapter:
            chapter = {"id": chapter_id, "title": "Revision booster", "key_concepts": []}

        # Return stored cards unless a refresh is explicitly requested.
        stored = gaps.get("revision_recommendations") or []
        if stored and not data.get("force"):
            return jsonify({
                "success": True,
                "cached": True,
                "topic_id": str(topic_id),
                "chapter_id": chapter_id,
                "weak_concepts": gaps.get("weak_concepts", []),
                "missing_prerequisites": gaps.get("missing_prerequisites", []),
                "revision_recommendations": stored,
                "source_citations": gaps.get("source_citations", []),
            })

        plan = generate_revision_plan(
            topic_id=topic_id,
            chapter=chapter,
            weak_concepts=gaps.get("weak_concepts", []) or [],
            missing_prerequisites=gaps.get("missing_prerequisites", []) or [],
            learning_profile=session.get("learning_profile", {}),
            cognitive_style=session.get("cognitive_style", "focus"),
            emotion=session.get("emotion", "okay"),
        )
        plan = sanitize_gap_report(plan)
        if gaps:
            gaps["revision_recommendations"] = plan.get("revision_recommendations", [])
            gaps["source_citations"] = plan.get("source_citations", gaps.get("source_citations", []))
            session["knowledge_gaps"] = gaps
            if str(topic_id) == str(session.get("active_topic_id")):
                session.modified = True
        try:
            db.collection('user_topics').document(str(topic_id)).set({
                'knowledge_gaps_json': json.dumps(gaps or plan),
                'last_accessed': time.time(),
            }, merge=True)
        except Exception as persist_exc:
            print(f"⚠️ [GENERATE-REVISION] Persistence skipped: {persist_exc}")
        return jsonify(plan)
    except Exception as exc:
        print(f"✗ [GENERATE-REVISION] Error: {exc}")
        import traceback
        traceback.print_exc()
        return jsonify({"success": False, "error": str(exc)}), 500


# === FEATURE 3: LIVE COGNITIVE LOAD INTERVENTION ===

@app.route("/api/emotion-intervention", methods=["POST"])
@login_required
def emotion_intervention():
    """Trigger mid-lesson content simplification based on sustained emotional state."""
    try:
        data = request.json
        state = data.get("state", "")
        chapter_id = data.get("chapter_id")
        topic_id = data.get("topic_id")
        user_id = session.get("user_id")

        # Log to emotion_logs regardless
        if user_id and chapter_id:
            db.collection('emotion_logs').add({
                'user_id': user_id,
                'topic_id': topic_id or session.get("active_topic_id"),
                'chapter_id': chapter_id,
                'emotion_state': state,
                'confidence': 0.9,
                'timestamp': firestore.SERVER_TIMESTAMP
            })

        # Only intervene for distress states
        if state not in ['distressed', 'anxious', 'tired']:
            return jsonify({"success": True, "intervention": False})

        # Retrieve chapter data from DB
        doc = db.collection('chapters').document(str(chapter_id)).get()
        if not doc.exists:
            return jsonify({"success": False, "error": "Chapter not found", "intervention": False}), 404

        chapter_data = json.loads(doc.to_dict().get("data_json", "{}"))
        learning_profile = session.get("learning_profile", {})

        # Generate simplified content
        narration = chapter_data.get("narration_script", "")
        title = chapter_data.get("title", "Chapter")
        key_concepts = chapter_data.get("key_concepts", [])

        simplified = generate_simplified_content(narration, title, key_concepts)

        # Build a simplified narration string from the cards
        simplified_narration = ""
        if simplified and simplified.get("cards"):
            parts = []
            for card in simplified["cards"]:
                parts.append(f"{card.get('emoji', '')} {card.get('heading', '')}: {card.get('content', '')}")
            simplified_narration = "\n\n".join(parts)
            if simplified.get("encouragement"):
                simplified_narration += f"\n\n{simplified['encouragement']}"
        else:
            simplified_narration = narration[:1500]

        # Determine comforting message based on state
        messages = {
            'distressed': "I noticed you might be feeling overwhelmed. Let me simplify things for you. 💚",
            'anxious': "Take a deep breath. Let's make this content a bit easier to follow. 🌿",
            'tired': "Feeling tired? Here's a gentler version of this section. Rest when you need to. 😊"
        }
        message = messages.get(state, "Let's take a moment and simplify things. 🌿")

        print(f"🌿 [INTERVENTION] Triggered for state={state}, chapter={chapter_id}")
        return jsonify({
            "success": True,
            "intervention": True,
            "simplified_narration": simplified_narration,
            "message": message
        })

    except Exception as e:
        print(f"✗ [INTERVENTION] Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e), "intervention": False}), 500


# === FEATURE 4: PROGRESS DNA CARD ===

@app.route("/api/dna-card/<topic_id>")
def dna_card(topic_id):
    """Generate Progress DNA Card data for a topic. Works for both logged-in and guest users."""
    try:
        user_id = session.get("user_id")
        
        topic_dict = {}
        chapter_progress = {}
        chapters_generated = {}
        
        # Try to load from database for logged-in users
        if user_id:
            doc = db.collection('user_topics').document(str(topic_id)).get()
            if doc.exists:
                topic_dict = doc.to_dict()
                chapters_generated = json.loads(topic_dict.get("chapters_generated_json", "{}"))
        
        # Fall back to session data (for guest users or if not in DB)
        if not topic_dict:
            ai_data = session.get("ai_data", {})
            syllabus = ai_data.get("syllabus", {})
            
            if not syllabus:
                return jsonify({"success": False, "error": "No learning data available"}), 404
            
            topic_dict = {
                "topic_title": syllabus.get("topic_title", "Learning Module"),
                "cognitive_style": session.get("cognitive_style", "focus"),
                "total_xp": session.get("total_xp", 0),
                "syllabus_json": json.dumps(syllabus),
                "chapters_generated_json": json.dumps(ai_data.get("chapters_generated", {}))
            }
            chapter_progress = session.get("chapter_progress", {})
            chapters_generated = ai_data.get("chapters_generated", {})
        else:
            chapter_progress = json.loads(topic_dict.get("chapter_progress_json", "{}"))

        # Completed chapter count
        completed = sum(1 for v in chapter_progress.values() if isinstance(v, dict) and v.get("completed"))
        syllabus = json.loads(topic_dict.get("syllabus_json", "{}"))
        total_chapters = len(syllabus.get("chapters", []))

        # Total XP
        total_xp = topic_dict.get("total_xp", 0) or 0

        # Emotion distribution from emotion_logs (only for logged-in users)
        emotion_distribution = {}
        if user_id:
            emotion_docs = db.collection('emotion_logs').where('user_id', '==', user_id).where('topic_id', '==', topic_id).get()
            for doc in emotion_docs:
                state = doc.get("emotion_state")
                emotion_distribution[state] = emotion_distribution.get(state, 0) + 1

        # Dominant emotion
        dominant_emotion = "focused"
        if emotion_distribution:
            dominant_emotion = max(emotion_distribution, key=emotion_distribution.get)

        # Average quiz score from chapter_progress
        quiz_scores = []
        for cid, prog in chapter_progress.items():
            if isinstance(prog, dict) and "quiz_score" in prog and prog.get("completed"):
                quiz_scores.append(prog["quiz_score"])
        avg_quiz_score = sum(quiz_scores) / len(quiz_scores) if quiz_scores else 0

        # Badge collection from generated chapters
        badge_collection = []
        for ch_id in chapters_generated.keys():
            ch_doc = db.collection('chapters').document(str(ch_id)).get()
            if ch_doc.exists:
                try:
                    ch_data = json.loads(ch_doc.to_dict().get("data_json", "{}"))
                    badge_collection.append({
                        "badge_emoji": ch_data.get("badge_emoji", "🏆"),
                        "badge_name": ch_data.get("badge_name", "Learner")
                    })
                except:
                    pass

        # Learning style
        learning_style = topic_dict.get("cognitive_style", "focus").capitalize()

        student_name = session.get("display_name", session.get("student_name", "Learner"))

        result = {
            "success": True,
            "student_name": student_name,
            "topic_title": topic_dict.get("topic_title", "Learning Module"),
            "total_xp": total_xp,
            "chapters_completed": completed,
            "total_chapters": total_chapters,
            "emotion_distribution": emotion_distribution,
            "avg_quiz_score": round(avg_quiz_score, 1),
            "badge_collection": badge_collection,
            "dominant_emotion": dominant_emotion,
            "learning_style": learning_style
        }

        print(f"🧬 [DNA-CARD] Generated for topic {topic_id}: {result['topic_title']}")
        return jsonify(result)

    except Exception as e:
        print(f"✗ [DNA-CARD] Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 500


# Study Battle feature removed per user request.


@app.errorhandler(Exception)
def handle_api_exception(exc):
    """Ensure /api/* routes always return JSON instead of HTML error pages."""
    from werkzeug.exceptions import HTTPException
    if request.path.startswith("/api/"):
        if isinstance(exc, HTTPException):
            return jsonify({"success": False, "error": exc.description or exc.name}), exc.code
        import traceback
        traceback.print_exc()
        return jsonify({"success": False, "error": str(exc) or "Internal server error"}), 500
    if isinstance(exc, HTTPException):
        return exc
    raise exc


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)

