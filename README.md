<div align="center">

# 🧠 NeuroLearn AI

### _Adaptive Learning Platform for Every Kind of Mind_

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Flask](https://img.shields.io/badge/Flask-3.0-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com)
[![Firebase](https://img.shields.io/badge/Firebase-Firestore-FFCA28?style=for-the-badge&logo=firebase&logoColor=black)](https://firebase.google.com)

<br />

**NeuroLearn AI** transforms PDFs, scanned notes, handwritten-note photos, presentations, or raw text into a fully personalized,  
multi-sensory learning experience — tailored for neurodivergent and neurotypical learners alike.

_Multi-Format OCR & RAG_ &nbsp;•&nbsp; _AI Narrations_ &nbsp;•&nbsp; _Arcade Games_ &nbsp;•&nbsp; _Emotion Tracking_ &nbsp;•&nbsp; _Multilingual TTS_ &nbsp;•&nbsp; _Parent Analytics_

<br />

🌐 **Live Demo:** [neurolearn.syntaxsyndicate.co.in](https://neurolearn.syntaxsyndicate.co.in/)

<br />

[Get Started](#-quick-start) · [Features](#-features) · [Architecture](docs/ARCHITECTURE.md)

---

</div>

<br />

## 🎯 What is NeuroLearn?

NeuroLearn is an **AI-powered adaptive learning platform** that takes static educational content and converts it into interactive, gamified learning modules. It is built to support students with **ADHD, Dyslexia, Dyscalculia, Autism, Anxiety, Dysgraphia, Irlen Syndrome, and processing speed variations** — while being equally engaging for neurotypical learners.

A parent or child uploads PDFs, scanned notes, handwritten-note images, PowerPoint decks, or pasted text → NeuroLearn extracts text (with OCR where needed), builds a persistent RAG knowledge base, and generates a structured syllabus → Each chapter includes personalized narrations, arcade games, adaptive quizzes, concept-gap diagnostics, and durable progress tracking — all adapted to the learner's cognitive profile.

<br />

## ✨ Features

### 📖 AI-Powered Adaptive Content Engine

| Capability                  | Description                                                                                                                                                  |
| --------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Multi-Format Ingestion**  | Accepts typed text, `.txt`/`.md`, `.pptx` (slides + speaker notes), digital PDFs, and images                                                    |
| **OCR for Scans & Notes**   | Pure-Python `rapidocr-onnxruntime` + PyMuPDF reads scanned PDFs and photos of handwritten notes — no `tesseract.exe` required; optional Vision-LLM fallback |
| **Persistent RAG Memory**   | Chunks every source into a per-topic knowledge base with citations; `sentence-transformers` + FAISS primary, NumPy TF-IDF fallback                              |
| **Syllabus Generation**     | LLM auto-structures content into 7–10 progressive chapters with prerequisites and balanced topic coverage                                                    |
| **Personalized Narrations** | Adapts tone, complexity, sentence length, and pacing to learner profile                                                                                      |
| **Concept Gap Analysis**    | Quiz telemetry identifies weak concepts and missing prerequisites, then generates cited revision boosters and micro-practice                                  |
| **Adaptive Difficulty**     | Chapter and quiz difficulty automatically steps up or down based on mastery, hints, and time spent                                                           |
| **Multilingual Support**    | Generates content and TTS audio in English, Hindi, Marathi, Tamil, and Telugu                                                                                |
| **Cognitive Adaptations**   | 15+ profile flags (ADHD subtype, dyslexia tracking, anxiety reassurance, working memory, sensory sensitivity, etc.) dynamically modify all generated content |

### 🎮 HTML5 Canvas Arcade Engine — 60fps

Pure interactive gameplay — animated physics, particle systems, screen shake, and trail effects.  
No quiz-like text buttons. Every game is a real game.

| Game                 | Type               | Mechanic                                                                               |
| -------------------- | ------------------ | -------------------------------------------------------------------------------------- |
| 🪐 **Orbit Launcher**| `orbit_launcher`   | Gravitational slingshot physics — launch projectiles at the orbiting correct answer    |
| 🌟 **Meteor Blast**  | `true_false_blitz` | Floating glowing orbs with physics — blast TRUE facts before they escape               |
| 🍬 **Candy Match**   | `concept_connect`  | Memory grid — match terms with their definitions                                       |
| ⚡ **Gravity Sort**  | `label_match`      | Catch falling items and sort them into the correct category buckets                    |
| 🔗 **Chain Reactor** | `sequence_sort`    | Build concept chains — figure out the order and connect lightning beams                |
| 💻 **Code Drop**     | `code_drop`        | Catch falling code snippets to complete syntax gaps (auto-enabled for coding subjects) |

### 📝 Adaptive Quizzes & Knowledge Gaps

- Multiple-choice questions tagged by difficulty (`Easy` / `Medium` / `Hard`) and concept
- Quality gate rejects placeholder options, duplicate choices, ambiguous answers, and generic "what is this chapter about" items; a grounded fallback quiz is built from the lesson narration when needed
- XP rewards scaled by performance: **350 XP** for mastery (90%+), down to scaled minimums
- Instant answer rationale explanations
- Per-question telemetry (selected answer, time spent, hint use) feeds a concept-mastery map
- Missing prerequisites and weak concepts trigger additive revision boosters — the core learning path is never locked

### 🔊 Real-Time Text-to-Speech

- Chunked audio streaming via `edge-tts` — zero-latency playback
- Customizable voice, rate, and pitch per learner profile
- Regional voice mapping for Hindi, Marathi, Tamil, Telugu
- Automatic fallback chain: Edge TTS → Google Translate TTS

### 👁️ Emotion Detection & Cognitive Load Intervention

- Real-time webcam-based emotion analysis via `face-api.js`
- Tracks: focused, bored, distracted, stressed, anxious states
- **Automatic intervention**: When sustained distress is detected, content is dynamically simplified mid-lesson with a calming message

### 💬 RAG-Grounded Socratic AI Tutor

- In-lesson Q&A drawer available on every chapter, including guest mode
- Retrieves the most relevant chunks from the topic's persistent knowledge base and answers with source citations
- Answers strictly from uploaded material and chapter context — never hallucinates external information
- Adapts tone based on learner profile (dyslexia-friendly language, anxiety reassurance, age-appropriate)

### 📖 Story Mode

- Transforms chapter content into manga-style illustrated story panels
- Text generation via Groq + image generation via Hugging Face
- Cached after first generation for instant replay

### 📋 Simple Mode

- One-tap simplified content cards for overwhelmed or tired learners
- Generated on-demand and cached in Firestore

### 🧬 Progress DNA & Dashboard

- **Student Dashboard**: Total XP, saved courses, attempted-lesson history badges, chapter completion, continue/export/delete topics
- **Parent Dashboard**: Emotion distribution charts, disorder-level indicators (anxiety, attention, stress, engagement), learning profile summary
- **Knowledge-Gap Overview**: Weak concepts, missing prerequisites, mastered counts, and current target difficulty across all topics
- **Progress DNA Card**: Per-topic summary with badges, dominant emotion, quiz averages, and learning style
- **Leaderboard**: Global XP ranking

### 🔐 Authentication & Durable Course Persistence

- Firebase Authentication REST API (`identitytoolkit.googleapis.com`) — users appear in Firebase Console
- Firestore REST API backed by an atomic local JSON store (`local_db/firestore_store.json`) so generated courses (`user_topics` + `course_chapters`), viewed lessons, quiz attempts, and game attempts survive server restarts even offline or without service-account credentials
- One-click **Save Course** and **Export JSON** from the Chapter Map (`/chapters`) and Student Dashboard (`/dashboard`)
- Guest mode with guest-safe course resume (`/api/resume-course/<id>`) and automatic transfer of all guest topics on signup/login
- Server-side Flask sessions (`flask-session`, filesystem-backed)

### 🧑‍👨‍👦 Parent Onboarding Flow

- Comprehensive 20+ field assessment form covering:
  - ADHD subtypes (mild, severe, hyperfocus) with special interest mapping
  - Dyslexia variants (decoding, tracking, Irlen syndrome)
  - Dysgraphia (motor, organisation, voice-first preference)
  - Dyscalculia (quantity sense, sequencing)
  - Processing speed with TTS rate and quiz time multipliers
  - Working memory severity
  - Autism traits (literal language, routine, predictability, sensory)
  - Anxiety variants (test, overwhelm, reassurance, avoidance)
  - Sensory sensitivities (visual, auditory, clutter)
  - Confidence level (1–5 scale mapped to low/medium/high)

<br />

## 🏗️ Architecture

> 📖 **Full Details:** See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the complete system design, data model, and cognitive adaptation logic.

```
NeuroLearn/
│
├── app.py                          # Flask application — all routes, Firebase REST client,
│                                   #   auth helpers, session management, streaming endpoints
├── requirements.txt                # Python dependencies
├── .env                            # Environment variables (API keys, model config)
├── .gitignore                      # Git ignore rules
│
├── docs/                           # Project Documentation
│   ├── API.md                      # Complete endpoint reference
│   ├── ARCHITECTURE.md             # System design and data models
│   ├── DEPLOYMENT.md               # Production deployment guides
│   └── ENVIRONMENT.md              # Env variables and Firebase setup
│
├── utils/
│   ├── ai_processor.py             # LLM orchestration — Groq & OpenRouter routing,
│   │                               #   syllabus generation, RAG-grounded chapter processing,
│   │                               #   15+ cognitive adaptation modifiers, PDF extraction
│   ├── document_loader.py          # Multi-format extraction — PDF/PPTX/images/text + RapidOCR
│   ├── rag_engine.py               # Persistent per-topic knowledge base — chunking, FAISS/TF-IDF,
│   │                               #   retrieval, citations, append-only material updates
│   ├── gap_agent.py                # Concept mastery, prerequisite detection, difficulty adaptation,
│   │                               #   cited revision plans and micro-practice generation
│   ├── profile_adapter.py          # Shared neurodivergent prompt modifiers for new AI features
│   ├── quiz_quality.py             # Quiz validation, placeholder rejection, balanced answer positions
│   ├── text_utils.py               # Markdown stripping & sanitization for chapter/gap outputs
│   ├── tts_engine.py               # Edge TTS streaming engine — multilingual voice mapping,
│   │                               #   async chunked audio generation, Google TTS fallback
│   └── story_generator.py          # Manga story panel generation (Groq text + HuggingFace images),
│                                   #   simplified content engine for Simple Mode
│
├── static/
│   ├── favicon.svg                 # SVG favicon
│   ├── favicon.png                 # PNG favicon
│   ├── css/
│   │   ├── styles.css              # Primary stylesheet — glassmorphism, animations, responsive
│   │   └── style.css               # Supplementary styles
│   └── js/
│       ├── main.js                 # Landing page logic — file upload, drag-drop, text paste
│       ├── engine.js               # Core UI engine shared across pages
│       ├── learn.js                # Learn view — narration display, TTS controls, mode switching
│       ├── game_engine.js          # HTML5 Canvas arcade engine — core game types,
│       │                           #   physics, particles, screen shake, trail effects
│       ├── orbit_launcher.js       # Orbit Launcher gravitational slingshot game module
│       ├── quiz.js                 # Quiz engine — difficulty tags, telemetry, scoring, XP calculation
│       ├── results.js              # Chapter results view — badge display, XP summary
│       ├── emotion_detector.js     # face-api.js integration — webcam emotion tracking,
│       │                           #   distress intervention triggers
│       ├── dna_card.js             # Progress DNA card component
│       ├── story_mode.js           # Story Mode UI — manga panel display and navigation
│       ├── simple_mode.js          # Simple Mode UI — simplified content card display
│       ├── accessibility_engine.js # Accessibility features — font scaling, contrast, overlays
│       ├── socratic_tutor.js       # RAG-grounded Socratic Tutor drawer with citations
│       └── cpp_arcade_bridge.js    # Bridge for experimental C++ arcade module
│
├── tests/
│   ├── test_adaptive_features.py   # Ingestion/OCR, RAG, gap analysis, adaptive difficulty, endpoint smoke
│   └── test_course_persistence.py  # Durable local store, saved courses, attempted-lesson tracking, export
│
├── templates/
│   ├── base.html                   # Base layout — nav, Firebase SDK init, global scripts
│   ├── index.html                  # Landing page — upload zone, role selection
│   ├── signup.html                 # User registration (child / parent roles)
│   ├── login.html                  # User login
│   ├── onboarding.html             # Student onboarding — name, style, voice, emotion, language
│   ├── parent_form.html            # Parent assessment form — 20+ cognitive profile fields
│   ├── loading.html                # Pipeline loading screen — progress animation
│   ├── chapters.html               # Chapter map — level-style progression
│   ├── learn.html                  # Learning view — narration, TTS, Story/Simple mode toggles
│   ├── game.html                   # Arcade game container
│   ├── quiz.html                   # Quiz interface
│   ├── results.html                # Chapter completion results — badge, XP, DNA card
│   ├── dashboard.html              # Student dashboard — topic list, XP, continue/delete
│   └── parent_dashboard.html       # Parent analytics — emotion charts, disorder indicators
│
└── cpp_games/
    └── neuro_arcade_engine.cpp     # Experimental C++ arcade engine prototype
```

<br />

## 🛠️ Tech Stack

| Layer                 | Technology                                                                                        |
| --------------------- | ------------------------------------------------------------------------------------------------- |
| **Backend**           | Python 3.10+, Flask 3.0, Gunicorn                                                                 |
| **Database**          | Firebase Firestore (REST API + atomic local JSON store fallback in `local_db/firestore_store.json`) |
| **Authentication**    | Firebase Auth REST API (`identitytoolkit.googleapis.com`)                                         |
| **AI / LLM**          | Groq (`openai/gpt-oss-20b`, `openai/gpt-oss-120b`, `qwen/qwen3.8-27b`), OpenRouter (dynamic free model routing) |
| **Text-to-Speech**    | `edge-tts` (primary), Google Translate TTS (fallback)                                             |
| **Image Generation**  | Hugging Face Inference API (manga panels)                                                         |
| **Frontend**          | Vanilla JavaScript (ES6+), HTML5 Canvas 2D, TailwindCSS                                           |
| **Emotion Detection** | `face-api.js` — webcam-based real-time emotion analysis                                           |
| **Document Ingestion**| PyMuPDF, `python-pptx`, RapidOCR (`rapidocr-onnxruntime`) with optional Vision-LLM OCR fallback     |
| **Retrieval (RAG)**   | `sentence-transformers` + FAISS primary; NumPy TF-IDF fallback (no PyTorch required)               |

<br />

## 🚀 Quick Start

### Prerequisites

- **Python 3.10** or higher
- A [Groq API key](https://console.groq.com) (free tier available)
- _(Optional)_ An [OpenRouter API key](https://openrouter.ai) for model diversity

### 1. Clone & Install

```bash
git clone https://github.com/Syntax-Syndicate-Ltd/NeuroLearn.git
cd NeuroLearn
pip install -r requirements.txt
```

### 2. Configure Environment

Create a `.env` file in the project root:

```env
# --- AI API Keys ---
GROQ_API_KEY="your-groq-api-key"
OPENROUTER_API_KEY="your-openrouter-api-key"      # Optional

# --- Model Configuration (verified live Sep 2026) ---
SYLLABUS_MODEL="openai/gpt-oss-20b"
CHAPTER_MODEL="openai/gpt-oss-20b"
FALLBACK_MODEL="openai/gpt-oss-20b"
OPENROUTER_FALLBACK_MODEL="openrouter/free"      # Groq -> OpenRouter fallback (text only)
TUTOR_MODEL="openai/gpt-oss-20b"
GAP_AGENT_MODEL="openai/gpt-oss-20b"

# --- Multi-format OCR (optional Vision-LLM fallback; blank disables) ---
VISION_OCR_MODEL=""

# --- Persistent RAG knowledge base ---
NEUROLEARN_KB_DIR="kb_store"
RAG_EMBED_MODEL="all-MiniLM-L6-v2"
RAG_ALLOW_MODEL_DOWNLOAD="0"
# Set to 0 to force the lightweight NumPy TF-IDF backend (no PyTorch needed).
RAG_USE_SENTENCE_TRANSFORMERS="1"

# --- Local Durable Persistence (optional override) ---
NEUROLEARN_LOCAL_DB_PATH="local_db/firestore_store.json"

# --- Flask ---
FLASK_SECRET_KEY="your-secret-key"

# --- Firebase ---
FIREBASE_API_KEY="your-firebase-api-key"
FIREBASE_PROJECT_ID="your-project-id"
FIREBASE_AUTH_DOMAIN="your-project.firebaseapp.com"
FIREBASE_STORAGE_BUCKET="your-project.firebasestorage.app"
FIREBASE_MESSAGING_SENDER_ID="your-sender-id"
FIREBASE_APP_ID="your-app-id"
FIREBASE_MEASUREMENT_ID="your-measurement-id"
```

### 3. Run

```bash
python app.py
```

Open **http://localhost:8000** in your browser.

### 4. Run the Verification Suite

```bash
python -m unittest discover -s tests -v
```

The suite forces the dependency-light TF-IDF RAG backend, so it runs without downloading PyTorch models. It covers multi-format extraction (including OCR), RAG persistence/citations, concept-gap detection, difficulty adaptation, durable course/attempted-lesson persistence, and endpoint smoke tests (25 tests).

<br />

## 🔌 API Endpoints

| Method     | Endpoint                      | Description                                           |
| ---------- | ----------------------------- | ----------------------------------------------------- |
| `POST`     | `/upload`                     | Upload files/images/PPTX/text to start pipeline       |
| `POST`     | `/api/add-material`           | Append more notes/images to an existing topic's KB    |
| `POST`     | `/api/init-pipeline`          | Generate syllabus, build the RAG knowledge base       |
| `GET`      | `/api/pipeline-status`        | SSE stream for syllabus generation progress           |
| `POST`     | `/api/generate-chapter/<id>`  | Generate full chapter content (narration, game, quiz) |
| `POST`     | `/api/tts/speak`              | Synthesize on-demand TTS audio from text              |
| `GET`      | `/api/audio/stream/<id>`      | Stream TTS audio for a chapter                        |
| `GET`      | `/api/game-data/<id>`         | Fetch game items for arcade engine                    |
| `POST`     | `/api/game-complete`          | Submit game score and record attempt                  |
| `GET`      | `/api/quiz-data/<id>`         | Fetch quiz questions                                  |
| `POST`     | `/api/submit-quiz`            | Submit quiz telemetry, compute XP & knowledge gaps    |
| `POST`     | `/api/generate-story`         | Generate manga story panels                           |
| `POST`     | `/api/generate-simple`        | Generate simplified content cards                     |
| `POST`     | `/api/ask-tutor`              | RAG-grounded tutor Q&A with citations                 |
| `GET`      | `/api/knowledge-gaps/<topic_id>` | Fetch concept mastery, weak concepts, prerequisites |
| `POST`     | `/api/generate-revision`      | Generate cited revision boosters and micro-practice   |
| `POST`     | `/api/emotion-log`            | Log emotion reading from webcam                       |
| `POST`     | `/api/emotion-intervention`   | Trigger cognitive load intervention                   |
| `GET`      | `/api/emotion-analytics/<id>` | Get emotion analytics for a topic                     |
| `GET`      | `/api/dna-card/<id>`          | Generate Progress DNA card data                       |
| `POST`     | `/api/save-course`            | Persist active course, chapters & attempted lessons   |
| `GET`      | `/api/saved-courses`          | List saved courses and attempted lessons              |
| `POST`     | `/api/resume-course/<id>`     | Restore a saved course (guest & logged-in safe)       |
| `GET`      | `/api/export-course/<id>`     | Export saved course & attempted lessons as JSON       |
| `POST`     | `/api/continue-topic/<id>`    | Restore a previous learning topic (logged-in)         |
| `POST`     | `/api/delete-topic/<id>`      | Delete a learning topic                               |
| `GET/POST` | `/api/leaderboard`            | Fetch or submit leaderboard entries                   |

<br />

## 🌍 Supported Languages

| Language   | TTS Voice (Female)    | TTS Voice (Male)          |
| ---------- | --------------------- | ------------------------- |
| 🇺🇸 English | `en-US-AriaNeural`    | `en-US-ChristopherNeural` |
| 🇮🇳 Hindi   | `hi-IN-SwaraNeural`   | `hi-IN-MadhurNeural`      |
| 🇮🇳 Marathi | `mr-IN-AarohiNeural`  | `mr-IN-ManoharNeural`     |
| 🇮🇳 Tamil   | `ta-IN-PallaviNeural` | `ta-IN-ValluvarNeural`    |
| 🇮🇳 Telugu  | `te-IN-ShrutiNeural`  | `te-IN-MohanNeural`       |

<br />

## 🧩 Learning Flow

```
┌─────────────┐     ┌──────────────┐     ┌──────────────────┐     ┌──────────────┐
│  Upload PDF │────▶│  Onboarding  │────▶│  AI Generates    │────▶│  Chapter Map │
│  or Text    │     │  (Profile)   │     │  Syllabus (LLM)  │     │  (7-10 ch.)  │
└─────────────┘     └──────────────┘     └──────────────────┘     └──────┬───────┘
                                                                         │
                    ┌────────────────────────────────────────────────────┘
                    ▼
         ┌─────────────────┐     ┌────────────────┐     ┌───────────────┐
         │  📖 Learn       │────▶│  📝 Quiz       │────▶│  🎮 Arcade    │
         │  (Narration+TTS)│     │  (Adaptive)    │     │  Game         │
         └────────┬────────┘     └────────────────┘     └──────┬────────┘
                  │                                            │
                  │  ┌──────────────┐                          │
                  ├──│ 📖 Story Mode│                          │
                  │  └──────────────┘                          │
                  │  ┌──────────────┐         ┌────────────────┘
                  ├──│ 📋 Simple    │         │
                  │  └──────────────┘         ▼
                  │  ┌──────────────┐  ┌──────────────┐
                  └──│ 💬 AI Tutor  │  │  🏆 Results  │
                     └──────────────┘  │  + DNA Card  │
                                       └──────────────┘
```

<br />

---

<div align="center">

**Built for every kind of learner by Syntax Syndicate.**

_NeuroLearn AI — because the way you think is your superpower._

</div>
