<div align="center">

# 🧠 Meeting Intelligence Layer
### *What Actually Got Decided?*

**An end-to-end NLP pipeline that extracts commitments from meeting audio, tracks them across sessions using a graph database, and surfaces unresolved items — automatically.**

<br/>

[![Python](https://img.shields.io/badge/Python-3.12+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Whisper](https://img.shields.io/badge/OpenAI-Whisper-412991?style=for-the-badge&logo=openai&logoColor=white)](https://github.com/openai/whisper)
[![Groq](https://img.shields.io/badge/Groq-LLaMA3-F55036?style=for-the-badge&logo=groq&logoColor=white)](https://console.groq.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![NetworkX](https://img.shields.io/badge/NetworkX-Graph_DB-blue?style=for-the-badge)](https://networkx.org)
[![Tests](https://img.shields.io/badge/Tests-18%20Passing-22c55e?style=for-the-badge&logo=pytest&logoColor=white)]()
[![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)

<br/>

> *Companies spend billions of hours in meetings. The real cost isn't time — it's that 60% of decisions made are either forgotten, misremembered, or never implemented. Existing tools give you a transcript. Nobody reads a 40-minute transcript. What you actually need is: **who committed to what, by when, and did they follow through?***

</div>

---

## 📌 Table of Contents

- [What It Does](#-what-it-does)
- [System Architecture](#-system-architecture)
- [Pipeline Flow](#-pipeline-flow)
- [Project Structure](#-project-structure)
- [Tech Stack](#-tech-stack)
- [Quick Start](#-quick-start)
- [Installation](#-installation)
- [Configuration](#-configuration)
- [Running the Project](#-running-the-project)
- [Dashboard](#-dashboard)
- [Testing](#-testing)
- [Module Breakdown](#-module-breakdown)
- [Troubleshooting](#-troubleshooting)
- [Configuration Reference](#-configuration-reference)
- [License](#-license)

---

## 🎯 What It Does

Meeting Intelligence Layer is a full-stack NLP system that answers one question after every meeting:

> **"Who promised what, by when — and did they actually do it?"**

| Stage | Input | Output |
|---|---|---|
| 🎙️ Transcription | `.mp3 / .wav / .m4a` audio | Timestamped speaker segments |
| 🔍 Extraction | Transcript text | Structured commitments with confidence scores |
| 🔗 Graph Storage | Commitments + meetings | Persistent `Person → Commitment → Meeting` graph |
| ✅ Resolution Tracking | New meeting segments | Automatically closed past commitments |
| 📊 Dashboard | Graph data | Live Streamlit UI with open/resolved views |
| 🔔 Slack Alerts | Commitment events | Post-meeting summaries + pre-meeting briefings |

**Commitment strength is scored, not binary.** The system distinguishes:
- `0.9+` → *"I'll send the report to the client by Friday"* — strong, deadline present
- `0.7` → *"I'll get that done this week"* — strong, no hard deadline
- `0.4` → *"I'll try to look into it"* — weak intent, filed separately
- `0.2` → *"Sure, yeah, maybe"* — noise, filtered out

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        AUDIO / TRANSCRIPT INPUT                      │
│                    Meeting recording or live audio                   │
└───────────────────────────────┬─────────────────────────────────────┘
                                │  OpenAI Whisper ASR
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│                       TRANSCRIPTION MODULE                           │
│              openai-whisper  ·  pyannote speaker diarization         │
└──────────────┬────────────────────────────────────────┬─────────────┘
               │                                        │
       ┌───────▼────────┐  ┌─────────────────┐  ┌──────▼──────────┐
       │ SPAN CLASSIFIER│  │TEMPORAL EXTRACTOR│  │  OWNER RESOLVER  │
       │  Commitment     │  │ Deadline & date  │  │ Speaker → person │
       │  strength       │  │   parsing        │  │    mapping       │
       └───────┬────────┘  └────────┬─────────┘  └──────┬──────────┘
               │                   │                     │
               └──────────┬────────┘─────────────────────┘
                          │  Groq LLaMA3 few-shot extraction
                          ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    FOLLOW-UP GRAPH  (NetworkX / Neo4j)               │
│          Commitment ──OWNED_BY──▶ Person ──RESOLVED_IN──▶ Meeting    │
└───────────┬──────────────────────────┬──────────────────────────────┘
            │                          │
  ┌─────────▼──────────┐   ┌──────────▼───────┐   ┌──────────────────┐
  │   SLACK ALERTS      │   │   STREAMLIT UI    │   │ CALENDAR BRIEFING│
  │ Post-meeting summary│   │ Commitment tracker│   │ Pre-meeting brief │
  │ Pre-meeting briefing│   │ per-person chart  │   │ open item list    │
  └─────────────────────┘   └──────────────────┘   └──────────────────┘
```

---

## 🔄 Pipeline Flow

Every time you run `python main.py --audio <file>`, five stages fire in sequence:

```
Step 1 ── TRANSCRIBE ──────────────────────────────────────────────────
          Whisper converts audio to timestamped segments.
          pyannote-audio assigns SPEAKER_00, SPEAKER_01 labels.
          Saved to transcripts/<meeting_id>.json for reuse.

Step 2 ── CHECK RESOLUTIONS ───────────────────────────────────────────
          sentence-transformers encodes all open commitments.
          Encodes every utterance in the new meeting.
          Cosine similarity ≥ 0.72 → marks that commitment resolved.
          ("I sent the report" closes "send Q3 report to client")

Step 3 ── EXTRACT COMMITMENTS ─────────────────────────────────────────
          Full dialogue sent to Groq LLaMA3 with few-shot prompt.
          Returns structured JSON: owner · text · deadline · confidence
          dateparser converts "by Friday" → ISO datetime.
          Confidence < 0.55 → filed as weak intent.

Step 4 ── STORE IN GRAPH ──────────────────────────────────────────────
          Meeting, Person, Commitment nodes added to NetworkX DiGraph.
          CONTAINS · OWNED_BY · RESOLVED_IN edges connected.
          Persisted to data/graph.pkl.

Step 5 ── NOTIFY ──────────────────────────────────────────────────────
          (If Slack enabled) Block Kit summary posted to channel.
          Open commitments surfaced before next meeting via --brief.
```

---

## 📁 Project Structure

```
meeting_intelligence/
│
├── main.py                        ← CLI entry point — run the full pipeline
├── requirements.txt               ← All Python dependencies
├── README.md
│
├── config/
│   ├── settings.example.yaml      ← Template — copy this, never edit directly
│   └── settings.yaml              ← Your config with API keys (gitignored)
│
├── src/
│   │
│   ├── transcription/
│   │   └── transcriber.py         ← Whisper + pyannote → list[Segment]
│   │
│   ├── extraction/
│   │   └── extractor.py           ← Groq LLM few-shot → ExtractionResult
│   │
│   ├── resolution/
│   │   └── tracker.py             ← Cosine similarity resolution matching
│   │
│   ├── graph/
│   │   └── store.py               ← NetworkX DiGraph with pickle persistence
│   │
│   ├── outputs/
│   │   ├── dashboard.py           ← Streamlit 4-page UI
│   │   └── slack_notifier.py      ← Block Kit post-meeting + pre-meeting alerts
│   │
│   └── utils/
│       ├── config.py              ← YAML loader with env-var overrides
│       ├── logger.py              ← Rich console + rotating file logger
│       └── models.py              ← Pydantic data models (Segment, Commitment, Meeting)
│
├── tests/
│   ├── test_extraction.py         ← 11 tests — LLM parsing, thresholds, speaker map
│   └── test_graph.py              ← 7 tests  — CRUD, resolution, person summary
│
├── audio/                         ← Drop your .mp3/.wav files here
├── transcripts/                   ← Auto-saved transcript JSONs
├── data/
│   └── graph.pkl                  ← Persistent commitment graph
└── logs/
    └── app.log                    ← Application logs
```

---

## 🛠️ Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| **Transcription** | `openai-whisper` | State-of-the-art speech-to-text (runs locally) |
| **Speaker ID** | `pyannote-audio` | Assigns speaker labels to each segment |
| **LLM** | `Groq` + LLaMA3-8b | Fast inference for commitment extraction |
| **NLP** | `sentence-transformers` | Semantic embeddings for resolution matching |
| **Date parsing** | `dateparser` | Converts "by Friday" → ISO datetime |
| **Data models** | `Pydantic v2` | Validated data structures throughout |
| **Graph DB** | `NetworkX` → `Neo4j` | Commitment relationship graph |
| **Dashboard** | `Streamlit` + `Plotly` | Interactive commitment tracker UI |
| **Notifications** | `slack-sdk` | Block Kit meeting summaries |
| **Config** | `PyYAML` + `python-dotenv` | Environment-aware configuration |
| **Logging** | `Rich` | Beautiful terminal + file logging |
| **Testing** | `pytest` | 18 unit tests, all mocked (no API key needed) |

### AI / ML Concepts Used
- **Few-shot prompting** — structured JSON extraction via Groq LLaMA3
- **NER (Named Entity Recognition)** — person and temporal entity extraction
- **Semantic similarity** — cosine distance on sentence embeddings for resolution detection
- **Confidence scoring** — commitment strength classification (0.0 → 1.0)
- **Graph modeling** — directed graph for commitment lifecycle tracking

---

## ⚡ Quick Start

```bash
# Clone the repo
git clone https://github.com/PSakthivel353/meeting-intelligence.git
cd meeting-intelligence

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate.bat       # Windows

# Install dependencies
pip install -r requirements.txt

# Set up config
cp config/settings.example.yaml config/settings.yaml
# → Edit config/settings.yaml and add your GROQ_API_KEY

# Run tests (no API key needed)
python -m pytest tests/ -v

# Process a meeting
python main.py --audio audio/meeting.mp3 --title "Weekly Sync"

# View dashboard
streamlit run src/outputs/dashboard.py
```

---

## 🔧 Installation

### Prerequisites
- Python **3.12+** — check with `python --version`
- ~2GB disk space (Whisper `base` model is ~140MB, PyTorch is large)
- A free [Groq API key](https://console.groq.com) (30 seconds to sign up)

### Step 1 — Clone and navigate

```bash
git clone https://github.com/PSakthivel353/meeting-intelligence.git
cd meeting-intelligence
```

### Step 2 — Create a virtual environment

```bash
python -m venv venv

# Activate:
source venv/bin/activate          # Mac / Linux
venv\Scripts\activate.bat         # Windows CMD
venv\Scripts\Activate.ps1         # Windows PowerShell
```

You should see `(venv)` in your terminal prompt. Always activate before running anything.

### Step 3 — Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> First install takes 5–10 minutes. PyTorch is large. Don't interrupt it.

If you hit errors with `pyannote.audio`, skip it for now — speaker diarization is optional:

```bash
pip install openai-whisper sentence-transformers groq networkx pydantic \
    dateparser streamlit plotly slack-sdk python-dotenv pyyaml numpy rich pytest
```

### Step 4 — Create required directories

If any of these are missing from the downloaded repo:

```bash
mkdir -p audio transcripts data logs
```

---

## ⚙️ Configuration

### Step 1 — Copy the example config

```bash
# Mac / Linux
cp config/settings.example.yaml config/settings.yaml

# Windows
copy config\settings.example.yaml config\settings.yaml
```

### Step 2 — Edit `config/settings.yaml`

```yaml
groq:
  api_key: "gsk_YOUR_GROQ_API_KEY_HERE"    # ← required
  model: "llama3-8b-8192"

slack:
  webhook_url: "https://hooks.slack.com/services/..."  # ← optional
  enabled: false                             # set true when webhook is configured

whisper:
  model_size: "base"                         # tiny | base | small | medium | large
  language: "en"

diarization:
  enabled: false                             # requires HuggingFace token
  hf_token: "hf_YOUR_TOKEN_HERE"
  num_speakers: null                         # null = auto-detect

embeddings:
  model: "all-MiniLM-L6-v2"
  resolution_threshold: 0.72                 # raise for stricter matching

graph:
  backend: "networkx"                        # "networkx" (default) or "neo4j"
  persist_path: "data/graph.pkl"

extraction:
  confidence_threshold: 0.55                 # below this = weak commitment
  max_retries: 3

logging:
  level: "INFO"
  file: "logs/app.log"
```

### API Keys

| Key | Required | Where to Get |
|---|---|---|
| `GROQ_API_KEY` | ✅ Yes | [console.groq.com](https://console.groq.com) — free |
| `SLACK_WEBHOOK_URL` | ❌ Optional | [api.slack.com/apps](https://api.slack.com/apps) |
| `HF_TOKEN` | ❌ Optional | [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) |

You can also set them as environment variables — they override `settings.yaml`:

```bash
export GROQ_API_KEY="gsk_..."
export SLACK_WEBHOOK_URL="https://hooks.slack.com/..."
export HF_TOKEN="hf_..."
```

---

## 🚀 Running the Project

### Process a meeting from audio

```bash
python main.py --audio audio/meeting.mp3 --title "Weekly Sync"
```

### Process from a saved transcript (skip re-transcribing)

```bash
python main.py --transcript transcripts/20240526_143000.json --title "Design Review"
```

### Post a pre-meeting brief to Slack

```bash
python main.py --brief "Friday Planning"
```

### Reset the graph database

```bash
python main.py --reset
```

### Launch the dashboard

```bash
streamlit run src/outputs/dashboard.py
# Open http://localhost:8501
```

---

## 📊 Dashboard

The Streamlit dashboard has four pages:

| Page | What it shows |
|---|---|
| **Overview** | Metrics (total / open / resolved / resolution rate), per-person bar chart |
| **Open Items** | Filterable table of open commitments with manual resolve button |
| **History** | All commitments across all meetings with status filter |
| **Pre-meeting Brief** | Generate open-item list, post to Slack with one click |

```bash
streamlit run src/outputs/dashboard.py
```

---

## 🧪 Testing

All 18 tests run without a real API key — the Groq client is mocked.

```bash
# Run all tests
python -m pytest tests/ -v

# Run a specific test
python -m pytest tests/test_extraction.py::test_parse_clean_json -v

# Run with coverage report
python -m pytest tests/ --cov=src --cov-report=html
```

**Expected output:**
```
tests/test_extraction.py::test_parse_clean_json              PASSED
tests/test_extraction.py::test_parse_json_with_markdown_fences PASSED
tests/test_extraction.py::test_parse_empty_array             PASSED
tests/test_extraction.py::test_parse_invalid_json_returns_empty PASSED
tests/test_extraction.py::test_parse_json_embedded_in_prose  PASSED
tests/test_extraction.py::test_parse_deadline_none           PASSED
tests/test_extraction.py::test_parse_deadline_empty          PASSED
tests/test_extraction.py::test_parse_deadline_future         PASSED
tests/test_extraction.py::test_extract_separates_by_threshold PASSED
tests/test_extraction.py::test_extract_applies_speaker_map   PASSED
tests/test_extraction.py::test_extract_handles_no_commitments PASSED
tests/test_graph.py::test_add_and_get_open_commitments       PASSED
tests/test_graph.py::test_filter_open_by_owner               PASSED
tests/test_graph.py::test_get_commitments_for_meeting        PASSED
tests/test_graph.py::test_mark_resolved                      PASSED
tests/test_graph.py::test_mark_resolved_nonexistent_returns_false PASSED
tests/test_graph.py::test_person_summary                     PASSED
tests/test_graph.py::test_reset_clears_graph                 PASSED

========================== 18 passed in X.XXs ==========================
```

---

## 🧩 Module Breakdown

### `src/transcription/transcriber.py`
Loads Whisper, transcribes audio, and optionally runs `pyannote-audio` to assign speaker labels. `segments_to_text()` converts the segment list to a dialogue string for LLM input. Saves transcripts as JSON so you can reprocess without re-transcribing.

### `src/extraction/extractor.py`
Core NLP module. Sends the dialogue to Groq's LLaMA3 with a few-shot prompt that forces structured JSON output. `dateparser` converts natural language deadlines to ISO datetimes. Retries on malformed JSON. Splits results into strong vs. weak commitments by confidence threshold.

### `src/graph/store.py`
Wraps a NetworkX `DiGraph`. Three node types (`meeting`, `commitment`, `person`) connected by three edge types (`CONTAINS`, `OWNED_BY`, `RESOLVED_IN`). Persists to `data/graph.pkl` using pickle — survives restarts. `get_person_summary()` powers the dashboard chart.

### `src/resolution/tracker.py`
Encodes all open commitments and all new utterances using `sentence-transformers`. Computes cosine similarity between every pair. If similarity ≥ threshold, marks the commitment resolved. This is how "I sent that report" closes the open "send Q3 report to client" item.

### `src/outputs/dashboard.py`
Streamlit app with four pages. The `@st.cache_resource` decorator ensures the graph is loaded once per session, not on every interaction. Manual resolve buttons write back to the graph.

### `src/outputs/slack_notifier.py`
Two Slack Webhook functions using Block Kit format. `post_meeting_summary()` fires after processing. `post_pre_meeting_brief()` can be triggered manually or on a schedule before a meeting.

### `src/utils/models.py`
Single source of truth for all data shapes. `Segment`, `Commitment`, `Meeting`, `ExtractionResult` — all Pydantic v2 models. Validates data at creation time, provides `.model_dump()` for JSON serialization.

---

## 🐛 Troubleshooting

**`ModuleNotFoundError` on any import**
→ Your virtual environment isn't activated. Look for `(venv)` in your terminal prompt.
```bash
source venv/bin/activate    # Mac/Linux
venv\Scripts\activate.bat   # Windows
```

**`KeyError` on `CONFIG`**
→ `config/settings.yaml` doesn't exist.
```bash
cp config/settings.example.yaml config/settings.yaml
```

**Groq API error / authentication failed**
→ Check your API key in `config/settings.yaml`. Get one free at [console.groq.com](https://console.groq.com).

**Streamlit won't start**
```bash
pip install --upgrade streamlit
streamlit run src/outputs/dashboard.py --logger.level=debug
```

**Audio file not found**
→ Use the full path or ensure you're running from the project root:
```bash
cd meeting-intelligence
python main.py --audio audio/myfile.mp3
```

**Graph not persisting between runs**
→ Make sure `data/` directory exists: `mkdir -p data`

**`pyannote.audio` install fails**
→ Skip it. Set `diarization.enabled: false` in config. Speaker labels will default to `SPEAKER_00` — the commitment extraction still works perfectly.

---

## 📊 Configuration Reference

| Setting | Default | Options | Effect |
|---|---|---|---|
| `whisper.model_size` | `base` | `tiny` `base` `small` `medium` `large` | Larger = more accurate, slower |
| `diarization.enabled` | `false` | `true` / `false` | Requires HuggingFace token |
| `embeddings.resolution_threshold` | `0.72` | `0.0` – `1.0` | Higher = stricter resolution matching |
| `extraction.confidence_threshold` | `0.55` | `0.0` – `1.0` | Below this = weak intent |
| `extraction.max_retries` | `3` | any int | LLM retry count on bad JSON |
| `graph.backend` | `networkx` | `networkx` `neo4j` | Neo4j for production scale |
| `slack.enabled` | `false` | `true` / `false` | Toggle Slack notifications |

---

## ✅ Pre-flight Checklist

Before running on a real meeting, confirm all of these:

- [ ] Python 3.12+ installed (`python --version`)
- [ ] Virtual environment activated (`(venv)` in prompt)
- [ ] Dependencies installed (`pip install -r requirements.txt`)
- [ ] `config/settings.yaml` created from example
- [ ] `GROQ_API_KEY` filled in config
- [ ] Empty folders exist: `audio/` `transcripts/` `data/` `logs/`
- [ ] Tests passing: `python -m pytest tests/ -v` → **18 passed**
- [ ] Audio file placed in `audio/` directory

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

You are free to use, modify, and distribute this project for personal, academic, or commercial purposes with attribution.

---

## 🙏 Credits

Built by **Sakthi** as an AI/ML portfolio project exploring NLP pipeline engineering, graph-based data modeling, and LLM-powered information extraction.

**Libraries and models this project depends on:**

- [OpenAI Whisper](https://github.com/openai/whisper) — Robust speech recognition
- [Groq](https://console.groq.com) — Ultra-fast LLaMA3 inference
- [sentence-transformers](https://www.sbert.net/) — Semantic embedding models
- [pyannote-audio](https://github.com/pyannote/pyannote-audio) — Speaker diarization
- [NetworkX](https://networkx.org/) — Graph data structures
- [Streamlit](https://streamlit.io/) — Rapid ML app development
- [Pydantic](https://docs.pydantic.dev/) — Data validation
- [dateparser](https://dateparser.readthedocs.io/) — Natural language date parsing
- [Rich](https://rich.readthedocs.io/) — Beautiful terminal output

---

<div align="center">

**Built with curiosity. Tested with pytest. Shipped with intent.**

*If this project helped you, consider giving it a ⭐ on GitHub.*

</div>
