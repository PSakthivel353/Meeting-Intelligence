# Meeting Intelligence Layer - Complete Setup & Troubleshooting Guide

## 📊 Project Status
✅ **All 18 tests passing** (Zero warnings after fixes)
- test_extraction.py: 11/11 tests ✓
- test_graph.py: 7/7 tests ✓

---

## 🎯 What This Project Does

**Meeting Intelligence Layer** is an end-to-end system that:

1. **Transcribes** audio meetings → timestamped speaker segments
2. **Extracts commitments** → structured action items using AI (Groq LLaMA3)
3. **Tracks resolutions** → checks if past commitments were completed using embeddings
4. **Stores in graph** → NetworkX (default) or Neo4j database
5. **Displays dashboard** → Streamlit UI for monitoring commitments
6. **Posts to Slack** → notifications after meetings or pre-meeting briefs

---

## ⚠️ Errors Encountered & Solutions

### Error 1: `ModuleNotFoundError` when running pytest
**Cause**: Missing dependencies (pytest, groq, pyyaml, dateparser, etc.)

**Solution**:
```bash
cd c:\Users\palan\OneDrive\Desktop\Sakthi\Meeting_intelligence
pip install -r requirements.txt
```

Or install specific packages:
```bash
pip install pytest groq pyyaml dateparser networkx streamlit plotly slack-sdk python-dotenv rich
```

---

### Error 2: `datetime.utcnow()` Deprecation Warnings
**Files affected**:
- `src/utils/models.py` (2 occurrences)
- `main.py` (1 occurrence)
- `src/outputs/slack_notifier.py` (1 occurrence)

**Issue**: Python 3.12+ deprecated `datetime.utcnow()`

**Status**: ✅ **FIXED** - Updated to use `datetime.now(timezone.utc)`

---

### Error 3: Configuration File Missing
**Error**: ModuleNotFoundError or KeyError when accessing `CONFIG`

**Cause**: `config/settings.yaml` doesn't exist

**Solution**:
```bash
# Copy the example config
copy config\settings.example.yaml config\settings.yaml
```

Then edit `config/settings.yaml` with your API keys:

```yaml
groq:
  api_key: "gsk_YOUR_GROQ_API_KEY_HERE"
  model: "llama3-8b-8192"

slack:
  webhook_url: "https://hooks.slack.com/services/YOUR/WEBHOOK/URL"
  enabled: true  # Set to false if not using Slack

whisper:
  model_size: "base"          # tiny | base | small | medium | large
  language: "en"

diarization:
  enabled: false              # requires HuggingFace token
  hf_token: "hf_YOUR_TOKEN_HERE"
  num_speakers: null          # null = auto-detect

embeddings:
  model: "all-MiniLM-L6-v2"
  resolution_threshold: 0.72  # similarity threshold to mark resolved

graph:
  backend: "networkx"         # "networkx" (default) or "neo4j"
  persist_path: "data/graph.pkl"

extraction:
  confidence_threshold: 0.55  # below this = weak commitment
  max_retries: 3

logging:
  level: "INFO"
  file: "logs/app.log"
```

---

## 🚀 How to Run Everything

### 1️⃣ Install Dependencies
```bash
pip install -r requirements.txt
```

### 2️⃣ Configure API Keys
```bash
copy config\settings.example.yaml config\settings.yaml
# Edit config/settings.yaml and add:
# - GROQ_API_KEY (get from https://console.groq.com)
# - SLACK_WEBHOOK_URL (optional, from Slack workspace settings)
```

### 3️⃣ Run Tests
```bash
python -m pytest tests/ -v
```

Expected output:
```
============================== 18 passed in X.XXs ===============================
```

### 4️⃣ Process a Meeting

**From audio file:**
```bash
python main.py --audio audio/meeting.mp3 --title "Weekly Sync"
```

**From saved transcript JSON:**
```bash
python main.py --transcript transcripts/meeting_abc.json --title "Design Review"
```

**Post pre-meeting brief to Slack:**
```bash
python main.py --brief "Friday Planning"
```

**Reset graph database (for testing):**
```bash
python main.py --reset
```

### 5️⃣ View Dashboard
```bash
streamlit run src/outputs/dashboard.py
```

Then open: `http://localhost:8501`

Dashboard pages:
- **Overview**: Total/open/resolved counts + per-person chart
- **Open Items**: Filterable table of open commitments
- **History**: All meetings and their commitments
- **Pre-meeting Brief**: Generate + post to Slack

---

## 📁 Project Structure

```
Meeting_intelligence/
├── main.py                          # Entry point - CLI for pipeline
├── requirements.txt                 # All Python dependencies
├── config/
│   ├── settings.example.yaml        # Template config (DO NOT EDIT)
│   └── settings.yaml                # YOUR config (create from example)
├── src/
│   ├── transcription/
│   │   └── transcriber.py           # Audio → Segments (Whisper + pyannote)
│   ├── extraction/
│   │   └── extractor.py             # Transcript → Commitments (Groq LLM)
│   ├── resolution/
│   │   └── tracker.py               # Check commitment resolutions (embeddings)
│   ├── graph/
│   │   └── store.py                 # NetworkX persistence layer
│   ├── outputs/
│   │   ├── dashboard.py             # Streamlit dashboard
│   │   └── slack_notifier.py        # Slack notifications
│   └── utils/
│       ├── config.py                # Config loader
│       ├── logger.py                # Rich logging
│       └── models.py                # Pydantic models
├── tests/
│   ├── test_extraction.py           # 11 tests
│   └── test_graph.py                # 7 tests
├── data/
│   └── graph.pkl                    # Persisted commitment graph
├── logs/
│   └── app.log                      # Application logs
└── audio/                           # Audio files for processing
    └── (your meeting.mp3 files)
```

---

## 🧩 Module Breakdown

### `transcriber.py` - Audio Processing
- **Input**: MP3/WAV/M4A audio file
- **Output**: `list[Segment]` with timestamps and speaker labels
- **Tech**: OpenAI Whisper + pyannote speaker diarization
- **Key function**: `transcribe(audio_path) → list[Segment]`

### `extractor.py` - Commitment Extraction
- **Input**: Transcript text
- **Output**: `ExtractionResult` with strong + weak commitments
- **Tech**: Groq LLaMA3 via few-shot prompting
- **Key function**: `extract_commitments(transcript_text, meeting_id) → ExtractionResult`
- **Validates**: JSON parsing, confidence thresholding (default 0.55)

### `tracker.py` - Resolution Tracking
- **Input**: New meeting segments + open commitments from graph
- **Output**: `list[resolved_items]` with similarity scores
- **Tech**: sentence-transformers embeddings + cosine similarity
- **Key function**: `check_resolutions(new_segments, meeting_id, store) → list[dict]`
- **Threshold**: Configurable (default 0.72)

### `store.py` - Graph Database
- **Nodes**: meetings, commitments, persons
- **Edges**: CONTAINS, OWNED_BY, RESOLVED_IN
- **Backend**: NetworkX DiGraph (default) or Neo4j (production)
- **Persistence**: Pickled to `data/graph.pkl`
- **Key methods**:
  - `add_meeting(meeting)`
  - `add_commitments(commitments)`
  - `mark_resolved(commitment_id, resolved_in_meeting_id)`
  - `get_open_commitments(owner=None)`
  - `get_person_summary()`

### `dashboard.py` - Streamlit UI
- **Framework**: Streamlit
- **Pages**: Overview, Open Items, History, Pre-meeting Brief
- **Data source**: GraphStore (cached)
- **Features**: Charts, filterable tables, manual Slack posting

### `slack_notifier.py` - Notifications
- **Functions**:
  - `post_meeting_summary()` - After processing
  - `post_pre_meeting_brief()` - Before meetings
- **Format**: Slack Block Kit messages
- **Condition**: Only if enabled in config + webhook URL set

---

## 🔑 Required API Keys

### 1. Groq API (Required)
Get from: https://console.groq.com
```bash
export GROQ_API_KEY="gsk_YOUR_KEY_HERE"
```

### 2. Slack Webhook (Optional)
1. Go to your Slack workspace
2. Create incoming webhook at: https://api.slack.com/apps
3. Copy webhook URL
```bash
export SLACK_WEBHOOK_URL="https://hooks.slack.com/services/YOUR/WEBHOOK"
```

### 3. HuggingFace Token (Optional, for speaker diarization)
Get from: https://huggingface.co/settings/tokens
```bash
export HF_TOKEN="hf_YOUR_TOKEN_HERE"
```

---

## 🧪 Testing

### Run All Tests
```bash
python -m pytest tests/ -v
```

### Run Specific Test
```bash
python -m pytest tests/test_extraction.py::test_parse_clean_json -v
```

### Run with Coverage
```bash
python -m pytest tests/ --cov=src --cov-report=html
```

### What's Tested
- ✅ JSON parsing with/without markdown fences
- ✅ Deadline parsing (natural language → ISO)
- ✅ Confidence threshold separation
- ✅ Speaker mapping
- ✅ Graph CRUD operations
- ✅ Person summary aggregation

---

## ⚡ Quick Start (30 seconds)

```bash
# 1. Install
pip install -r requirements.txt

# 2. Configure
copy config\settings.example.yaml config\settings.yaml
# Edit config/settings.yaml and add GROQ_API_KEY

# 3. Test
python -m pytest tests/ -v

# 4. Process a meeting
python main.py --audio audio/meeting.mp3 --title "Team Sync"

# 5. View results
streamlit run src/outputs/dashboard.py
```

---

## 🐛 Troubleshooting

### Issue: "No module named 'dateparser'"
**Fix**: `pip install dateparser`

### Issue: "Groq API Error"
**Fix**: Check GROQ_API_KEY is set correctly in config/settings.yaml

### Issue: Streamlit won't start
**Fix**: 
```bash
pip install --upgrade streamlit
streamlit run src/outputs/dashboard.py --logger.level=debug
```

### Issue: Audio file not found
**Fix**: Check file path is absolute or relative to project root

### Issue: Graph not persisting
**Fix**: Check `data/` directory exists and is writable

---

## 📊 Configuration Reference

| Setting | Default | Options |
|---------|---------|---------|
| `whisper.model_size` | `base` | tiny, base, small, medium, large |
| `diarization.enabled` | `false` | true/false |
| `embeddings.resolution_threshold` | `0.72` | 0.0-1.0 |
| `extraction.confidence_threshold` | `0.55` | 0.0-1.0 |
| `graph.backend` | `networkx` | networkx, neo4j |

---

## ✅ Verification Checklist

- [ ] Python 3.12+ installed
- [ ] Dependencies installed: `pip install -r requirements.txt`
- [ ] Config file created: `config/settings.yaml`
- [ ] GROQ_API_KEY configured
- [ ] Tests passing: `pytest tests/ -v` (18/18 ✓)
- [ ] Audio files in `audio/` directory
- [ ] Dashboard accessible at `http://localhost:8501`

---

## 🎓 Next Steps

1. **Process your first meeting**: `python main.py --audio audio/meeting.mp3 --title "Your Meeting"`
2. **View the dashboard**: `streamlit run src/outputs/dashboard.py`
3. **Configure Slack** (optional): Add webhook URL to enable notifications
4. **Customize extraction**: Edit prompts in `src/extraction/extractor.py`
5. **Fine-tune thresholds**: Adjust confidence/similarity in `config/settings.yaml`

---

## 📝 Notes

- All timestamps are in **UTC** (timezone-aware)
- Graph is **persistent** (survives restarts)
- Weak commitments (confidence < 0.55) are stored but hidden by default
- Slack messages use **Block Kit** format
- Embeddings are cached for performance
