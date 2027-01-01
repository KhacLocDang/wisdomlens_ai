# WisdomLens AI

WisdomLens AI helps users explore life questions through multiple perspectives:

- Buddhism
- Western philosophy
- Psychology
- Christianity
- Islam
- Eastern philosophy
- Natural sciences
- Literature
- Art
- Music

This project provides structured information and perspectives so humans and AI can reason together. It is **not** a therapist or deep life advisor.

## Tech stack

- **Backend:** FastAPI (Python) + multiple LLM providers (Gemini by default, Claude and OpenAI GPT)
- **Database:** PostgreSQL 16
- **Frontend:** Streamlit (Python)
- **Run:** Docker Compose

## Prerequisites

- [Docker Desktop](https://www.docker.com/products/docker-desktop/) installed and running (Windows)

## Setup (one time)

From the project root (`wisdomlens_ai`):

```powershell
copy .env.example .env
```

Open `.env` and set your provider credentials:

```env
GEMINI_API_KEY=your-real-gemini-key-here
CLAUDE_API_KEY=your-real-claude-key-here
OPENAI_API_KEY=your-real-openai-key-here
AI_PROVIDER=gemini
```

> **Note:** Use file `.env` (not `.env.example`). Docker reads `.env` at the project root. Do not commit `.env` to Git.

Optional variables in `.env`:

| Variable | Default | Description |
|----------|---------|-------------|
| `USE_FAKE_ANSWERS` | `false` | Set to `true` to skip model generation and return static placeholder answers |
| `AI_PROVIDER` | `gemini` | Default provider for generation (`gemini`, `claude`, or `openai`) |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Default Gemini model when UI does not send `model` |
| `CLAUDE_MODEL` | `claude-3-5-haiku-20241022` | Default Claude model when using the Claude provider |
| `CLAUDE_MAX_TOKENS` | `8192` | Default Claude output-token ceiling; the Ask UI can override it within the selected model's supported limit |
| `OPENAI_MODEL` | `gpt-4o-mini` | Default OpenAI model when using the OpenAI provider |
| `USE_RAG` | `false` | Set to `true` to make `/ask` use retrieval context by default |
| `RAG_MIN_SCORE` | `0.35` | Minimum cosine similarity score for a retrieved chunk to be used as context |
| `POSTGRES_USER` | `wisdomlens` | PostgreSQL username (local dev) |
| `POSTGRES_PASSWORD` | `wisdomlens` | PostgreSQL password (local dev — change for production) |
| `POSTGRES_DB` | `wisdomlens` | PostgreSQL database name |
| `DATABASE_URL` | `postgresql+psycopg2://...` | Full SQLAlchemy DB connection string specifying `psycopg2` driver dialect |

PostgreSQL credentials are read from `.env` by Docker Compose. `DATABASE_URL` for the backend uses `postgresql+psycopg2://` scheme to ensure compatibility with `psycopg2-binary`. Each successful `/ask` request is saved to the `inquiries` table.

Schema is managed by **Alembic**. Migrations run automatically on startup (`alembic upgrade head`).

## Run with Docker

```powershell
docker compose up --build
```

- **Frontend:** http://localhost:8501
- **Backend:** http://localhost:8000
- **Health check:** http://localhost:8000/health
- **API docs:** http://localhost:8000/docs

Stop with `Ctrl+C`, or run in background: `docker compose up -d --build`

## Example API requests

Ask a question (Vietnamese + model):

```powershell
curl -X POST "http://localhost:8000/ask" `
  -H "Content-Type: application/json" `
  -d "{\"question\": \"Vì sao con người sợ thất bại?\", \"language\": \"vi\", \"model\": \"gemini-2.5-flash\"}"
```

Ask a question (English):

```powershell
curl -X POST "http://localhost:8000/ask" `
  -H "Content-Type: application/json" `
  -d "{\"question\": \"Why are humans afraid of failure?\", \"language\": \"en\"}"
```

`language` accepts `"vi"` (default) or `"en"`.  
`model` is optional — pick an id from `GET /models`, or omit to use `GEMINI_MODEL`.
`use_rag` is optional — set it to `true` to force RAG for one request, or omit it to use `USE_RAG`.

Ask with RAG enabled for one request:

```powershell
curl -X POST "http://localhost:8000/ask" `
  -H "Content-Type: application/json" `
  -d "{\"question\": \"Why do humans suffer?\", \"language\": \"en\", \"use_rag\": true}"
```

List available models for the default provider (Gemini by default):

```powershell
curl "http://localhost:8000/models"
```

List available models for Claude explicitly:

```powershell
curl "http://localhost:8000/models?provider=claude"
```

List available models for OpenAI explicitly:

```powershell
curl "http://localhost:8000/models?provider=openai"
```

Ask a question using OpenAI GPT:

```powershell
curl -X POST "http://localhost:8000/ask" `
  -H "Content-Type: application/json" `
  -d "{\"question\": \"Ý nghĩa của chánh niệm là gì?\", \"language\": \"vi\", \"provider\": \"openai\", \"model\": \"gpt-4o-mini\"}"
```

List saved questions:

```powershell
curl "http://localhost:8000/inquiries?limit=20"
```

Search saved questions:

```powershell
curl "http://localhost:8000/inquiries?q=thất bại&limit=20"
```

Get one saved question by id:

```powershell
curl "http://localhost:8000/inquiries/1"
```

## UI

The Streamlit app includes tabs for:

- **Hỏi (Ask)** — ask a new question, choose language, provider (Gemini, Claude, or OpenAI GPT), model, and whether to use RAG for that request
- **Lịch sử (History)** — browse saved questions from PostgreSQL, including stored RAG source metadata
- **Nghiên cứu AI thủ công (Manual AI Research)** — copy a prompt to an external AI, paste its complete answer, optionally tag topics, and save it to History
- **Quản lý Prompt (Prompt Management)** — view, customize, and restore system prompts and access the reusable AI critique template
- **Semantic Retrieval** — search stored chunks directly
- **Tài liệu (Documents)** — inspect uploaded documents and their chunks

## Feature: Select Multiple Perspectives

- **Backend:** Added a `perspectives` JSONB column to the `inquiries` table to store answers for any number of perspectives. The column is populated from the request's `perspectives` list.
- **API:** The `/ask` endpoint now accepts an optional `"perspectives": ["buddhism", "psychology", ...]` field. The backend builds a dynamic prompt that includes each selected perspective and returns a dictionary of answers.
- **Frontend:** Introduced a multiselect UI (`st.multiselect`) defined by the `PERSPECTIVES` constant, allowing users to pick any combination of available perspectives.
- **Migration:** Alembic migration creates the `perspectives` column and keeps the older perspective columns nullable for backward compatibility.
- **Schema:** `GeminiWisdomFields` now includes a `perspectives: dict[str, str]` field, and responses store each perspective's answer in this dict.

## Feature: Multiple LLM Providers (Gemini, Claude & OpenAI)

WisdomLens AI allows flexible switching between multiple AI providers:
- **Supported Providers:** Google Gemini (`gemini`), Anthropic Claude (`claude`), and OpenAI GPT (`openai`).
- **Default behavior:** Gemini remains the default provider for backward compatibility.
- **Configuration (`.env`):** Set `GEMINI_API_KEY`, `CLAUDE_API_KEY`, or `OPENAI_API_KEY`. Optionally set `AI_PROVIDER=openai` (or `claude`).
- **Streamlit UI:** Select provider from the "Nhà cung cấp AI" dropdown in the Ask tab; model list updates automatically (`gpt-4o-mini`, `gpt-4o`, `o3-mini`, etc.).
- **API `/ask`:** Pass `"provider": "openai"` and `"model": "gpt-4o-mini"` in the JSON payload.
- **Extensibility:** The provider layer uses a standardized `BaseLLMProvider` contract and factory registry, making it easy to add future providers (e.g. local open-source models).

## Feature: Text-to-Speech (TTS)

WisdomLens AI includes on-demand Text-to-Speech (TTS) using Google Gemini or OpenAI Realtime:
- **Audio Output:** Converts synthesized wisdom answers into expressive speech on demand.
- **Read Content:** Choose to read the question together with the answer or only the answer. The current default keeps the existing behavior and includes both; the selection applies to both immediate playback generation and saving audio for an inquiry.
- **Provider and voices:** Gemini remains the default and supports `Aoede`, `Kore`, `Puck`, `Charon`, and `Fenrir`. OpenAI Realtime is also selectable, with its Realtime voices and `gpt-realtime-2.1-mini` model.
- **Configuration (`.env`):**
  - `GEMINI_TTS_MODEL`: default TTS model (e.g. `gemini-3.8-flash-tts`).
  - `GEMINI_TTS_VOICE`: default voice (e.g. `Aoede`).
  - `OPENAI_API_KEY`: required to use OpenAI Realtime TTS.
  - `OPENAI_TTS_MODEL` and `OPENAI_TTS_VOICE`: optional OpenAI defaults (`gpt-realtime-2.1-mini`, `marin`).
  - `OPENAI_TTS_PROJECTS`: optional comma-separated project slugs for OpenAI TTS, such as `default,project_one`.
  - `OPENAI_TTS_DEFAULT_PROJECT`: default project slug when a request does not provide `project_id`.
  - `OPENAI_TTS_PROJECT_<SLUG>_NAME`: display name shown in the UI.
  - `OPENAI_TTS_PROJECT_<SLUG>_API_KEY`: project-scoped API key used only for OpenAI TTS.
- **Project selection:** OpenAI TTS can choose a configured Project in the UI. The Project label is a configured display name; a project-scoped API key identifies the actual OpenAI Project. Existing `OPENAI_API_KEY` remains the legacy default when no TTS project registry is configured.
- **Gemini API compatibility:** TTS model discovery and synthesis use the Gemini `v1beta` API. The backend requires `google-genai>=2.25.0`; after changing this dependency, rebuild the backend image with `docker compose up -d --build backend`.
- **OpenAI implementation:** Uses the Python Realtime WebSocket SDK (`openai[realtime]`) with text input and PCM audio output, wrapped as WAV. Realtime is a conversational model rather than a dedicated TTS model; check Vietnamese pronunciation and verbatim reading quality before relying on it. The voice is AI-generated.
- **Streamlit UI:** Click **"🔊 Đọc câu trả lời (Read Aloud)"** in the answer panel to generate and listen to the audio directly in your browser.

### Saved Audio for Answers

Audio can also be saved with an inquiry from the History answer view:

- **Create and replay:** Generate audio on demand, then play the saved file later from that inquiry.
- **Storage:** Audio files are stored outside PostgreSQL at `data/audio/inquiry_<id>.wav`. The inquiry row stores the filename, MIME type, voice, TTS model, provider, Project ID/name snapshot, and creation time. Apply the new Alembic migration with `cd backend` then `alembic upgrade head` before saving audio after updating.
- **Docker persistence:** Compose mounts `./data/audio` on the host at `/data/audio` in the backend container, so container recreation does not discard the audio files.
- **Delete:** The answer's delete control removes the application file and clears its metadata from PostgreSQL. It does not delete copies already backed up to OneDrive.
- **Scope:** Saved-audio controls are available for inquiries opened from History. The immediate `/ask` response does not include its saved inquiry ID yet.

The audio API is available at `POST /inquiries/{inquiry_id}/audio` to synthesize and save, `GET` on the same path to stream the saved file, and `DELETE` to remove the application copy.

## Feature: Manual AI Research

Use the **Nghiên cứu AI thủ công** tab when you want to work with an external AI service, such as Claude, ChatGPT, or Gemini, without sending an API request from WisdomLens:

1. Enter a question. Ask for one or more perspectives in the question if needed.
2. Review or edit the System Prompt, then copy the complete prompt into your chosen AI service.
3. Paste the AI's complete answer into one answer field and enter its source and model.
4. Optionally select one or more topic labels, or leave them empty.
5. Save the question-answer pair to History. The answer can then use the existing on-demand TTS controls.

Manual answers are stored in the existing `inquiries` table: the question goes to `question`, the full answer to `summary`, and the AI source/model to `source`/`model`. Optional topic keys are stored separately in the `topics` JSONB field; they do not split or alter the answer or its perspectives. Existing inquiries default to an empty topic list.

Available topic labels are Buddhism, Psychology, Western Philosophy, Christianity, Islam, Eastern Philosophy, Natural Science, Literature, Art, Music, and Other. Topic labels are metadata only and do not affect the prompt or TTS text. Markdown tables in a pasted AI answer render as tables when it uses standard Markdown table syntax.

Manual Research does not call any LLM API and does not require an API key. `CLAUDE_API_KEY` is only needed for the separate Claude provider in the Ask tab. The supporting endpoints are `GET /manual-research/config` and `POST /manual-research`.

## Feature: Answer Editing and Versioning (Forking)

WisdomLens AI allows users to refine saved wisdom answers directly or branch them into new versions:

- **In-place Update:** Directly modifies the summary, perspectives, similarities, differences, or references of an existing record via `PUT /inquiries/{id}`. Useful for correcting minor typos or refining phrasing.
- **Fork as New Revision:** Creates a new record that retains the original question and model metadata while storing the edited answer and referencing the original via `parent_id` via `POST /inquiries/{id}/fork`.
- **Intuitive UI:** Expand the **"✏️ Chỉnh sửa câu trả lời (Edit Answer)"** section under any answer in the History tab to edit fields and select the desired save mode. Revisions are clearly tagged with `🌿 (sửa từ #...)` in both the selection list and metadata details.

## Feature: Prompt Management and AI Answer Critique Workflow

WisdomLens AI includes a centralized Prompt Management tab in the Streamlit frontend and supporting backend APIs to manage, customize, and restore application prompts:

- **Prompt Inventory:** View, edit, save, and restore built-in prompts:
  - `ask_system_prompt_vi`: Vietnamese system prompt for `/ask`
  - `ask_system_prompt_en`: English system prompt for `/ask`
  - `rag_instructions`: Guidance added when RAG context is available
  - `manual_research_system_prompt`: Prompt for the Manual AI Research feature
  - `critique_template`: Reusable, model-independent critique prompt template
- **Single Source of Truth:** Default prompts are retained in code as shipped defaults. Users can customize any prompt and save it; clicking **"Khôi phục mặc định (Restore Default)"** immediately reverts it to the code constant.
- **Safe Substitution:** Dynamic variables like `{sentence_count}` are parsed safely without runtime errors even if braces `{}` are added or removed during editing.
- **Optional & Manual Critique:** The critique prompt template is provider-independent. Users copy the template and question/answer manually to an external AI or model; the application does not make automated critique API calls or alter the Ask flow.
- **Database Safety:** An isolated `prompts` table stores customized text without touching `inquiries`, `documents`, or `document_chunks`.
- **Future Access Control:** As this is currently a single-user system, Prompt Management is accessible to the user. When multi-user authentication is added, access to this tab and the `/prompts` API endpoints will be restricted exclusively to Admins.

## Research Agent (Experimental)

A standalone exploratory tool (`analysis/research_agent.py`) that reads saved inquiries from PostgreSQL (read-only) and uses Gemini to identify recurring life themes, compare perspective patterns, and generate hypotheses for further research. Reports are saved to `analysis/research_report.md`.

Quick commands:

```powershell
# Verify DB connection, schema, prompt size, and API key configuration without calling Gemini:
python analysis/research_agent.py --check-only

# Run full analysis and generate report:
python analysis/research_agent.py

# Preview sample prepared records:
python analysis/research_agent.py --preview --preview-records 3

# Customize analysis:
python analysis/research_agent.py --limit 100 --model gemini-2.5-flash
```

## Database migrations (Alembic)

Schema changes are managed with Alembic. Migrations run automatically on `docker compose up`.

To run migrations manually inside the backend container:

```powershell
docker compose exec backend alembic upgrade head
```

To create a new migration after changing a model:

```powershell
docker compose exec backend alembic revision --autogenerate -m "describe change"
docker compose exec backend alembic upgrade head
```

> **Important:** Never use `docker compose down -v` unless you intentionally want to erase all data. Use `docker compose down` (without `-v`) to stop safely.

## Backup and restore

### Backup (database and audio → local + OneDrive)

```powershell
.\scripts\backup.ps1
```

Saves a `.sql` file to `backups/` and copies it to `WisdomLens_Backups\` inside your OneDrive folder. It also copies audio files referenced by the current database into `WisdomLens_Backups\audio\`.

By default the script uses the `%ONEDRIVE%` environment variable. If you have **multiple OneDrive accounts** on the same machine, set `ONEDRIVE_BACKUP_PATH` in your `.env` to the exact folder of the account you want:

```env
ONEDRIVE_BACKUP_PATH=C:\Users\YourName\OneDrive - Personal
```

- Local backups: kept for **14 days**
- OneDrive SQL backups: kept for **30 days**
- OneDrive audio: stored in one fixed folder and not automatically deleted or age-pruned. Files with the same name are updated on the next backup; old audio copies are left for manual cleanup.

The script reads distinct `audio_filename` values from `inquiries` and copies only those files from `data/audio`. If a referenced file is missing locally, the script stops and reports the missing file.

To schedule daily backups automatically, add the script to Windows Task Scheduler:

- **Action:** `powershell.exe -ExecutionPolicy Bypass -File "<project-root>\scripts\backup.ps1"`
- **Trigger:** Daily at your preferred time

Replace `<project-root>` with where you cloned this repo (e.g. `%USERPROFILE%\dev\wisdomlens_ai`).

### Restore

```powershell
.\scripts\restore.ps1 -BackupFile ".\backups\wisdomlens_2026-06-17_0800.sql"
```

## Current limitations

- Gemini remains the default provider; Claude and OpenAI GPT are available as fully supported options
- Static placeholder answers are still used when `USE_FAKE_ANSWERS=true`
- RAG is optional and only uses stored chunks that pass the similarity threshold
- History shows all saved questions, with no login or per-user filtering yet
- No authentication or user accounts
- Source citations are stored as metadata for future UI work, but not rendered inline yet

## Next steps

1. Render source citations inline in the UI
2. Improve retrieval ranking and chunk metadata
3. Add authentication and per-user history
4. Add open-source local model support via Ollama (e.g. Llama, Gemma) using the same provider abstraction

## License & Usage Notice

WisdomLens AI is a personal project created for learning, research, and experimentation.

This project is provided as a reference and is not sold as a product or service. The source code is publicly available for learning, research, and experimentation.

The software is provided "as is", without warranties or guarantees that it will work for every environment or use case. APIs, AI models, SDKs, dependencies, pricing, quotas, and provider terms may change or be discontinued without notice. As a result, features may stop working, require code or configuration changes, incur costs, or produce unexpected results. Anyone who chooses to use, modify, or deploy this project is responsible for reviewing current provider documentation and terms, configuring their own credentials and billing, testing changes, and evaluating the results and any associated risks. The author is not responsible for losses, charges, or other consequences arising from its use.

Please use this project responsibly and do not use it for illegal, harmful, malicious, abusive, or unethical purposes.

This repository may contain third-party libraries, resources, documentation, or other materials that are subject to their respective licenses and terms. Their rights remain with their respective owners.

Unless otherwise stated, no general license is granted to redistribute, relicense, or commercially distribute the source code itself without permission from the author.
