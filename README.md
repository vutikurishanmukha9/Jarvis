<div align="center">

# J.A.R.V.I.S.

```text
                     ██╗ █████╗ ██████╗ ██╗   ██╗██╗███████╗
                     ██║██╔══██╗██╔══██╗██║   ██║██║██╔════╝
                     ██║███████║██████╔╝██║   ██║██║███████╗
                ██   ██║██╔══██║██╔══██╗╚██╗ ██╔╝██║╚════██║
                ╚█████╔╝██║  ██║██║  ██║ ╚████╔╝ ██║███████║
                 ╚════╝ ╚═╝  ╚═╝╚═╝  ╚═╝  ╚═══╝  ╚═╝╚══════╝
Joint Autonomous Real-time Vision & Intelligence System
```

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Interface-Streamlit-red.svg)](https://streamlit.io/)
[![Deep Agents](https://img.shields.io/badge/Agent-Deep%20Agents-purple.svg)](https://docs.langchain.com/oss/python/deepagents/overview)
[![License MIT](https://img.shields.io/badge/License-MIT-lightgrey.svg)](LICENSE)

</div>

Jarvis is a personal AI assistant for document research, multi-step missions, web research, and spreadsheet and report generation. Use the terminal, the local Streamlit dashboard, or an allowlisted Telegram bot.

- [Quick start](#quick-start)
- [Mission control](#mission-control)
- [Document research](#document-research)
- [Telegram gateway](#telegram-gateway)
- [Outreach and optional features](#outreach-and-optional-features)
- [Runtime and storage](#runtime-and-storage)
- [Development checks](#development-checks)

## Quick start

### Install on Windows

Use Python 3.12. Run the following from PowerShell.

```powershell
git clone https://github.com/vutikurishanmukha9/Jarvis.git
Set-Location Jarvis
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-core.txt
Copy-Item .env.example .env
python cli.py doctor
```

On Linux or macOS, create the environment with `python3.12 -m venv .venv`, activate it with `source .venv/bin/activate`, and copy the environment template with `cp .env.example .env`. Windows-specific wake-word and Job Object features require Windows.

The pinned core install covers chat, native document parsing, cited Word briefs, saved missions, and the local Python worker. It installs without PyTorch. Use a fresh environment for the pinned runtime when `doctor` reports the legacy `AgentExecutor`. The Windows core check expects `CompiledStateGraph`.

### Configure the model

Set `JARVIS_PROVIDER` in `.env` and replace the placeholder for your provider. See [.env.example](.env.example) for the full configuration.

| Provider | Settings |
| --- | --- |
| OpenRouter | `JARVIS_PROVIDER=OpenRouter` and `OPENROUTER_API_KEY` |
| OpenAI | `JARVIS_PROVIDER=OpenAI` and `OPENAI_API_KEY` |
| OpenAI-compatible endpoint | `JARVIS_PROVIDER=Custom`, `JARVIS_BASE_URL`, and `JARVIS_API_KEY` |

Set `JARVIS_MODEL` to override the provider's default model for CLI use. In Streamlit, select the provider and enter its API key in the sidebar. The sidebar also has model and endpoint controls. `python cli.py doctor` reports the selected provider, agent runtime, Python worker health, and optional voice, OCR, and embedding dependencies without issuing a model request.

### Launch

```text
python cli.py
python cli.py --help
python -m streamlit run app.py
```

Open [the local dashboard](http://127.0.0.1:8501) after starting Streamlit. The server listens on loopback by default. The dashboard includes **Intelligence Chat**, **Autonomous Mission Control**, **Career & ATS Studio**, **HR Outreach & Campaigns**, **Workspace Files**, and **Personal Profile & Memory**.

In the terminal chat, use `/help` to see available commands. Common commands include `/goal <description>` to start a mission, `/search <query>` to search conversation memory, and `/workspace` or `/read <filename>` to inspect local files.

## Mission control

In **Autonomous Mission Control**, type or dictate a goal and select **Draft mission plan**. Review the required uploaded files, edit task instructions and dependencies, and name any required output files. Select the review checkbox and choose **Approve and run**.

Local missions write to `workspace/missions/<mission_id>/`. The mission records each file's producing task, state, and checksum. **Saved missions and files** lets you inspect previous missions and download verified files or their artifact manifest. If a mission used uploaded documents, reopen the original collection or upload the original files before resuming it.

The CLI shows the dependency plan before running a new mission. Replace `MISSION_ID` with the ID printed by the CLI or shown in **Saved missions and files**.

```text
python cli.py goal "Prepare a Word brief on the main public transport options"
python cli.py missions
python cli.py resume MISSION_ID
python cli.py cancel MISSION_ID
```

Run `cancel` from a separate terminal while a mission is in progress, or use **Request cancellation** in the saved mission panel. Resume normally to reuse completed tasks. If a task may have made changes before it stopped, inspect those changes before confirming a retry in Streamlit or running `python cli.py resume MISSION_ID --retry-interrupted`.

## Document research

1. Upload files from the sidebar. The ingestion panel shows each file's status and parser. PDFs with unreadable pages can require OCR.
2. In **Intelligence Chat**, open **Ask uploaded documents** and submit a question. Jarvis checks quoted excerpts against the retrieved text and checks numeric claims against their excerpts. Citations include the file and a page number when available. Jarvis reports when it lacks enough evidence.
3. Open **Inspect source excerpts** to review the evidence. Use **Download Word brief** to export the answer and its sources.
4. Use **Document collections** in the sidebar to save and reopen a set of uploads. Select the collection before saving a brief to it. Deleting a collection removes its stored uploads and saved briefs.

From the terminal, ask a question across multiple files and write a cited brief to `workspace/brief.docx`.

```text
python cli.py doc first.pdf second.pdf --query "What changed between the reports?" --export brief.docx
```

OpenAI mode uses OpenAI embeddings. Other modes try local sentence embeddings and fall back to keyword retrieval. Jarvis sends the question and selected excerpts to the configured reasoning model.

## Telegram gateway

Create a Telegram bot and set `TELEGRAM_BOT_TOKEN` and `TELEGRAM_ALLOWED_USERS` in `.env`. The allowlist is a comma-separated list of numeric Telegram user IDs. Jarvis accepts commands from allowlisted users in their private chats with the bot.

```text
python cli.py gateway
```

| Telegram command | What it does |
| --- | --- |
| `/goal <objective>` | Plans and runs a mission and returns its ID. |
| `/workspace` | Lists files in the chat owner's personal workspace. |
| `/cancel <mission_id>` | Requests cancellation of the chat owner's mission. |
| `/resume <mission_id>` | Resumes a saved mission. |
| `/resume <mission_id> retry` | Retries an interrupted task after you review its effects. |
| `/resume <mission_id> retry-delivery` | Retries an uncertain upload after you check whether it arrived. |

Telegram sends verified files from completed mission tasks to the mission owner. Chat owners have separate workspaces and memory. Voice notes use the available transcription engine, then pass the transcript to the assistant.

## Outreach and optional features

**HR Outreach & Campaigns** renders recipient-specific messages and provides a simulation mode with Excel audit files. For live SMTP over STARTTLS, set `JARVIS_SMTP_HOST` and `JARVIS_SMTP_FROM_EMAIL` in `.env`. Add `JARVIS_SMTP_PORT`, `JARVIS_SMTP_USER`, and `JARVIS_SMTP_PASSWORD` as required by your mail server. In the local dashboard, review the sender, recipients, subjects, and bodies, then approve and send those messages. The audit records SMTP acceptance, rejection, and uncertain delivery. Agent-initiated outreach uses simulation.

| Feature | Requirements and behavior |
| --- | --- |
| Voice | Install `faster-whisper` for local transcription. Jarvis can use a configured cloud Whisper endpoint as a fallback. Hands-free wake-word listening uses Windows Speech. |
| OCR and document layout | Install the relevant optional parser or OCR engine for your files. Tesseract requires the `pytesseract` Python package and a Tesseract executable on PATH. |
| Vision and career models | `python -m pip install -r requirements.txt` adds the expanded environment, including PyTorch, computer-vision packages, and sentence embeddings. Individual engines can require model files or system dependencies. The career UI labels the salary estimation mode and any fallback. |
| Web research | Use `python cli.py web https://example.com --tier scrapling` for basic extraction. Optional Crawl4AI and Firecrawl integrations depend on local browser setup or service credentials. The built-in browser prepares local form previews. |

With the relevant optional dependencies installed, use these commands with your own files.

```text
python cli.py ats resume.docx job-description.txt
python cli.py vision sample.png
python cli.py voice memo.wav
python cli.py voice --listen
```

## Runtime and storage

```mermaid
flowchart LR
    CLI["CLI"] --> Agent["Deep Agents / LangGraph"]
    UI["Streamlit"] --> Agent
    TG["Allowlisted Telegram"] --> Agent
    CLI --> Missions["Mission planner and runner"]
    UI --> Missions
    TG --> Missions
    Missions --> Agent
    Missions --> State["SQLite checkpoints and artifact manifests"]
    Agent --> Tools["Document, web, workspace, and specialist tools"]
    Agent --> Model["Configured reasoning model"]
```

| Path | Contents |
| --- | --- |
| `workspace/` | Local deliverables, mission folders, and learned skills |
| `private-workspaces/` | Separate workspaces for Telegram owners |
| `logs/missions.db` | Mission plans, checkpoints, artifact records, and attempt timing |
| `logs/document-library.db` | Saved local document collections and briefs |
| `logs/` | Conversation history, profiles, memory, and outreach records |

The built-in page reader and browser check public destinations and redirects and enforce time and response-size limits. The local Python worker runs in a separate process with a temporary directory, memory and execution limits, and filesystem and network audit checks. Windows attaches the worker to a Job Object. Agent-generated Python is available in trusted local sessions. Hosting the dashboard for multiple users would require application authentication and OS-level isolation.

## Development checks

Install the expanded environment and development tools before running the full suite. The [CI workflow](.github/workflows/ci.yml) lists the system dependencies for Linux and the targeted Windows core checks.

```text
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m pytest -q
ruff check app.py cli.py src tests
ruff format --check app.py cli.py src tests
mypy app.py cli.py src tests
bandit -q -c pyproject.toml -r src app.py cli.py
```

Run the document benchmark with fixture-controlled OCR and model responses. It reports citation accuracy, refusals when evidence is missing, and elapsed time across scan, table, and conflicting-source cases.

```text
python -m pytest -q -s tests/tools/test_grounded_document_brief.py -k benchmark
```

When changing the core dependency inputs, regenerate the lock with `uv pip compile requirements-core.in --universal --python-version 3.12 --no-annotate -o requirements-core.txt`.

See [the technical documentation](DOCUMENTATION.md) for additional implementation details.

## License

[MIT](LICENSE)
