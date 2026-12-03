import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from docx import Document

from src.assistant.autonomous_runner import AutonomousRunner
from src.assistant.mission_store import MissionError, MissionStore
from src.assistant.workspace_tools import generate_word_document
from src.modules.gateway.telegram_bridge import TelegramGateway


def _plan():
    return {"tasks": [{"id": "write", "title": "Write report", "expected_files": ["report.docx"]}]}


def _orchestrator(content):
    def run(user_input, chat_history):
        if user_input.startswith("VERIFICATION TASK"):
            return {"output": "PASS\nThe requested report is present."}
        output = generate_word_document.invoke(
            {"filename": "report.docx", "title": "Report", "markdown_content": content}
        )
        assert output.startswith("Successfully"), output
        return {"output": "The requested report has been created."}

    return SimpleNamespace(run=run)


def test_simultaneous_missions_deliver_only_their_own_report(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = MissionStore(tmp_path / "missions.db")
    delivered = []

    def send(client, chat_id, path, caption):
        content = Document(BytesIO(path.read_bytes())).paragraphs[-1].text
        delivered.append((chat_id, path.name, content))
        return True

    def run(chat_id):
        mission_id = store.create("Write report", _plan(), owner=f"telegram:{chat_id}")
        gateway = TelegramGateway(orchestrator=_orchestrator(f"Private report {chat_id}"))
        monkeypatch.setattr(gateway, "_send_text", lambda *_: None)
        monkeypatch.setattr(gateway, "_send_document", send)
        gateway._run_remote_mission(None, chat_id, store, mission_id)
        gateway._run_remote_mission(None, chat_id, store, mission_id)
        return mission_id

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(run, [101, 202])
    assert sorted(delivered) == [(101, "report.docx", "Private report 101"), (202, "report.docx", "Private report 202")]
    assert store.artifacts(first, owner="telegram:101")[0].delivery == "sent"
    assert store.artifacts(second, owner="telegram:202")[0].task_id == "write"
    with pytest.raises(MissionError):
        store.artifacts(first, owner="telegram:202")


def test_telegram_guards_against_resending_unknown_delivery(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    owner = "telegram:101"
    store = MissionStore(tmp_path / "missions.db")
    mission_id = store.create("Write report", _plan(), owner=owner)
    gateway = TelegramGateway(bot_token="test-fixture-token", orchestrator=_orchestrator("Report"))
    sent = []

    def transport(request):
        if request.url.path.endswith("sendDocument"):
            sent.append(request.read())
            if len(sent) == 1:
                raise httpx.ReadTimeout("No confirmation received.")
        return httpx.Response(200, json={"ok": True})

    with httpx.Client(transport=httpx.MockTransport(transport)) as client:
        gateway._run_remote_mission(client, 101, store, mission_id)
        assert store.artifacts(mission_id, owner=owner)[0].delivery == "unknown"
        gateway._run_remote_mission(client, 101, store, mission_id)
        assert len(sent) == 1
        gateway._run_remote_mission(client, 101, store, mission_id, retry_delivery=True)
    assert b"report.docx" in sent[1]
    assert store.artifacts(mission_id, owner=owner)[0].delivery == "sent"


def test_resume_reuses_artifacts_after_a_process_reopens_the_database(tmp_path, monkeypatch):
    project = Path(__file__).resolve().parents[2]
    monkeypatch.chdir(tmp_path)
    database = tmp_path / "missions.db"
    store = MissionStore(database)
    plan = _plan()
    plan["tasks"].append({"id": "next", "title": "Next task", "depends_on": ["write"]})
    mission_id = store.create("Write report", plan)

    def stop_after_write(saved, task_id, message):
        if task_id == "write" and saved["tasks"][0]["status"] == "completed":
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        AutonomousRunner(_orchestrator("Original content"), step_callback=stop_after_write).execute_saved_mission(
            store, mission_id
        )
    script = """
from pathlib import Path
from types import SimpleNamespace
import sys
from src.assistant.autonomous_runner import AutonomousRunner
from src.assistant.mission_store import MissionStore

def run(user_input, chat_history):
    if user_input.startswith("VERIFICATION TASK"):
        return {"output": "PASS\\nVerified."}
    assert "Next task" in user_input
    assert "The requested report has been created." in user_input
    return {"output": "The next task reused the first step."}

store = MissionStore(Path(sys.argv[1]))
result = AutonomousRunner(SimpleNamespace(run=run)).execute_saved_mission(store, sys.argv[2])
assert result["plan"]["status"] == "completed"
assert store.artifacts(sys.argv[2])[0].verified()
"""
    process = subprocess.run(
        [sys.executable, "-c", script, str(database), mission_id],
        env={**os.environ, "PYTHONPATH": str(project)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert process.returncode == 0, process.stderr
    assert store.get(mission_id).plan["status"] == "completed"


def test_cancellation_preserves_committed_output_for_review(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = MissionStore(tmp_path / "missions.db")
    mission_id = store.create("Write a report", _plan())
    delegate = _orchestrator("Original content")

    def stop_after_write(user_input, chat_history):
        result = delegate.run(user_input, chat_history)
        store.request_cancel(mission_id)
        return result

    runner = AutonomousRunner(SimpleNamespace(run=stop_after_write))
    result = runner.execute_saved_mission(store, mission_id)
    assert result["plan"]["status"] == "interrupted"
    assert store.artifacts(mission_id)[0].verified()
    with pytest.raises(MissionError, match="interrupted"):
        runner.execute_saved_mission(store, mission_id)
