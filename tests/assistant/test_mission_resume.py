from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.assistant.autonomous_runner import AutonomousRunner
from src.assistant.mission_store import MissionError, MissionStore


def test_resume_reuses_completed_results_after_restart(tmp_path):
    path = tmp_path / "missions.db"
    store = MissionStore(path)
    mission_id = store.create(
        "Create a report",
        {
            "tasks": [
                {"id": "gather", "title": "Gather facts", "instruction": "Find the reporting period"},
                {"id": "write", "title": "Write report", "depends_on": ["gather"]},
            ],
        },
    )

    def stop_after_first_task(plan, task_id, message):
        if task_id == "gather" and plan["tasks"][0]["status"] == "completed":
            raise KeyboardInterrupt

    before_restart = Mock(
        side_effect=[
            {"output": "The reporting period is January."},
            {"output": "PASS\nThe period was identified."},
        ]
    )
    runner = AutonomousRunner(SimpleNamespace(run=before_restart), step_callback=stop_after_first_task)
    with pytest.raises(KeyboardInterrupt):
        runner.execute_saved_mission(store, mission_id)

    after_restart = Mock(
        side_effect=[
            {"output": "The report for January has been prepared."},
            {"output": "PASS\nReport content is complete."},
        ]
    )
    reopened = MissionStore(path)
    result = AutonomousRunner(SimpleNamespace(run=after_restart)).execute_saved_mission(reopened, mission_id)
    assert result["plan"]["status"] == "completed"
    assert "The reporting period is January." in after_restart.call_args_list[0].kwargs["user_input"]
    assert "CURRENT SUBTASK (2/2): Write report" in after_restart.call_args_list[0].kwargs["user_input"]
    assert after_restart.call_count == 2
    assert reopened.list_incomplete() == []


def test_interrupted_execution_requires_an_explicit_retry(tmp_path):
    store = MissionStore(tmp_path / "missions.db")
    mission_id = store.create("Prepare output", {"tasks": [{"id": "write", "title": "Write output"}]})
    run = Mock(side_effect=KeyboardInterrupt)
    runner = AutonomousRunner(SimpleNamespace(run=run))
    with pytest.raises(KeyboardInterrupt):
        runner.execute_saved_mission(store, mission_id)

    run.reset_mock(side_effect=True)
    with pytest.raises(MissionError, match="interrupted"):
        runner.execute_saved_mission(store, mission_id)
    run.assert_not_called()

    run.side_effect = [{"output": "The requested output was created."}, {"output": "PASS\nOutput is present."}]
    result = runner.execute_saved_mission(store, mission_id, retry_interrupted=True)
    assert result["plan"]["status"] == "completed"


def test_only_owner_can_resume_and_only_one_runner_holds_a_claim(tmp_path):
    store = MissionStore(tmp_path / "missions.db")
    mission_id = store.create("Private goal", {"tasks": [{"id": "task", "title": "Task"}]}, owner="telegram:1")
    runner = AutonomousRunner()
    with pytest.raises(MissionError, match="not found"):
        runner.execute_saved_mission(store, mission_id, owner="telegram:2")
    with store.claim(mission_id):
        with pytest.raises(MissionError, match="already running"):
            runner.execute_saved_mission(store, mission_id, owner="telegram:1")
