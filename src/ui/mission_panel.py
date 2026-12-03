"""Approval and deliverable views for a saved mission."""

import json
from copy import deepcopy
from pathlib import PurePosixPath

import streamlit as st

from src.assistant.goal_planner import InvalidMissionPlan, topological_sort
from src.assistant.mission_store import MissionStore


def review_mission_plan(draft: dict, available_inputs: set[str]) -> dict | None:
    with st.form("review_mission"):
        st.subheader("Review mission plan")
        st.caption(
            "The mission can write to its own folder. External form submissions and live email require separate review."
        )
        inputs = st.text_input(
            "Required uploaded files (comma-separated)", value=", ".join(draft.get("required_inputs", []))
        )
        plan = deepcopy(draft)
        for task in plan["tasks"]:
            task_id = task["id"]
            st.markdown(f"**{task['title']}**")
            task["instruction"] = st.text_area("Instruction", value=task["instruction"], key=f"instruction_{task_id}")
            task["expected_deliverable"] = st.text_input(
                "Expected result", value=task["expected_deliverable"], key=f"result_{task_id}"
            )
            files = st.text_input(
                "Required output files (comma-separated)",
                value=", ".join(task.get("expected_files", [])),
                key=f"files_{task_id}",
            )
            task["expected_files"] = [part.strip().replace("\\", "/") for part in files.split(",") if part.strip()]
            task["depends_on"] = st.multiselect(
                "Depends on",
                [other["id"] for other in plan["tasks"] if other["id"] != task_id],
                default=task["depends_on"],
                key=f"dependencies_{task_id}",
            )
        accepted = st.checkbox("I reviewed the inputs, instructions, and required outputs")
        launch = st.form_submit_button("Approve and run", type="primary")
    if not launch:
        return None
    if not accepted:
        st.warning("Review and approve the plan before launching.")
        return None
    try:
        plan["required_inputs"] = [part.strip() for part in inputs.split(",") if part.strip()]
        missing = sorted(set(plan["required_inputs"]) - available_inputs)
        if missing:
            raise InvalidMissionPlan(f"Missing indexed input files: {', '.join(missing)}.")
        for task in plan["tasks"]:
            for filename in task["expected_files"]:
                path = PurePosixPath(filename)
                if path.is_absolute() or ".." in path.parts or ":" in filename or path == PurePosixPath("."):
                    raise InvalidMissionPlan("Expected output files must be relative to the mission workspace.")
        plan["tasks"] = topological_sort(plan["tasks"])
    except InvalidMissionPlan as exc:
        st.error(str(exc))
        return None
    return plan


def render_artifacts(store: MissionStore, mission_id: str) -> None:
    files = store.artifacts(mission_id)
    if not files:
        return
    st.markdown("#### Mission files")
    for file in files:
        if file.verified():
            st.download_button(
                f"Download {file.name}",
                file.path.read_bytes(),
                file_name=file.path.name,
                key=f"mission_{mission_id}_{file.name}",
            )
        else:
            st.warning(f"{file.name} needs review.")
    st.download_button(
        "Download artifact manifest",
        json.dumps(
            [
                {
                    "file": item.name,
                    "task": item.task_id,
                    "state": item.state,
                    "sha256": item.digest,
                    "delivery": item.delivery,
                }
                for item in files
            ],
            indent=2,
        ),
        file_name="manifest.json",
        mime="application/json",
        key=f"manifest_{mission_id}",
    )
