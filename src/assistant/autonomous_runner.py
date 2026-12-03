"""
Autonomous Multi-Step Execution Runner for Auto-JARVIS.
Executes subtask plans in dependency-aware topological order, verifies each output
against the expected deliverable, and performs error self-correction.

Architecture:
- Artifact Store: Each completed task stores its output in _artifact_store[task_id].
  Subsequent tasks only receive artifacts from their declared depends_on tasks,
  not the full context history (prevents token bloat).
- Output Verification: After successful execution, the LLM verifies whether the
  output satisfies the instruction and expected deliverable. If verification fails,
  the self-correction retry loop is triggered.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional
from zipfile import BadZipFile, ZipFile

from ..config import MAX_RETRY_PER_TASK
from ..execution_context import ExecutionStopped, execution_scope, remaining_timeout
from .goal_planner import InvalidMissionPlan, topological_sort
from .mission_store import MissionArtifact, MissionError, MissionStore
from .profile_manager import ProfileManager
from .workspace_tools import get_workspace_tools

if TYPE_CHECKING:
    from ..core.orchestrator import JarvisOrchestrator

logger = logging.getLogger(__name__)


def _verify_artifacts(artifacts: list[MissionArtifact], expected_files: list[str]) -> None:
    recorded = {artifact.name for artifact in artifacts}
    missing = set(expected_files) - recorded
    if missing:
        raise ValueError(f"Required files are missing: {', '.join(sorted(missing))}.")
    for artifact in artifacts:
        if not artifact.verified() or artifact.path.stat().st_size == 0:
            raise ValueError(f"File needs review: {artifact.name}.")
        required_member = {".docx": "word/document.xml", ".xlsx": "xl/workbook.xml"}.get(artifact.path.suffix.lower())
        if required_member:
            try:
                with ZipFile(artifact.path) as archive:
                    if required_member not in archive.namelist():
                        raise ValueError(f"Invalid Office document: {artifact.name}.")
            except BadZipFile as exc:
                raise ValueError(f"Unreadable Office document: {artifact.name}.") from exc


class AutonomousRunner:
    """Executes a decomposed goal plan with dependency-aware ordering, output verification, and error recovery."""

    def __init__(
        self,
        orchestrator: Optional[JarvisOrchestrator] = None,
        step_callback: Optional[Callable[[Dict[str, Any], str, str], None]] = None,
    ):
        self.orchestrator = orchestrator
        self.step_callback = step_callback
        self._artifact_store: Dict[str, str] = {}  # task_id -> output text

        if self.orchestrator and hasattr(self.orchestrator, "tools"):
            # Ensure orchestrator has workspace tools
            ws_tools = get_workspace_tools()
            names = {tool.name for tool in self.orchestrator.tools}
            missing = [tool for tool in ws_tools if tool.name not in names]
            if missing:
                self.orchestrator.tools.extend(missing)
                self.orchestrator.agent_graph = self.orchestrator._build_agent_graph()

    def _build_dependency_context(self, task: Dict[str, Any]) -> str:
        """
        Build context from only the declared dependencies of a task.
        Instead of concatenating all prior results (which causes token bloat),
        each task receives only the outputs from its depends_on tasks.
        """
        depends_on = task.get("depends_on", [])
        if not depends_on:
            return ""

        context_parts = []
        for dep_id in depends_on:
            if dep_id in self._artifact_store:
                context_parts.append(f"[Artifact from {dep_id}]:\n{self._artifact_store[dep_id]}")

        if not context_parts:
            return ""

        return "\n\nDEPENDENCY ARTIFACTS:\n" + "\n---\n".join(context_parts)

    def _verify_output(self, task_result: str, instruction: str, expected_deliverable: str) -> Dict[str, Any]:
        """
        Verify whether a task output satisfies the instruction and expected deliverable.
        Uses the LLM to perform semantic verification rather than just checking for exceptions.

        Returns:
            {"passed": True/False, "reason": "explanation"}
        """
        if not self.orchestrator:
            return {"passed": True, "reason": "No orchestrator — skipping verification."}

        # Skip verification for very short or obviously failed outputs
        if not task_result or len(task_result.strip()) < 10:
            return {"passed": False, "reason": "Output is empty or too short."}

        # Check for explicit error markers
        error_markers = [
            "An error occurred during agent processing",
            "Python Execution Error:",
            "Security Restriction:",
            "Execution Timeout:",
            "Failed to retrieve",
        ]
        for marker in error_markers:
            if marker in task_result:
                return {"passed": False, "reason": f"Output contains error marker: '{marker}'"}

        verification_prompt = (
            f"VERIFICATION TASK: Evaluate whether the following output satisfies the requirements.\n\n"
            f"INSTRUCTION: {instruction}\n"
            f"EXPECTED DELIVERABLE: {expected_deliverable}\n\n"
            f"ACTUAL OUTPUT:\n{task_result[:3000]}\n\n"
            f"Does this output adequately fulfill the instruction and expected deliverable?\n"
            f"Respond with exactly one word on the first line: PASS or FAIL\n"
            f"Then provide a brief reason on the second line."
        )

        try:
            model_verifier = getattr(type(self.orchestrator), "verify_mission_output", None)
            if model_verifier is not None:
                verify_text = model_verifier(self.orchestrator, verification_prompt).strip()
            else:
                verify_result = self.orchestrator.run(user_input=verification_prompt, chat_history=[])
                verify_text = verify_result.get("output", "").strip()

            # Parse the verification response
            first_line = verify_text.split("\n")[0].strip(" *_`.:!").upper()
            reason = verify_text.split("\n")[1].strip() if "\n" in verify_text else "No reason provided."

            if first_line == "PASS":
                return {"passed": True, "reason": reason}
            else:
                return {"passed": False, "reason": reason}

        except Exception as e:
            logger.warning(f"Output verification failed with error: {str(e)}")
            return {"passed": False, "reason": f"Verification failed: {e}"}

    def execute_plan(
        self,
        plan: Dict[str, Any],
        initial_goal: str,
        max_mission_duration_seconds: float = 300.0,
        max_cumulative_retries: int = 6,
        *,
        resume: bool = False,
        checkpoint: Optional[Callable[[Dict[str, Any]], None]] = None,
        record_artifact: Optional[Callable[[str, Path, str], None]] = None,
        record_attempt: Optional[Callable[[str, int, str, float | None], None]] = None,
        artifacts: Optional[Callable[[], list[MissionArtifact]]] = None,
    ) -> Dict[str, Any]:
        """
        Execute all subtasks in dependency-aware topological order with enterprise governance.
        Enforces global mission timeouts, subtask retry budgets, and graceful degraded synthesis.
        """
        tasks: List[Dict[str, Any]] = plan.get("tasks", [])
        if not tasks:
            raise InvalidMissionPlan("The mission contains no tasks.")
        for index, task in enumerate(tasks, 1):
            task.setdefault("id", f"task_{index}")
        tasks = topological_sort(tasks, preserve_order=True)

        def save_progress() -> None:
            if checkpoint is not None:
                checkpoint(plan)

        all_steps: List[Dict[str, Any]] = []
        all_figures: List[Any] = []
        all_annotated_imgs: List[Any] = []

        total_tasks = len(tasks)
        plan["status"] = "running"
        self._artifact_store.clear()
        if resume:
            self._artifact_store.update(
                (task["id"], task["result"])
                for task in tasks
                if task.get("status") in {"completed", "completed_with_warnings"}
            )
        save_progress()

        mission_start_time = time.monotonic()
        cumulative_retries = 0
        timed_out = False
        stopped = False

        for idx, task in enumerate(tasks):
            task_id = task.get("id", f"task_{idx + 1}")
            if resume and task_id in self._artifact_store:
                continue
            if stopped:
                continue
            prior_attempts = task.get("attempts", 0) if resume else 0
            task["attempts"] = prior_attempts
            task.pop("verification", None)

            # Check global mission timeout ceiling
            elapsed_time = time.monotonic() - mission_start_time
            if elapsed_time > max_mission_duration_seconds or cumulative_retries >= max_cumulative_retries:
                timed_out = True
                task["status"] = "skipped_due_to_timeout"
                task["result"] = (
                    f"Mission exceeded budget (elapsed: {elapsed_time:.1f}s, retries: {cumulative_retries})."
                )
                save_progress()
                continue

            missing_dependencies = [dep for dep in task.get("depends_on", []) if dep not in self._artifact_store]
            if missing_dependencies:
                task["status"] = "skipped_due_to_dependency"
                task["result"] = f"Required subtasks did not complete successfully: {', '.join(missing_dependencies)}."
                save_progress()
                if self.step_callback:
                    self.step_callback(plan, task_id, task["result"])
                continue

            task_title = task.get("title", task.get("description", f"Subtask {idx + 1}"))
            task_instruction = task.get("instruction", task.get("description", ""))
            expected_deliverable = task.get("expected_deliverable", "Actionable result")
            filenames = ", ".join(task.get("expected_files", []))
            required_outputs = f"REQUIRED OUTPUT FILES: {filenames}\n" if filenames else ""
            task["status"] = "in_progress"
            save_progress()
            logger.info("Mission %s task %s started", plan.get("mission_id", "unsaved"), task_id)

            if self.step_callback:
                self.step_callback(plan, task_id, f"Executing Subtask {idx + 1}/{total_tasks}: {task_title}")

            # If no orchestrator is attached, perform simulated execution
            if not self.orchestrator:
                task["attempts"] = 1
                task["status"] = "completed"
                task_result_text = f"Simulated autonomous completion of: {task_title}"
                task["result"] = task_result_text
                self._artifact_store[task_id] = task_result_text
                save_progress()
                if self.step_callback:
                    self.step_callback(plan, task_id, f"Finished Subtask {idx + 1}/{total_tasks}: COMPLETED")
                continue

            # Build dependency-scoped context (not full history)
            dependency_context = self._build_dependency_context(task)

            subtask_prompt = (
                f"[AUTONOMOUS MISSION: '{initial_goal}']\n"
                f"CURRENT SUBTASK ({idx + 1}/{total_tasks}): {task_title}\n"
                f"SPECIFIC INSTRUCTION: {task_instruction}\n"
                f"EXPECTED DELIVERABLE: {expected_deliverable}\n"
                f"{required_outputs}"
                f"{dependency_context}\n\n"
                f"Execute the appropriate tools autonomously. If creating files, save them into the workspace. "
                f"Be precise and comprehensive."
            )

            # Execution with verification + self-correction retry loop
            task_result_text = ""
            verification: Dict[str, Any] = {"passed": False, "reason": "No prior attempt."}
            for attempt in range(1, MAX_RETRY_PER_TASK + 1):
                elapsed_time = time.monotonic() - mission_start_time
                if elapsed_time > max_mission_duration_seconds or cumulative_retries >= max_cumulative_retries:
                    timed_out = True
                    task["status"] = "skipped_due_to_timeout"
                    task["result"] = (
                        f"Mission exceeded budget (elapsed: {elapsed_time:.1f}s, retries: {cumulative_retries})."
                    )
                    break
                task["attempts"] = prior_attempts + attempt
                attempt_started = time.monotonic()
                had_side_effect = False
                attempt_outcome = "unknown"
                save_progress()
                if record_attempt is not None:
                    record_attempt(task_id, task["attempts"], "in_progress", None)

                def note_effect() -> None:
                    nonlocal had_side_effect
                    had_side_effect = True

                def record(path: Path, state: str, owner_task: str = task_id, mark=note_effect) -> None:
                    if record_artifact is not None:
                        record_artifact(owner_task, path, state)
                        mark()

                try:
                    remaining_timeout(max_mission_duration_seconds)
                    with execution_scope(artifact=record if record_artifact is not None else None, effect=note_effect):
                        run_res = self.orchestrator.run(
                            user_input=subtask_prompt
                            if attempt == 1
                            else (
                                f"[SELF-CORRECTION RETRY {attempt}]: Previous attempt was inadequate. "
                                f"Reason: {verification.get('reason', 'Unknown')}. "
                                f"Analyze and fix: {subtask_prompt}"
                            ),
                            chat_history=[],
                        )
                    remaining_timeout(max_mission_duration_seconds)

                    task_result_text = run_res.get("output", "")
                    all_steps.extend(run_res.get("steps", []))
                    all_figures.extend(run_res.get("figures", []))
                    all_annotated_imgs.extend(run_res.get("annotated_images", []))

                    if artifacts is not None:
                        _verify_artifacts(
                            [item for item in artifacts() if item.task_id == task_id],
                            task.get("expected_files", []),
                        )
                    verification = self._verify_output(task_result_text, task_instruction, expected_deliverable)
                    remaining_timeout(max_mission_duration_seconds)
                    attempt_outcome = "completed" if verification["passed"] else "verification_failed"

                    if had_side_effect and not verification["passed"]:
                        task.update(status="needs_review", result=task_result_text, verification=verification)
                        break

                    if verification["passed"]:
                        task["status"] = "completed"
                        task["result"] = task_result_text
                        task["verification"] = verification
                        self._artifact_store[task_id] = task_result_text
                        break
                    else:
                        cumulative_retries += 1
                        logger.warning("Task %s attempt %d did not pass verification", task_id, attempt)
                        if attempt < MAX_RETRY_PER_TASK:
                            if self.step_callback:
                                self.step_callback(
                                    plan,
                                    task_id,
                                    f"Verification failed for '{task_title}'. "
                                    f"Self-correcting (Attempt {attempt + 1})...",
                                )
                            time.sleep(1.0)
                        else:
                            # Final attempt also failed verification — accept with warning
                            task["status"] = "completed_with_warnings"
                            task["result"] = task_result_text
                            self._artifact_store[task_id] = task_result_text
                            task["verification"] = verification

                except ExecutionStopped as exc:
                    attempt_outcome = "interrupted"
                    stopped = True
                    task.update(status="needs_review", result=str(exc))
                    break
                except Exception as e:
                    attempt_outcome = "error"
                    cumulative_retries += 1
                    logger.warning(
                        "Mission %s task %s attempt %d failed", plan.get("mission_id", "unsaved"), task_id, attempt
                    )
                    verification = {"passed": False, "reason": str(e)}
                    if had_side_effect:
                        task.update(
                            status="needs_review", result="Review the changes made by this task before retrying."
                        )
                        break
                    if attempt < MAX_RETRY_PER_TASK:
                        if self.step_callback:
                            self.step_callback(
                                plan, task_id, f"Error in '{task_title}'. Self-correcting (Attempt {attempt + 1})..."
                            )
                        time.sleep(1.0)
                    else:
                        task["status"] = "failed"
                        task["result"] = f"Failed after {MAX_RETRY_PER_TASK} attempts: {str(e)}"
                finally:
                    elapsed = time.monotonic() - attempt_started
                    if record_attempt is not None:
                        record_attempt(task_id, task["attempts"], attempt_outcome, elapsed)
                    logger.info(
                        "Mission %s task %s attempt %d outcome=%s elapsed=%.2fs",
                        plan.get("mission_id", "unsaved"),
                        task_id,
                        task["attempts"],
                        attempt_outcome,
                        elapsed,
                    )

            save_progress()
            if self.step_callback:
                self.step_callback(plan, task_id, f"Finished Subtask {idx + 1}/{total_tasks}: {task['status'].upper()}")

        # Final synthesis
        statuses = [task["status"] for task in tasks]
        if stopped:
            plan["status"] = "interrupted"
        elif statuses and all(status == "completed" for status in statuses):
            plan["status"] = "completed"
        elif timed_out or any(status in ("completed", "completed_with_warnings") for status in statuses):
            plan["status"] = "partially_completed"
        else:
            plan["status"] = "failed"
        final_summary = self._generate_mission_summary(initial_goal, plan, artifacts() if artifacts else [])
        save_progress()

        # Closed-loop procedural skill extraction (Hermes Learning Loop)
        learned_skill = None
        if plan["status"] == "completed":
            try:
                from .skill_learner import get_skill_learner

                learner = get_skill_learner()
                learned_skill = learner.learn_from_completed_plan(initial_goal, plan, final_synthesis=final_summary)
            except Exception as e:
                logger.debug("Skill learning skipped: %s", e)

        return {
            "plan": plan,
            "final_summary": final_summary,
            "steps": all_steps,
            "figures": all_figures,
            "annotated_images": all_annotated_imgs,
            "learned_skill": learned_skill,
        }

    def execute_saved_mission(
        self, store: MissionStore, mission_id: str, *, owner: str = "local", retry_interrupted: bool = False
    ) -> Dict[str, Any]:
        """Resume a saved mission from its last committed task."""
        store.get(mission_id, owner=owner)
        with store.claim(mission_id):
            mission = store.get(mission_id, owner=owner)
            plan = mission.plan
            plan["mission_id"] = mission_id

            def listed() -> list[MissionArtifact]:
                return store.artifacts(mission_id, owner=owner)

            saved_files = listed()
            for task in plan["tasks"]:
                if task.get("status") in {"completed", "completed_with_warnings"}:
                    try:
                        _verify_artifacts(
                            [item for item in saved_files if item.task_id == task["id"]],
                            task.get("expected_files", []),
                        )
                    except (OSError, ValueError):
                        task.update(
                            status="needs_review", result="A completed task's output changed and requires review."
                        )
                        plan["status"] = "needs_review"
                        store.save(mission_id, plan, owner=owner)
            if plan.get("status") == "completed":
                with execution_scope(owner=owner):
                    return {
                        "plan": plan,
                        "final_summary": self._generate_mission_summary(mission.goal, plan, saved_files),
                    }
            if not retry_interrupted and any(
                task.get("status") in {"in_progress", "needs_review"} for task in plan["tasks"]
            ):
                raise MissionError(
                    "A task was interrupted before its result was saved. Review its side effects before retrying it."
                )
            if retry_interrupted:
                store.clear_cancel(mission_id)
            root = store.workspace_for(mission_id, owner)
            with execution_scope(
                owner=owner,
                workspace=root,
                deadline=time.monotonic() + 300,
                cancelled=lambda: store.is_cancelled(mission_id),
            ):
                return self.execute_plan(
                    plan,
                    mission.goal,
                    resume=True,
                    checkpoint=lambda updated: store.save(mission_id, updated, owner=owner),
                    record_artifact=lambda task_id, path, state: store.record_artifact(
                        mission_id, owner, task_id, path, state
                    ),
                    record_attempt=lambda task_id, attempt, outcome, elapsed: store.record_attempt(
                        mission_id, owner, task_id, attempt, outcome, elapsed
                    ),
                    artifacts=listed,
                )

    def _generate_mission_summary(
        self, goal: str, plan: Dict[str, Any], artifacts: Optional[list[MissionArtifact]] = None
    ) -> str:
        """Compile a structured final mission briefing."""
        profile = ProfileManager.load_profile()
        user_name = profile.get("user_name", "Boss")

        tasks = plan.get("tasks", [])
        completed = [t for t in tasks if t.get("status") in ("completed", "completed_with_warnings")]
        failed = [t for t in tasks if t.get("status") == "failed"]
        warned = [t for t in tasks if t.get("status") == "completed_with_warnings"]

        lines = [
            "# Autonomous Mission Briefing",
            f"**Status**: {plan.get('status', 'unknown').replace('_', ' ').capitalize()}",
            f"**Assigned Goal**: {goal}",
            f"**Executed For**: {user_name}",
            f"**Completed**: {len(completed)} / {len(tasks)}",
            f"**Failed**: {len(failed)} / {len(tasks)}",
            f"**Warnings**: {len(warned)} / {len(tasks)}",
            "---",
            "### Executive Summary of Deliverables",
            "",
        ]

        for t in tasks:
            status = t.get("status", "unknown")
            status_tag = f"[{status.replace('_', ' ').upper()}]"
            lines.append(f"#### {status_tag} {t.get('title')}")

            # Show verification result if present
            verification = t.get("verification")
            if verification:
                v_status = "✓ PASS" if verification["passed"] else "⚠ MARGINAL"
                lines.append(f"*Verification: {v_status} — {verification.get('reason', '')}*")

            res_snippet = t.get("result", "").strip()
            lines.append(res_snippet)
            lines.append("")

        if artifacts:
            lines.extend(["---", "### Mission Files"])
            lines.extend(f"- `{item.name}` ({item.state})" for item in artifacts)

        return "\n".join(lines)
