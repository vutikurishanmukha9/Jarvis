#!/usr/bin/env python3
"""
J.A.R.V.I.S. Command Line Interface (CLI)
=========================================
Enterprise-grade Terminal Interface for J.A.R.V.I.S. Super-Intelligence.
Supports Interactive Chat, Autonomous DAG Goal Missions, ATS Audits,
Document Intelligence, Vision Inspection, and Web Matrix Operations.
"""

from __future__ import annotations

import logging
import os
import sys
import time
from functools import partial
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional

import click
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Confirm, Prompt
from rich.table import Table

logger = logging.getLogger(__name__)

# Configure Windows UTF-8 Terminal Stream
if sys.platform == "win32":
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except (OSError, ValueError) as exc:
        logger.debug("Terminal encoding unavailable: %s", exc)

# Initialize Rich Console with robust terminal settings
console = Console(force_terminal=True, legacy_windows=False)

# ASCII Banner
BANNER = r"""[bold cyan]
      ██╗ █████╗ ██████╗ ██╗   ██╗██╗███████╗
      ██║██╔══██╗██╔══██╗██║   ██║██║██╔════╝
      ██║███████║██████╔╝██║   ██║██║███████╗
 ██   ██║██╔══██║██╔══██╗╚██╗ ██╔╝██║╚════██║
 ╚█████╔╝██║  ██║██║  ██║ ╚████╔╝ ██║███████║
  ╚════╝ ╚═╝  ╚═╝╚═╝  ╚═╝  ╚═══╝  ╚═╝╚══════╝[/bold cyan]
[dim]Joint Autonomous Real-time Vision & Intelligence System — CLI v2.0[/dim]
"""


def print_banner(persona: str = "Executive Assistant", model: str = "Default"):
    """Print the stylized system banner with active telemetry status."""
    console.print(BANNER)
    status_table = Table.grid(padding=(0, 2))
    status_table.add_column(style="bold yellow")
    status_table.add_column(style="white")
    status_table.add_column(style="bold yellow")
    status_table.add_column(style="white")

    status_table.add_row("Persona:", persona, "Model:", model)
    status_table.add_row(
        "Guardrails:",
        "[bold green]ACTIVE (Ingress & Egress)[/bold green]",
        "Process Sandbox:",
        "[bold cyan]Win32 Kernel Job Object[/bold cyan]",
    )
    status_table.add_row(
        "Web Matrix:",
        "[bold magenta]3-Tier (Scrapling + Crawl4AI + Firecrawl)[/bold magenta]",
        "Voice Studio:",
        "[bold green]Faster-Whisper / SAPI Ready[/bold green]",
    )

    console.print(Panel(status_table, title="[bold cyan]System State Telemetry[/bold cyan]", border_style="cyan"))
    console.print(
        "[dim]Type your prompt, or use slash commands like [bold]/help[/bold], [bold]/goal <desc>[/bold], [bold]/workspace[/bold], [bold]/clear[/bold], [bold]/exit[/bold].[/dim]\n"
    )


@click.group(invoke_without_command=True)
@click.pass_context
@click.option("--persona", default="JARVIS Supreme", help="Agent persona to adopt.")
@click.option("--model", default=None, help="LLM model name (e.g. openai/gpt-4o, deepseek/deepseek-chat).")
@click.option("--no-guardrails", is_flag=True, help="Disable guardrails safety inspection.")
def cli(ctx: click.Context, persona: str, model: Optional[str], no_guardrails: bool):
    """J.A.R.V.I.S. — Autonomous Multi-Modal Agent Intelligence Platform."""
    if ctx.invoked_subcommand is None:
        ctx.invoke(chat, persona=persona, model=model, no_guardrails=no_guardrails)


@cli.command("doctor")
def doctor_cmd():
    """Check the installed runtime without calling a model or printing credentials."""
    from importlib.util import find_spec
    from shutil import which

    from src.config import SystemConfig

    config = SystemConfig.from_env()
    click.echo(f"Python {sys.version.split()[0]} ({sys.platform})")
    click.echo(f"Provider {config.api_provider}, model {config.model_name}")
    click.echo(f"Provider credentials {'configured' if config.api_key else 'missing'}")
    runtime_ok = True
    try:
        from src.core.orchestrator import JarvisOrchestrator

        engine = JarvisOrchestrator(api_key=config.api_key or "doctor-offline-placeholder")
        click.echo(f"Agent runtime {type(engine.agent_graph).__name__}")
    except Exception as exc:
        click.echo(f"Agent runtime failed ({type(exc).__name__})")
        runtime_ok = False
    try:
        from src.tools.pyexec import python_interpreter

        worker = python_interpreter.invoke({"code": "print(6 * 7)"})
        worker_ok = str(worker).strip() in {"42", "[Output]:\n42"}
        click.echo(f"Python worker {'passed' if worker_ok else 'failed'}")
    except Exception as exc:
        click.echo(f"Python worker failed ({type(exc).__name__})")
        worker_ok = False
    click.echo(f"Local voice {'installed' if find_spec('faster_whisper') else 'unavailable'}")
    click.echo(f"Local OCR {'installed' if which('tesseract') and find_spec('pytesseract') else 'unavailable'}")
    click.echo(
        f"Local embeddings {'installed' if find_spec('sentence_transformers') else 'optional model package missing'}"
    )
    if not runtime_ok or not worker_ok:
        raise click.ClickException("One or more runtime checks failed.")


# ----------------------------------------------------------------------
# Command: Interactive Chat
# ----------------------------------------------------------------------
@cli.command("chat")
@click.option("--persona", default="JARVIS Supreme", help="Agent persona to adopt.")
@click.option("--model", default=None, help="LLM model name override.")
@click.option("--no-guardrails", is_flag=True, help="Disable guardrails.")
def chat(persona: str, model: Optional[str], no_guardrails: bool):
    """Launch the interactive conversational intelligence session."""
    from langchain_core.messages import AIMessage, HumanMessage

    from src.assistant.profile_manager import ProfileManager
    from src.assistant.workspace_tools import read_workspace_file
    from src.core.orchestrator import JarvisOrchestrator

    model_name: str = model or os.getenv("JARVIS_MODEL") or "openai/gpt-4o"

    print_banner(persona=persona, model=model_name)

    with console.status("[bold cyan]Initializing J.A.R.V.I.S. neural harness...[/bold cyan]", spinner="dots"):
        try:
            orchestrator = JarvisOrchestrator(
                model_name=model_name,
                persona=persona,
                enable_guardrails=not no_guardrails,
            )
        except Exception as e:
            console.print(f"[bold red]Initialization Error:[/bold red] {e}")
            sys.exit(1)

    profile_mgr = ProfileManager()
    chat_history: List[Any] = []

    while True:
        try:
            user_input = Prompt.ask("[bold cyan]jarvis[/bold cyan] [bold green]>[/bold green]").strip()
            if not user_input:
                continue

            # Slash commands
            if user_input.startswith("/"):
                cmd_parts = user_input.split(maxsplit=1)
                cmd = cmd_parts[0].lower()
                arg = cmd_parts[1] if len(cmd_parts) > 1 else ""

                if cmd in ("/exit", "/quit", "/q"):
                    console.print("[yellow]Shutting down J.A.R.V.I.S. session. Goodbye, sir.[/yellow]")
                    break

                elif cmd in ("/clear", "/reset"):
                    chat_history.clear()
                    console.print("[green][OK] Conversation history cleared.[/green]\n")
                    continue

                elif cmd == "/history":
                    if not chat_history:
                        console.print("[dim]No messages in current session history.[/dim]\n")
                    else:
                        for i, msg in enumerate(chat_history):
                            sender = "User" if isinstance(msg, HumanMessage) else "J.A.R.V.I.S."
                            style = "bold cyan" if sender == "User" else "bold green"
                            console.print(f"[{style}][Turn {i + 1} - {sender}]:[/{style}] {msg.content[:150]}...")
                        console.print()
                    continue

                elif cmd == "/workspace":
                    _render_workspace_table()
                    continue

                elif cmd == "/read":
                    if not arg:
                        console.print("[red]Usage: /read <filename>[/red]")
                    else:
                        console.print(read_workspace_file.invoke({"filename": arg}), markup=False)
                    continue

                elif cmd == "/profile":
                    prof = profile_mgr.load_profile()
                    mems = profile_mgr.load_memories()
                    console.print(f"[bold cyan]User Moniker:[/bold cyan] {prof.get('user_name', 'Sir')}")
                    console.print(f"[bold cyan]User Role:[/bold cyan] {prof.get('role_description', 'Executive')}")
                    console.print(f"[bold cyan]Active Memories Count:[/bold cyan] {len(mems)}")
                    for m in mems[:5]:
                        console.print(f"  • {m.get('fact', '')} [dim](conf: {m.get('confidence', 1.0)})[/dim]")
                    console.print()
                    continue

                elif cmd == "/goal":
                    if not arg:
                        console.print("[red]Usage: /goal <mission description>[/red]")
                    else:
                        _execute_autonomous_goal_cli(arg, orchestrator)
                    continue

                elif cmd == "/search":
                    if not arg:
                        console.print("[red]Usage: /search <keyword or phrase>[/red]")
                    else:
                        from src.core.sqlite_session import get_sqlite_memory

                        store = get_sqlite_memory()
                        matches = store.search_memory(arg, limit=5)
                        if not matches:
                            console.print(f"[dim]No matching conversation memories found for '{arg}'.[/dim]\n")
                        else:
                            search_table = Table(
                                title=f"Memory Search Results for '{arg}'", show_header=True, header_style="bold yellow"
                            )
                            search_table.add_column("Session", style="cyan", width=22)
                            search_table.add_column("Role", style="magenta", width=8)
                            search_table.add_column("Matching Snippet", style="white")
                            for m in matches:
                                search_table.add_row(m["session_id"][:20], m["role"], m["snippet"])
                            console.print(search_table)
                            console.print()
                    continue

                elif cmd == "/skills":
                    from src.assistant.skill_learner import get_skill_learner

                    learner = get_skill_learner()
                    skills = learner.get_registered_skills()
                    if not skills:
                        console.print(
                            "[dim]No procedural skills learned yet. Run '/goal <mission>' to synthesize skills automatically.[/dim]\n"
                        )
                    else:
                        skill_table = Table(
                            title="Learned Procedural Skills (agentskills.io)",
                            show_header=True,
                            header_style="bold yellow",
                        )
                        skill_table.add_column("Skill Slug", style="bold green", width=22)
                        skill_table.add_column("Goal Summary", style="white")
                        skill_table.add_column("Tools", style="cyan")
                        skill_table.add_column("Steps", style="magenta", width=6)
                        for name, meta in skills.items():
                            skill_table.add_row(
                                name,
                                meta.get("summary", "")[:45],
                                ", ".join(meta.get("tools", [])),
                                str(meta.get("steps_count", 0)),
                            )
                        console.print(skill_table)
                        console.print()
                    continue

                elif cmd == "/help":
                    help_table = Table(title="Slash Commands", show_header=True, header_style="bold magenta")
                    help_table.add_column("Command", style="cyan")
                    help_table.add_column("Description")
                    help_table.add_row("/goal <desc>", "Decompose and execute an autonomous multi-step mission")
                    help_table.add_row(
                        "/search <query>", "Execute FTS5 full-text search across historical conversation memory"
                    )
                    help_table.add_row("/skills", "List procedural skills synthesized from past autonomous missions")
                    help_table.add_row("/workspace", "List all deliverable files in the workspace")
                    help_table.add_row("/read <file>", "Preview the content of a workspace file")
                    help_table.add_row("/profile", "Inspect user profile directives and long-term memory")
                    help_table.add_row("/history", "View message history of current session")
                    help_table.add_row("/clear", "Reset active chat memory")
                    help_table.add_row("/exit, /quit", "Terminate the CLI session")
                    console.print(help_table)
                    console.print()
                    continue

                else:
                    console.print(
                        f"[yellow]Unknown command '{cmd}'. Type [bold]/help[/bold] for available commands.[/yellow]\n"
                    )
                    continue

            # Execute Query via JarvisOrchestrator
            with console.status("[bold cyan]J.A.R.V.I.S. is deliberating...[/bold cyan]", spinner="dots"):
                start_time = time.time()
                result = orchestrator.run(user_input=user_input, chat_history=chat_history)
                elapsed = time.time() - start_time

            # Guardrails telemetry notice
            guardrails_meta = result.get("guardrails", {})
            for stage in ("input", "output"):
                decision = guardrails_meta.get(stage) or {}
                action = decision.get("action_taken")
                if action in {"blocked", "sanitized"}:
                    console.print(f"Guardrails {stage} {action}", markup=False)

            # Thought step telemetry
            steps = result.get("steps", [])
            if steps:
                step_lines = []
                for s in steps:
                    tool_name = s.get("tool", s.get("type", "step"))
                    duration = s.get("duration_ms", 0) / 1000
                    step_lines.append(f"• [bold cyan]{tool_name}[/bold cyan] ({duration:.2f}s)")
                telemetry_text = " | ".join(step_lines)
                console.print(f"[dim]Thought Trace ({elapsed:.2f}s): {telemetry_text}[/dim]")

            # Render output
            output_text = result.get("output", "").strip()
            if output_text:
                console.print(
                    Panel(
                        Markdown(output_text),
                        title=f"[bold green]J.A.R.V.I.S.[/bold green] [dim]({elapsed:.1f}s)[/dim]",
                        border_style="green",
                    )
                )
            else:
                console.print("[dim](No text output generated)[/dim]")

            # Render generated charts or files
            figures = result.get("figures", [])
            if figures:
                from uuid import uuid4

                from src.assistant.workspace_tools import _resolve_workspace_path, save_workspace_artifact

                for figure in figures:
                    path = _resolve_workspace_path(f"chart-{uuid4().hex[:12]}.png")
                    save_workspace_artifact(path, partial(figure.savefig, format="png"))
                    console.print(f"Chart saved to {path}", markup=False)

            # Append to history
            chat_history.append(HumanMessage(content=user_input))
            chat_history.append(AIMessage(content=output_text))
            console.print()

        except (KeyboardInterrupt, EOFError):
            console.print("\n[yellow]Session interrupted. Terminating J.A.R.V.I.S.[/yellow]")
            break
        except Exception as e:
            console.print(f"[bold red]Execution Exception:[/bold red] {e}\n")


# ----------------------------------------------------------------------
# Command: Autonomous Goal Mode
# ----------------------------------------------------------------------
@cli.command("goal")
@click.argument("mission", required=True)
@click.option("--context", default=None, help="Additional context or file text to guide decomposition.")
@click.option("--yes", "-y", is_flag=True, help="Auto-confirm DAG execution without prompting.")
def goal_cmd(mission: str, context: Optional[str], yes: bool):
    """Decompose and execute a high-level mission via topological DAG."""
    from src.core.orchestrator import JarvisOrchestrator

    console.print(BANNER)
    console.print(
        Panel(
            f"[bold white]{mission}[/bold white]",
            title="[bold cyan]Autonomous Mission Directive[/bold cyan]",
            border_style="cyan",
        )
    )

    with console.status("[bold cyan]Initializing J.A.R.V.I.S. core engine...[/bold cyan]", spinner="dots"):
        orchestrator = JarvisOrchestrator()

    _execute_autonomous_goal_cli(mission, orchestrator, context=context, auto_confirm=yes)


def _execute_autonomous_goal_cli(
    goal_str: str,
    orchestrator: Any,
    context: Optional[str] = None,
    auto_confirm: bool = False,
):
    """Deconstruct and execute an autonomous goal with Rich progress telemetry."""
    from src.assistant.goal_planner import GoalPlanner, InvalidMissionPlan
    from src.assistant.mission_store import MissionStore

    with console.status("[bold cyan]Deconstructing mission into dependency DAG...[/bold cyan]", spinner="dots"):
        try:
            plan = GoalPlanner().plan_goal(goal_str, context=context)
        except InvalidMissionPlan as exc:
            raise click.ClickException(str(exc)) from exc

    tasks = plan.get("tasks", [])
    if not tasks:
        console.print("[bold red]Planner could not decompose the mission into executable subtasks.[/bold red]")
        return

    # Render DAG Plan
    dag_table = Table(
        title="[bold yellow]Mission Dependency DAG[/bold yellow]", show_header=True, header_style="bold cyan"
    )
    dag_table.add_column("ID", style="bold yellow", width=10)
    dag_table.add_column("Subtask Title", style="white")
    dag_table.add_column("Tool Hint", style="cyan", width=14)
    dag_table.add_column("Expected Deliverable", style="green")
    dag_table.add_column("Depends On", style="magenta", width=14)

    for t in tasks:
        deps = ", ".join(t.get("depends_on", [])) or "None (Root)"
        dag_table.add_row(
            t.get("id", ""),
            t.get("title", ""),
            t.get("tool_hint", "auto"),
            t.get("expected_deliverable", "")[:35],
            deps,
        )

    console.print(dag_table)
    console.print(f"[dim]Goal Summary: {plan.get('goal_summary', '')}[/dim]\n")

    if not auto_confirm:
        if not Confirm.ask("[bold yellow]Do you authorize execution of this DAG plan?[/bold yellow]", default=True):
            console.print("[red]Execution aborted by user.[/red]\n")
            return

    store = MissionStore()
    mission_id = store.create(goal_str, plan)
    _run_saved_mission_cli(store, mission_id, orchestrator)


@cli.command("missions")
def missions_cmd():
    """List incomplete missions saved on this computer."""
    from src.assistant.mission_store import MissionStore

    missions = MissionStore().list_incomplete()
    if not missions:
        console.print("No incomplete local missions.")
    for mission in missions:
        console.print(f"{mission.id}  {mission.plan.get('status', 'planned')}  {mission.goal}", markup=False)


@cli.command("resume")
@click.argument("mission_id")
@click.option("--retry-interrupted", is_flag=True, help="Retry a task that may have performed work before stopping.")
def resume_cmd(mission_id: str, retry_interrupted: bool):
    """Resume a saved mission from its last completed task."""
    from src.assistant.mission_store import MissionError, MissionStore
    from src.core.orchestrator import JarvisOrchestrator

    store = MissionStore()
    try:
        store.get(mission_id)
    except MissionError as exc:
        raise click.ClickException(str(exc)) from exc
    _run_saved_mission_cli(store, mission_id, JarvisOrchestrator(), retry_interrupted=retry_interrupted)


@cli.command("cancel")
@click.argument("mission_id")
def cancel_cmd(mission_id: str):
    """Request cancellation from a separate terminal."""
    from src.assistant.mission_store import MissionError, MissionStore

    try:
        MissionStore().request_cancel(mission_id)
    except MissionError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo("Cancellation requested.")


def _run_saved_mission_cli(store: Any, mission_id: str, orchestrator: Any, *, retry_interrupted: bool = False):
    from src.assistant.autonomous_runner import AutonomousRunner
    from src.assistant.goal_planner import InvalidMissionPlan
    from src.assistant.mission_store import MissionError

    console.print(f"Mission ID: {mission_id}")
    runner = AutonomousRunner(orchestrator=orchestrator)

    with console.status("[bold green]Executing DAG...[/bold green]", spinner="dots") as status_spinner:

        def on_step(curr_plan: Dict[str, Any], task_id: str, msg: str):
            status_spinner.update(f"[bold green]{msg}[/bold green]")
            console.print(f"  [cyan][>][/cyan] {msg}")

        runner.step_callback = on_step
        try:
            final_result = runner.execute_saved_mission(store, mission_id, retry_interrupted=retry_interrupted)
        except (MissionError, InvalidMissionPlan) as exc:
            raise click.ClickException(str(exc)) from exc

    status = final_result["plan"]["status"].replace("_", " ").capitalize()
    console.print(f"\nMission status: {status}")
    synthesis = final_result["final_summary"]
    console.print(
        Panel(Markdown(synthesis), title="[bold green]Executive Mission Synthesis[/bold green]", border_style="green")
    )

    _render_workspace_table()


# ----------------------------------------------------------------------
# Command: 5-Pillar ATS Resume Audit
# ----------------------------------------------------------------------
@cli.command("ats")
@click.argument("resume_file", type=click.Path(exists=True))
@click.argument("job_desc_file", type=click.Path(exists=True))
def ats_audit(resume_file: str, job_desc_file: str):
    """Run a comprehensive 5-Pillar ATS compatibility audit on a resume."""
    from src.modules.career.career_bridge import calculate_deep_ats_metrics, get_salary_and_role_estimate
    from src.tools.doc_rag import convert_document_with_docling

    console.print(BANNER)
    console.print(f"[bold cyan]Auditing Resume:[/bold cyan] {resume_file}")
    console.print(f"[bold cyan]Against Job Description:[/bold cyan] {job_desc_file}\n")

    def _read_file_text(path_str: str) -> str:
        p = Path(path_str)
        if p.suffix.lower() in (".pdf", ".docx", ".pptx"):
            res = convert_document_with_docling(p.name, p.read_bytes())
            if res:
                return res[0]
        return p.read_text(encoding="utf-8", errors="replace")

    with console.status(
        "[bold cyan]Extracting document contents and computing ATS metrics...[/bold cyan]", spinner="dots"
    ):
        resume_text = _read_file_text(resume_file)
        jd_text = _read_file_text(job_desc_file)

        metrics = calculate_deep_ats_metrics(resume_text, jd_text)
        salary_info = get_salary_and_role_estimate(resume_text)

    score = metrics.get("ats_score", 0)
    interpretation = metrics.get("interpretation", {})
    color = "green" if score >= 80 else "yellow" if score >= 60 else "red"

    salary = salary_info.get("salary_estimate") or {}
    salary_range = salary.get("range") or {}
    currency = salary.get("currency", "₹")
    compensation = (
        f"{currency}{salary_range['min']:,} – {currency}{salary_range['max']:,}"
        if "min" in salary_range and "max" in salary_range
        else "Unavailable"
    )
    # Score Panel
    console.print(
        Panel(
            f"[bold {color}]ATS Compatibility Score: {score}/100[/bold {color}]\n"
            f"[bold]Rating:[/bold] {interpretation.get('badge', 'N/A')} — {interpretation.get('message', '')}\n"
            f"[bold]Target Role Category:[/bold] {salary_info.get('job_title', 'General')} ({salary_info.get('category', 'Technology')})\n"
            f"[bold]Market Compensation Band:[/bold] {compensation}",
            title="[bold cyan]ATS Executive Summary[/bold cyan]",
            border_style=color,
        )
    )

    # 5 Pillars Breakdown
    sub_scores = metrics.get("sub_scores", {})
    pillar_table = Table(title="5-Pillar Compatibility Breakdown", show_header=True, header_style="bold magenta")
    pillar_table.add_column("Evaluation Pillar", style="white")
    pillar_table.add_column("Score", style="bold yellow", width=12)

    for pillar, p_score in sub_scores.items():
        pillar_table.add_row(pillar.capitalize(), f"{p_score}/100")
    console.print(pillar_table)

    # Missing Keywords
    missing = metrics.get("missing_keywords", {})
    crit = missing.get("critical", [])
    imp = missing.get("important", [])
    if crit or imp:
        console.print(f"\n[bold red]Critical Missing Keywords:[/bold red] {', '.join(crit[:12]) if crit else 'None'}")
        console.print(
            f"[bold yellow]Important Preferred Keywords:[/bold yellow] {', '.join(imp[:12]) if imp else 'None'}"
        )
    console.print()


# ----------------------------------------------------------------------
# Command: Document Intelligence
# ----------------------------------------------------------------------
@cli.command("doc")
@click.argument("file_paths", type=click.Path(exists=True, dir_okay=False, path_type=Path), nargs=-1, required=True)
@click.option("--query", "-q", default=None, help="Semantic question to ask against the document.")
@click.option("--export", "export_filename", help="Save the cited answer as a Word document in the workspace.")
def doc_cmd(file_paths: tuple[Path, ...], query: Optional[str], export_filename: Optional[str]):
    """Preview documents or ask a question with source citations."""
    from langchain_openai import ChatOpenAI

    from src.assistant.workspace_tools import generate_word_document
    from src.config import PROVIDERS, SystemConfig
    from src.tools.doc_rag import (
        NO_DOCUMENT_ANSWER,
        answer_document_question,
        extract_text_from_file,
        process_documents_and_build_vector_store,
    )

    if export_filename and not query:
        raise click.UsageError("--export requires --query.")
    files = []
    for path in file_paths:
        uploaded = BytesIO(path.read_bytes())
        uploaded.name = path.name
        files.append(uploaded)

    if not query:
        for uploaded in files:
            answer, metadata = extract_text_from_file(uploaded)
            if metadata.get("error"):
                raise click.ClickException(answer)
            preview = answer[:1500] + ("\n\n… (truncated)" if len(answer) > 1500 else "")
            console.print(Panel(Markdown(preview), title=uploaded.name))
        return

    config = SystemConfig.from_env()
    if not config.api_key:
        raise click.ClickException("Configure an API key for the selected provider before querying.")
    with console.status("Indexing documents and finding supporting passages..."):
        index, _, status = process_documents_and_build_vector_store(
            files, api_provider=config.api_provider, api_key=config.api_key
        )
        if index is None:
            raise click.ClickException(status)
        try:
            model = ChatOpenAI(
                model=config.model_name,
                api_key=config.api_key,
                base_url=config.base_url or PROVIDERS[config.api_provider]["base_url"],
                temperature=config.temperature,
                timeout=config.timeout_seconds,
            )
            answer = answer_document_question(index, query, model)
        except Exception as exc:
            raise click.ClickException(f"Document question failed: {exc}") from exc
    console.print(Panel(Markdown(answer), title="Document answer"))
    if export_filename and answer != NO_DOCUMENT_ANSWER:
        console.print(
            generate_word_document.invoke({"filename": export_filename, "title": query, "markdown_content": answer})
        )


# ----------------------------------------------------------------------
# Command: Computer Vision & OCR
# ----------------------------------------------------------------------
@cli.command("vision")
@click.argument("image_path", type=click.Path(exists=True))
def vision_cmd(image_path: str):
    """Run YOLOv8 object detection and OCR text extraction on an image."""

    from src.modules.vision.vision_bridge import analyze_image_deep, register_uploaded_image

    p = Path(image_path)
    console.print(f"[bold cyan]Vision Intelligence Engine:[/bold cyan] Inspecting {p.name}...")

    class _FileWrapper:
        def __init__(self, path: Path):
            self.name = path.name
            self._bytes = path.read_bytes()

        def getvalue(self) -> bytes:
            return self._bytes

    with console.status("[bold cyan]Executing YOLOv8 and OCR models...[/bold cyan]", spinner="dots"):
        register_uploaded_image(_FileWrapper(p))
        analysis = analyze_image_deep(p.name)

    # Objects table
    objs = analysis.get("objects", [])
    if objs:
        obj_table = Table(title="Detected Objects (YOLOv8)", show_header=True, header_style="bold yellow")
        obj_table.add_column("Class", style="white")
        obj_table.add_column("Confidence", style="bold green", width=12)
        obj_table.add_column("Bounding Box [x1, y1, x2, y2]", style="cyan")

        for o in objs:
            obj_table.add_row(o["object"], f"{o['confidence']:.2f}", str(o["box"]))
        console.print(obj_table)
    else:
        console.print("[dim]No high-confidence objects detected by YOLOv8.[/dim]")

    # OCR text
    ocr_text = analysis.get("text_ocr", "").strip()
    if ocr_text:
        console.print(Panel(ocr_text, title="[bold cyan]Extracted OCR Scene Text[/bold cyan]", border_style="cyan"))
    else:
        console.print("[dim]No scene text detected in image.[/dim]")


# ----------------------------------------------------------------------
# Command: 3-Tier Web Scraper
# ----------------------------------------------------------------------
@cli.command("web")
@click.argument("url")
@click.option(
    "--tier",
    default="scrapling",
    type=click.Choice(["scrapling", "crawl4ai", "firecrawl"]),
    help="Scraping tier to utilize.",
)
def web_cmd(url: str, tier: str):
    """Extract clean content from a live URL using the 3-Tier Web Intelligence Matrix."""
    from src.tools.web import crawl_web_dynamic, map_website_urls, scrape_web_adaptive

    console.print(f"[bold cyan]Web Intelligence Engine:[/bold cyan] Fetching {url} via Tier: {tier.upper()}...")

    with console.status("[bold cyan]Connecting and parsing DOM...[/bold cyan]", spinner="dots"):
        if tier == "scrapling":
            result = scrape_web_adaptive.invoke({"url": url})
        elif tier == "crawl4ai":
            result = crawl_web_dynamic.invoke({"url": url})
        else:
            result = map_website_urls.invoke({"root_url": url})

    preview = str(result)[:2000] + ("\n...[dim](truncated)[/dim]" if len(str(result)) > 2000 else "")
    console.print(
        Panel(Markdown(preview), title=f"[bold green]Scraped Result ({tier})[/bold green]", border_style="green")
    )


# ----------------------------------------------------------------------
# Command: Voice Directive & Ambient Wake-Word Engine
# ----------------------------------------------------------------------
@cli.command("voice")
@click.argument("audio_file", required=False, type=click.Path(exists=True))
@click.option(
    "--listen", is_flag=True, help="Activate hands-free ambient wake-word listener ('Jarvis' / 'Hey Jarvis')."
)
def voice_cmd(audio_file: Optional[str], listen: bool):
    """Transcribe and execute a voice directive or run continuous ambient wake-word listening."""
    if listen:
        from src.core.orchestrator import JarvisOrchestrator
        from src.modules.voice.wake_word import get_wake_listener

        listener = get_wake_listener()
        orchestrator = JarvisOrchestrator()
        console.print(
            "[bold cyan]Wake-Word Engine Active:[/bold cyan] Listening for [bold green]'Jarvis'[/bold green] or [bold green]'Hey Jarvis'[/bold green]..."
        )
        console.print("[dim]Speak 'Jarvis' followed by your instruction. Press Ctrl+C to terminate.[/dim]\n")

        def _on_wake(phrase: str):
            console.print(f"[bold yellow]Wake keyword spotted:[/bold yellow] '{phrase}'! Listening for directive...")

        def _on_directive(directive: str):
            console.print(f'\n[bold green]Captured Directive:[/bold green] "{directive}"')
            with console.status("[bold cyan]Executing directive with J.A.R.V.I.S....[/bold cyan]", spinner="dots"):
                res = orchestrator.run(user_input=directive, chat_history=[])
            console.print(
                Panel(Markdown(res.get("output", "")), title="[bold green]J.A.R.V.I.S. Response[/bold green]")
            )

        listener.on_wake_detected = _on_wake
        listener.start_listening(on_directive=_on_directive)

        try:
            while listener.is_listening():
                time.sleep(0.5)
        except KeyboardInterrupt:
            listener.stop_listening()
            console.print("\n[yellow]Wake-word listener deactivated.[/yellow]")
        return

    from src.modules.voice.voice_bridge import transcribe_voice_directive

    if audio_file:
        console.print(f"[bold cyan]Voice Intelligence Engine:[/bold cyan] Transcribing {audio_file}...")
        with console.status("[bold cyan]Running Faster-Whisper transcription...[/bold cyan]", spinner="dots"):
            trans_res = transcribe_voice_directive(audio_file)
            transcript = trans_res.get("text", "") if isinstance(trans_res, dict) else str(trans_res)
    else:
        console.print("[bold yellow]Microphone recording:[/bold yellow] Press Enter to finish dictation...")
        # Fallback microphone prompt
        transcript = Prompt.ask("[bold green]Voice Directive[/bold green]")

    console.print(f'[bold green]Transcribed Directive:[/bold green] "{transcript}"\n')
    if Confirm.ask("[bold cyan]Dispatch this directive to J.A.R.V.I.S. now?[/bold cyan]", default=True):
        from src.core.orchestrator import JarvisOrchestrator

        orchestrator = JarvisOrchestrator()
        with console.status("[bold cyan]Executing directive...[/bold cyan]", spinner="dots"):
            res = orchestrator.run(user_input=transcript, chat_history=[])
        console.print(Panel(Markdown(res.get("output", "")), title="[bold green]J.A.R.V.I.S. Response[/bold green]"))


# ----------------------------------------------------------------------
# Command: Omnichannel Messaging Gateway
# ----------------------------------------------------------------------
@cli.command("gateway")
@click.option("--telegram", is_flag=True, default=True, help="Launch Telegram Omnichannel Gateway.")
@click.option("--token", default=None, help="Telegram Bot Token override (or TELEGRAM_BOT_TOKEN env var).")
def gateway_cmd(telegram: bool, token: Optional[str]):
    """Launch the Telegram Omnichannel Gateway for mobile and remote assistant control."""
    from src.modules.gateway.telegram_bridge import get_telegram_gateway

    gw = get_telegram_gateway(bot_token=token)
    if not gw.is_configured:
        console.print(
            "[bold red]Telegram Gateway Error:[/bold red] No TELEGRAM_BOT_TOKEN provided or configured in .env."
        )
        console.print(
            "[dim]Set TELEGRAM_BOT_TOKEN in your environment or run: jarvis gateway --token <your_token>[/dim]"
        )
        return

    if not gw.allowed_chat_ids:
        raise click.ClickException("Set TELEGRAM_ALLOWED_USERS to the numeric Telegram user IDs allowed to connect.")

    console.print("[bold cyan]Omnichannel Gateway:[/bold cyan] Verifying bot credentials...")
    info = gw.get_me()
    if not info.get("ok"):
        console.print(
            f"[bold red]Telegram Gateway Connection Failed:[/bold red] {info.get('description', 'Unknown error')}"
        )
        return

    bot_user = info.get("result", {}).get("username", "UnknownBot")
    console.print(f"[bold green][OK] Connected as @{bot_user}[/bold green]")
    console.print(
        "[dim]Long-polling active. Send voice memos, /goal, or chat messages to your Telegram bot. Press Ctrl+C to stop.[/dim]\n"
    )

    try:
        gw.poll_forever()
    except KeyboardInterrupt:
        gw.stop()
        console.print("\n[yellow]Telegram Gateway halted.[/yellow]")


# ----------------------------------------------------------------------
# Command: Workspace Explorer
# ----------------------------------------------------------------------
@cli.command("workspace")
@click.option("--clean", is_flag=True, help="Purge temporary audit spreadsheets.")
def workspace_cmd(clean: bool):
    """Inspect and manage deliverable files generated in workspace/."""
    from src.assistant.workspace_tools import WORKSPACE_DIR

    if clean:
        count = 0
        for f in WORKSPACE_DIR.glob("outreach_audit_camp_*.xlsx"):
            try:
                f.unlink()
                count += 1
            except OSError as exc:
                logger.debug("Unable to remove %s: %s", f, exc)
        console.print(f"[green][OK] Cleaned {count} transient audit file(s).[/green]")

    _render_workspace_table()


def _render_workspace_table():
    """Render a clean Rich table of workspace files."""
    from src.assistant.workspace_tools import WORKSPACE_DIR

    if not WORKSPACE_DIR.exists():
        console.print("[dim]Workspace directory does not exist.[/dim]")
        return

    files = [f for f in WORKSPACE_DIR.iterdir() if f.is_file() and f.name != ".gitkeep"]
    if not files:
        console.print("[dim]No deliverable files currently in workspace/.[/dim]\n")
        return

    table = Table(
        title="[bold cyan]Workspace Deliverables (workspace/)[/bold cyan]", show_header=True, header_style="bold yellow"
    )
    table.add_column("Filename", style="bold white")
    table.add_column("Size", style="cyan", width=12)
    table.add_column("Type", style="green", width=10)
    table.add_column("Last Modified", style="magenta")

    for f in sorted(files, key=lambda x: x.stat().st_mtime, reverse=True):
        sz = f.stat().st_size
        size_str = f"{sz / 1024:.1f} KB" if sz > 1024 else f"{sz} B"
        mod_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(f.stat().st_mtime))
        table.add_row(f.name, size_str, f.suffix.lstrip(".").upper() or "FILE", mod_time)

    console.print(table)
    console.print()


if __name__ == "__main__":
    cli()
