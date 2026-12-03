"""
Workspace Management and Artifact Generation Tools for Auto-JARVIS.
Enables autonomous file operations (read, write, edit, list) and artifact creation (.xlsx, .docx, .md, .csv).
"""

import io
import json
import logging
import re
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import List

import pandas as pd
from langchain_core.tools import BaseTool, tool

from ..config import WORKSPACE_DIR
from ..execution_context import active_workspace, current_execution, remaining_timeout
from .profile_manager import ProfileManager

logger = logging.getLogger(__name__)


def _resolve_workspace_path(path_str: str) -> Path:
    """Resolve a relative path, strictly rejecting every attempt to leave ``WORKSPACE_DIR``."""
    remaining_timeout(60)
    if not isinstance(path_str, str) or not path_str.strip():
        raise ValueError("A non-empty workspace-relative path is required.")

    clean_path = path_str.strip()

    # Reject null bytes (common filesystem bypass technique)
    if "\x00" in clean_path:
        logger.warning(f"Path traversal security block: Null byte detected in path '{clean_path}'")
        raise ValueError("Null byte injection detected in path.")

    # Reject drive letters (C:, D:) and UNC network paths (\\server\share)
    if re.search(r"^[a-zA-Z]:", clean_path) or clean_path.startswith(("\\\\", "//")):
        logger.warning(f"Path traversal security block: Drive letter or UNC path detected in '{clean_path}'")
        raise ValueError("Drive letters and UNC network paths are not permitted in workspace.")

    # Reject suspicious multi-dot obfuscation (e.g., .../ or ..../)
    if re.search(r"\.{3,}", clean_path):
        logger.warning(f"Path traversal security block: Multi-dot sequence detected in '{clean_path}'")
        raise ValueError("Path must remain inside the workspace.")

    # Reject excessive path length
    if len(clean_path) > 255:
        raise ValueError("Path exceeds maximum permitted length (255 characters).")

    candidate = Path(clean_path)
    if candidate.is_absolute():
        logger.warning(f"Path traversal security block: Absolute path attempted '{clean_path}'")
        raise ValueError("Absolute paths are not allowed in the workspace.")

    workspace_resolved = active_workspace(WORKSPACE_DIR).resolve()
    target = (workspace_resolved / candidate).resolve()
    try:
        target.relative_to(workspace_resolved)
    except ValueError as exc:
        logger.warning(f"Path traversal security block: Path '{clean_path}' resolves outside workspace boundary.")
        raise ValueError("Path must remain inside the workspace.") from exc
    return target


def save_workspace_artifact(target: Path, write: Callable[[Path], object]) -> None:
    """Write a file atomically and associate it with its active mission step."""
    remaining_timeout(60)
    target.parent.mkdir(parents=True, exist_ok=True)
    record = current_execution().artifact
    if record is not None:
        record(target, "writing")
    with tempfile.NamedTemporaryFile(dir=target.parent, suffix=target.suffix, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        write(temporary)
        remaining_timeout(60)
        temporary.replace(target)
        if record is not None:
            record(target, "ready")
    finally:
        temporary.unlink(missing_ok=True)


@tool
def write_workspace_file(filename: str, content: str) -> str:
    """
    Creates or overwrites a file in the workspace sandbox.
    Supports .md, .txt, .py, .csv, .json, .html, etc.
    Use this tool whenever you need to produce a report, write a script, generate a dataset, or save notes on the user's behalf.
    """
    try:
        target = _resolve_workspace_path(filename)
        save_workspace_artifact(target, lambda temporary: temporary.write_text(content, encoding="utf-8"))
        size_bytes = len(content.encode("utf-8"))
        logger.info(f"Wrote workspace file: {target.name} ({size_bytes} bytes)")
        return f"Successfully created workspace file: '{target.name}' ({size_bytes} bytes) at {target}"
    except Exception as e:
        logger.error(f"Failed to write file {filename}: {str(e)}")
        return f"Error writing file '{filename}': {str(e)}"


@tool
def read_workspace_file(filename: str) -> str:
    """
    Reads the content of an existing file in the workspace sandbox.
    Use this to inspect files previously created or uploaded into the workspace.
    """
    try:
        target = _resolve_workspace_path(filename)
        if not target.exists():
            return f"File '{filename}' does not exist in workspace."
        with open(target, "r", encoding="utf-8") as f:
            content = f.read()
        return f"=== Content of '{target.name}' ({len(content)} chars) ===\n{content}"
    except Exception as e:
        return f"Error reading file '{filename}': {str(e)}"


@tool
def list_workspace_files(subdirectory: str = "") -> str:
    """
    Lists all files and directories currently inside the workspace.
    Use this tool to check existing deliverables, dataset files, or documents created for the user.
    """
    try:
        root = active_workspace(WORKSPACE_DIR).resolve()
        target_dir = _resolve_workspace_path(subdirectory) if subdirectory else root
        if not target_dir.exists():
            return "Workspace directory is currently empty."

        files = list(target_dir.rglob("*"))
        if not files:
            return "Workspace is empty. No files created yet."

        file_list = []
        for p in sorted(files):
            rel_path = p.relative_to(root)
            if p.is_file():
                size_kb = round(p.stat().st_size / 1024, 2)
                file_list.append(f"- [FILE] {rel_path} ({size_kb} KB)")
            elif p.is_dir():
                file_list.append(f"- [DIR]  {rel_path}/")

        return "=== Workspace Files ===\n" + "\n".join(file_list)
    except Exception as e:
        return f"Error listing workspace: {str(e)}"


@tool
def generate_excel_spreadsheet(filename: str, json_table_data: str, sheet_name: str = "Data") -> str:
    """
    Generates a structured Microsoft Excel (.xlsx) spreadsheet in the workspace.
    `json_table_data` must be a JSON array of objects representing rows, e.g. '[{"Name": "A", "Revenue": 100}, {"Name": "B", "Revenue": 200}]'.
    Use this tool when the user asks to build financial models, data comparison tables, or structured spreadsheets.
    """
    try:
        if not filename.endswith(".xlsx"):
            filename += ".xlsx"
        target = _resolve_workspace_path(filename)
        records = json.loads(json_table_data)
        df = pd.DataFrame(records)
        save_workspace_artifact(target, lambda temporary: df.to_excel(temporary, index=False, sheet_name=sheet_name))

        return f"Successfully generated Excel spreadsheet: '{target.name}' with {len(df)} rows and {len(df.columns)} columns."
    except Exception as e:
        logger.error(f"Excel generation failed: {str(e)}")
        return f"Error generating Excel file: {str(e)}"


def render_word_document(title: str, markdown_content: str) -> bytes:
    """Render the workspace report format into a downloadable Word document."""
    from docx import Document

    document = Document()
    document.add_heading(title, level=0)
    for raw_line in markdown_content.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("### "):
            document.add_heading(line[4:], level=2)
        elif line.startswith("## "):
            document.add_heading(line[3:], level=1)
        elif line.startswith("# "):
            document.add_heading(line[2:], level=1)
        elif line.startswith(("- ", "* ")):
            document.add_paragraph(line[2:], style="List Bullet")
        elif re.match(r"^\d+[.\)]\s+", line):
            document.add_paragraph(re.sub(r"^\d+[.\)]\s+", "", line), style="List Number")
        else:
            document.add_paragraph(line)

    output = io.BytesIO()
    document.save(output)
    return output.getvalue()


@tool
def generate_word_document(filename: str, title: str, markdown_content: str) -> str:
    """
    Generates a formatted Microsoft Word (.docx) document in the workspace from Markdown text.
    Use this tool when the user asks for a formal report, whitepaper, project brief, or proposal.
    """
    try:
        if not filename.endswith(".docx"):
            filename += ".docx"
        target = _resolve_workspace_path(filename)
        try:
            data = render_word_document(title, markdown_content)
            save_workspace_artifact(target, lambda temporary: temporary.write_bytes(data))
            return f"Successfully generated Word Document: '{target.name}' at {target}"
        except ImportError:
            # Fallback to saving markdown if docx library is not available
            fallback_target = target.with_suffix(".md")
            save_workspace_artifact(
                fallback_target,
                lambda temporary: temporary.write_text(f"# {title}\n\n{markdown_content}", encoding="utf-8"),
            )
            return f"Saved document as Markdown '{fallback_target.name}' (python-docx not installed)."
    except Exception as e:
        logger.error(f"Word document generation failed: {str(e)}")
        return f"Error creating Word document: {str(e)}"


@tool
def save_personal_memory(fact: str, category: str = "preference") -> str:
    """
    Saves a persistent long-term memory fact about the user, their projects, or preferences.
    Use this tool whenever the user tells you to remember something for future tasks.
    """
    remaining_timeout(60)
    effect = current_execution().effect
    if effect is not None:
        effect()
    success = ProfileManager.add_memory(fact, category)
    if success:
        return f"Logged into persistent memory: '{fact}' [Category: {category}]"
    return "Failed to record memory entry."


def get_workspace_tools() -> List[BaseTool]:
    """Retrieve the full suite of workspace and assistant automation tools."""
    return [
        write_workspace_file,
        read_workspace_file,
        list_workspace_files,
        generate_excel_spreadsheet,
        generate_word_document,
        save_personal_memory,
    ]
