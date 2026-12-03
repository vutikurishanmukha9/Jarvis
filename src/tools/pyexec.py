import ast
import io
import json
import sys
from base64 import b64decode
from pathlib import Path
from typing import Any, List, Optional

from langchain_core.tools import tool

from ..tool_state import get_tool_state
from ._python_worker import MAX_CHART_BYTES, MAX_CHART_SIDE, MAX_CHARTS

MAX_OUTPUT_BYTES = 50_000
MAX_CODE_CHARACTERS = 200_000
EXECUTION_TIMEOUT_SECONDS = 30

# Modules blocked from exec() namespace to prevent escape
BLOCKED_MODULES = [
    "os",
    "subprocess",
    "shutil",
    "socket",
    "ctypes",
    "importlib",
    "pathlib",
    "signal",
    "multiprocessing",
    "http",
    "urllib",
    "ftplib",
    "smtplib",
    "webbrowser",
    "code",
    "codeop",
    "compile",
    "compileall",
    "tempfile",
    "glob",
    "fnmatch",
    "pickle",
    "shelve",
    "marshal",
    "pty",
    "commands",
    "sys",
    "builtins",
    "gc",
    "inspect",
    "posix",
    "nt",
]

DANGEROUS_ATTRIBUTES = {
    "__subclasses__",
    "__bases__",
    "__mro__",
    "__globals__",
    "__builtins__",
    "__code__",
    "__class__",
    "__reduce__",
    "__reduce_ex__",
}

DANGEROUS_CALL_NAMES = {
    "__import__",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "eval",
    "exec",
    "compile",
    "breakpoint",
    "exit",
    "quit",
    "input",
    "open",
}


def _validate_python_ast(code_str: str) -> Optional[str]:
    """Parse and inspect Python AST for security violations prior to execution."""
    try:
        tree = ast.parse(code_str)
    except SyntaxError as e:
        return f"Python Execution Error: SyntaxError: {str(e)}"

    for node in ast.walk(tree):
        # 1. Check imports
        if isinstance(node, ast.Import):
            for alias in node.names:
                base_mod = alias.name.split(".")[0]
                if base_mod in BLOCKED_MODULES:
                    return f"Security Restriction: Import of '{alias.name}' is blocked."
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                base_mod = node.module.split(".")[0]
                if base_mod in BLOCKED_MODULES:
                    return f"Security Restriction: Import from '{node.module}' is blocked."

        # 2. Check direct calls to forbidden functions
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in DANGEROUS_CALL_NAMES:
                return f"Security Restriction: Call to '{node.func.id}()' is prohibited in controlled environment."

        # 3. Check access to dangerous dunder attributes
        elif isinstance(node, ast.Attribute):
            if node.attr in DANGEROUS_ATTRIBUTES:
                return f"Security Restriction: Access to attribute '{node.attr}' is prohibited."

    return None


def get_and_clear_figure_buffer() -> List[Any]:
    """Retrieve and clear figures for the current tool session."""
    figures = get_tool_state().figures
    captured = list(figures)
    figures.clear()
    return captured


def _execute_python(code: str) -> tuple[int, str]:
    from ..core.job_sandbox import run_sandboxed_python_code
    from ..execution_context import current_execution

    if current_execution().owner != "local":
        return 1, "Python execution is available only in a trusted local session."
    clean_code = code.strip()
    if clean_code.startswith("```python"):
        clean_code = clean_code[9:]
    elif clean_code.startswith("```"):
        clean_code = clean_code[3:]
    clean_code = clean_code.removesuffix("```").strip()

    if len(clean_code) > MAX_CODE_CHARACTERS:
        return 1, "Python Execution Error: Source exceeds the script size limit."
    ast_error = _validate_python_ast(clean_code)
    if ast_error:
        return 1, ast_error

    worker_path = Path(__file__).with_name("_python_worker.py").resolve()
    worker_code = (
        "from runpy import run_path\n"
        f"execute = run_path({str(worker_path)!r})['execute']\n"
        f"print(execute({clean_code!r}, {BLOCKED_MODULES!r}, {DANGEROUS_CALL_NAMES!r}, {MAX_OUTPUT_BYTES}))"
    )
    exit_code, stdout, stderr = run_sandboxed_python_code(
        worker_code,
        memory_limit_mb=1024 if sys.platform == "win32" else 2048,
        timeout_seconds=EXECUTION_TIMEOUT_SECONDS,
    )
    if exit_code == -1:
        return -1, f"Execution Timeout: Code did not complete within {EXECUTION_TIMEOUT_SECONDS} seconds."
    if exit_code:
        return exit_code, f"Python Execution Error: {stderr[:2000].strip() or 'Worker stopped without a result.'}"

    try:
        result = json.loads(stdout)
        if result["error"]:
            return 1, str(result["error"])[:2000]
        figures = [_decode_chart(chart) for chart in result["charts"][:MAX_CHARTS]]
        output = str(result["stdout"])[: MAX_OUTPUT_BYTES + 100]
        warnings = str(result["stderr"])[: MAX_OUTPUT_BYTES + 100]
    except (ValueError, OSError, KeyError, TypeError, AttributeError):
        return 1, "Python Execution Error: The worker returned an invalid result."

    get_tool_state().figures.extend(figures)
    parts = []
    if output:
        parts.append(f"[Output]:\n{output}")
    if warnings:
        parts.append(f"[Warnings/Stderr]:\n{warnings}")
    if not parts:
        parts.append("[Success: Code executed without textual output]")
    if figures:
        parts.append(f"[Chart Generated: {len(figures)} figure(s) rendered to user interface]")
    return 0, "\n\n".join(parts)


def _decode_chart(chart: str) -> Any:
    from matplotlib.figure import Figure
    from PIL import Image

    if len(chart) > 4 * ((MAX_CHART_BYTES + 2) // 3):
        raise ValueError("Chart exceeds the image size limit.")
    data = b64decode(chart, validate=True)
    with Image.open(io.BytesIO(data), formats=["PNG"]) as image:
        if max(image.size) > MAX_CHART_SIDE:
            raise ValueError("Chart dimensions exceed the image size limit.")
        figure = Figure(figsize=(image.width / 100, image.height / 100))
        axes = figure.add_axes((0, 0, 1, 1))
        axes.imshow(image.convert("RGBA"))
        axes.set_axis_off()
        return figure


@tool
def python_interpreter(code: str) -> str:
    """
    Run Python for calculations, pandas and NumPy analysis, and matplotlib charts.
    Use print() to show results. Scripts execute in a separate, time-limited process.
    """
    return _execute_python(code)[1]


@tool
def sandboxed_python_runner(code: str) -> str:
    """Run a Python script in the resource-limited worker and report its exit code."""
    exit_code, output = _execute_python(code)
    if exit_code:
        output = f"[Stderr/Errors]:\n{output}"
    return f"Sandboxed Execution (Exit Code {exit_code}):\n\n{output}"
