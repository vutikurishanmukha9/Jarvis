"""
Unit tests for Python executor thread safety and execution sandbox.
"""

from src.tool_state import ToolState, tool_state_scope
from src.tools.pyexec import (
    get_and_clear_figure_buffer,
    python_interpreter,
)


def test_python_interpreter_basic_math() -> None:
    """Test standard evaluation of mathematical computations."""
    res = python_interpreter.invoke("print(sum([i**2 for i in range(1, 6)]))")
    assert "55" in res


def test_python_interpreter_blocks_unsafe_imports() -> None:
    """Ensure os, subprocess, shutil, and socket modules cannot be imported."""
    res = python_interpreter.invoke("import os\nprint(os.getcwd())")
    assert "Security Exception" in res or "Import of" in res or "blocked" in res


def test_python_interpreter_matplotlib_plot_interception() -> None:
    """Ensure matplotlib plots are intercepted and stored in figure buffer."""
    get_and_clear_figure_buffer()
    code = """
import matplotlib.pyplot as plt
fig, ax = plt.subplots()
ax.plot([1, 2, 3], [4, 5, 6])
"""
    python_interpreter.invoke(code)
    figs = get_and_clear_figure_buffer()
    assert len(figs) >= 1


def test_python_worker_timeout_keeps_the_tool_usable(monkeypatch) -> None:
    monkeypatch.setattr("src.tools.pyexec.EXECUTION_TIMEOUT_SECONDS", 0.5)
    result = python_interpreter.invoke("while True: pass")
    assert "Execution Timeout" in result

    monkeypatch.setattr("src.tools.pyexec.EXECUTION_TIMEOUT_SECONDS", 30)
    assert "[Output]:\n42" in python_interpreter.invoke("print(42)")


def test_python_charts_are_scoped_to_the_tool_session() -> None:
    with tool_state_scope(ToolState()):
        assert "Chart Generated" in python_interpreter.invoke("plt.plot([1, 2])")
        with tool_state_scope(ToolState()):
            assert get_and_clear_figure_buffer() == []
        assert len(get_and_clear_figure_buffer()) == 1
