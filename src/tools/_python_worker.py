"""Numerical Python worker. It runs in the resource-limited child process."""

import ast
import builtins
import io
import json
import math
import os
import sys
from base64 import b64encode
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any

MAX_CHARTS = 8
MAX_CHART_BYTES = 1_000_000
MAX_CHART_SIDE = 2000


def _restrict_access() -> None:
    scratch = Path(os.environ["TEMP"]).resolve()
    readable = {Path(sys.base_prefix).resolve(), Path(sys.prefix).resolve(), scratch}
    readable.update(Path(entry).resolve() for entry in sys.path if entry and "site-packages" in Path(entry).parts)
    windows = os.getenv("WINDIR")
    if windows:
        readable.add((Path(windows) / "Fonts").resolve())

    def check_path(value: Any, write: bool) -> None:
        if not isinstance(value, (str, bytes, os.PathLike)):
            raise PermissionError("Direct file descriptors are unavailable in the Python worker.")
        path = Path(os.fsdecode(value)).resolve()
        if not any(path.is_relative_to(allowed) for allowed in ({scratch} if write else readable)):
            raise PermissionError(
                "File access is limited to the Python worker scratch directory and read-only runtime files."
            )

    def check(event: str, args: tuple[Any, ...]) -> None:
        if event.startswith(("socket.", "subprocess.", "ctypes.dlopen", "os.exec", "os.spawn")) or event in {
            "os.system",
            "os.fork",
            "os.startfile",
            "os.link",
            "os.symlink",
            "os.chdir",
        }:
            raise PermissionError("External access is unavailable in the Python worker.")
        if event == "open":
            check_path(args[0], bool(args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)))
        elif event in {"os.listdir", "os.scandir"}:
            check_path(args[0] or ".", False)
        elif event in {"os.remove", "os.mkdir", "os.rmdir", "os.chmod", "os.utime"}:
            check_path(args[0], True)
        elif event == "os.rename":
            check_path(args[0], True)
            check_path(args[1], True)

    sys.addaudithook(check)


class BoundedOutput(io.StringIO):
    def __init__(self, limit: int) -> None:
        super().__init__()
        self.limit = limit
        self.truncated = False

    def write(self, message: str) -> int:
        available = max(0, self.limit - self.tell())
        self.truncated |= len(message) > available
        super().write(message[:available])
        return len(message)

    def result(self) -> str:
        suffix = f"\n\n[Output truncated at {self.limit} characters]" if self.truncated else ""
        return self.getvalue().strip() + suffix


def execute(code: str, blocked_modules: list[str], blocked_calls: set[str], output_limit: int) -> str:
    def restricted_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.split(".")[0] in blocked_modules:
            raise ImportError(f"Import of '{name}' is blocked in the controlled execution environment.")
        return builtins.__import__(name, *args, **kwargs)

    safe_builtins = {name: value for name, value in vars(builtins).items() if name not in blocked_calls}
    safe_builtins["__import__"] = restricted_import
    namespace = {"__builtins__": safe_builtins, "math": math, "json": json}
    stdout = BoundedOutput(output_limit)
    stderr = BoundedOutput(output_limit)
    charts: list[str] = []
    error = ""
    with redirect_stdout(stdout), redirect_stderr(stderr):
        try:
            tree = ast.parse(code)
            names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
            packages: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    packages.update(item.name.split(".")[0] for item in node.names)
                if isinstance(node, ast.ImportFrom) and node.module:
                    packages.add(node.module.split(".")[0])
            requested = names | packages

            if requested & {"np", "numpy"}:
                try:
                    import numpy as np

                    namespace.update(np=np, numpy=np)
                except ImportError:
                    pass
            if requested & {"pd", "pandas"}:
                try:
                    import pandas as pd

                    namespace.update(pd=pd, pandas=pd)
                except ImportError:
                    pass
            pyplot = None
            if requested & {"plt", "matplotlib", "pylab", "seaborn"}:
                try:
                    import matplotlib

                    matplotlib.use("Agg")
                    import matplotlib.pyplot as plt

                    pyplot = plt
                    namespace.update(plt=pyplot, matplotlib=matplotlib)
                except ImportError:
                    pass
            if requested & {"px", "go", "plotly"}:
                try:
                    import plotly.express as px
                    import plotly.graph_objects as go

                    namespace.update(px=px, go=go)
                except ImportError:
                    pass

            _restrict_access()
            script = compile(tree, "<jarvis-script>", "exec")
            exec(script, namespace)  # nosec B102
            if pyplot is not None:
                for number in pyplot.get_fignums()[:MAX_CHARTS]:
                    figure = pyplot.figure(number)
                    width, height = figure.get_size_inches()
                    if not (0 < width <= MAX_CHART_SIDE and 0 < height <= MAX_CHART_SIDE):
                        continue
                    with io.BytesIO() as image:
                        figure.savefig(image, format="png", dpi=min(100, MAX_CHART_SIDE / max(width, height)))
                        if image.tell() <= MAX_CHART_BYTES:
                            charts.append(b64encode(image.getvalue()).decode("ascii"))
        except ImportError as exc:
            error = f"Security Restriction: {exc}"
        except Exception as exc:
            error = f"Python Execution Error: {type(exc).__name__}: {exc}"

    return json.dumps({"stdout": stdout.result(), "stderr": stderr.result(), "charts": charts, "error": error[:2000]})
