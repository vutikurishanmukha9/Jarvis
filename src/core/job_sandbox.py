"""
Windows Job Object Sandbox & Process Resource Governor for J.A.R.V.I.S.
Inspired by the Chromium Core Multiprocess Architecture (chromium-main).

Applies memory limits and an execution deadline on Windows and POSIX.
Windows Job Objects also restrict child-process creation.
"""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import sys
import sysconfig
import tempfile
import time
from contextlib import suppress
from pathlib import Path
from typing import Any, Optional, Tuple

from ..execution_context import ExecutionStopped, current_execution, remaining_timeout

logger = logging.getLogger(__name__)

# Win32 Constants for Job Objects
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
JOB_OBJECT_LIMIT_JOB_MEMORY = 0x00000200
JOB_OBJECT_LIMIT_ACTIVE_PROCESS = 0x00000008
JobObjectExtendedLimitInformation = 9

if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel32.CreateJobObjectW.argtypes = (wintypes.LPVOID, wintypes.LPCWSTR)
    _kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    _kernel32.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD)
    _kernel32.SetInformationJobObject.restype = wintypes.BOOL
    _kernel32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    _kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    _kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    _kernel32.CloseHandle.restype = wintypes.BOOL

    class IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]


class WindowsJobSandbox:
    """
    Manages a Windows Job Object instance to restrict memory and child processes.
    Replicates Chromium's renderer process isolation model.
    """

    def __init__(self, memory_limit_mb: int = 256, kill_on_close: bool = True) -> None:
        self.memory_limit_mb = memory_limit_mb
        self.memory_limit_bytes = memory_limit_mb * 1024 * 1024
        self.kill_on_close = kill_on_close
        self.job_handle: Optional[int] = None

        if sys.platform == "win32":
            self._init_windows_job()

    def _init_windows_job(self) -> None:
        """Initialize Windows kernel Job Object with extended limit info."""
        if sys.platform == "win32":
            try:
                handle = _kernel32.CreateJobObjectW(None, None)
                if not handle:
                    logger.warning("Failed to create Windows Job Object handle.")
                    return

                self.job_handle = handle

                info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
                flags = JOB_OBJECT_LIMIT_PROCESS_MEMORY | JOB_OBJECT_LIMIT_JOB_MEMORY | JOB_OBJECT_LIMIT_ACTIVE_PROCESS
                if self.kill_on_close:
                    flags |= JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE

                info.BasicLimitInformation.LimitFlags = flags
                info.BasicLimitInformation.ActiveProcessLimit = 1
                info.ProcessMemoryLimit = self.memory_limit_bytes
                info.JobMemoryLimit = self.memory_limit_bytes

                success = _kernel32.SetInformationJobObject(
                    self.job_handle,
                    JobObjectExtendedLimitInformation,
                    ctypes.byref(info),
                    ctypes.sizeof(info),
                )
                if not success:
                    logger.warning("SetInformationJobObject failed with error code %d", ctypes.get_last_error())
                    self.close()
                else:
                    logger.debug(
                        "Windows Job Object configured with %d MB memory limit and KillOnClose=%s.",
                        self.memory_limit_mb,
                        self.kill_on_close,
                    )
            except Exception as e:
                logger.warning("Error configuring Windows Job Object: %s", e)
                self.close()

    def assign_process(self, process: subprocess.Popen) -> bool:
        """Assign a running subprocess to the Job Object."""
        if sys.platform == "win32" and self.job_handle:
            try:
                res = _kernel32.AssignProcessToJobObject(self.job_handle, int(process._handle))  # type: ignore[attr-defined]
                if not res:
                    err = ctypes.get_last_error()
                    logger.warning("AssignProcessToJobObject failed for PID %d (error %d)", process.pid, err)
                    return False

                logger.debug("Successfully assigned PID %d to Windows Job Sandbox.", process.pid)
                return True
            except Exception as e:
                logger.warning("Failed to assign process to Job Object: %s", e)
                return False
        return False

    def close(self) -> None:
        """Close the job handle, automatically killing child processes if kill_on_close is set."""
        if sys.platform == "win32" and self.job_handle:
            try:
                _kernel32.CloseHandle(self.job_handle)
            except Exception as e:
                logger.debug("Error closing Job Object handle: %s", e)
            finally:
                self.job_handle = None

    def __enter__(self) -> WindowsJobSandbox:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


def run_sandboxed_python_code(
    code: str,
    memory_limit_mb: int = 256 if sys.platform == "win32" else 2048,
    timeout_seconds: float = 30.0,
    cwd: Optional[str] = None,
) -> Tuple[int, str, str]:
    """
    Execute Python code in a resource-limited subprocess with a reduced environment.

    Args:
        code: Python source code string.
        memory_limit_mb: Memory cap in megabytes, with a larger address space on POSIX.
        timeout_seconds: Hard execution deadline in seconds (default 30s).
        cwd: Optional working directory (defaults to a temporary directory).

    Returns:
        Tuple of (exit_code, stdout, stderr).
    """
    bootstrap = "import sys; sys.stdout.reconfigure(encoding='utf-8'); sys.stderr.reconfigure(encoding='utf-8'); "
    python_executable = sys.executable
    python_flags = ["-I", "-B"]
    if sys.platform == "win32" and sys.prefix != sys.base_prefix:
        # Attach the interpreter itself to the job before letting it read any script.
        python_executable = sys._base_executable  # type: ignore[attr-defined]
        python_flags.append("-S")
        package_paths = list(dict.fromkeys(sysconfig.get_path(key) for key in ("purelib", "platlib")))
        bootstrap += f"sys.path.extend({package_paths!r}); "
    if sys.platform != "win32":
        limit = memory_limit_mb * 1024 * 1024
        bootstrap += f"import resource; resource.setrlimit(resource.RLIMIT_AS, ({limit}, {limit})); "

    deadline = time.monotonic() + remaining_timeout(timeout_seconds)
    try:
        with tempfile.TemporaryDirectory(prefix="jarvis-python-") as scratch, WindowsJobSandbox(memory_limit_mb) as job:
            if sys.platform == "win32" and not job.job_handle:
                return 1, "", "Sandbox Execution Error: Unable to configure the Windows Job Object."
            env = {name: os.environ[name] for name in ("SYSTEMROOT", "WINDIR") if name in os.environ}
            env.update(
                HOME=scratch,
                USERPROFILE=scratch,
                TEMP=scratch,
                TMP=scratch,
                TMPDIR=scratch,
                MPLCONFIGDIR=scratch,
                OPENBLAS_NUM_THREADS="1",
                OMP_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
            )
            script_path = Path(scratch) / "worker.py"
            script_path.write_text(code, encoding="utf-8")
            authorized_bootstrap = (
                bootstrap
                + "\n"
                + (
                    "if sys.stdin.read(1) != '1': sys.exit(1)\n"
                    f"with open({str(script_path)!r}, encoding='utf-8') as script:\n"
                    "    exec(compile(script.read(), '<jarvis-worker>', 'exec'))"  # nosec B102
                )
            )
            # The fixed bootstrap releases the approved job only after isolation is attached.
            with subprocess.Popen(  # nosec B603
                [python_executable, *python_flags, "-c", authorized_bootstrap],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                cwd=Path(cwd) if cwd else scratch,
                env=env,
                start_new_session=sys.platform != "win32",
            ) as proc:
                if sys.platform == "win32" and not job.assign_process(proc):
                    with suppress(OSError):
                        proc.kill()
                    proc.communicate()
                    return 1, "", "Sandbox Execution Error: Unable to attach the worker to the Windows Job Object."
                try:
                    input_code: str | None = "1"
                    while True:
                        budget = deadline - time.monotonic()
                        if budget <= 0:
                            raise subprocess.TimeoutExpired(proc.args, timeout_seconds)
                        if current_execution().cancelled is not None:
                            budget = min(budget, 0.25)
                        try:
                            stdout, stderr = proc.communicate(input_code, timeout=remaining_timeout(budget))
                            break
                        except subprocess.TimeoutExpired:
                            input_code = None
                except (subprocess.TimeoutExpired, ExecutionStopped) as exc:
                    if sys.platform == "win32":
                        job.close()
                        with suppress(OSError):
                            proc.kill()
                    else:
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)  # type: ignore[attr-defined]
                        except ProcessLookupError:
                            pass
                    stdout, _ = proc.communicate()
                    if isinstance(exc, ExecutionStopped):
                        raise
                    return -1, stdout, f"Sandbox Timeout: Execution exceeded {timeout_seconds}s deadline."
                return proc.returncode, stdout, stderr
    except ExecutionStopped:
        raise
    except Exception as e:
        return 1, "", f"Sandbox Execution Error: {e}"
