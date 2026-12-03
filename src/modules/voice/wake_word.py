"""
Ambient Wake-Word & Continuous Acoustic Keyword Spotter for J.A.R.V.I.S.
Inspired by Hermes Agent wake-word listener (tools/wake_word.py).
Provides continuous hands-free keyword detection ("Jarvis", "Hey Jarvis")
using Windows Speech / acoustic spotter with seamless faster-whisper transcription.
"""

from __future__ import annotations

import logging
import os
import subprocess
import threading
import time
from contextlib import suppress
from pathlib import Path
from typing import Callable, Optional

logger = logging.getLogger(__name__)


class WakeWordListener:
    """Continuous ambient keyword spotter that listens for 'Jarvis' and executes speech directives."""

    def __init__(
        self,
        wake_phrase: str = "jarvis",
        on_wake_detected: Optional[Callable[[str], None]] = None,
        on_directive_captured: Optional[Callable[[str], None]] = None,
    ):
        self.wake_phrase = wake_phrase.lower()
        self.on_wake_detected = on_wake_detected
        self.on_directive_captured = on_directive_captured
        self._is_running = False
        self._thread: Optional[threading.Thread] = None
        self._process: Optional[subprocess.Popen[str]] = None
        self._dictation_process: Optional[subprocess.Popen[str]] = None
        self._process_lock = threading.Lock()

    def is_listening(self) -> bool:
        """Return whether ambient listening is currently active."""
        with self._process_lock:
            return self._is_running and self._thread is not None and self._thread.is_alive()

    def start(self) -> bool:
        """Start ambient wake-word listening in a background daemon thread."""
        with self._process_lock:
            if self._thread and self._thread.is_alive():
                return self._is_running
            self._is_running = True
            self._thread = threading.Thread(target=self._ambient_listen_loop, daemon=True, name="JarvisWakeWordThread")
            self._thread.start()
        logger.info("WakeWordListener started (keyword: '%s').", self.wake_phrase)
        return True

    def start_listening(self, on_directive: Optional[Callable[[str], None]] = None) -> bool:
        """Start listening, optionally registering the on_directive callback."""
        if on_directive is not None:
            self.on_directive_captured = on_directive
        return self.start()

    def stop(self) -> None:
        """Stop ambient listening."""
        with self._process_lock:
            self._is_running = False
            thread = self._thread
            for process in (self._process, self._dictation_process):
                if process is not None:
                    with suppress(OSError):
                        process.terminate()
        if thread and thread is not threading.current_thread():
            thread.join(timeout=2.0)
            with self._process_lock:
                if self._thread is thread and not thread.is_alive():
                    self._thread = None
        logger.info("WakeWordListener stopped.")

    def stop_listening(self) -> None:
        """Stop ambient listening (alias for stop)."""
        self.stop()

    def _ambient_listen_loop(self) -> None:
        """Acoustic monitoring loop."""
        logger.info("Listening for '%s'...", self.wake_phrase)

        # On Windows, we can use PowerShell System.Speech for zero-dependency keyword spotting
        if os.name == "nt":
            self._run_windows_sapi_listener()
        else:
            # Generic fallback mock listener for non-Windows or simulated environments
            while self._is_running:
                time.sleep(1.0)

    def _run_windows_sapi_listener(self) -> None:
        """Uses Windows SAPI speech recognition to spot wake phrase."""
        ps_script = """
Add-Type -AssemblyName System.Speech
$engine = New-Object System.Speech.Recognition.SpeechRecognitionEngine
$engine.SetInputToDefaultAudioDevice()
$grammar = New-Object System.Speech.Recognition.Choices
$phrase = $env:JARVIS_WAKE_PHRASE
$grammar.Add([string[]]@($phrase, "hey $phrase", "jarvis", "hey jarvis"))
$gb = New-Object System.Speech.Recognition.GrammarBuilder($grammar)
$g = New-Object System.Speech.Recognition.Grammar($gb)
$engine.LoadGrammar($g)

while ($true) {
    $result = $engine.Recognize([TimeSpan]::FromSeconds(3))
    if ($result -ne $null -and $result.Confidence -gt 0.6) {
        [Console]::WriteLine("WAKE:" + $result.Text)
    }
}
"""
        powershell = (
            Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe"
        )
        cmd = [str(powershell), "-NoProfile", "-NonInteractive", "-Command", ps_script]
        proc = None
        try:
            # The PowerShell source is fixed and the keyword is read as an environment value.
            proc = subprocess.Popen(  # nosec B603
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL,
                text=True,
                bufsize=1,
                env={**os.environ, "JARVIS_WAKE_PHRASE": self.wake_phrase},
            )
            with self._process_lock:
                self._process = proc
                if not self._is_running:
                    proc.terminate()

            while self._is_running and proc.poll() is None:
                line = proc.stdout.readline() if proc.stdout else ""
                if not line:
                    break

                line = line.strip()
                if line.startswith("WAKE:"):
                    detected = line.split(":", 1)[1].strip()
                    logger.info("Wake phrase recognized: '%s'", detected)

                    if self.on_wake_detected:
                        self.on_wake_detected(detected)

                    # Trigger listening for full directive
                    directive = self.capture_directive() if self._is_running else ""
                    if self._is_running and directive and self.on_directive_captured:
                        self.on_directive_captured(directive)

        except Exception as e:
            logger.debug("SAPI listener stopped: %s", e)
        finally:
            if proc is not None:
                with suppress(OSError):
                    if proc.poll() is None:
                        proc.kill()
                with suppress(OSError):
                    proc.wait()
                if proc.stdout is not None:
                    proc.stdout.close()
                with self._process_lock:
                    if self._process is proc:
                        self._process = None

    def capture_directive(self, duration_seconds: int = 5) -> str:
        """
        Record and transcribe the command following a wake-word trigger.
        Returns the transcribed text string.
        """
        logger.info("Capturing directive for %ds...", duration_seconds)
        # Windows voice recording via sound recording or audio stream
        if os.name != "nt":
            return ""
        duration_seconds = max(1, min(60, int(duration_seconds)))
        powershell = (
            Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe"
        )
        ps_record = """
Add-Type -AssemblyName System.Speech
$recognizer = New-Object System.Speech.Recognition.SpeechRecognitionEngine
$recognizer.SetInputToDefaultAudioDevice()
$grammar = New-Object System.Speech.Recognition.DictationGrammar
$recognizer.LoadGrammar($grammar)
$result = $recognizer.Recognize([TimeSpan]::FromSeconds([int]$env:JARVIS_DICTATION_SECONDS))
if ($result -ne $null) {
    [Console]::WriteLine($result.Text)
}
"""
        try:
            # The PowerShell source is fixed and reads only a bounded integer from the environment.
            with subprocess.Popen(  # nosec B603
                [str(powershell), "-NoProfile", "-NonInteractive", "-Command", ps_record],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL,
                text=True,
                env={**os.environ, "JARVIS_DICTATION_SECONDS": str(duration_seconds)},
            ) as process:
                try:
                    with self._process_lock:
                        if threading.current_thread() is self._thread and not self._is_running:
                            process.terminate()
                            return ""
                        self._dictation_process = process
                    stdout, _ = process.communicate(timeout=duration_seconds + 3)
                    text = stdout.strip() if process.returncode == 0 else ""
                except subprocess.TimeoutExpired:
                    with suppress(OSError):
                        process.kill()
                    process.communicate()
                    return ""
                finally:
                    with self._process_lock:
                        if self._dictation_process is process:
                            self._dictation_process = None
            if text:
                logger.info("Captured directive: '%s'", text)
                return text
        except Exception as e:
            logger.debug("Failed to record directive via SAPI: %s", e)

        return ""


_GLOBAL_WAKE_LISTENER: Optional[WakeWordListener] = None


def get_wake_listener() -> WakeWordListener:
    """Return the global WakeWordListener singleton."""
    global _GLOBAL_WAKE_LISTENER
    if _GLOBAL_WAKE_LISTENER is None:
        _GLOBAL_WAKE_LISTENER = WakeWordListener()
    return _GLOBAL_WAKE_LISTENER
