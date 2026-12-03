"""
Telegram Remote Gateway Bridge for J.A.R.V.I.S.
Enables smartphone remote control, voice memo processing, goal dispatching,
and deliverable file uploads via Telegram Bot API using httpx.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

from src.assistant.autonomous_runner import AutonomousRunner
from src.assistant.goal_planner import GoalPlanner
from src.assistant.mission_store import MissionStore
from src.assistant.workspace_tools import WORKSPACE_DIR
from src.core.orchestrator import JarvisOrchestrator
from src.execution_context import active_workspace, current_execution, execution_scope
from src.modules.voice.voice_bridge import transcribe_voice_directive

logger = logging.getLogger(__name__)


class _BotURLFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return "https://api.telegram.org/" not in record.getMessage()


_BOT_URL_FILTER = _BotURLFilter()


class TelegramGateway:
    """Manages Telegram Bot polling, inbound dispatching, and file delivery for J.A.R.V.I.S."""

    def __init__(
        self,
        bot_token: Optional[str] = None,
        orchestrator: Optional[JarvisOrchestrator] = None,
        allowed_chat_ids: Optional[List[int]] = None,
    ):
        if bot_token is not None:
            self.bot_token = bot_token.strip()
        else:
            self.bot_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
        self._orchestrator = orchestrator
        self._owner_orchestrators: dict[str, JarvisOrchestrator] = {}
        self._owner_lock = threading.Lock()
        self._lifecycle_lock = threading.Lock()
        if allowed_chat_ids is None:
            entries = os.getenv("TELEGRAM_ALLOWED_USERS", "").split(",")
            try:
                allowed_chat_ids = [int(entry.strip()) for entry in entries if entry.strip()]
                if any(user_id <= 0 for user_id in allowed_chat_ids):
                    raise ValueError("Expected positive Telegram user IDs.")
            except ValueError:
                logger.warning("TELEGRAM_ALLOWED_USERS must contain comma-separated positive user IDs.")
                allowed_chat_ids = []
        self.allowed_chat_ids = frozenset(allowed_chat_ids)
        self._is_running = False
        self._thread: Optional[threading.Thread] = None
        self._missions: ThreadPoolExecutor | None = None
        self._last_update_id = 0
        self.base_url = f"https://api.telegram.org/bot{self.bot_token}"
        logging.getLogger("httpx").addFilter(_BOT_URL_FILTER)

    @property
    def orchestrator(self) -> JarvisOrchestrator:
        """Lazily initialize the JarvisOrchestrator when needed."""
        if self._orchestrator is not None:
            return self._orchestrator
        owner = current_execution().owner
        with self._owner_lock:
            if owner not in self._owner_orchestrators:
                self._owner_orchestrators[owner] = JarvisOrchestrator()
            return self._owner_orchestrators[owner]

    @orchestrator.setter
    def orchestrator(self, val: JarvisOrchestrator) -> None:
        self._orchestrator = val

    @property
    def is_configured(self) -> bool:
        """Check if a valid Telegram bot token is configured."""
        return bool(self.bot_token and len(self.bot_token) > 10)

    def is_active(self) -> bool:
        """Return whether the polling loop is currently active."""
        return self._is_running and self._thread is not None and self._thread.is_alive()

    def start(self) -> bool:
        """Start the background polling loop."""
        if not self.is_configured:
            logger.warning("TelegramGateway: TELEGRAM_BOT_TOKEN is not set.")
            return False
        if not self.allowed_chat_ids:
            logger.warning("TelegramGateway: TELEGRAM_ALLOWED_USERS is empty or invalid.")
            return False

        with self._lifecycle_lock:
            if self._thread and self._thread.is_alive():
                return self._is_running
            self._is_running = True
            self._thread = threading.Thread(target=self._poll_loop, daemon=True, name="TelegramGatewayThread")
            self._thread.start()
        logger.info("TelegramGateway started polling.")
        return True

    def get_me(self) -> Dict[str, Any]:
        """Fetch bot metadata from getMe endpoint."""
        if not self.is_configured:
            return {"ok": False, "description": "Token not configured."}
        try:
            with httpx.Client(timeout=10.0) as client:
                resp = client.get(f"{self.base_url}/getMe")
                return resp.json()
        except (httpx.HTTPError, ValueError):
            return {"ok": False, "description": "Telegram did not return bot metadata."}

    def poll_forever(self) -> None:
        """Run the polling loop synchronously on the calling thread."""
        if not self.is_configured or not self.allowed_chat_ids:
            raise ValueError("Configure the Telegram bot token and allowed users before polling.")
        with self._lifecycle_lock:
            if self._thread and self._thread.is_alive():
                raise RuntimeError("Telegram gateway is already running or stopping.")
            self._thread = threading.current_thread()
            self._is_running = True
        self._poll_loop()

    def stop(self) -> None:
        """Stop the background polling loop."""
        with self._lifecycle_lock:
            self._is_running = False
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=3.0)
        logger.info("TelegramGateway stop requested.")

    def _poll_loop(self) -> None:
        """Long-polling update loop for Telegram Bot API."""
        try:
            with httpx.Client(timeout=35.0) as client, ThreadPoolExecutor(max_workers=2) as self._missions:
                while self._is_running:
                    try:
                        params = {"offset": self._last_update_id + 1, "timeout": 25}
                        resp = client.get(f"{self.base_url}/getUpdates", params=params)
                        if resp.status_code != 200:
                            logger.debug("Telegram polling status %d: %s", resp.status_code, resp.text)
                            time.sleep(3.0)
                            continue

                        data = resp.json()
                        if not data.get("ok"):
                            time.sleep(3.0)
                            continue

                        updates = data.get("result", [])
                        for update in updates:
                            update_id = update.get("update_id", 0)
                            if update_id > self._last_update_id:
                                self._last_update_id = update_id

                            self._handle_update(client, update)

                    except Exception as e:
                        if self._is_running:
                            logger.debug("Telegram polling exception (%s)", type(e).__name__)
                            time.sleep(2.0)
        finally:
            self._missions = None
            with self._owner_lock:
                for orchestrator in self._owner_orchestrators.values():
                    orchestrator.close()
                self._owner_orchestrators.clear()
            with self._lifecycle_lock:
                self._is_running = False
                if self._thread is threading.current_thread():
                    self._thread = None

    def _handle_update(self, client: httpx.Client, update: Dict[str, Any]) -> None:
        """Route incoming message, voice note, or command."""
        message = update.get("message") or update.get("edited_message")
        if not message:
            return

        chat = message.get("chat", {})
        chat_id = chat.get("id")
        if not chat_id:
            return

        sender_id = (message.get("from") or {}).get("id")
        if chat.get("type") != "private" or sender_id != chat_id or sender_id not in self.allowed_chat_ids:
            logger.warning("Unauthorized Telegram access attempt from chat_id %s", chat_id)
            self._send_text(
                client, chat_id, "⛔ Access Denied. Your Telegram chat ID is not authorized to control J.A.R.V.I.S."
            )
            return

        with execution_scope(owner=f"telegram:{chat_id}"):
            self._handle_authorized_message(client, chat_id, message)

    def _handle_authorized_message(self, client: httpx.Client, chat_id: int, message: dict[str, Any]) -> None:
        voice = message.get("voice") or message.get("audio")
        if voice:
            self._handle_voice_message(client, chat_id, voice)
            return

        # Check for Text Message
        text = (message.get("text") or "").strip()
        if not text:
            return

        # Slash Commands
        if text.startswith("/start") or text.startswith("/help"):
            welcome = (
                "🤖 *J.A.R.V.I.S. Remote Gateway Connected*\n\n"
                "I am your autonomous personal assistant. You can send me directives via text or voice memo!\n\n"
                "*Available Commands:*\n"
                "• `/goal <objective>` — Plan and run an autonomous mission\n"
                "• `/resume <mission_id>` — Resume a saved mission\n"
                "• `/cancel <mission_id>` — Request cancellation\n"
                "• `/workspace` — List personal workspace files\n"
                "• Send any voice memo to transcribe and execute\n"
                "• Send any question to chat directly"
            )
            self._send_text(client, chat_id, welcome)
            return

        if text.startswith("/workspace"):
            workspace = active_workspace(WORKSPACE_DIR)
            files = [f for f in workspace.glob("*") if f.is_file() and not f.is_symlink() and f.name != ".gitkeep"]
            if not files:
                self._send_text(client, chat_id, "📁 *Workspace is currently empty.*")
            else:
                lines = [f"• `{f.name}` ({f.stat().st_size / 1024:.1f} KB)" for f in files[:15]]
                self._send_text(client, chat_id, "📁 *Workspace Deliverables:*\n" + "\n".join(lines))
            return

        parts = text.split(maxsplit=1)
        command, arguments = parts[0], parts[1] if len(parts) > 1 else ""
        if command == "/goal":
            goal_prompt = arguments.strip()
            if not goal_prompt:
                self._send_text(client, chat_id, "⚠️ Please provide a mission description: `/goal <objective>`")
                return
            self._dispatch_mission(self._execute_remote_goal, client, chat_id, goal_prompt)
            return

        if command == "/cancel":
            try:
                MissionStore().request_cancel(arguments.strip(), owner=f"telegram:{chat_id}")
                self._send_text(client, chat_id, "Cancellation requested.")
            except ValueError as exc:
                self._send_text(client, chat_id, str(exc))
            return
        if command == "/resume":
            parts = arguments.split()
            option = parts[1] if len(parts) == 2 else ""
            if not parts or len(parts) > 2 or option not in {"", "retry", "retry-delivery"}:
                self._send_text(
                    client,
                    chat_id,
                    "Usage: `/resume <mission_id> [retry|retry-delivery]`. Review unknown outcomes before retrying.",
                )
                return
            try:
                self._dispatch_mission(
                    self._resume_remote,
                    client,
                    chat_id,
                    parts[0],
                    retry_interrupted=option == "retry",
                    retry_delivery=option == "retry-delivery",
                )
            except Exception as exc:
                self._send_text(client, chat_id, f"Could not resume mission: {exc}")
            return

        # Standard Conversational Query
        self._send_text(client, chat_id, "💭 *J.A.R.V.I.S. is deliberating...*")
        try:
            result = self.orchestrator.run(user_input=text, chat_history=[])
            output = result.get("output", "Done.")
            self._send_text(client, chat_id, output)
        except Exception:
            self._send_text(client, chat_id, "Execution failed.")

    def _dispatch_mission(self, callback, client: httpx.Client, chat_id: int, *args, **kwargs) -> None:
        if self._missions is None:
            callback(client, chat_id, *args, **kwargs)
            return

        def run() -> None:
            with execution_scope(owner=f"telegram:{chat_id}"), httpx.Client(timeout=35.0) as mission_client:
                callback(mission_client, chat_id, *args, **kwargs)

        self._missions.submit(run)

    def _resume_remote(self, client: httpx.Client, chat_id: int, mission_id: str, **options) -> None:
        try:
            self._run_remote_mission(client, chat_id, MissionStore(), mission_id, **options)
        except ValueError as exc:
            self._send_text(client, chat_id, str(exc))
        except Exception:
            self._send_text(client, chat_id, "Mission could not be resumed.")

    def _handle_voice_message(self, client: httpx.Client, chat_id: int, voice: Dict[str, Any]) -> None:
        """Download and transcribe audio voice memo via Faster-Whisper, then execute."""
        file_id = voice.get("file_id")
        if not file_id:
            return

        self._send_text(client, chat_id, "🎙️ *Transcribing voice directive with Faster-Whisper...*")

        try:
            # 1. Fetch file path from Telegram
            metadata_response = client.get(f"{self.base_url}/getFile", params={"file_id": file_id})
            metadata_response.raise_for_status()
            file_meta = metadata_response.json()
            if not file_meta.get("ok"):
                self._send_text(client, chat_id, "❌ Could not download voice memo.")
                return

            file_path = file_meta["result"]["file_path"]
            download_url = f"https://api.telegram.org/file/bot{self.bot_token}/{file_path}"
            download = client.get(download_url)
            download.raise_for_status()
            audio_bytes = download.content

            # 2. Transcribe
            trans_res = transcribe_voice_directive(audio_bytes)
            transcript_text = (
                trans_res.get("text", "").strip() if isinstance(trans_res, dict) else str(trans_res).strip()
            )
            if not transcript_text:
                self._send_text(client, chat_id, "⚠️ Could not understand voice memo.")
                return

            self._send_text(client, chat_id, f'🗣️ *Transcribed Directive:*\n_"{transcript_text}"_\n\n⚙️ *Executing...*')

            # 3. Execute Directive
            result = self.orchestrator.run(user_input=transcript_text, chat_history=[])
            self._send_text(client, chat_id, result.get("output", "Execution completed."))

        except Exception as e:
            logger.error("Telegram voice processing failed (%s)", type(e).__name__)
            self._send_text(client, chat_id, "Voice memo processing failed.")

    def _execute_remote_goal(self, client: httpx.Client, chat_id: int, goal_str: str) -> None:
        """Deconstruct and execute an autonomous mission, streaming progress and sending files."""
        self._send_text(client, chat_id, f"🎯 *Deconstructing Autonomous Mission:*\n_{goal_str}_")

        try:
            planner = GoalPlanner()
            plan = planner.plan_goal(goal_str)
            tasks = plan.get("tasks", [])
            store = MissionStore()
            mission_id = store.create(goal_str, plan, owner=f"telegram:{chat_id}")

            task_summary = "\n".join([f"• `{t.get('id')}`: {t.get('title')}" for t in tasks])
            self._send_text(
                client,
                chat_id,
                f"📋 *Generated Plan DAG ({len(tasks)} subtasks):*\n{task_summary}\n\nMission ID: `{mission_id}`",
            )
            self._run_remote_mission(client, chat_id, store, mission_id)

        except Exception as e:
            logger.error("Telegram mission failed (%s)", type(e).__name__)
            self._send_text(client, chat_id, "Mission execution failed. Use its mission ID to check or resume it.")

    def _run_remote_mission(
        self,
        client: httpx.Client,
        chat_id: int,
        store: MissionStore,
        mission_id: str,
        *,
        retry_interrupted: bool = False,
        retry_delivery: bool = False,
    ) -> None:
        owner = f"telegram:{chat_id}"
        store.get(mission_id, owner=owner)
        if not retry_delivery:
            with execution_scope(owner=owner):
                orchestrator = self._orchestrator or JarvisOrchestrator()
                try:
                    result = AutonomousRunner(orchestrator=orchestrator).execute_saved_mission(
                        store, mission_id, owner=owner, retry_interrupted=retry_interrupted
                    )
                finally:
                    if self._orchestrator is None:
                        orchestrator.close()
            self._send_text(client, chat_id, result["final_summary"])
        with store.claim(mission_id):
            completed_tasks = {
                task["id"] for task in store.get(mission_id, owner=owner).plan["tasks"] if task["status"] == "completed"
            }
            for artifact in store.artifacts(mission_id, owner=owner):
                if artifact.task_id not in completed_tasks or not artifact.verified():
                    continue
                if store.begin_delivery(mission_id, artifact.name, owner=owner, retry_unknown=retry_delivery):
                    confirmed = self._send_document(
                        client, chat_id, artifact.path, caption=f"Deliverable: {artifact.name}"
                    )
                    store.finish_delivery(mission_id, artifact.name, owner=owner, confirmed=confirmed)
            if any(item.delivery in {"sending", "unknown"} for item in store.artifacts(mission_id, owner=owner)):
                self._send_text(
                    client,
                    chat_id,
                    f"Delivery needs review. Check this chat before using /resume {mission_id} retry-delivery.",
                )

    def _send_text(self, client: httpx.Client, chat_id: int, text: str) -> None:
        """Send a text message to Telegram chat (with automatic fallback to plain text)."""
        url = f"{self.base_url}/sendMessage"
        # Try Markdown first
        payload = {"chat_id": chat_id, "text": text[:4000], "parse_mode": "Markdown"}
        try:
            resp = client.post(url, json=payload)
            if resp.status_code == 400:
                # Fallback to plain text without Markdown parsing errors
                client.post(url, json={"chat_id": chat_id, "text": text[:4000]})
        except Exception as e:
            logger.debug("Telegram message send failed (%s)", type(e).__name__)

    def _send_document(self, client: httpx.Client, chat_id: int, file_path: Path, caption: str = "") -> bool:
        """Send a document or deliverable file directly to the user's Telegram."""
        url = f"{self.base_url}/sendDocument"
        try:
            with open(file_path, "rb") as fp:
                files = {"document": (file_path.name, fp)}
                data = {"chat_id": chat_id, "caption": caption[:1000]}
                response = client.post(url, data=data, files=files, timeout=60.0)
                response.raise_for_status()
                return response.json().get("ok") is True
        except (OSError, ValueError, httpx.HTTPError) as exc:
            logger.warning("Telegram document delivery unconfirmed (%s)", type(exc).__name__)
            return False


_GLOBAL_TELEGRAM_GATEWAY: Optional[TelegramGateway] = None
_GATEWAY_LOCK = threading.Lock()


def get_telegram_gateway(bot_token: Optional[str] = None) -> TelegramGateway:
    """Return the global TelegramGateway singleton."""
    global _GLOBAL_TELEGRAM_GATEWAY
    if _GLOBAL_TELEGRAM_GATEWAY is None:
        with _GATEWAY_LOCK:
            if _GLOBAL_TELEGRAM_GATEWAY is None:
                _GLOBAL_TELEGRAM_GATEWAY = TelegramGateway(bot_token=bot_token)
    elif bot_token and bot_token != _GLOBAL_TELEGRAM_GATEWAY.bot_token:
        _GLOBAL_TELEGRAM_GATEWAY.bot_token = bot_token
        _GLOBAL_TELEGRAM_GATEWAY.base_url = f"https://api.telegram.org/bot{bot_token}"
    return _GLOBAL_TELEGRAM_GATEWAY
