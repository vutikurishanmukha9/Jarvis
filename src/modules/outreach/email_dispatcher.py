"""
Email Dispatcher for Smart HR Outreach & Cold Email Engine.
Supports secure SMTP TLS/SSL delivery and simulated dry-run campaign previews with audit logging.

SECURITY: Live SMTP dispatch requires explicit human approval through the UI.
The autonomous agent is restricted to simulation mode only.
"""

import json
import logging
import os
import smtplib
import sqlite3
import ssl
import time
import uuid
from contextlib import closing
from email.errors import MessageDefect, MessageError
from email.headerregistry import Address
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from hashlib import sha256
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from filelock import FileLock, Timeout

from ...assistant.workspace_tools import _resolve_workspace_path, save_workspace_artifact
from ...execution_context import current_execution, remaining_timeout
from .campaign_manager import CampaignManager

logger = logging.getLogger(__name__)


def smtp_settings() -> dict[str, Any]:
    settings = {
        field: os.getenv(f"JARVIS_SMTP_{field.upper()}", "")
        for field in ("host", "port", "user", "password", "from_email")
    }
    return settings if settings["host"] and settings["from_email"] else {}


def review_campaign(subject, body, recipients, tags, sender):
    messages = [
        (
            str(recipient.get("email", "")).strip(),
            CampaignManager.render_template(subject, recipient, tags),
            CampaignManager.render_template(body, recipient, tags),
        )
        for recipient in recipients
    ]
    digest = sha256(json.dumps((sender, messages), ensure_ascii=False).encode()).hexdigest()
    return digest, messages


class _DeliveryReceipts:
    def __init__(self):
        self.path = Path("logs/outreach-delivery.db")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS receipts (id TEXT PRIMARY KEY, state TEXT NOT NULL)")

    def start(self, key, retry_unknown):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE receipts SET state='unknown' WHERE id=? AND state='sending'", (key,))
            if retry_unknown:
                db.execute("UPDATE receipts SET state='retry' WHERE id=? AND state='unknown'", (key,))
            return (
                db.execute(
                    "INSERT INTO receipts VALUES (?, 'sending') ON CONFLICT(id) DO UPDATE SET state='sending' WHERE state='retry'",
                    (key,),
                ).rowcount
                == 1
            )

    def finish(self, key, state):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE receipts SET state=? WHERE id=?", (state, key))

    def status(self, key):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT state FROM receipts WHERE id=?", (key,)).fetchone()
            return row[0] if row else "unknown"

    def claim(self, key: str) -> FileLock:
        return FileLock(self.path.with_suffix(f".{sha256(key.encode()).hexdigest()}.lock"), timeout=0)


def _valid_address(value: str) -> bool:
    if not value or "\r" in value or "\n" in value:
        return False
    try:
        address = Address(addr_spec=value)
        return bool(address.username and address.domain)
    except (ValueError, IndexError, MessageDefect, MessageError):
        return False


def _send_reviewed_message(server, receipts, key, sender, message, retry_unknown) -> str:
    recipient, subject, body = message
    if "\r" in subject or "\n" in subject:
        return "Failed (Invalid Subject)"
    try:
        with receipts.claim(key):
            if not receipts.start(key, retry_unknown):
                return f"Skipped ({receipts.status(key)})"
            try:
                msg = MIMEMultipart()
                msg["From"] = sender
                msg["To"] = recipient
                msg["Subject"] = subject
                msg.attach(MIMEText(body, "plain"))
                payload = msg.as_string()
            except (TypeError, ValueError):
                receipts.finish(key, "failed")
                return "Failed before sending"
            try:
                server.sendmail(sender, [recipient], payload)
            except (smtplib.SMTPRecipientsRefused, smtplib.SMTPSenderRefused, smtplib.SMTPDataError):
                receipts.finish(key, "rejected")
                return "Rejected by SMTP server"
            except (OSError, smtplib.SMTPException):
                receipts.finish(key, "unknown")
                return "Needs review (delivery unknown)"
            receipts.finish(key, "accepted")
            return "Accepted by SMTP server"
    except Timeout:
        return "Skipped (another delivery is active)"


class EmailDispatcher:
    """Dispatches cold outreach campaigns via live SMTP or sandboxed simulation."""

    @staticmethod
    def dispatch(
        subject_template: str,
        body_template: str,
        recipients: List[Dict[str, Any]],
        global_tags: Optional[Dict[str, Any]] = None,
        smtp_config: Optional[Dict[str, Any]] = None,
        simulated: bool = True,
        delay_seconds: float = 0.05,
        approval: str = "",
        retry_unknown: bool = False,
    ) -> Dict[str, Any]:
        """
        Execute campaign delivery for a list of recipients.

        Args:
            subject_template: Subject with dynamic {tag} variables.
            body_template: Body with dynamic {tag} variables.
            recipients: List of recipient dicts.
            global_tags: Additional global variables (e.g. candidateName, portfolio).
            smtp_config: Dict with host, port, user, password, from_email.
            simulated: If True, executes in safe sandbox mode without sending live network emails.
            delay_seconds: Throttle delay between emails.
        """
        if not recipients:
            return {
                "status": "error",
                "message": "No recipients provided for dispatch.",
                "total": 0,
                "sent": 0,
                "failed": 0,
            }

        sent_count = 0
        failed_count = 0
        delivery_logs: List[Dict[str, Any]] = []

        server: smtplib.SMTP | None = None
        sender = (smtp_config or {}).get("from_email", "")
        digest, reviewed_messages = review_campaign(subject_template, body_template, recipients, global_tags, sender)
        if not simulated and (
            not smtp_config
            or not _valid_address(sender)
            or approval != digest
            or current_execution().owner != "local"
            or current_execution().workspace is not None
        ):
            return {
                "status": "error",
                "message": "Live dispatch requires configured SMTP and approval of the reviewed messages in the local UI.",
                "total": len(recipients),
                "sent": 0,
                "failed": len(recipients),
            }

        receipts = None
        if not simulated and smtp_config:
            receipts = _DeliveryReceipts()
            try:
                host = smtp_config.get("host", "smtp.gmail.com")
                port = int(smtp_config.get("port") or 587)
                user = smtp_config.get("user", "")
                pwd = smtp_config.get("password", "")

                context = ssl.create_default_context()
                if port == 465:
                    server = smtplib.SMTP_SSL(host, port, timeout=15, context=context)
                else:
                    server = smtplib.SMTP(host, port, timeout=15)
                    server.starttls(context=context)
                if user and pwd:
                    server.login(user, pwd)
            except Exception as e:
                if server is not None:
                    server.close()
                logger.error("SMTP connection failed (%s)", type(e).__name__)
                return {
                    "status": "error",
                    "message": "SMTP connection failed.",
                    "total": len(recipients),
                    "sent": 0,
                    "failed": len(recipients),
                }

        # UUIDs avoid audit-file and history collisions during concurrent dispatches.
        campaign_id = f"camp_{uuid.uuid4().hex}"
        start_time = time.strftime("%Y-%m-%d %H:%M:%S")

        try:
            for idx, rec in enumerate(recipients):
                remaining_timeout(15)
                email_addr, rendered_subj, _ = reviewed_messages[idx]
                if not _valid_address(email_addr):
                    failed_count += 1
                    delivery_logs.append(
                        {
                            "recipient": email_addr or f"Row {idx + 1}",
                            "name": rec.get("firstName", "Unknown"),
                            "company": rec.get("company", "Unknown"),
                            "status": "Failed (Invalid Email)",
                            "timestamp": time.strftime("%H:%M:%S"),
                        }
                    )
                    continue

                if "\r" in rendered_subj or "\n" in rendered_subj:
                    failed_count += 1
                    delivery_logs.append({"recipient": email_addr, "status": "Failed (Invalid Subject)"})
                    continue

                if simulated:
                    # Sandboxed execution simulation
                    time.sleep(delay_seconds)
                    sent_count += 1
                    delivery_logs.append(
                        {
                            "recipient": email_addr,
                            "name": rec.get("firstName", "there"),
                            "company": rec.get("company", "your organization"),
                            "status": "Simulated Sent",
                            "subject": rendered_subj,
                            "timestamp": time.strftime("%H:%M:%S"),
                        }
                    )
                elif receipts is not None and server is not None:
                    receipt_key = f"{digest}:{idx}"
                    status = _send_reviewed_message(
                        server, receipts, receipt_key, sender, reviewed_messages[idx], retry_unknown
                    )
                    if status == "Accepted by SMTP server":
                        sent_count += 1
                    elif not status.startswith("Skipped"):
                        failed_count += 1
                    delivery_logs.append(
                        {
                            "recipient": email_addr,
                            "status": status,
                            "subject": rendered_subj,
                            "timestamp": time.strftime("%H:%M:%S"),
                        }
                    )
                    time.sleep(delay_seconds)
        finally:
            if server:
                try:
                    server.quit()
                except Exception as exc:
                    logger.debug("SMTP connection cleanup failed: %s", exc)
                    server.close()

        # Generate Excel Audit Sheet in workspace
        audit_filename = f"outreach_audit_{campaign_id}.xlsx"
        audit_path = _resolve_workspace_path(audit_filename)
        try:
            df_audit = pd.DataFrame(delivery_logs)
            save_workspace_artifact(audit_path, lambda path: df_audit.to_excel(path, index=False))
        except Exception as e:
            logger.warning(f"Could not write audit spreadsheet: {e}")

        # Save Campaign Record
        record = {
            "campaign_id": campaign_id,
            "timestamp": start_time,
            "simulated": simulated,
            "subject": subject_template,
            "total_recipients": len(recipients),
            "sent": sent_count,
            "failed": failed_count,
            "audit_file": audit_filename if audit_path.exists() else None,
        }
        CampaignManager.save_campaign_record(record)

        return {
            "status": "success",
            "campaign_id": campaign_id,
            "simulated": simulated,
            "total": len(recipients),
            "sent": sent_count,
            "failed": failed_count,
            "delivery_logs": delivery_logs,
            "audit_file": str(audit_path) if audit_path.exists() else None,
            "message": f"Campaign {'simulation' if simulated else 'delivery'} complete: {sent_count}/{len(recipients)} sent successfully.",
        }
