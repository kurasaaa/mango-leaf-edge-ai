"""Optional farmer notifications (secondary to the dashboard; never required).

Backends: TelegramNotifier (credentials from TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID) and
MockNotifier (records messages; used by simulation/tests). Add another service by subclassing
Notifier.

State-change suppression (config.yaml -> notifications):
  * uncertain results          -> suppressed unless notify_on_uncertain
  * healthy results            -> suppressed unless notify_on_healthy
  * same (disease, severity) as the previous confident scan -> suppressed (suppress_repeat)
  * optional cooldown_minutes since the last sent alert
Every decision (sent / suppressed + reason / failed) is logged to the notifications table.
Messages contain the diagnosis only - no treatment advice.
"""
from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta

from . import config
from .database import Database, DatabaseError

log = logging.getLogger(__name__)


class Notifier:
    name = "base"

    def available(self) -> tuple[bool, str]:
        return True, ""

    def send(self, text: str) -> None:
        raise NotImplementedError


class MockNotifier(Notifier):
    name = "mock"

    def __init__(self):
        self.sent: list[str] = []

    def send(self, text: str) -> None:
        self.sent.append(text)


class TelegramNotifier(Notifier):
    name = "telegram"

    def __init__(self, token: str | None = None, chat_id: str | None = None, timeout: float = 10):
        self.token = token if token is not None else os.environ.get("TELEGRAM_BOT_TOKEN", "")
        self.chat_id = chat_id if chat_id is not None else os.environ.get("TELEGRAM_CHAT_ID", "")
        self.timeout = timeout

    def available(self) -> tuple[bool, str]:
        if not self.token or not self.chat_id:
            return False, "Telegram credentials missing (TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID)"
        return True, ""

    def send(self, text: str) -> None:
        url = f"https://api.telegram.org/bot{self.token}/sendMessage"
        data = urllib.parse.urlencode({"chat_id": self.chat_id, "text": text}).encode()
        with urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=self.timeout) as resp:
            body = json.loads(resp.read().decode())
            if not body.get("ok"):
                raise RuntimeError(f"Telegram API error: {body}")


def make_notifier(backend: str | None = None) -> Notifier:
    backend = backend or config.get_config()["notifications"]["backend"]
    if backend == "mock":
        return MockNotifier()
    if backend == "telegram":
        return TelegramNotifier()
    raise ValueError(f"Unknown notification backend '{backend}'")


def format_message(scan: dict) -> str:
    lines = [f"Mango leaf scan #{scan['id']} ({scan['timestamp']})",
             f"Result: {scan['predicted_class']} (confidence {scan['confidence']:.0%})"]
    if scan.get("affected_area_percent") is not None:
        lines.append(f"Estimated visible affected area: {scan['affected_area_percent']:.1f}%")
    if scan.get("severity"):
        lines.append(f"Prototype severity grade (not validated): {scan['severity']}")
    lines.append("Automated prototype result - not a professional diagnosis. See the dashboard for details.")
    return "\n".join(lines)


class NotificationManager:
    def __init__(self, db: Database, notifier: Notifier | None = None, ncfg: dict | None = None):
        self.db = db
        self.cfg = ncfg or config.get_config()["notifications"]
        self.enabled = bool(self.cfg.get("enabled"))
        self.notifier = notifier
        if self.enabled and self.notifier is None:
            try:
                self.notifier = make_notifier(self.cfg.get("backend"))
            except ValueError as e:
                log.error("%s - notifications disabled", e)
                self.enabled = False

    def status(self) -> dict:
        if not self.enabled:
            return {"enabled": False, "message": "Notifications disabled (dashboard only)."}
        ok, why = self.notifier.available()
        return {"enabled": True, "backend": self.notifier.name, "ready": ok, "message": why or "ready"}

    def decide(self, scan: dict) -> tuple[bool, str | None]:
        """Return (should_send, suppression_reason)."""
        c = self.cfg
        if scan["status"] != "diagnosis":
            if not c.get("notify_on_uncertain"):
                return False, "uncertain diagnosis"
        healthy = str(scan.get("predicted_class", "")).lower() == "healthy"
        if healthy and scan["status"] == "diagnosis" and not c.get("notify_on_healthy"):
            return False, "healthy result"
        if c.get("suppress_repeat", True) and scan["status"] == "diagnosis":
            prev = self.db.previous_confident_scan(scan["id"])
            if prev and prev["predicted_class"] == scan["predicted_class"] and prev["severity"] == scan["severity"]:
                return False, f"unchanged state ({scan['predicted_class']}, severity {scan['severity'] or 'n/a'})"
        cd = c.get("cooldown_minutes") or 0
        if cd > 0:
            last = self.db.last_sent_notification()
            if last and datetime.fromisoformat(last["timestamp"]) > datetime.now() - timedelta(minutes=cd):
                return False, f"cooldown ({cd} min) since last alert"
        return True, None

    def handle(self, scan: dict) -> dict:
        """Never raises: notification problems must not break the analysis."""
        if not self.enabled:
            return {"status": "disabled"}
        try:
            send, reason = self.decide(scan)
            if not send:
                self.db.insert_notification(scan["id"], "alert", "suppressed", reason)
                log.info("Notification suppressed for scan %s: %s", scan["id"], reason)
                return {"status": "suppressed", "reason": reason}
            ok, why = self.notifier.available()
            if not ok:
                self.db.insert_notification(scan["id"], "alert", "failed", why)
                log.warning("Notification not sent: %s", why)
                return {"status": "failed", "reason": why}
            text = format_message(scan)
            try:
                self.notifier.send(text)
            except (urllib.error.URLError, OSError, RuntimeError) as e:
                self.db.insert_notification(scan["id"], "alert", "failed", f"send error: {e}", text)
                log.warning("Notification send failed: %s", e)
                return {"status": "failed", "reason": f"send error: {e}"}
            self.db.insert_notification(scan["id"], "alert", "sent", None, text)
            log.info("Notification sent for scan %s", scan["id"])
            return {"status": "sent"}
        except DatabaseError as e:
            log.error("Notification bookkeeping failed: %s", e)
            return {"status": "failed", "reason": str(e)}
