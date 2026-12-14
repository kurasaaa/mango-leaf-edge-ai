import pytest

from src.database import Database, DatabaseError
from src.notifications import MockNotifier, NotificationManager, TelegramNotifier

NCFG = {"enabled": True, "backend": "mock", "notify_on_uncertain": False, "notify_on_healthy": False,
        "suppress_repeat": True, "cooldown_minutes": 0}


def scan(db, cls, status="diagnosis", severity=None, conf=0.97):
    row = {"predicted_class": cls, "confidence": conf, "uncertainty": status != "diagnosis", "status": status,
           "severity": severity, "affected_area_percent": 12.0 if severity else None, "severity_available": bool(severity),
           "inference_ms": 50.0, "model_version": "test", "probabilities": {cls: conf}, "quality_warnings": []}
    sid = db.insert_scan(row)
    return {**db.get_scan(sid)}


def test_scan_insert_and_retrieve(db):
    s = scan(db, "Anthracnose", severity="Low")
    assert s["id"] == 1 and s["predicted_class"] == "Anthracnose"
    assert s["probabilities"] == {"Anthracnose": 0.97}
    assert s["uncertainty"] is False and s["severity_available"] is True
    assert db.list_scans()[0]["id"] == 1
    assert db.get_scan(999) is None


def test_summary(db):
    scan(db, "Anthracnose", severity="Low")
    scan(db, "Healthy", severity="None")
    scan(db, "Healthy", status="uncertain", conf=0.4)
    s = db.summary()
    assert s["total_scans"] == 3 and s["uncertain_scans"] == 1
    assert s["disease_distribution"] == {"Anthracnose": 1, "Healthy": 1}
    assert 0 < s["average_confidence"] < 1


def test_database_unavailable(tmp_path):
    d = tmp_path / "adir"
    d.mkdir()
    with pytest.raises(DatabaseError):
        Database(d)  # a directory cannot be opened as a database


def test_state_change_sends_and_repeat_suppresses(db):
    mock = MockNotifier()
    nm = NotificationManager(db, mock, NCFG)
    out = [nm.handle(scan(db, c, severity=s)) for c, s in [
        ("Healthy", "None"), ("Healthy", "None"), ("Healthy", "None"),
        ("Anthracnose", "Low"), ("Anthracnose", "Low"), ("Anthracnose", "Low"),
        ("Anthracnose", "Moderate")]]
    statuses = [o["status"] for o in out]
    assert statuses == ["suppressed"] * 3 + ["sent", "suppressed", "suppressed", "sent"]
    assert out[0]["reason"] == "healthy result"
    assert out[4]["reason"].startswith("unchanged state")
    assert len(mock.sent) == 2
    assert "not a professional diagnosis" in mock.sent[0]
    logged = db.list_notifications()
    assert len(logged) == 7 and sum(n["status"] == "sent" for n in logged) == 2


def test_uncertain_is_suppressed(db):
    nm = NotificationManager(db, MockNotifier(), NCFG)
    assert nm.handle(scan(db, "Anthracnose", status="uncertain", conf=0.3)) == {"status": "suppressed",
                                                                              "reason": "uncertain diagnosis"}


def test_missing_credentials_do_not_crash(db, monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    nm = NotificationManager(db, TelegramNotifier(), NCFG)
    assert nm.status()["ready"] is False
    r = nm.handle(scan(db, "Anthracnose", severity="Low"))
    assert r["status"] == "failed" and "credentials" in r["reason"]


def test_send_failure_is_recorded(db):
    class Broken(MockNotifier):
        def send(self, text):
            raise OSError("network down")
    nm = NotificationManager(db, Broken(), NCFG)
    r = nm.handle(scan(db, "Die Back", severity="High"))
    assert r["status"] == "failed" and "network down" in r["reason"]


def test_disabled_notifications(db):
    nm = NotificationManager(db, None, {**NCFG, "enabled": False})
    assert nm.handle(scan(db, "Anthracnose")) == {"status": "disabled"}
    assert db.list_notifications() == []
