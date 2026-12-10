"""Tests for the schema migration, ``updated_at`` and the audit trail."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from ai.inference.fall_detector import EventStatus
from backend.database.repository import SCHEMA_VERSION, EventRepository


def _old_schema_database(path: Path) -> None:
    """Create the v1 database exactly as an earlier release would have left it."""
    connection = sqlite3.connect(path)
    connection.execute(
        """
        CREATE TABLE fall_events (
            event_id        TEXT PRIMARY KEY,
            timestamp       TEXT    NOT NULL,
            camera_id       TEXT    NOT NULL,
            prediction      TEXT    NOT NULL,
            confidence      REAL    NOT NULL,
            peak_confidence REAL    NOT NULL DEFAULT 0.0,
            status          TEXT    NOT NULL DEFAULT 'detected',
            window_frames   INTEGER NOT NULL DEFAULT 0,
            source          TEXT    NOT NULL DEFAULT '',
            notified        INTEGER NOT NULL DEFAULT 0,
            note            TEXT    NOT NULL DEFAULT '',
            created_at      TEXT    NOT NULL
        )
        """
    )
    connection.execute(
        """
        INSERT INTO fall_events
            (event_id, timestamp, camera_id, prediction, confidence, peak_confidence,
             status, window_frames, source, notified, note, created_at)
        VALUES ('legacy_1', '2026-01-01T00:00:00Z', 'camera_01', 'FALL', 0.9, 0.9,
                'detected', 8, 'legacy', 0, '', '2026-01-01T00:00:00Z')
        """
    )
    connection.commit()
    connection.close()


def test_schema_version_was_bumped():
    assert SCHEMA_VERSION >= 2


def test_updated_at_is_written_on_insert(repository: EventRepository, make_event):
    repository.add(make_event("evt_a"))
    stored = repository.get("evt_a")
    assert stored["updated_at"].endswith("Z")
    assert stored["updated_at"] == stored["created_at"]


def test_update_status_writes_an_audit_row(repository: EventRepository, make_event):
    repository.add(make_event("evt_a"))
    assert repository.update_status("evt_a", EventStatus.ACKNOWLEDGED, note="checked") is True

    stored = repository.get("evt_a")
    assert stored["status"] == "acknowledged"
    assert stored["updated_at"] >= stored["created_at"]

    entries = repository.list_audit("evt_a")
    assert len(entries) == 1
    assert entries[0]["old_status"] == "detected"
    assert entries[0]["new_status"] == "acknowledged"
    assert entries[0]["note"] == "checked"
    assert entries[0]["changed_at"].endswith("Z")


def test_audit_rows_are_ordered_oldest_first(repository: EventRepository, make_event):
    repository.add(make_event("evt_a"))
    repository.update_status("evt_a", EventStatus.ALERTED)
    repository.update_status("evt_a", EventStatus.ACKNOWLEDGED)
    repository.update_status("evt_a", EventStatus.FALSE_POSITIVE)
    entries = repository.list_audit("evt_a")
    assert [entry["new_status"] for entry in entries] == [
        "alerted", "acknowledged", "false_positive",
    ]
    assert [entry["old_status"] for entry in entries] == [
        "detected", "alerted", "acknowledged",
    ]


def test_unknown_event_produces_no_audit_row(repository: EventRepository):
    assert repository.update_status("missing", EventStatus.ACKNOWLEDGED) is False
    assert repository.list_audit("missing") == []


def test_audit_limit_is_validated(repository: EventRepository, make_event):
    repository.add(make_event("evt_a"))
    for limit in (0, 1001):
        with pytest.raises(ValueError):
            repository.list_audit("evt_a", limit=limit)


def test_deleting_an_event_cascades_to_its_audit_rows(repository: EventRepository, make_event):
    repository.add(make_event("evt_a"))
    repository.update_status("evt_a", EventStatus.ACKNOWLEDGED)
    assert len(repository.list_audit("evt_a")) == 1
    assert repository.delete("evt_a") is True
    assert repository.list_audit("evt_a") == []


def test_legacy_database_is_migrated_in_place(tmp_path: Path):
    path = tmp_path / "legacy.db"
    _old_schema_database(path)

    repository = EventRepository(path)
    try:
        stored = repository.get("legacy_1")
        assert stored is not None
        # The migration backfills updated_at from created_at.
        assert stored["updated_at"] == "2026-01-01T00:00:00Z"
        # New writes still work against the migrated table.
        repository.update_status("legacy_1", EventStatus.ACKNOWLEDGED, note="migrated")
        assert repository.get("legacy_1")["status"] == "acknowledged"
        assert len(repository.list_audit("legacy_1")) == 1
    finally:
        repository.close()

    # Reopening must be idempotent (no duplicate-column error).
    reopened = EventRepository(path)
    try:
        assert reopened.count() == 1
    finally:
        reopened.close()


def test_reopening_a_migrated_database_keeps_the_audit_trail(tmp_path: Path, make_event):
    path = tmp_path / "audit.db"
    first = EventRepository(path)
    try:
        first.add(make_event("evt_a"))
        first.update_status("evt_a", EventStatus.ACKNOWLEDGED)
    finally:
        first.close()

    second = EventRepository(path)
    try:
        entries = second.list_audit("evt_a")
        assert len(entries) == 1
        assert entries[0]["new_status"] == "acknowledged"
    finally:
        second.close()
