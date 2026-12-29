"""Tests for the run-trace store and its CLI."""

from __future__ import annotations

import sqlite3

import pytest
from typer.testing import CliRunner

from isaac.agents.trace import TraceStore
from isaac.cli import app


def test_trace_store_records_full_run_lifecycle(tmp_path) -> None:
    store = TraceStore(tmp_path / "traces.db")
    rid = store.start_run("organise my downloads")
    store.record_event(rid, "iteration", {"n": 1})
    store.record_event(rid, "tool_call", {"name": "fs_list", "args": {"path": "~"}})
    store.record_event(rid, "final", {"text": "done"})
    store.finish_run(rid, stopped_reason="final", iterations=1, output="done")

    runs = store.recent_runs()
    assert len(runs) == 1
    assert runs[0]["run_id"] == rid
    assert runs[0]["stopped_reason"] == "final"
    assert runs[0]["iterations"] == 1
    assert runs[0]["finished_at"] is not None

    events = store.run_events(rid)
    assert [e["kind"] for e in events] == ["iteration", "tool_call", "final"]
    assert "fs_list" in events[1]["data_json"]


def test_trace_omits_task_arguments_and_output_by_default(tmp_path) -> None:
    store = TraceStore(tmp_path / "traces.db")
    secret = "private-account-number-123"
    rid = store.start_run(f"Look up {secret}")
    store.record_event(rid, "tool_call", {"name": "fs_list", "args": {"path": secret}})
    store.record_event(rid, "thought", {"text": secret})
    store.finish_run(rid, stopped_reason="final", iterations=1, output=secret)
    assert secret not in str(store.recent_runs())
    assert secret not in str(store.run_events(rid))
    assert "fs_list" in store.run_events(rid)[0]["data_json"]


def test_existing_trace_content_is_scrubbed_on_upgrade(tmp_path) -> None:
    db_path = tmp_path / "traces.db"
    secret = "private-account-number-123"
    legacy = TraceStore(db_path, include_content=True)
    rid = legacy.start_run(secret)
    legacy.record_event(rid, "tool_call", {"name": "fs_list", "args": {"path": secret}})
    legacy.finish_run(rid, stopped_reason="final", iterations=1, output=secret)
    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA user_version=0")
    reopened = TraceStore(db_path)
    assert secret not in str(reopened.recent_runs())
    assert secret not in str(reopened.run_events(rid))


def test_trace_retention_removes_old_runs_and_events(tmp_path) -> None:
    db_path = tmp_path / "traces.db"
    store = TraceStore(db_path)
    old = store.start_run("old")
    store.record_event(old, "iteration", {"n": 1})
    with sqlite3.connect(db_path) as conn:
        conn.execute("UPDATE agent_runs SET started_at=0 WHERE run_id=?", (old,))
    store.start_run("new")
    assert all(run["run_id"] != old for run in store.recent_runs())
    assert store.run_events(old) == []


def test_trace_store_handles_unserialisable_event_data(tmp_path) -> None:
    store = TraceStore(tmp_path / "traces.db")
    rid = store.start_run("t")
    store.record_event(rid, "weird", {"obj": object()})  # default=str fallback
    assert store.run_events(rid)[0]["kind"] == "weird"


def test_trace_oversized_event_stays_valid_json(tmp_path) -> None:
    import json

    store = TraceStore(tmp_path / "traces.db", include_content=True)
    rid = store.start_run("big")
    store.record_event(rid, "thought", {"text": "x" * 20_000})

    event = store.run_events(rid)[0]
    payload = json.loads(event["data_json"])
    assert payload["truncated"] is True
    assert payload["size"] > 8_000


def test_recent_runs_ordering_and_unknown_run(tmp_path) -> None:
    store = TraceStore(tmp_path / "traces.db")
    first = store.start_run("first")
    second = store.start_run("second")
    ids = [r["run_id"] for r in store.recent_runs()]
    assert set(ids) == {first, second}
    assert store.run_events("does-not-exist") == []
    assert store.run_summary("does-not-exist") is None


@pytest.fixture
def trace_db(tmp_path, monkeypatch):
    path = tmp_path / "traces.db"
    monkeypatch.setattr("isaac.agents.trace.default_trace_db", lambda: path)
    return path


def test_trace_cli_shows_recorded_metrics_and_events_without_task_or_output(trace_db) -> None:
    store = TraceStore(trace_db, include_content=True)
    rid = store.start_run("sensitive task text")
    store.record_event(rid, "tool_call", {"name": "fs_list"})
    store.finish_run(
        rid,
        stopped_reason="final",
        iterations=2,
        output="sensitive output text",
        prompt_tokens=123,
        completion_tokens=45,
        total_latency_ms=456.75,
    )
    assert store.run_summary(rid) == {
        "run_id": rid,
        "stopped_reason": "final",
        "iterations": 2,
        "prompt_tokens": 123,
        "completion_tokens": 45,
        "total_latency_ms": 456.75,
    }

    result = CliRunner().invoke(app, ["trace", rid])

    assert result.exit_code == 0, result.output
    assert f"Run {rid}  [final]  iters=2" in result.output
    assert "Prompt tokens: 123" in result.output
    assert "Completion tokens: 45" in result.output
    assert "Run latency: 456.75 ms" in result.output
    assert "tool_call" in result.output and "name=fs_list" in result.output
    assert "sensitive task text" not in result.output
    assert "sensitive output text" not in result.output


def test_trace_cli_shows_known_run_with_no_events_and_preserves_unknown_exit(trace_db) -> None:
    store = TraceStore(trace_db)
    rid = store.start_run("pending task")

    cli = CliRunner()
    result = cli.invoke(app, ["trace", rid])

    assert result.exit_code == 0, result.output
    assert f"Run {rid}  [running]" in result.output
    assert "Prompt tokens: 0 or unavailable" in result.output
    assert "Completion tokens: 0 or unavailable" in result.output
    assert "Run latency: unavailable" in result.output
    assert "No events recorded for this run." in result.output
    assert "pending task" not in result.output

    unknown = cli.invoke(app, ["trace", "unknown"])
    assert unknown.exit_code == 1
    assert "No trace found for run 'unknown'." in unknown.output


def test_trace_cli_reads_legacy_runs_without_metric_columns(trace_db) -> None:
    with sqlite3.connect(trace_db) as conn:
        conn.executescript(
            """
            CREATE TABLE agent_runs (
                run_id TEXT PRIMARY KEY, task TEXT NOT NULL, started_at REAL NOT NULL,
                finished_at REAL, stopped_reason TEXT NOT NULL DEFAULT '',
                iterations INTEGER NOT NULL DEFAULT 0, output TEXT NOT NULL DEFAULT ''
            );
            INSERT INTO agent_runs VALUES (
                'legacy', 'legacy task text', 1700000000, 1700000001, 'final', 1,
                'legacy output text'
            );
            """
        )

    result = CliRunner().invoke(app, ["trace", "legacy"])

    assert result.exit_code == 0, result.output
    assert "Run legacy  [final]  iters=1" in result.output
    assert "Prompt tokens: 0 or unavailable" in result.output
    assert "Completion tokens: 0 or unavailable" in result.output
    assert "Run latency: unavailable" in result.output
    assert "No events recorded for this run." in result.output
    assert "legacy task text" not in result.output
    assert "legacy output text" not in result.output
