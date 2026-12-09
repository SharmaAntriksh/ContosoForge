"""Focused contracts for the web database-import wizard."""
from __future__ import annotations

from pathlib import Path

import pytest

httpx = pytest.importorskip("httpx", reason="httpx required for web route tests")
from starlette.testclient import TestClient  # noqa: E402

from web.api import app  # noqa: E402
from web.routes import import_routes as routes  # noqa: E402


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        (
            "2026-08-15 12:42:07 PM | INFO |   Applying Columnstore Indexes (45 tables)",
            "Applying Columnstore Indexes (45 tables)",
        ),
        (
            "2026-08-15 12:42:07 PM | INFO |   Creating Indexes",
            "Creating Indexes",
        ),
        ("2026-08-15 12:42:07 PM | INFO |   Server: localhost", None),
        ("2026-08-15 12:42:07 PM | WORK |     01_create_indexes.sql", None),
        ("not an importer log line", None),
    ],
)
def test_import_status_tracks_engine_agnostic_info_phases(line: str, expected: str | None) -> None:
    assert routes._status_from_import_log(line) == expected


def test_postgres_command_uses_env_password_and_forwards_options(tmp_path: Path) -> None:
    request = routes.ImportRequest(
        engine="postgres",
        server="db.internal",
        port=5544,
        database="contoso",
        dataset="run",
        user="analytics",
        password="do-not-log-me",
        verify=True,
        identifier_case="snake",
        load_workers=4,
    )

    command, env = routes._build_import_command(request, tmp_path)
    rendered = " ".join(command)

    assert "run_postgres_import.py" in rendered
    assert command[command.index("--host") + 1] == "db.internal"
    assert command[command.index("--port") + 1] == "5544"
    assert command[command.index("--identifier-case") + 1] == "snake"
    assert command[command.index("--load-workers") + 1] == "4"
    assert "--no-verify" not in command
    assert "do-not-log-me" not in rendered
    assert env["PGPASSWORD"] == "do-not-log-me"


def test_postgres_command_can_skip_verification(tmp_path: Path) -> None:
    request = routes.ImportRequest(
        engine="postgres",
        server="localhost",
        database="contoso",
        dataset="run",
        user="postgres",
        verify=False,
    )

    command, _env = routes._build_import_command(request, tmp_path)

    assert "--no-verify" in command


def test_existing_sql_server_request_contract_remains_default(tmp_path: Path) -> None:
    request = routes.ImportRequest(
        server=r"HOST\SQLEXPRESS",
        database="Contoso",
        dataset="run",
        trusted=False,
        user="sa",
        password="do-not-log-me",
        apply_cci=True,
        verify=True,
        server_data_path="/data/my run",
    )

    command, env = routes._build_import_command(request, tmp_path)
    rendered = " ".join(command)

    assert request.engine == "sqlserver"
    assert "run_sql_server_import.py" in rendered
    assert "--apply-cci" in command
    assert "--server-data-path=/data/my run" in command
    assert "--verify" in command
    assert "--password-env" in command
    assert "--trust-server-certificate" not in command
    assert "do-not-log-me" not in rendered
    assert env["SYNDATA_DB_PASSWORD"] == "do-not-log-me"


def test_trust_server_certificate_is_forwarded(tmp_path: Path) -> None:
    request = routes.ImportRequest(
        server="localhost,1433",
        database="Contoso",
        dataset="run",
        trusted=False,
        user="sa",
        password="x",
        trust_server_certificate=True,
    )

    command, _env = routes._build_import_command(request, tmp_path)

    assert "--trust-server-certificate" in command


def test_import_status_exposes_current_activity() -> None:
    job = {
        "id": "job-1",
        "status": "running",
        "logs": [],
        "started": 1.0,
        "elapsed": 0,
        "exit_code": None,
        "dataset": "run",
        "database": "Contoso",
        "server": "localhost",
        "engine": "sqlserver",
        "current_status": "Applying Columnstore Indexes (45 tables)",
    }
    with routes._import_lock:
        previous = routes._current_import
        routes._current_import = job
    try:
        with TestClient(app, base_url="http://localhost") as client:
            response = client.get("/api/import/status")
    finally:
        with routes._import_lock:
            routes._current_import = previous

    assert response.status_code == 200
    assert response.json()["current_status"] == "Applying Columnstore Indexes (45 tables)"


def test_import_stream_carries_current_activity() -> None:
    job = {
        "id": "job-2",
        "status": "done",
        "logs": [],
        "started": 1.0,
        "ended": 3.0,
        "elapsed": 2.0,
        "exit_code": 0,
        "current_status": "Import completed",
    }
    with routes._import_lock:
        previous = routes._current_import
        routes._current_import = job
    try:
        with TestClient(app, base_url="http://localhost") as client:
            response = client.get("/api/import/stream")
    finally:
        with routes._import_lock:
            routes._current_import = previous

    assert response.status_code == 200
    assert '"current_status": "Import completed"' in response.text
    assert response.text.count('"type": "end"') == 1


def test_cancel_stays_non_terminal_until_import_thread_finishes(monkeypatch) -> None:
    class RunningProcess:
        @staticmethod
        def poll() -> None:
            return None

    stopped = []
    job = {
        "id": "job-cancel",
        "status": "running",
        "logs": [],
        "process": RunningProcess(),
        "started": 1.0,
        "elapsed": 0,
        "current_status": "Loading data",
    }
    monkeypatch.setattr(routes, "_stop_child", lambda current, proc: stopped.append(proc))
    with routes._import_lock:
        previous = routes._current_import
        routes._current_import = job
    try:
        with TestClient(app, base_url="http://localhost") as client:
            response = client.post("/api/import/cancel")
    finally:
        with routes._import_lock:
            routes._current_import = previous

    assert response.status_code == 200
    assert job["status"] == "cancelling"
    assert job["current_status"] == "Cancelling import"
    assert stopped == [job["process"]]


def test_capabilities_are_available_on_both_api_prefixes(monkeypatch) -> None:
    monkeypatch.setattr(routes, "_postgres_available", lambda: True)

    with TestClient(app, base_url="http://localhost") as client:
        legacy = client.get("/api/import/capabilities")
        versioned = client.get("/v1/api/import/capabilities")

    assert legacy.status_code == 200
    assert versioned.status_code == 200
    assert legacy.json()["postgres"] == {
        "available": True,
        "driver": "psycopg",
        "error": None,
    }
    assert versioned.json() == legacy.json()


def test_postgres_start_requires_username_before_launch() -> None:
    with TestClient(app, base_url="http://localhost") as client:
        response = client.post(
            "/api/import/start",
            json={
                "engine": "postgres",
                "server": "localhost",
                "database": "contoso",
                "dataset": "run",
                "user": "",
            },
        )

    assert response.status_code == 400
    assert response.json()["detail"] == "PostgreSQL username is required."


# ---------------------------------------------------------------------------
# Review part 13: early cancel, server shutdown, bounded logs with a cursor
# ---------------------------------------------------------------------------

def _set_current_import(job):
    with routes._import_lock:
        previous = routes._current_import
        routes._current_import = job
    return previous


def test_cancel_before_the_importer_starts_is_accepted(monkeypatch) -> None:
    stopped = []
    monkeypatch.setattr(routes, "_stop_child", lambda current, proc: stopped.append(proc))
    job = {
        "id": "job-early", "status": "running", "logs": routes._new_log_buffer(),
        "process": None, "started": 1.0, "elapsed": 0, "current_status": "Starting",
    }
    previous = _set_current_import(job)
    try:
        with TestClient(app, base_url="http://localhost") as client:
            response = client.post("/api/import/cancel")
    finally:
        _set_current_import(previous)
    assert response.status_code == 200
    assert job["status"] == "cancelling"
    # Nothing to stop yet: the import thread stops the importer when it starts.
    assert stopped == []


def test_import_cancelled_before_launch_never_starts_the_importer(monkeypatch, tmp_path: Path) -> None:
    popen_calls = []
    monkeypatch.setattr(routes, "_build_import_command", lambda req, path: (["importer"], {}))
    monkeypatch.setattr(routes.subprocess, "Popen", lambda *a, **k: popen_calls.append(a))
    job = {
        "id": "job-never", "status": "cancelling", "logs": routes._new_log_buffer(),
        "process": None, "started": 1.0, "elapsed": 0, "current_status": "Cancelling import",
    }
    request = routes.ImportRequest(
        engine="postgres", server="localhost", database="contoso",
        dataset="run", user="postgres",
    )
    routes._run_import_thread(job, request, tmp_path)
    assert popen_calls == []
    assert job["status"] == "cancelled"


def test_finished_import_cannot_be_cancelled(monkeypatch) -> None:
    class ExitedProcess:
        @staticmethod
        def poll() -> int:
            return 0

    job = {
        "id": "job-done", "status": "running", "logs": routes._new_log_buffer(),
        "process": ExitedProcess(), "started": 1.0, "elapsed": 0, "current_status": "Finishing",
    }
    previous = _set_current_import(job)
    try:
        with TestClient(app, base_url="http://localhost") as client:
            response = client.post("/api/import/cancel")
    finally:
        _set_current_import(previous)
    assert response.status_code == 400
    assert job["status"] == "running"


def test_server_shutdown_stops_and_waits_for_a_running_import(monkeypatch) -> None:
    class RunningProcess:
        @staticmethod
        def poll() -> None:
            return None

    class FakeThread:
        def __init__(self):
            self.alive = True
            self.join_timeouts = []

        def join(self, timeout):
            self.join_timeouts.append(timeout)
            self.alive = False

        def is_alive(self):
            return self.alive

    stopped = []
    monkeypatch.setattr(routes, "_stop_child", lambda current, proc: stopped.append(proc))
    process, thread = RunningProcess(), FakeThread()
    job = {
        "id": "job-shutdown", "status": "running", "logs": routes._new_log_buffer(),
        "process": process, "thread": thread, "started": 1.0, "elapsed": 0,
        "current_status": "Loading data",
    }
    previous = _set_current_import(job)
    try:
        routes.shutdown_import()
    finally:
        _set_current_import(previous)
    assert stopped == [process]
    assert job["status"] == "cancelling"
    assert "shutting down" in job["logs"][-1]
    # Waits through the importer's grace window, so its cleanup can run.
    assert thread.join_timeouts == [routes._KILL_GRACE + 2]


def test_web_server_shutdown_includes_imports() -> None:
    source = (Path(routes.__file__).resolve().parents[1] / "api.py").read_text(encoding="utf-8")
    assert "asyncio.to_thread(shutdown_import)" in source


def test_import_logs_are_bounded_and_stream_from_a_cursor() -> None:
    logs = routes._new_log_buffer(max_items=3)
    for number in range(1, 6):
        logs.append(f"line {number}")
    job = {
        "id": "job-logs", "status": "done", "logs": logs, "process": None,
        "started": 1.0, "elapsed": 2.0, "exit_code": 0, "current_status": "Import completed",
    }
    previous = _set_current_import(job)
    try:
        with TestClient(app, base_url="http://localhost") as client:
            body = client.get("/api/import/stream?after=4").text
            status = client.get("/api/import/status").json()
    finally:
        _set_current_import(previous)
    assert len(logs) == 3
    assert '"line 5"' in body and '"line 4"' not in body
    assert "id: 5" in body
    assert status["last_sequence"] == 5


def test_import_page_picks_up_a_running_import() -> None:
    source = (Path(routes.__file__).resolve().parents[1] / "frontend" / "database-import.jsx").read_text(encoding="utf-8")
    assert 'window.apiRequest(API + "/import/status")' in source
    assert "/import/stream?after=" in source
    assert "const IMPORT_LOG_LIMIT = 2000" in source
    # A dropped connection asks the server instead of reporting a failure.
    assert 'stream.onerror = () => stopTimers("failed")' not in source


def test_cancel_of_a_cancelling_import_is_accepted(monkeypatch) -> None:
    stopped = []
    monkeypatch.setattr(routes, "_stop_child", lambda current, proc: stopped.append(proc))
    job = {
        "id": "job-twice", "status": "cancelling", "logs": routes._new_log_buffer(),
        "process": None, "started": 1.0, "elapsed": 0, "current_status": "Cancelling import",
    }
    previous = _set_current_import(job)
    try:
        with TestClient(app, base_url="http://localhost") as client:
            response = client.post("/api/import/cancel")
    finally:
        _set_current_import(previous)
    # Already stopping: no error and no second stop.
    assert response.status_code == 200
    assert stopped == []
    assert job["status"] == "cancelling"


def test_error_before_launch_stays_a_failure_after_a_cancel(monkeypatch, tmp_path: Path) -> None:
    job = {
        "id": "job-fail", "status": "running", "logs": routes._new_log_buffer(),
        "process": None, "started": 1.0, "elapsed": 0, "current_status": "Starting",
    }

    def broken_command(req, path):
        job["status"] = "cancelling"  # a cancel arrives while the command is built
        raise OSError("dataset files are missing")

    monkeypatch.setattr(routes, "_build_import_command", broken_command)
    request = routes.ImportRequest(
        engine="postgres", server="localhost", database="contoso",
        dataset="run", user="postgres",
    )
    routes._run_import_thread(job, request, tmp_path)
    assert job["status"] == "failed"


def test_import_stream_starts_a_new_import_from_its_first_line() -> None:
    logs = routes._new_log_buffer()
    for number in range(1, 4):
        logs.append(f"new line {number}")
    job = {
        "id": "job-new", "status": "done", "logs": logs, "process": None,
        "started": 1.0, "elapsed": 2.0, "exit_code": 0, "current_status": "Import completed",
    }
    previous = _set_current_import(job)
    try:
        with TestClient(app, base_url="http://localhost") as client:
            # The page had 400 lines of an earlier import.
            other = client.get("/api/import/stream?after=400&job_id=job-old").text
            same = client.get("/api/import/stream?after=2&job_id=job-new").text
    finally:
        _set_current_import(previous)
    assert '"new_job"' in other and '"new line 1"' in other
    assert '"new_job"' not in same and '"new line 1"' not in same and '"new line 3"' in same


def test_import_page_keeps_the_restored_import_and_hides_a_second_cancel() -> None:
    source = (Path(routes.__file__).resolve().parents[1] / "frontend" / "database-import.jsx").read_text(encoding="utf-8")
    # The dataset and server lists load later and must not replace the restored import.
    assert "csvDatasets.length > 0 && !restoredRef.current" in source
    assert "servers.length && !restoredRef.current" in source
    assert '(status.engine === "postgres" ? setPgHost : setServer)(status.server)' in source
    assert 'disabled={jobStatus === "cancelling"}' in source
    assert "&job_id=" in source and 'data.type === "new_job"' in source
