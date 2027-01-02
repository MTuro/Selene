from __future__ import annotations

import json
import subprocess
from dataclasses import asdict

import httpx
import pytest

from isaac.cli.local_coding import main
from isaac.core import local_coding
from isaac.core.local_coding import CodingTask, LocalCodingExecutor

_EDIT = {"path": "code.py", "old": "value = 1", "new": "value = 2"}


@pytest.fixture
def task(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "code.py").write_text("value = 1\n", encoding="utf-8")
    (tmp_path / "unrelated.py").write_text("never send me", encoding="utf-8")
    return CodingTask(
        repository_path=tmp_path,
        objective="Update the value",
        allowed_files=("code.py",),
        acceptance_criteria=("The value is 2",),
    )


@pytest.fixture
def ollama(monkeypatch):
    requests = []
    responses = []
    client = httpx.Client

    def handler(request):
        assert str(request.url) == "http://127.0.0.1:11434/api/generate"
        requests.append(json.loads(request.content))
        edits = responses.pop(0)
        if callable(edits):
            edits = edits()
        if isinstance(edits, httpx.Response):
            return edits
        return httpx.Response(
            200,
            json={
                "done": True,
                "prompt_eval_count": 180,
                "eval_count": 24,
                "response": json.dumps({"edits": edits}) if isinstance(edits, list) else edits,
            },
        )

    def mock_client(**kwargs):
        assert kwargs["trust_env"] is False
        return client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(local_coding.httpx, "Client", mock_client)
    return requests, responses


def test_dry_run_selects_context_and_records_usage(task, ollama):
    requests, responses = ollama
    root = task.repository_path
    (root / "large.py").write_bytes(b"x" * 10_000)
    task = task.model_copy(update={"allowed_files": ("large.py", "code.py")})
    responses.append([_EDIT])

    result = LocalCodingExecutor().execute(task)

    assert result.status == "dry_run"
    assert result.modified_files == []
    assert result.skipped_files == ["large.py"]
    assert "-value = 1\n+value = 2\n" in result.diff
    assert (root / "code.py").read_text() == "value = 1\n"
    assert (result.prompt_tokens, result.generated_tokens, result.attempts) == (180, 24, 1)
    assert result.duration_ms >= 0
    request = requests[0]
    assert request["model"] == "k2-horizon:8k"
    assert request["options"]["num_ctx"] == 8192
    assert request["options"]["num_predict"] == local_coding.OUTPUT_TOKENS
    assert len(request["prompt"].encode()) <= local_coding.PROMPT_BUDGET
    assert "code.py" in request["prompt"]
    assert "The value is 2" in request["prompt"]
    assert "large.py" not in request["prompt"]
    assert "never send me" not in request["prompt"]


def test_apply_retries_and_preserves_existing_content_and_mode(task, ollama):
    root = task.repository_path
    source = root / "code.py"
    source.write_bytes(b"# uncommitted\r\nvalue = 1")
    source.chmod(0o755)
    task = task.model_copy(update={"allowed_files": ("code.py", "new.py"), "retry_limit": 1})
    requests, responses = ollama
    responses.extend(["bad JSON", [_EDIT, {"path": "new.py", "old": None, "new": "# new\n"}]])

    result = LocalCodingExecutor().execute(task, apply=True)

    assert result.status == "applied"
    assert result.error is None
    assert result.modified_files == ["code.py", "new.py"]
    assert source.read_bytes() == b"# uncommitted\r\nvalue = 2"
    assert source.stat().st_mode & 0o777 == 0o755
    assert (root / "new.py").read_text() == "# new\n"
    assert "\\ No newline at end of file" in result.diff
    assert (result.prompt_tokens, result.generated_tokens, result.attempts) == (360, 48, 2)
    assert "previous response failed" in requests[1]["prompt"]


@pytest.mark.parametrize("path", ["unrelated.py", "../escape.py", "/tmp/escape.py", ".git/config"])
def test_rejects_unapproved_batch(task, ollama, path):
    _, responses = ollama
    responses.append([_EDIT, {**_EDIT, "path": path}])
    result = LocalCodingExecutor().execute(task, apply=True)
    assert result.status == "failed"
    assert result.modified_files == []
    assert result.attempts == 1
    assert (task.repository_path / "code.py").read_text() == "value = 1\n"


@pytest.mark.parametrize("linked_path", ["link.py", "link/code.py"])
def test_rejects_links_before_sending_context(task, ollama, tmp_path_factory, linked_path):
    outside = tmp_path_factory.mktemp("outside")
    (outside / "code.py").write_text("outside")
    root = task.repository_path
    path = root / linked_path
    if path.parent == root:
        path.symlink_to(outside / "code.py")
    else:
        path.parent.symlink_to(outside, target_is_directory=True)
    task = task.model_copy(update={"allowed_files": (linked_path,)})
    requests, _ = ollama

    result = LocalCodingExecutor().execute(task, apply=True)

    assert result.status == "failed"
    assert requests == []
    assert (outside / "code.py").read_text() == "outside"


def test_rejects_stale_snapshot_before_writing_any_file(task, ollama):
    root = task.repository_path
    task = task.model_copy(update={"allowed_files": ("code.py", "new.py")})

    def changed_during_generation():
        (root / "code.py").write_text("concurrent edit\n")
        return [{"path": "new.py", "old": None, "new": "new"}, _EDIT]

    _, responses = ollama
    responses.append(changed_during_generation)

    result = LocalCodingExecutor().execute(task, apply=True)

    assert result.status == "failed"
    assert "changed since context was read" in result.error
    assert result.modified_files == []
    assert (root / "code.py").read_text() == "concurrent edit\n"
    assert not (root / "new.py").exists()


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(503),
        httpx.Response(200, json={"done": True, "done_reason": "length", "response": "{}"}),
        [{**_EDIT, "old": "does not match"}],
    ],
)
def test_failed_generations_obey_retry_limit(task, ollama, response):
    requests, responses = ollama
    task = task.model_copy(update={"retry_limit": 1})
    responses.extend([response, response])

    result = LocalCodingExecutor().execute(task, apply=True)

    assert result.status == "failed"
    assert len(requests) == result.attempts == 2
    assert result.modified_files == []


def test_cli_defaults_to_preview(task, ollama, tmp_path, monkeypatch, capsys):
    _, responses = ollama
    responses.append([_EDIT])
    path = tmp_path / "task.json"
    path.write_text(task.model_dump_json())
    monkeypatch.setattr("sys.argv", ["local_coding", str(path)])

    assert main() == 0
    output = json.loads(capsys.readouterr().out)
    assert output.keys() == asdict(local_coding.CodingResult()).keys()
    assert output["status"] == "dry_run"
    assert (task.repository_path / "code.py").read_text() == "value = 1\n"
