"""Run the CI dependency audit report step with offline auditor fixtures."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml  # type: ignore[import-untyped]

WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "ci.yml"
BASH = shutil.which("bash")
JQ = shutil.which("jq")
SKIPPED = {"name": "local-example", "skip_reason": "not indexed\n::notice::fixture"}
ALL_SKIPPED = json.dumps({"dependencies": [SKIPPED], "fixes": []})
CLEAN = json.dumps(
    {
        "dependencies": [
            {"name": "example", "version": "1.0", "vulns": []},
            SKIPPED,
        ],
        "fixes": [],
    }
)
DESCRIPTION = "Description with a newline\n::notice::fixture\r##[warning]fixture\n```"
FINDINGS = json.dumps(
    {
        "dependencies": [
            {
                "name": "example",
                "version": "1.0",
                "vulns": [
                    {"id": "ADVISORY-1", "description": DESCRIPTION, "fix_versions": ["1.1"]},
                    {"id": "ADVISORY-2", "fix_versions": []},
                ],
            },
            {
                "name": "other-example",
                "version": "2.0",
                "vulns": [{"id": "ADVISORY-3", "fix_versions": []}],
            },
        ],
        "fixes": [],
    }
)


@pytest.mark.skipif(os.name == "nt" or not BASH or not JQ, reason="Requires Bash and jq")
@pytest.mark.parametrize(
    ("audit_status", "report", "exit_status", "message"),
    [
        (0, CLEAN, 0, "found no known vulnerabilities"),
        (0, ALL_SKIPPED, 0, "did not audit any dependencies"),
        (1, FINDINGS, 0, "::warning::pip-audit found known vulnerabilities"),
        (1, "", 1, "produced no JSON report (exit 1)"),
        (1, '{"dependencies":[', 1, "produced a malformed JSON report"),
        (0, '{"dependencies":[{"name":"example"}]}', 1, "produced a malformed JSON report"),
        (0, f"{CLEAN}\n{CLEAN}", 1, "produced a malformed JSON report"),
        (1, CLEAN, 1, "exit status disagrees"),
        (0, FINDINGS, 1, "exit status disagrees"),
        (2, FINDINGS, 1, "failed (exit 2)"),
    ],
)
def test_dependency_audit_report(tmp_path, audit_status, report, exit_status, message):
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    steps = workflow["jobs"]["lint-and-type-check"]["steps"]
    step = next(step for step in steps if step.get("name") == "Security audit (pip-audit)")
    assert step["shell"] == "bash"
    audit_stub = r"""
pip() { printf '%s\n' '::notice::stub install'; }
pip-audit() {
  printf '%s\n' '::notice::stub stdout'
  printf '%s\n' '##[warning]stub stderr' >&2
  for arg in "$@"; do
    if [[ "$arg" == --output=* ]]; then
      printf '%s' "$AUDIT_JSON" > "${arg#--output=}"
      return "$AUDIT_STATUS"
    fi
  done
  return 2
}
"""
    summary = tmp_path / "summary"
    result = subprocess.run(
        [BASH, "--noprofile", "--norc", "-eo", "pipefail", "-c", audit_stub + step["run"]],
        env={
            "PATH": os.pathsep.join((str(Path(JQ).parent), os.defpath)),
            "TMPDIR": str(tmp_path),
            "AUDIT_JSON": report,
            "AUDIT_STATUS": str(audit_status),
            "GITHUB_STEP_SUMMARY": str(summary),
        },
        cwd=tmp_path,
        encoding="utf-8",
        capture_output=True,
        timeout=10,
        check=False,
    )

    assert result.returncode == exit_status
    assert message in result.stdout
    assert "fixture" not in result.stdout and "stub" not in result.stdout
    assert result.stderr == ""
    if exit_status == 0 and report in (CLEAN, ALL_SKIPPED):
        assert "::warning::pip-audit skipped dependencies (1)." in result.stdout
    if report == ALL_SKIPPED:
        assert "found no known vulnerabilities" not in result.stdout
    has_findings = report == FINDINGS and exit_status == 0
    assert summary.exists() == has_findings
    if not has_findings:
        return
    lines = summary.read_text(encoding="utf-8").splitlines()
    assert lines[:2] == ["### pip-audit findings", ""]
    assert all(line.startswith("    {") for line in lines[2:])
    findings = [json.loads(line) for line in lines[2:]]
    assert [(row["package"], row["version"], row["id"]) for row in findings] == [
        ("example", "1.0", "ADVISORY-1"),
        ("example", "1.0", "ADVISORY-2"),
        ("other-example", "2.0", "ADVISORY-3"),
    ]
    assert findings[0]["description"] == DESCRIPTION
