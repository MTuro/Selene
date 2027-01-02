# Security Policy

## Supported Versions

| Version | Supported |
|---------|-----------|
| 1.6.x   | ✅ Yes    |

---

## Reporting a Vulnerability

**Do not open a public GitHub issue for security vulnerabilities.**

To report a vulnerability privately:

1. Email **matheussoranco@gmail.com** with the subject `[I.S.A.A.C. SECURITY] <brief description>`.
2. Include:
   - A clear description of the vulnerability and its potential impact
   - Reproduction steps (minimal code sample or config if applicable)
   - Affected version(s)
   - Suggested fix (optional)

You will receive an acknowledgement within **48 hours** and a full response within **7 days**.

---

## Security Architecture

See the [SELENE threat model](docs/THREAT_MODEL.md) for trust boundaries,
execution scopes, and remaining risks.

I.S.A.A.C. is designed with multiple defence-in-depth layers. Understanding the security model helps contributors assess risk correctly:

### Execution Isolation
- Python submitted to the code executor runs in **ephemeral Docker containers** with:
  - `--network=none` (total network isolation)
  - `--cap-drop=ALL` (no Linux capabilities)
  - Read-only root filesystem
  - 256 MB memory hard limit, 1 CPU, 64 PIDs
  - `nobody` (UID 65534) as the running user
  - Custom seccomp profile (100+ syscall allowlist)
- Generated and learned Python is verified and executed in Docker by default.
  The host verifier exists only as an explicit development/test fallback
  (`ISAAC_SKILL_VERIFICATION_REQUIRE_SANDBOX=false`).

### Pre-execution Code Scanning
- AST import scanner in `sandbox/executor.py` blocks 20+ dangerous module imports before Docker execution
- Input sanitizer strips ANSI sequences, control characters, null bytes, and HTML injection vectors

### Audit Trail
- Hash-chained JSONL audit log (`security/audit.py`) records all system events
- Capability tokens (`security/capabilities.py`) are checked and consumed at
  execution time. Connector calls fail closed without a scoped, unexpired
  token; high-risk agent tools require human approval, explicit auto-approval,
  or a pre-issued operator token.

### Prompt Injection Guard
- `guard_node` uses regex patterns + LLM analysis to detect and reject prompt injection attempts on graph routes that enter the guard

---

## Known Limitations

- The AST import scanner is a defence-in-depth measure, not a sandbox replacement. The Docker container is the primary isolation boundary.
- Read-only graph connectors receive short-lived, one-use grants internally.
  Shell connector execution is never auto-authorized by that path.
- Cron tasks require explicit unattended approval and constitutional review.
  Connector calls use one-use tokens. An approved pre-run script or script-only
  job that passes review runs in a host shell with a timeout and inherits the
  scheduler's environment and permissions.
- Filesystem tools share a credential deny-list for `.ssh`, cloud credentials,
  `.env*`, private keys, and equivalent protected paths.

## Real desktop control

The native app exposes desktop capabilities as separate tools. Read-only
capture (`computer_view`) stays local and only updates the interface.
Interpretation (`computer_describe`) can disclose the current screenshot to the
configured vision provider and therefore requires approval. Input control
(`computer_control`) is also approval-gated and accepts only one bounded action
per call; it cannot execute arbitrary scripts or shell commands. PyAutoGUI's
top-left-corner failsafe remains enabled as an emergency stop.

Screen captures can contain passwords, notifications, private conversations,
or other sensitive material. Close or hide sensitive windows before approving
visual interpretation, and inspect the proposed action shown by the app before
approving desktop input.

In the separate OpenAI `gpt-5.6-sol` computer mode, each batch with desktop
input requires explicit approval of those actions. Screenshot-only and
wait-only batches run without a per-batch prompt. After an accepted batch, the
app sends the captured screen to OpenAI as the computer tool result. Close or
hide sensitive windows before starting this mode.

Cloud keys saved through the app are stored through the operating-system
keyring (Windows Credential Manager). The local FastAPI server binds only to
loopback, rejects browser WebSocket origins that do not match its own host, and
never serializes stored credentials in `/api/status`, WebSocket events, SQLite
conversation history, or the UI.
- The Computer-Use sandbox (`sandbox_image_ui`) allows outbound browser network access when `ISAAC_UI_SANDBOX_ALLOW_BROWSER_NETWORK=true`; leave this disabled unless required.
