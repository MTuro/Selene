# SELENE threat model

This document covers the local SELENE installation and the ISAAC engines it uses
for reasoning, tool calls, voice, and project access. It describes controls present
in the source and the risks that remain. It tracks the threat model item in
[Product Roadmap §1.4](../PRODUCT_ROADMAP.md#14-security-hardening-).
See the [security policy](../SECURITY.md) for private vulnerability reporting.

## Assets and trust boundaries

| Boundary | Assets and trust assumptions |
| --- | --- |
| CLI, microphone, and native app → local process | The operator controls the OS account, local configuration, and CLI used to grant access. Typed tasks, microphone transcripts, and approval inputs have different authority. The terminal voice REPL transcribes audio locally. The native app uses a loopback server and checks browser origins. Loopback still trusts software running locally. [CLI](../src/isaac/cli/legacy.py), [voice REPL](../src/isaac/interfaces/voice_repl.py), [desktop server](../src/isaac/interfaces/desktop_app.py), [origin checks](../src/isaac/interfaces/web_app.py) |
| Local process → files and databases | Protect project source, credentials, conversation and memory contents, traces, and the integrity of project grants and capability tokens. The app stores conversation text in local SQLite and saves supported provider keys through the OS keyring. Provider keys can also come from environment or profile settings. Project grants live in SQLite and general capability grants in a local file. These stores rely on the operator's OS account and filesystem permissions. [Conversation store](../src/isaac/interfaces/conversation_store.py), [memory](../src/isaac/memory/long_term.py), [credentials](../src/isaac/security/credentials.py), [project grants](../src/isaac/security/projects.py), [capabilities](../src/isaac/security/capabilities.py) |
| Model inputs and outputs → execution | Prompts, retrieved memory, web pages, email, repository content, MCP metadata and results, and model-generated tool calls can carry misleading instructions. The graph guard uses pattern checks and optional model review. The connector execution node labels selected observations as untrusted. AgentLoop validates tool arguments and labels output from selected tools as untrusted. These checks reduce exposure to prompt injection. Authorization and tool-specific checks determine which proposed actions actually run. [Graph guard](../src/isaac/nodes/guard.py), [connector node](../src/isaac/nodes/connector_execution.py), [AgentLoop](../src/isaac/agents/agent_loop.py) |
| Local process → MCP servers and model providers | ISAAC's inbound MCP server runs over stdio and exposes its registered handlers to the connected client, including memory and approved project reads. The outbound MCP integration can start a configured local program over stdio or send tool arguments to a configured remote SSE endpoint. A selected cloud model or fallback can receive prompts and context. Local speech recognition leaves transcript routing and optional cloud speech synthesis as separate disclosure decisions. [MCP server](../src/isaac/mcp/server.py), [MCP handlers](../src/isaac/mcp/tools.py), [MCP client](../src/isaac/mcp/client.py), [MCP registration](../src/isaac/mcp/integration.py), [model routing](../src/isaac/llm/router.py), [speech synthesis](../src/isaac/multimodal/voice/tts.py) |
| Tools → external effects | Protect user files, accounts, and desktop state from unintended changes. Example effects include file deletion, sending mail, writing calendar events, browser actions, and real desktop input. Desktop capture can reveal sensitive screen content. The separate description tool can send a screenshot to the configured vision provider. [File tools](../src/isaac/tools/file.py), [mail](../src/isaac/tools/email.py), [calendar](../src/isaac/tools/calendar.py), [browser](../src/isaac/tools/browser.py), [desktop tools](../src/isaac/tools/desktop.py) |

## Authorization and filesystem scope

- **AgentLoop** limits calls to its tool registry and any caller-supplied tool
  allowlist. It validates arguments and uses each tool's risk level and approval
  rule. Above the configured threshold, or when a tool requests approval, it
  requires a successful callback, a matching operator token, or explicit
  auto-approval. The interactive CLI supplies a callback when attached to a
  terminal and auto-approval is off. AgentLoop consumes a matching grant or
  issues and consumes a one-use grant before calling the tool. This gate uses
  tool name and the `execute` action. Individual tools can enforce additional
  checks. [AgentLoop](../src/isaac/agents/agent_loop.py), [CLI](../src/isaac/cli/legacy.py),
  [token scope](../src/isaac/security/capabilities.py)
- **Graph connectors** require a valid connector token at registry dispatch.
  The graph can issue a short-lived, one-use grant for its fixed read-only
  connector actions. A shell connector call requires an operator grant.
  The graph's virtual computer-use actions use a separate approval callback.
  Cron requires explicit unattended approval plus constitutional review, and
  uses one-use tokens for connector calls. Approved pre-run scripts, including
  script-only jobs, run in a host shell after review, outside the restricted
  shell tool and container. They inherit the scheduler's environment and OS
  permissions and are subject to a subprocess timeout. [Connector registry](../src/isaac/skills/connectors/registry.py),
  [graph connector policy](../src/isaac/nodes/connector_execution.py),
  [graph](../src/isaac/core/graph.py), [cron](../src/isaac/background/cron_engine.py)
- **Host filesystem tools** use configured roots, defaulting to the ISAAC
  workspace, or an explicit per-run workspace where set. Path checks apply
  to credential locations such as `.ssh`, `.aws`, `.env*`, known browser
  profiles, and private key filenames or extensions. The host shell has its
  own restricted command policy. [Settings](../src/isaac/config/settings.py),
  [workspace checks](../src/isaac/security/workspace.py), [sensitive paths](../src/isaac/security/path_policy.py),
  [host shell](../src/isaac/security/safe_shell.py)
- **Registered projects** use a separate local grant for a canonical directory and
  a list of allowed operations. Requests recheck the grant and original directory
  identity. Project list and read operations walk relative paths using directory
  descriptors and reject symlinks. File reads also require bounded, single-link
  regular files. MCP clients with access to the local server can call the granted
  reads. Running tests additionally requires a host-held voice proposal.
  [Project CLI](../src/isaac/cli/projects.py), [registry and file access](../src/isaac/security/projects.py),
  [project dispatch](../src/isaac/mcp/projects.py)
- **Voice approval** applies to a fixed test command on a registered project.
  The deterministic voice route accepts “confirm tests” in the next active
  microphone turn after the proposal. The one-use, 60-second proposal binds the
  originating turn, session, project configuration, tool and arguments and is
  consumed immediately before launch. A different follow-up clears the pending
  request. Typed messages, model output, and incoming MCP requests cannot supply
  the host-held approval. The microphone boundary provides no speaker
  authentication. A confirmed run may already have started by the time a voice
  interruption arrives. [Voice session](../src/isaac/interfaces/realtime_voice.py),
  [project route](../src/isaac/nodes/project.py),
  [proposal binding](../src/isaac/security/project_approval.py), [launch](../src/isaac/sandbox/project.py)

## Isolation and network

- **Generated Python** uses ephemeral Docker with network disabled, a read-only
  root and input mount, a non-root user, dropped capabilities, and resource and
  time limits. The AST import scan adds an early check. The default policy uses
  Docker's default seccomp when custom profile generation fails. Skill
  verification uses Docker by default and supports an explicitly enabled host
  development or test verifier. [Executor](../src/isaac/sandbox/executor.py),
  [Docker policy](../src/isaac/sandbox/security.py),
  [skill verification](../src/isaac/memory/skill_verification.py)
- **Project Git status and tests** use Linux bubblewrap with read-only project
  input, a cleared environment, limited mounts, and bounded runtime and output.
  Tests receive a filtered read-only snapshot and fixed arguments. The trusted
  bootstrap installs resource limits and a seccomp allowlist that excludes socket
  and process creation before starting Git or tests. [Project sandbox](../src/isaac/sandbox/project.py),
  [bootstrap](../src/isaac/sandbox/project_child.py)
- **Virtual desktop and host network** have separate policies. The virtual
  desktop has a writable root and uses network isolation by default. Enabling
  `ISAAC_UI_SANDBOX_ALLOW_BROWSER_NETWORK` switches it to Docker bridge networking.
  Host-side browser, web fetch, MCP and provider traffic operate outside the code
  container. Host browser and web fetch code check destinations individually.
  [Virtual desktop policy](../src/isaac/sandbox/security.py),
  [host browser](../src/isaac/tools/browser.py), [web fetch](../src/isaac/skills/connectors/web_fetch.py),
  [MCP transport](../src/isaac/mcp/client.py), [model routing](../src/isaac/llm/router.py)

Native OpenAI Computer mode uses a separate screenshot and action loop from
the `computer_describe` tool. Batches with desktop input require explicit
approval of those actions. Screenshot-only and wait-only batches can run
without a prompt. The app sends the resulting screenshot to OpenAI as computer
tool output, including after those read-only batches. Sensitive content may
therefore leave the host when simply visible on a captured monitor.
[Native computer agent](../src/isaac/agents/computer_agent.py),
[desktop tools](../src/isaac/tools/desktop.py)

## Audit, redaction, and remaining risk

- Project requests, outcomes and approvals emit audit events. The JSONL audit
  chain can detect inconsistent records when verified. Its trust depends on
  protecting the local log and host. Audit details are caller-supplied, and
  connector audit records can include portions of arguments and results.
  [Audit log](../src/isaac/security/audit.py),
  [project audit events](../src/isaac/mcp/projects.py), [connector audit](../src/isaac/skills/connectors/registry.py)
- Pattern-based redaction covers normally returned AgentLoop output, project file
  excerpts and sandbox output, and persisted AgentLoop trace content. Trace
  content is omitted by default. Conversation text, console and audit messages,
  and data sent to providers should be treated as sensitive. Arbitrary private
  content and secrets held in otherwise permitted project files can still be
  disclosed. [Redactor](../src/isaac/security/redact.py), [AgentLoop](../src/isaac/agents/agent_loop.py),
  [project reads](../src/isaac/mcp/projects.py), [trace store](../src/isaac/agents/trace.py),
  [conversation store](../src/isaac/interfaces/conversation_store.py)
- When loaded, discovered MCP tools are assigned risk level 1 irrespective of
  server-side effects. A configured MCP server, a compromised provider or local
  dependency, misleading tool output, or nearby speech can undermine operator
  expectations. Even a read can disclose data to a client or provider. Use
  trusted server configurations and narrow tool and project grants.
  [MCP wrapper](../src/isaac/mcp/integration.py), [MCP server](../src/isaac/mcp/server.py),
  [voice approval](../src/isaac/security/project_approval.py)
- Sandboxes depend on their runtime, image, dependencies, and host kernel.
  Approval reduces unintended execution while leaving the external effect of an
  allowed tool in place. The wider security sign-off also calls for adversarial
  testing and dependency review. [Docker policy](../src/isaac/sandbox/security.py),
  [project sandbox](../src/isaac/sandbox/project.py),
  [release criteria](ROADMAP-1.0.md)
