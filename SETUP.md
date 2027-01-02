# I.S.A.A.C. — Setup Guide

This guide includes the SELENE changes for conversational voice on Arch Linux.

> **Intelligent System for Autonomous Action and Cognition** v1.6.2

## Prerequisites

| Requirement       | Version   | Notes                                          |
| ----------------- | --------- | ---------------------------------------------- |
| Python            | ≥ 3.12    | 3.12 or 3.13                                  |
| Docker            | ≥ 24.0    | For sandboxed code execution                   |
| Ollama            | ≥ 0.3     | Local LLM — the **default** provider (`ollama pull qwen3.6`) |
| Microphone + speakers | any   | Only needed for the voice REPL                 |

## 1. Clone & Install

```bash
git clone https://github.com/Matheussoranco/I.S.A.A.C.git
cd I.S.A.A.C

# Create a virtual environment
python -m venv .venv
.venv\Scripts\activate     # Windows
# source .venv/bin/activate  # Linux/macOS

# Core install
pip install -e ".[dev]"

# Optional extras
pip install -e ".[vision]"     # mss + Pillow (screen + image input)
pip install -e ".[voice]"      # whisper + piper + sounddevice + webrtcvad
pip install -e ".[multimodal]" # vision + voice combined
pip install -e ".[browser,calendar]" # connectors
```

## 2. Configuration

### Switch profiles

```bash
isaac profile create research
isaac profile create coding
isaac profile switch research
isaac profile current
isaac profile list
```

Named profiles keep `config.yaml`, `.env`, skills, memory, and the default
Kanban database under `~/.isaac/profiles/<name>/`. `ISAAC_HOME` relocates the
installation root. Files are created as needed; creating a profile does not
copy another profile's data or credentials. `default` keeps existing storage
paths and can still read the checkout's legacy `.env`.

The saved selection applies on the next launch, not to running agents. Set
`ISAAC_PROFILE` to override it for a process. `isaac config --profile <name>`
targets a profile for one command without changing the selection. Named
profiles do not read each other's `.env` files or the checkout's `.env`.
Environment variables exported by the launcher are still shared, so keep
profile-specific credentials in that profile's `.env` or desktop keyring
entry. Named profiles use their own skills and memory paths even if the
legacy paths are configured. Explicit external workspaces and an explicitly
shared `ISAAC_KANBAN_DB` are outside this isolation.

### Automatic long-term memory maintenance

Every 50 completed top-level AgentLoop or Orchestrator turns, I.S.A.A.C.
consolidates the active profile’s long-term memory. A completed stream counts
as a turn; cancelled runs and nested specialist calls do not. The counter
survives restarts. To change the interval, use
`isaac config set memory_consolidation_interval 100` (allowed range: 5–1000).

The pass merges exact duplicates of the same memory type, reduces importance
for weak, unused entries older than 30 days, and prunes unused entries below
0.1 importance. It does not modify the episodic ring buffer, call a model, or
require the improvement engine. The write respects the turn's cancellation
and time budget until SQLite begins committing. Once the commit starts, the
turn finishes rather than reporting a cancellation that cannot undo the write.
If storage stays unavailable after up to one second of retries, the failure
is logged and the turn may go uncounted.

### Profile settings and credentials

Use `isaac config paths` to find the active profile’s `config.yaml`. Put
non-secret settings there, using the same nesting as the CLI’s dotted keys:

```yaml
llm:
  llm_provider: ollama
  model_name: qwen3.6
```

Keep tokens, API keys, and passwords in the environment or in the ignored
`.env` file, using `ISAAC_` variable names (for example,
`ISAAC_EMAIL_SMTP_PASSWORD`). Desktop provider credentials can still use the
OS keyring. Existing `.env` settings continue to work; non-secret profile
settings take precedence over environment settings and built-in defaults.

```bash
isaac config show
isaac config set llm.temperature 0.4
isaac config get llm.temperature
isaac config check --profile work
isaac config edit --profile work
isaac config paths --profile work
```

`check` validates only profile YAML without changing it. Missing YAML is
valid (no overrides); invalid YAML returns a nonzero exit status.
`edit` opens a draft in `VISUAL`, then `EDITOR` if `VISUAL` is unset.
If neither is set, it uses Notepad on Windows and `vi` elsewhere. Quote
editor paths that contain spaces and use a wait flag when required by
the editor. The draft replaces the profile file only after the editor
exits successfully and the draft passes validation. Comments and formatting
are preserved; invalid drafts are discarded, not written to the profile.
If another I.S.A.A.C. process saves the profile after `edit`, `set`, or `unset`
reads it, the stale change is rejected. Review the saved file and try again.

Use `edit` to repair invalid YAML, including duplicate keys. Move any
credential to `.env` before removing it from the YAML. The runtime ignores
invalid profile YAML and warns without printing its contents.

### Environment variable reference

`.env.example` documents the supported environment variables. For local
development, create an ignored `.env` if you need one:

```bash
cp .env.example .env
```

### Required for local-first (default)

The default install talks to **Ollama** on `http://localhost:11434` using the
model **`qwen3.6`** — no API key of any kind. The only thing you need to do is
pull the model:

```bash
ollama pull qwen3.6            # text (the default)
ollama pull llava:7b           # vision (optional)
```

| Variable                    | Default                  | Purpose |
| --------------------------- | ------------------------ | ------- |
| `ISAAC_LLM_PROVIDER`        | `ollama`                 | `ollama` / `llamacpp` / `openai_compat` / `openai` / `anthropic` |
| `ISAAC_MODEL_NAME`          | `qwen3.6`                | Default model tag |
| `ISAAC_OLLAMA_BASE_URL`     | `http://localhost:11434` | Ollama daemon URL |
| `ISAAC_OLLAMA_LIGHT_MODEL`  | `qwen3.6`                | Simple / moderate tasks |
| `ISAAC_OLLAMA_HEAVY_MODEL`  | `qwen3.6`                | Complex / reasoning tasks |
| `ISAAC_OLLAMA_PREFLIGHT`    | `true`                   | Check daemon + model before the first call |

If the daemon is down or the model was never pulled, I.S.A.A.C. stops with an
error that names the exact command to run (`ollama serve`, `ollama pull qwen3.6`)
instead of failing cryptically — and it never silently redirects the request to
a paid cloud API. Run `isaac doctor` to see the same diagnosis up front.

### Optional — Cloud providers

Cloud backends are fully supported; they are simply not the default. Their API
keys are validated **only** when you actually select one.

| Variable              | When to set                              |
| --------------------- | ---------------------------------------- |
| `OPENAI_API_KEY`      | Set when using `openai` provider or as fallback |
| `ANTHROPIC_API_KEY`   | Set when using `anthropic` provider or as fallback |
| `ISAAC_LLM_FALLBACK_PROVIDER` | `openai` / `anthropic` — opt-in; empty by default so nothing bills you unexpectedly |

```bash
# Example: drive I.S.A.A.C. with Claude instead of the local default
export ISAAC_LLM_PROVIDER=anthropic
export ISAAC_MODEL_NAME=claude-opus-4-8
export ANTHROPIC_API_KEY=sk-ant-...
```

### Optional — Voice

| Variable                       | Default                  | Purpose |
| ------------------------------ | ------------------------ | ------- |
| `ISAAC_VOICE_ENABLED`          | `true`                   | Master switch |
| `ISAAC_VOICE_DEVICE`           | `cpu`                    | `auto` / `cpu` / `cuda` |
| `ISAAC_VOICE_STT_MODEL`        | `base`                   | Whisper size: `tiny` / `base` / `small` / `medium` / `large-v3` |
| `ISAAC_VOICE_STT_LANGUAGE`     | (auto-detect)            | Leave blank for Portuguese or English input. Set an ISO 639-1 code to force one input language |
| `ISAAC_IDENTITY_PROFILE`      | `isaac`                  | Set `selene` for the SELENE identity, English replies, and a Whisper bias toward “Selene” |
| `ISAAC_VOICE_STT_COMPUTE_TYPE` | `int8`                   | faster-whisper compute (`int8` / `float16` / `float32`) |
| `ISAAC_VOICE_STT_ALLOW_CLOUD`  | `false`                  | Opt in to the credential-backed OpenAI fallback for conversational STT |
| `ISAAC_VOICE_TTS_PROVIDER`     | `edge`                   | `edge` / `piper` / `openai` / `elevenlabs` |
| `ISAAC_VOICE_TTS_EDGE_VOICE`   | `pt-BR-ThalitaMultilingualNeural` | Default Microsoft Edge voice ID |
| `ISAAC_VOICE_TTS_VOICE`        | `en_US-lessac-medium`    | Piper voice file under `~/.isaac/voices` or `$PIPER_VOICE_DIR` |
| `ISAAC_VOICE_TTS_RATE`         | `175`                    | Words/min (pyttsx3 only) |

Download a Piper voice (one-time):

```bash
mkdir -p ~/.isaac/voices
curl -L -o ~/.isaac/voices/en_US-lessac-medium.onnx \
  https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx
curl -L -o ~/.isaac/voices/en_US-lessac-medium.onnx.json \
  https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json
```

### Optional — Vision

| Variable                  | Default      |
| ------------------------- | ------------ |
| `ISAAC_VISION_ENABLED`    | `true`       |
| `ISAAC_VISION_MODEL`      | `llava:7b`   |
| `ISAAC_VISION_STRONG_MODEL` | (none)     |

### Optional — Self-improvement

| Variable                              | Default | Purpose |
| ------------------------------------- | ------- | ------- |
| `ISAAC_IMPROVEMENT_ENABLED`           | `false` | Auto-run periodic improvement cycles |
| `ISAAC_IMPROVEMENT_INTERVAL_MINUTES`  | `240`   | Cycle period (10 ≤ x ≤ 10080)        |
| `ISAAC_IMPROVEMENT_PROMOTE_RUNS`      | `10`    | Min runs before a skill can be promoted |
| `ISAAC_IMPROVEMENT_PROMOTE_THRESHOLD` | `0.85`  | Success rate required to promote     |
| `ISAAC_IMPROVEMENT_DEPRECATE_RUNS`    | `8`     | Min runs before a skill can be deprecated |
| `ISAAC_IMPROVEMENT_DEPRECATE_THRESHOLD` | `0.30` | Success rate below which to deprecate |

### Optional — Connectors

| Variable               | Connector       | Description                            |
| ---------------------- | --------------- | -------------------------------------- |
| `ISAAC_GITHUB_TOKEN`   | GitHub          | Personal access token                  |
| `ISAAC_EMAIL_*`        | Email           | IMAP (inbound) + SMTP (outbound)       |
| `ISAAC_CALDAV_*`       | Calendar        | CalDAV server                          |
| `ISAAC_OBSIDIAN_VAULT_PATH` | Obsidian   | Absolute vault path                    |

## 3. Build Docker Sandbox Images

```bash
docker build -t isaac-sandbox:latest -f sandbox_image/Dockerfile sandbox_image/
docker build -t isaac-ui-sandbox:latest -f sandbox_image_ui/Dockerfile sandbox_image_ui/
```

## 4. Start Ollama

```bash
ollama serve             # in one terminal
ollama pull qwen3.6      # the default model — once
```

Verify with `isaac doctor`; it reports `fail` (with the exact fix) if the daemon
is unreachable or `qwen3.6` has not been pulled.

## 5. Run I.S.A.A.C.

### Graphical interface

```bash
pip install -e ".[desktop]"    # once: native window + desktop controls
isaac desktop                  # native Windows application

isaac ui                       # opens http://127.0.0.1:8765
isaac ui --no-open             # start without opening a browser tab
isaac ui --port 9000           # choose another local port
```

Both commands use the same local interface. `isaac desktop` hosts it in a
native WebView window, while `isaac ui` opens it in a browser. The interface
streams agent steps and tool results over a local WebSocket.
When the `browser` tool is used, it mirrors the Chromium viewport and animates
the agent cursor at the selector's real coordinates. Risk-level 4–5 actions
pause and present an approval dialog; API keys remain in the Python process and
are never sent to the web client.

The real-PC tools are deliberately split by capability:

- `computer_view` takes a local screenshot for the on-screen preview and does
  not send that image to the model provider.
- `computer_describe` may send the screenshot to the configured vision model,
  so it requires approval.
- `computer_control` performs exactly one bounded mouse/keyboard action and
  requires approval on every call. Move the pointer to the top-left corner to
  trigger the PyAutoGUI emergency stop.

To produce a self-contained Windows executable:

```powershell
.\scripts\build_windows.ps1
```

The output is one versioned executable, for example
`dist\ISAAC-1.6.2-Windows-x64.exe`. It contains the Python runtime, native DLLs,
and UI assets, so no adjacent `_internal` directory or system Python install is
required. To install it for the current Windows user, create Start Menu/Desktop
shortcuts, and launch it:

```powershell
.\scripts\install_windows.ps1
```

The installed application lives at `%LOCALAPPDATA%\Programs\ISAAC`. A model
and reasoning selector is available by clicking the model chip in the title
bar. OpenAI and Anthropic keys entered there are stored in Windows Credential
Manager. They can alternatively be supplied through `OPENAI_API_KEY` and
`ANTHROPIC_API_KEY`; environment variables take precedence.

The packaged desktop application supports 64-bit Windows 10 and Windows 11.
Microsoft Edge WebView2 Runtime must be available; it is included by default on
current Windows installations. The first launch can take longer while the
single-file package expands its private runtime into the user's temporary
directory.

With provider `OpenAI`, model `gpt-5.6-sol`, and mode `Computador`, I.S.A.A.C.
uses the OpenAI Responses API computer loop: it receives `computer_call`
actions, asks for local approval, performs them, captures the resulting screen,
and sends it back as `computer_call_output` with original image detail. This is
the direct computer-use path; local/other providers use I.S.A.A.C.'s generic
bounded desktop tools instead.

### Text REPL (Rich UI, default)

```bash
isaac run
```

### Voice REPL

```bash
isaac voice                  # push-to-talk
isaac voice --hands-free     # continuous listening (VAD)
```

#### SELENE voice on Arch Linux and Hyprland

Use a Python 3.12 or 3.13 virtual environment. The `[voice]` extra installs
Edge, faster-whisper, WebRTC VAD and Piper. The `[audio]` extra can also run
this flow with energy-based VAD.

```bash
python -m pip install -e '.[voice]'
wpctl status
ollama list
```

In the Hyprland session, check that WirePlumber lists the G535 microphone and
headphones as the default source and sink. SELENE opens the default PortAudio
devices. The Arch audio packages used here are `portaudio`, `pipewire-alsa`,
and `libsndfile` for decoding Edge's MP3 through SoundFile.

Place the following in the checkout's `.env` or the active profile's `.env`.
Use the same installed chat model in all three model fields. This example
uses `qwen2.5:3b`.

```dotenv
ISAAC_LLM_PROVIDER=ollama
ISAAC_LLM_FALLBACK_PROVIDER=
ISAAC_OLLAMA_BASE_URL=http://localhost:11434
ISAAC_MODEL_NAME=qwen2.5:3b
ISAAC_OLLAMA_LIGHT_MODEL=qwen2.5:3b
ISAAC_OLLAMA_HEAVY_MODEL=qwen2.5:3b
ISAAC_FAST_MODEL=
ISAAC_STRONG_MODEL=
ISAAC_VOICE_ENABLED=true
ISAAC_IDENTITY_PROFILE=selene
ISAAC_VOICE_STT_ALLOW_CLOUD=false
ISAAC_VOICE_DEVICE=cpu
ISAAC_VOICE_STT_MODEL=base
ISAAC_VOICE_STT_COMPUTE_TYPE=int8
ISAAC_VOICE_STT_LANGUAGE=
ISAAC_VOICE_TTS_PROVIDER=edge
ISAAC_VOICE_TTS_EDGE_VOICE=pt-BR-ThalitaMultilingualNeural
```

Run `isaac voice --hands-free` for continuous listening. Start speaking to
interrupt a reply and ask your next question. “Stop” by itself ends the current
reply and leaves the microphone listening. Run `isaac voice` for push-to-talk,
then press Enter before each utterance. Say “quit” or “Selene, quit” in either
mode, type `/q` at the push-to-talk prompt, or press Ctrl+C during an active
session. SELENE stops listening, prints “The moon will be here when you return.”
and plays that sentence through the configured TTS before exiting. The text
remains available if TTS or playback fails. Terminal EOF closes push-to-talk
quietly. Startup failures, a further interrupt during shutdown, or forced
termination can end the session without completing the farewell.

On first use, faster-whisper may download the `base` model if it is absent
from the local cache. Terminal voice transcribes locally. Speak in Portuguese
or English. SELENE is prompted to reply in English with Thalita and uses
Marcos when appropriate. “Selene” is an optional form of address. The terminal
shows the original transcript before normalizing the spoken name.

Edge TTS requires internet and sends each reply segment to Microsoft's service.
If audio fails during a conversation, the terminal keeps the text reply
visible and accepts another turn. For local speech output, select `piper` and point
`ISAAC_VOICE_TTS_VOICE` to a Piper model.

##### Verify barge-in on a Logitech G535

1. Plug in the USB receiver, wear the headset, lower the boom mic, and use
   `wpctl status` to find the G535 input source and output sink. If needed,
   run `wpctl set-default <id>` for each. Select the physical microphone source
   for the input. Confirm the PortAudio defaults with
   `python -m sounddevice`. On Arch the ALSA `default` device can route through
   PipeWire with `pipewire-alsa`.
2. Run `isaac voice --hands-free 2>selene-voice.log` and ask “Selene, explain how
   Docker containers work.” Listen for SELENE to begin before the complete reply
   appears in the terminal. On a fast local model, the Edge network request
   can take longer than the entire generation. Compare `first_tts_segment`
   with `reply_text_ready` in the log to check whether synthesis and generation
   overlapped.
3. While SELENE is still speaking, say “Selene, stop. What is Kubernetes?”
   The Docker audio should cut off once your speech is confirmed. Pause for
   transcription. The next audio should answer the Kubernetes question, with
   no later fragments of the Docker reply. Repeat several times, including during
   the first sentence and while a subsequent segment is playing.
4. Let several replies finish while staying quiet. Check that SELENE never
   transcribes her own audio during the run. Use your normal headset volume
   and microphone gain. Repeat with quiet and normal speaking voices to verify
   that you can still interrupt.
5. While idle, unplug and reconnect the receiver. Confirm that hands-free mode
   resumes capture and answers another question. If PipeWire changes its defaults
   after reconnecting, select the G535 again and relaunch voice mode.

##### Verify the farewell

1. Start `isaac voice --hands-free` with the SELENE identity and a working TTS
   provider. Say “Selene, quit.” Keep speaking while the farewell plays and
   verify that it plays once, finishes before the CLI exits, and triggers no
   additional microphone turn.
2. Repeat with `isaac voice`. Check a spoken “quit” after pressing Enter,
   `/q` at the prompt, and Ctrl+C in fresh sessions. Each should finish with
   the same sentence. With TTS unavailable, the sentence should appear once
   as text and the command should still exit.

##### Hands-free sensitivity and timeouts

Each VAD frame is 30 ms. Energy thresholds use normalized microphone RMS.

| Variable | Default | Effect |
| --- | --- | --- |
| `ISAAC_VOICE_VAD_MODE` | `2` | WebRTC aggressiveness, from 0 to 3. |
| `ISAAC_VOICE_VAD_ENERGY` | `0.005` | Minimum RMS for speech in quiet. |
| `ISAAC_VOICE_VAD_ONSET_FRAMES` | `5` | Consecutive speech frames required in quiet (150 ms). |
| `ISAAC_VOICE_VAD_SILENCE_S` | `0.55` | Pause that ends an utterance. |
| `ISAAC_VOICE_BARGE_IN_ENERGY` | `0.012` | Minimum RMS during playback and its tail. The quiet threshold remains a floor. |
| `ISAAC_VOICE_BARGE_IN_ONSET_FRAMES` | `4` | Speech frames required during playback and its tail, with one missed frame allowed (120–150 ms). |
| `ISAAC_VOICE_ECHO_TAIL_S` | `0.15` | Time after playback that the stricter settings remain active. |
| `ISAAC_VOICE_LLM_TOKEN_TIMEOUT_S` | `60` | Max wait for the first or next direct-response model chunk. Also used as the Ollama HTTP timeout in voice guard and perception calls. |
| `ISAAC_VOICE_TTS_SEGMENT_TIMEOUT_S` | `15` | Max wait for synthesis of each segment. |

If playback triggers interruptions, lower headphone volume or mic gain first.
Then raise `ISAAC_VOICE_BARGE_IN_ENERGY` or
`ISAAC_VOICE_BARGE_IN_ONSET_FRAMES` and repeat the quiet test. If your speech
misses interruptions, lower one value at a time and repeat both tests. Install
the `[voice]` extra to use WebRTC VAD. The energy fallback can react to sustained
non-speech sounds. The playback gate relies on headset isolation and may miss
quiet speech or trigger on loud leakage. For open speakers, PipeWire can supply
an echo-canceled virtual source and sink. Route both capture and playback
through that pair so PipeWire has a playback reference.
[PipeWire echo cancellation](https://docs.pipewire.org/page_module_echo_cancel.html)

The direct-response route streams generated sentences. Routes that supply a final
graph message play it after the graph finishes. A slow model or Edge connection
can leave gaps between sentences. Barge-in stops playback and invalidates the
previous turn immediately. If a graph node is already executing a tool, it
finishes under its existing policy before the latest captured request is
processed. The microphone stays active and keeps only the newest pending
utterance.

The runtime logs JSON metric payloads on stderr keyed by `turn_id`. The
`speech_endpoint` interval starts at the last voiced frame.
`stt_transcription` measures local STT, including WAV preparation.
`first_llm_token`, `first_tts_segment`, `reply_text_ready`, and
`first_spoken_audio` start when the graph is submitted. They mark the first
answer token, the first synthesis request, the complete answer reaching the
terminal, and the first samples handed to PortAudio, respectively.
`barge_in_cancel` measures from confirmed speech onset to playback abort, or
to turn invalidation when audio is idle. These timings exclude residual
hardware buffering. The metrics contain no audio or transcripts.

### Vision one-shot

```bash
isaac vision ~/Pictures/screen.png --prompt "What error is this dialog showing?"
```

### Self-improvement

```bash
isaac improve            # one cycle on demand
isaac improve --report   # cycle + show curation decisions
```

### Provider / model inspection

```bash
isaac providers          # all providers + ollama install list
isaac models list        # the good/better/best preset ladder
```

### Telegram + scheduler daemon

```bash
isaac serve
```

## 6. CLI reference

| Command                     | Description                                 |
| --------------------------- | ------------------------------------------- |
| `isaac desktop`             | Native Windows agent application            |
| `isaac ui`                  | Graphical chat, activity, and browser view  |
| `isaac run`                 | Rich text REPL                              |
| `isaac run --classic`       | Plain `print()` REPL                        |
| `isaac voice [--hands-free]`| Voice REPL                                  |
| `isaac vision <path>`       | Ask the local VLM about an image            |
| `isaac improve [--report]`  | Run one self-improvement cycle              |
| `isaac providers`           | List providers + Ollama models              |
| `isaac models [list\|show\|recommend\|use]` | Good/better/best model presets |
| `isaac eval-toolcalls`      | Measure tool-call reliability on a model    |
| `isaac serve`               | Telegram gateway + heartbeat scheduler      |
| `isaac audit [--verify]`    | View / verify the audit chain               |
| `isaac memory "<query>"`    | Query the unified memory system             |
| `isaac tools`               | List registered tools                       |
| `isaac connectors`          | List connectors and availability            |
| `isaac cron …`              | Manage background cron tasks                |
| `isaac tokens …`            | Manage capability tokens                    |

Scheduled tasks are created inert by default. To authorize a task to run
without a live prompt, make that choice explicit when adding it:

```bash
isaac cron add --name "Hourly check" --schedule "0 * * * *" \
  --command "web_search:query=status" --approve-unattended
```

Critical constitutional blocks still apply to approved tasks. Generated-skill
verification also requires a running Docker engine by default; the
`ISAAC_SKILL_VERIFICATION_REQUIRE_SANDBOX=false` escape hatch is intended only
for trusted development tests.

## 7. Running Tests

```bash
pytest -v
```

## 8. Project Structure (v1.6.2)

```
src/isaac/
├── __init__.py
├── __main__.py
├── cli.py                       # Typer CLI: run, serve, voice, vision,
│                                # improve, models, audit, memory, …
├── identity/
│   └── soul.py                  # Personality + soul loader
├── config/
│   └── settings.py              # Pydantic settings (ALL env vars)
├── core/
│   ├── state.py                 # IsaacState TypedDict
│   ├── graph.py                 # LangGraph builder (telemetry-wrapped)
│   ├── transitions.py           # Conditional edge routing
│   └── telemetry.py             # NEW — track_node / track_skill decorators
├── llm/
│   ├── providers/               # NEW — first-class provider builders
│   │   ├── ollama.py
│   │   ├── llamacpp.py
│   │   ├── openai_compat.py
│   │   ├── openai.py
│   │   └── anthropic.py
│   ├── multimodal_router.py     # NEW — (modality × complexity) router
│   ├── provider.py              # legacy tier factory (kept)
│   ├── router.py                # legacy complexity router (kept)
│   └── prompts.py
├── multimodal/                  # NEW
│   ├── voice/
│   │   ├── stt.py               # Whisper backends
│   │   ├── tts.py               # Piper / Coqui / pyttsx3
│   │   └── audio_io.py          # mic + speaker + VAD
│   ├── vision/
│   │   ├── vision_lm.py         # local VLM wrapper
│   │   └── screen_capture.py
│   └── input.py                 # unified multimodal HumanMessage builder
├── improvement/                 # NEW — self-improvement engine
│   ├── performance.py
│   ├── skill_curation.py
│   ├── prompt_evolution.py
│   ├── self_critique.py
│   └── engine.py
├── memory/                      # 5-layer memory (unchanged in 0.3.0)
├── nodes/                       # cognitive graph nodes
├── skills/connectors/           # external connectors
├── background/                  # cron daemon
├── sandbox/                     # Docker sandbox management
├── security/                    # audit, capabilities, guard
├── scheduler/                   # heartbeat + improvement_job
├── interfaces/
│   ├── repl.py
│   ├── voice_repl.py            # NEW — conversational voice loop
│   ├── terminal_ui.py
│   └── telegram_gateway.py
├── tools/
└── arc/
```

## License

[Apache License, Version 2.0](LICENSE).
