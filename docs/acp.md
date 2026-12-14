# ACP: Freehand in an editor or another client

`freehand acp` exposes Freehand over the stable [Agent Client Protocol v1](https://agentclientprotocol.com/).
The client starts a local process and exchanges newline-delimited JSON-RPC on stdin/stdout. This is not a network
server. stdout is reserved for the protocol; diagnostics go to stderr.

## Start here

Install Freehand and sign in from a terminal first:

```bash
freehand login                     # or any provider login described in usage.md
command -v freehand                # use this absolute path in your client's configuration
```

The agent uses the same credentials, provider settings and sessions as the terminal and browser interfaces. It does
not require a particular model provider. There is no interactive login over ACP; if credentials are missing, the
prompt fails with instructions to run `freehand login`.

Set defaults through Freehand's normal configuration, or put per-process overrides **before** `acp`:

```bash
freehand --provider openai-chat --api-base http://localhost:8000/v1 --model local-model acp
```

Overrides apply to new sessions, not to global defaults or the configuration of a loaded session. A client can
switch a session's saved connection, model, reasoning effort and automatic compaction; see **Session configuration**
below. Clients launched outside a terminal
may have a different `PATH` and environment; use an absolute executable path and arrange for any required API-key
environment variable to be inherited. Do not put keys in command-line arguments.

### Zed

In **Agent Settings → External Agents → Add Agent → Add Custom Agent**, add this to your Zed settings, replacing
`/absolute/path/to/freehand` with the result of `command -v freehand`:

```json
{
  "agent_servers": {
    "Freehand": {
      "type": "custom",
      "command": "/absolute/path/to/freehand",
      "args": ["acp"],
      "env": {}
    }
  }
}
```

Start a Freehand thread from the Agent Panel. See Zed's
[external-agent documentation](https://zed.dev/docs/ai/external-agents#custom-agents) for its current configuration UI.

### JetBrains AI Assistant

Open AI Chat's agent configuration (`acp.json`) and add a custom agent:

```json
{
  "agent_servers": {
    "Freehand": {
      "command": "/absolute/path/to/freehand",
      "args": ["acp"],
      "env": {}
    }
  }
}
```

Select Freehand in AI Chat. JetBrains can expose its IDE MCP server and user-configured MCP servers to agents; enable
only the ones you intend to use. See the
[JetBrains ACP documentation](https://www.jetbrains.com/help/ai-assistant/acp.html) for the relevant settings.
These snippets follow the clients' documented format; see **Verification** below for what
has actually been tested.

### Browser and other hosts

A host such as Chrome ACP or OpenBot can launch the same command and supply its tools through `mcpServers` in
`session/new` or `session/load`. A browser extension generally needs its own local bridge to start a stdio process;
`freehand acp` is not a WebSocket endpoint and does not itself provide browser-control tools. This is distinct from
`freehand web`, which displays Freehand's own browser interface.

## Supported protocol surface

- `initialize`: negotiates protocol version 1 and declares only implemented capabilities, including
  `sessionCapabilities` (`list`, `fork`, `resume`, `close`) and `_meta.steering` (on both `agentCapabilities._meta`
  and the top-level response `_meta`).
- `session/list`: discovers locally saved Freehand sessions (including sessions created in the CLI or browser
  interface), newest first, with `sessionId`, resolved absolute `cwd`, ISO-8601 UTC `updatedAt`, and `title` when
  available. Accepts an optional absolute `cwd` filter (matched by resolved directory) and an opaque `cursor` for
  pagination (50 sessions per page; returns `nextCursor` when more remain). Archived, symlinked and corrupt session
  directories are skipped; credentials, tokens, headers and private URLs are never returned.
- `session/new`: creates a normal Freehand session in an existing absolute `cwd`, then emits an
  `available_commands_update` notification listing the session's slash commands and skills.
- `session/prompt`: handles built-in slash commands, expands dynamic commands and skills, or starts a model turn that
  streams assistant text, reasoning when provided by the model, tool starts (with conservative `kind` and clickable
  `locations`), running command output, final tool status with structured `rawOutput`, turn-end snapshot-backed `diff`
  blocks when files changed, context-usage updates (`usage_update`) and compaction notices. The result reports the
  turn's stop reason and per-turn token `usage` when tokens were used. Invalid or unsupported content is rejected. A
  retry notice separates restarted model output; already-streamed partial text cannot be retracted over ACP.
- `session/cancel`: stops the model request and running command, including an active session MCP request. The original
  prompt resolves as `cancelled` after turn cleanup. A later prompt can continue the session.
- `session/load`: uses an exact Freehand session ID, replays saved messages, tools (with `kind`, `locations` and
  `rawOutput`), turn-end snapshot `diff` blocks and compaction notices, emits a `usage_update` when prior usage exists,
  binds the client's current MCP servers, and emits an `available_commands_update` and (when the session has a title)
  `session_info_update` after the `session/load` response. The supplied `cwd` must match the saved working directory.
  History is replayed, not re-executed.
- `session/resume`: attaches to an existing session without replaying history (`mcpServers` is optional and defaults to
  `[]`). It enforces the same `sessionId`, `cwd`, locking and MCP refresh rules as `session/load`, then emits
  `available_commands_update`, `usage_update` (if prior usage exists) and `session_info_update` (if titled) after the
  response.
- `session/fork`: forks an existing idle session into a new session ID without replaying history (`mcpServers` is
  optional and defaults to `[]`). The parent session stays untouched and its live MCP broker is never shared; the fork
  binds fresh client MCP servers and refreshes the model-visible MCP list when prior history exists. Supplying a
  different `cwd` (such as a new Git worktree) updates the fork's `workdir` and applies Freehand's project-trust
  decision for that directory without auto-trusting it, and skips copying the parent's file snapshots so `/diff` and
  `/undo` never reference the old directory. After the response, Freehand emits `available_commands_update`,
  `usage_update` (if prior usage exists) and `session_info_update`.
- `session/close`: cancels any running prompt on an open session, stops its session MCP broker and watcher, frees its
  slot in the per-process session limit, and returns `{}`. The saved session stays on disk and can be loaded or resumed
  later.
- `session/set_config_option` and the older `session/set_model`: switch the saved connection, model, reasoning effort
  or automatic compaction (below).
- `session_info_update`: emitted as a `session/update` notification with `title` and ISO-8601 UTC `updatedAt` when
  background automatic titling finishes, when `/rename <title>` succeeds, and after `session/load`, `session/resume`
  and `session/fork` when the session has a title.
- `_session/steering` and `_session/unqueue`: ACP extension methods for mid-turn steering, deferred follow-up queuing,
  and withdrawing undelivered follow-ups without changing ACP v1 `session/prompt` semantics (see below).

Text, resource links, embedded UTF-8 resources and supported images are accepted. Resource links are passed to the
model as references; the adapter does not fetch arbitrary URLs. Binary resources other than supported images and
audio are not supported. Image handling reuses Freehand's existing PNG/JPEG/GIF/WebP support, with up to eight images
per prompt; the selected model must also support images.

Different sessions can run concurrently in one process. A second `session/prompt` in an already-busy session is always
rejected with `-32000`, never silently turned into a steering message; clients that want mid-turn steering or follow-up
queuing use `_session/steering`. One ACP process owns each session's client MCP binding at a time. Closing
the connection cancels active turns and releases its MCP resources; saved history remains on disk.

There is no remote transport, v2 preview, client filesystem/terminal delegation, or ACP permission-request mechanism.
Commands run locally via Freehand's existing bash tool. Clients can discover saved sessions via `session/list` (or
retain returned IDs directly); `freehand sessions --all` also lists locally saved IDs in a terminal.

## Session configuration and model selection

`session/new`, `session/load`, `session/resume` and `session/fork` return the session's configuration options in
`configOptions` (current ACP) alongside `models` (the unstable models API that ACP has since removed, kept for older
clients). The model list is the one `/model` offers: the connection's saved list, otherwise the provider's model list.
The session's current model is always included, so if the provider lists no models, that model is the only choice.

```json
{"sessionId": "…",
 "configOptions": [
   {"id": "connection", "name": "Connection", "type": "select", "currentValue": "work",
    "description": "Saved provider connection used from the next turn, and for new sessions.",
    "options": [{"value": "work", "name": "Work", "description": "openai-responses · gpt-a"},
                {"value": "local", "name": "Local", "description": "openai-chat · local-b"}]},
   {"id": "model", "name": "Model", "category": "model", "type": "select", "currentValue": "gpt-a",
    "description": "Used from the next turn of this session, and for new sessions.",
    "options": [{"value": "gpt-a", "name": "gpt-a"}, {"value": "gpt-b", "name": "gpt-b"}]},
   {"id": "reasoning_effort", "name": "Reasoning effort", "category": "thought_level", "type": "select",
    "currentValue": "high", "options": [{"value": "low", "name": "low"}, {"value": "high", "name": "high"}]},
   {"id": "compaction", "name": "Compaction", "type": "select", "currentValue": "off",
    "description": "Automatically summarize older context when nearing the context window.",
    "options": [{"value": "off", "name": "Off"}, {"value": "auto", "name": "Auto"}]}],
 "models": {"currentModelId": "gpt-a",
            "availableModels": [{"modelId": "gpt-a", "name": "gpt-a"}, {"modelId": "gpt-b", "name": "gpt-b"}]}}
```

- `connection` (`type: "select"`): included when two or more saved connections exist in Freehand's settings (omitted
  when only one connection is configured). Each option lists a saved connection's name, provider and default model
  without exposing API keys, tokens, headers or private URLs. If a session runs with an unsaved connection (for
  example from CLI overrides or a deleted profile), an extra entry represents the current session so `currentValue`
  remains valid. Switching connections updates the session's provider settings, converts the transcript when the
  provider API changes (such as `openai-responses` ↔ `openai-chat` ↔ `anthropic`), activates the connection globally
  for new sessions, and refreshes the returned `model` and `reasoning_effort` options.
- `model` (`category: "model"`, `type: "select"`): the model for this session and new sessions on the same connection.
- `reasoning_effort` (`category: "thought_level"`, `type: "select"`): present only when the selected model's effort
  can be set, listing the levels that model accepts.
- `compaction` (`type: "select"`, values `"off"` and `"auto"`): always present. Toggling it updates
  `compaction.enabled` while preserving any configured token budgets (`threshold_tokens`, `reserve_tokens`,
  `keep_recent_tokens` and `model_overrides`).

- `session/set_config_option` `{sessionId, configId: "connection" | "model" | "reasoning_effort" | "compaction", value}`
  returns the complete `{"configOptions": [...]}`. Switching `connection` or `model` can change the `model` and
  `reasoning_effort` options.
- `session/set_model` `{sessionId, modelId}` returns `{}` and sends a `config_option_update` with the new options.
- Unknown option IDs, unknown connection IDs, models the list does not offer, efforts the model does not take, invalid
  compaction values, and boolean values are rejected with `-32602`.

Switches are saved in the session's `config.json`, so later turns and `session/load` use them, and also update the
matching global default for new sessions. A switch that arrives during a prompt is accepted and reported as the
current value, but takes effect when that turn ends (in order: connection, model, reasoning effort, compaction),
because a turn does not change connection or model halfway. Before that prompt's result, a `config_option_update`
notification reports the options that were actually applied.

## Slash commands and dynamic skills

Right after responding to `session/new`, `session/load`, `session/resume` and `session/fork`, Freehand sends a
`session/update` notification with `sessionUpdate: "available_commands_update"` and `availableCommands` so clients can
populate a `/` command menu. Sending the update after the `session/new` and `session/fork` responses guarantees the
client already knows `sessionId`.

Built-in local commands execute inside `session/prompt`, stream their output via `agent_message_chunk`, and resolve
with `stopReason: "end_turn"`:

- `/compact`: run context compaction immediately (requires credentials, respects session locking and `session/cancel`,
  emits compaction notices and `usage_update`, and includes per-turn `usage` when tokens were used).
- `/undo`: restore files changed since the last message via the session's checkpoints.
- `/diff [all | path]`: show file changes since the last message (or `all` since the first checkpoint), optionally
  narrowed to a path within the session working directory. Long patches are clipped cleanly.
- `/status`: show session ID, title, directory, model, reasoning effort, context usage, cost, project trust and MCP
  server names.
- `/usage`: show session model/tool calls, token breakdown (input, cached, cache write, output, reasoning) and cost.
- `/rename <title>`: set the session's title and emit a `session_info_update` notification.
- `/skills`: list available skills for this session.
- `/mcp`: list configured global and session MCP servers by name and source only (never credentials, headers,
  environment values or private URLs).
- `/help`: list built-in and session-specific slash commands.

Local commands other than `/compact` do not require model credentials. Attaching images to any built-in local command
is rejected with `-32602`.

Dynamic prompt-expanding commands come from Freehand's built-in `/init` and `/review`, discovered skills, and custom
Markdown commands (`~/.freehand/commands/*.md` and `<repo>/.freehand/commands/*.md`). They expand their prompt text
with any supplied arguments (and work with attached images or embedded resources) before running a normal model turn.
Project-local commands and skills are advertised and expanded only when the session's project is trusted
(`project_instructions` is not `false`). Prompts starting with a filesystem path such as `/etc/hosts` or an unknown
`/name` pass through to the model untouched.

## Mid-turn steering and message queuing

ACP v1 keeps `session/prompt` strictly single-flight per session: sending a second `session/prompt` while a turn is
running always returns `-32000` so standard ACP v1 clients never experience silent turn overlap. To expose Freehand's
native mid-turn steering and deferred follow-up queue without breaking v1 clients (and ahead of any future ACP v2
preview steering specification), Freehand implements the `_session/steering` and `_session/unqueue` ACP extension
methods.

`initialize` advertises steering support in both `agentCapabilities._meta` and top-level `_meta`:

```json
{
  "_meta": {
    "steering": {"supported": true, "modes": ["steer", "queue"], "unqueue": true}
  }
}
```

### `_session/steering`

Accepts the same `sessionId` and `prompt` content blocks as `session/prompt` (text, `resource_link`, embedded UTF-8
`resource` and supported images), plus an optional `_meta.steering` object:

- `mode`: `"steer"` (default) injects the message into the running turn at the model's next step (or live on providers
  that support mid-response steering); `"queue"` defers the message to run automatically as a follow-up turn once the
  current turn finishes. Any other value is rejected with `-32602`.
- `idleBehavior`: `"promptRequired"` (default) returns `{"outcome": "promptRequired"}` immediately if no turn is
  running so the client can issue a normal `session/prompt`; `"startNewTurn"` starts a normal turn when idle and
  resolves when that turn finishes with `{"outcome": "startedNewTurn", "stopReason": "…", "usage": {…}}` (omitting
  `usage` when no tokens were consumed). Any other value is rejected with `-32602`.

When a normal model turn is actively running:

- `mode: "steer"` returns immediately with `{"outcome": "injected", "mode": "steer", "queueId": "…"}`.
- `mode: "queue"` returns immediately with `{"outcome": "queued", "mode": "queue", "queueId": "…"}`.

Dynamic prompt-expanding commands and skills expand on `_session/steering` just like `session/prompt`. Built-in local
slash commands (such as `/compact`, `/undo`, `/rename`) are rejected with `-32602` because they run via
`session/prompt` when idle. Steering or queuing while `/compact` or cancellation is active is rejected with `-32000`.

When a steered or queued follow-up is actually delivered to the model, Freehand emits `user_message_chunk`
notifications (for text and any attached images) in the live `session/update` stream at the point of delivery, matching
`session/load` replay without duplicating the initial `session/prompt` user message. Sending `session/cancel` cancels
the active turn cleanly and discards any undelivered steered or queued follow-ups so the original `session/prompt`
resolves with `stopReason: "cancelled"`.

### `_session/unqueue`

Withdraws an undelivered steered or queued follow-up before the model reads it.

- Params: `sessionId` (required), and `queueId` (nonempty string) and/or `text` (nonempty string); at least one of
  `queueId` or `text` is required (`-32602` otherwise).
- Returns `{"removed": true, "queueId": "…"}` when withdrawn before delivery.
- Returns `-32000` if the message has already been delivered to the model, does not exist, or cannot be withdrawn out of
  order.

## Usage, compaction and errors

- **Context window and cost (`usage_update`)**: after each model response during a turn, after compaction or a
  transcript edit (using the post-edit token estimate), and on `session/load`, `session/resume` and `session/fork` when
  the session has prior usage, Freehand emits a `session/update` with `sessionUpdate: "usage_update"`, `used` (tokens
  currently in context), `size` (configured `context_window`, or `0` when unknown), and
  `cost: {"amount": ..., "currency": "USD"}` when session cost is known and tracked.
- **Per-turn `usage` in `session/prompt`**: when a prompt consumes tokens, the response includes `"usage"` with the
  turn's deltas (`inputTokens`, `outputTokens`, `totalTokens`, plus optional `cachedReadTokens`, `cachedWriteTokens`
  and `thoughtTokens` when nonzero). Prompts cancelled before a model response completes omit `"usage"`.
- **Compaction visibility**: when context compaction runs during a turn, Freehand emits a start notice, a completion or
  skip notice, and an updated `usage_update` with the post-compaction estimate. Saved compaction notices are also
  replayed during `session/load`.
- **Stop and error diagnostics**: usage limits (`stopped_usage_limit`) and session cost limits (`stopped_max_cost`)
  return Freehand's safe summary. Provider, authentication and network failures are classified into actionable
  JSON-RPC errors (`-32000` for authentication failures, `-32603` for rate limits, quota, server and connection errors)
  without echoing raw provider bodies, API keys, tokens, headers or private MCP URLs.

## Tool calls, locations and inline diffs

Freehand keeps its single `bash` tool unchanged for the model and enriches the ACP `session/update` notifications that
clients display:

- **Conservative `kind` classification**: when a `bash` command parses as a single simple command with `shlex` and
  contains no shell operators (`|`, `;`, `&&`, `||`, `>`, `>>`, `<`, `&`, parentheses, backticks, `$(...)` or newlines)
  and no in-place edit or execution flags:
  - Read-only inspection commands (`cat`, `head`, `tail`, `nl`, `wc`, `ls`, `stat`, `file`, `tree`, `sed -n` without
    `-i`/`--in-place`/`-f`) are reported with `kind: "read"`.
  - Read-only search commands (`rg`, `grep`, `egrep`, `fgrep`, `ag`, `fd` without `-x`/`--exec`/`-X`/`--exec-batch`,
    `find` without `-exec`/`-execdir`/`-ok`/`-delete`, and `git status`/`diff`/`log`/`show`/`grep`/`ls-files` without
    `--output`) are reported with `kind: "search"`.
  - Everything else (including pipelines, redirects, multi-command scripts and `sed -i`) stays `kind: "execute"`.
- **Clickable `locations`**: command arguments that resolve strictly inside the session's `cwd` and exist as files on
  disk are emitted in `locations` (up to 10 entries) on `tool_call` both live and during `session/load` replay, with an
  optional 1-based `line` when clearly specified (for example `sed -n '10,20p' path` or `tail -n +15 path`). Paths
  outside `cwd`, escaping symlinks, directories and non-existent tokens are never emitted.
- **Structured `rawOutput`**: final `tool_call_update` notifications (live and during `session/load` replay) include
  `rawOutput: {"output": ..., "ok": bool, "status": str}` alongside the existing text `content` item.
- **Snapshot-backed inline `diff` blocks**: when a turn modifies files and snapshots are active, Freehand reads the
  before/after UTF-8 text from the turn's start and end snapshot commits and emits a completed `tool_call`
  (`kind: "edit"`, `status: "completed"`, title `"Edited <path>"` or `"Edited N files"`, `locations` inside `cwd`, and
  `rawOutput` with the file change stats list). `content` contains ACP `diff` items (`type: "diff"`, `path`, `oldText`,
  `newText` with `oldText: null` for created files and `newText: ""` for deleted files). Inline diffs are bounded to
  20 files, 64 KiB per file side and 256 KiB total; binary, non-UTF-8 or over-limit files are summarized in a brief
  text item instead of flooding stdio. Saved turn changes are replayed on `session/load` and degrade gracefully to a
  text summary without failing the turn or reload if snapshot commits are missing or unreadable.

## Session MCP

Clients may supply **stdio** servers (`name`, `command`, `args`, `env`) and **Streamable HTTP** servers (`type: "http"`,
`name`, `url`, `headers`). `env` and `headers` are arrays of `{ "name": "...", "value": "..." }` pairs, including when
empty. HTTP responses can be JSON or SSE; the deprecated standalone SSE transport is not supported. Loopback HTTP
URLs are allowed, so a host can expose local tools without publishing a server on the network.

- Client servers belong only to that session, alongside configured global servers. Duplicate names and collisions
  with global server names are rejected. Names use letters, digits, underscore, dot or hyphen, begin with a letter or
  digit and are at most 128 characters.
- The model sees the server names and uses the existing `freehand mcp tools/call` commands through bash. No MCP schemas
  become model tools. On load, the next prompt refreshes the model-visible list without altering the system prompt.
- Client-provided environment values and HTTP headers are literal, not expanded from `${VARIABLE}` on the agent host.
- Live MCP connections and stdio processes are reused within the session, never shared across sessions. Calls to the
  same server are serialized by rejecting overlapping calls as busy, rather than queueing work after cancellation.
- Credentials and connection specifications stay in memory and private pipes. Only names, removed-name markers and
  a private local socket address are persisted. Transport failures are sanitized, not echoed with their headers or
  URLs. Tool results are still ordinary model input and history: a server that returns a secret exposes that secret.
- Reconnecting requires fresh `mcpServers`; old URLs, environment values and headers are not restored from history.
  Removed, missing and disconnected bindings fail closed rather than falling back to a same-named global server.
  `freehand mcp add/remove` still explicitly edits global configuration.

Limits: 16 MiB per incoming ACP frame, 64 open sessions per process, 64 client MCP servers per session, and a maximum
120-second wait per session MCP call. Output buffering is bounded; a client that stops reading is disconnected
rather than allowed to hold the agent indefinitely. Command output uses the existing controller's display limit.

## Trust and permissions

**ACP is an integration, not a sandbox or approval layer.** Freehand still executes commands with the user's file,
network and credential access, without asking for ACP permission. Do not assume an editor's approval UI protects
these commands. Client-supplied stdio MCP servers execute code as the same user; use only trusted clients and servers.
Session isolation prevents accidental configuration crossover, not access by another process running as you.

Opening an ACP session does not automatically trust its project. Existing Freehand project-trust decisions determine
whether project instructions and skills are included, exactly as with other session entry points. Run Freehand
interactively in the project if you want to make that trust decision. See [security.md](security.md).

Freehand supports macOS and Linux, and Windows through WSL. In WSL the agent, `cwd`, command paths and loopback MCP
endpoint must be reachable from the same environment; a Windows host's `127.0.0.1` is not necessarily the agent's.
Native Windows execution is not added by this adapter.

## Verification

Offline subprocess tests run the actual `freehand acp` entry point against fake model and MCP servers: streaming,
file writes, cancellation during model wait/stream/commands, restart/load, session MCP isolation, HTTP authentication
and SSE responses, endpoint replacement, malformed input, slow clients and resource cleanup. No real model API or
personal Freehand home is used.

For an independent check with the official Python SDK (optional, pinned, not a production dependency):

```bash
uv run --no-sync --with agent-client-protocol==0.8.1 python tests/acp_sdk_smoke.py
```

This exercises initialization, session listing, a prompt, tool updates, actual long-command cancellation, process
restart, history load, resume, fork and another prompt. It does not skip cancellation and is not ACP certification.

The initial implementation was verified locally on macOS with these tests and the SDK check. **Interactive Zed,
JetBrains, Chrome ACP/OpenBot and WSL acceptance remain unverified.** Before claiming a particular client works, use
a clean temporary `FREEHAND_HOME` and demo project to check new → edit → running output → stop → load → continue,
plus an actual host-injected tool call where supported. Never capture screenshots from a personal Freehand home.
