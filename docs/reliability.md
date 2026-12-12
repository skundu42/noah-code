# Reliability and long-running sessions

Noah Code separates conversational persistence from host runtime persistence. The NOOA session
database stores conversation and snapshots; Noah's runtime database stores the state needed to
recover work safely: active runs, queued steering, file-operation intents, user interactions,
background jobs, external effects, usage, budgets, and a bounded operational event log.

## What survives a restart

A resumed session restores:

- conversation history, summaries, todos, mode, model, reasoning effort, and remembered session
  permissions;
- pending steering messages and attachment paths, in FIFO order;
- token, cost, and wall-clock budget counters;
- managed full-output artifacts and background-job logs;
- the persistent undo/redo journal and rolling Git checkpoints; and
- the original request and state of an interrupted run.

Resume the latest session for a repository or select an exact ID:

```bash
noah --continue .
noah sessions list .
noah --session SESSION_ID .
```

Inside the TUI, use `Ctrl+O`, `/continue`, or `/sessions SESSION_ID`.

## Startup recovery

At startup Noah performs recovery before accepting a new turn:

1. By default it acquires an exclusive lease for the canonical checkout. A second process must use
   a separate Git worktree, created with `/worktree create` or `noah worktree create`. Resuming an
   existing session opens the NOOA `0.0.13` SQLite database with `must_exist=True` (refusing to
   create ghost directories or empty DBs for missing session IDs) and inspects NOOA's lock owner
   (`read_lock_owner`), surfacing `locked by pid@host` in `/sessions`, `/resume`, and
   `SessionLockedError` messages on contention.
2. On startup/resume and `/new`, the host emits NOOA `0.0.13` `SessionResumed` and
   `SessionCleared` runtime lifecycle events and calls `await agent.aclose()` on teardown before
   closing LLM transports, tools, and SQLite storage.
3. It restores the latest atomic host-state generation, including usage and budget counters.
4. It rolls back workspace-tool file operations whose durable intent was recorded but never
   committed.
5. It verifies process identity before terminating orphaned background process groups. Durable logs
   remain readable after restart.
6. It expires approval or question prompts that belonged to the old process.
7. It restores queued steering and discovers the newest non-terminal run.

Running, recovering, retrying, and process-waiting runs continue automatically. A run that was
waiting for user input stays paused; the next user message continues that run instead of creating a
new one. Completed, failed, cancelled, and explicitly rejected work is never auto-resumed.

When an agent returns `WAIT`, Noah requires at least one live managed job. The host sleeps without
spending model calls and wakes when a job reaches a terminal state or steering arrives. On a
job wakeup, Noah refreshes workspace context and sends changed status to the model. Running
jobs take priority over older finished jobs. Use `await self.processes.status()` for durations and
the complete list.

## Tool execution and discovery

Noah's native coding loop offers a small set of typed tools alongside `execute_python`
and `return_result`. A plain user message enters the conversation directly. A provider
can then request a single operation without asking Python to parse or execute a cell.

| Direct tool | Example arguments | Purpose |
| --- | --- | --- |
| `ws_list` | `{"pattern":"*.py"}` | List matching paths |
| `ws_read` | `{"path":"app.py","lines":[1,40]}` | Read text with inclusive line numbers |
| `ws_search` | `{"pattern":"parse(","regex":false}` | Search for a literal string |
| `ws_edit` | `{"path":"app.py","old":"x = 1","new":"x = 2"}` | Replace a unique match |
| `ws_checks` | `{}` | Inspect recorded checks against the current workspace |
| `tool_search` | `{"query":"diagnostics"}` | Find available tools by topic |

These calls use the same workspace permissions, journal and verification checks as
Python. A failed direct call stops the remaining calls in its response. Earlier successful
calls stay applied. Use `await self.ws.apply_patch(changes)` for an atomic batch.

Repeated `ws_read` requests for the same path and range recheck permissions and
read the current file. Noah returns an unchanged marker or a unified diff when
that saves space. Diff line numbers are relative to the requested range. Pass
`{"path":"app.py","full":true}` to refresh the baseline. The in-memory cache holds
up to 16 reads of at most 32,000 characters each. Oversized previews stay bounded.
Compaction, pruning and a fresh session discard baselines. Python reads retain
their usual text and edit anchors.

For plain text requests, a source outline can supply declaration names, line
numbers and imports from named files or cached symbol and module matches. Noah
only uses already permitted sources, skips files over 128,000 bytes, and caps each
outline at 400 characters. Import detection uses the Python syntax tree and
best-effort patterns for other languages. An outline does not count as reading
the file for editing.

Discovery returns up to six short matches. Search again with an exact name such as
`lsp.diagnostics` for its signature, return type and any examples. In Python, call
`print(self.tools.search("diagnostics"))` or `print(self.tools.help("lsp.diagnostics"))`.
Python also supports retained variables, edit anchors, parallel reads and local filtering.

Before running a generated cell, Noah checks recognizable `self` calls against the
available signatures. It reports the line number for missing or unexpected arguments,
clear literal type mismatches and common `await` mistakes. An error anywhere in that
preflight prevents the whole cell from starting. Dynamic calls, unpacked arguments
and computed values still depend on runtime checks. This check does not roll back
code that fails after execution begins.

## Coding checkpoints

Once the prompt reaches 70% of the compaction budget, Noah projects the last
increase over the next two requests. If that would reach the budget, or usage
already reaches 90%, it checks for stale output. This early pass runs locally
and leaves the LLM summary threshold unchanged.

Noah keeps recent events intact and replaces large or duplicate
older outputs with recall links. The original text stays available through
`await self.ws.read_output(output_id)` within the output store's retention window.
The pruning pass preserves user input, direct edits, check results and scoped instructions.

When a narrative summary is needed, Noah adds a bounded snapshot of the current plan,
recent journaled file changes, explicit decisions and check statuses. Decision lines
begin with `Decision:` in user or assistant messages. The snapshot gives unresolved
checks priority over passing ones. It describes the workspace at compaction time.
Use `ws_checks` to refresh the evidence after another change. File mutations made
outside the workspace tools may be absent from the journal.

## File and external-effect safety

Direct workspace writes and atomic multi-file patches record their pre-images in the runtime
database before changing the checkout. A crash before the commit record restores those pre-images
on the next launch. Before rollback, the current contents and path metadata are saved in the session's
`recovery/` directory, whose location is reported at startup. This preserves repairs made after the
crash. If the backup cannot be saved, recovery stops before replacing that file. The persistent edit
journal used by `/undo` and `/redo` retains the newest 20 turns in memory and across restarts.

Workspace edit tools validate the complete contents of `.py` and `.pyi` files with Python's
compiler before recording or writing a change. A syntax error reports its location and leaves
the entire patch batch untouched. An already broken file must be repaired completely in one
write or patch. This checks syntax using Noah's Python interpreter, without importing or executing
the file; it does not establish type or behavioral correctness, and newer Python syntax may
require running Noah with a newer interpreter. Shell writes remain outside this preflight.

Inside CodeAct, `print(self.tools.help("ws"))` returns tool signatures, return shapes, and
executable examples through the sandbox. `self.tools.list()` lists supported groups. Read/search
anchors preserve the preimage for `await self.ws.replace(anchor, new_text)`; batch patches require
explicit `path`, `old`, and `new` fields. Invalid calls receive concise recovery guidance.

Git checkpoints are enabled by default. Noah captures them at turn boundaries and before mutating
shell commands, stores them under `refs/noah-code/checkpoints/<session>/`, and keeps the newest 50
by default. Capturing uses a temporary Git index and does not move `HEAD` or disturb the user's
index. Capture batches filter-free hashing and index updates,
so repository clean filters never execute during capture, and paths the permission engine
classifies as secrets (`.env`, key stores, credential files) are never staged into checkpoint
refs. Restore also excludes these paths, preserving their current contents and index entries.
Inspect and restore checkpoints with:

```text
/checkpoints
```

```bash
noah checkpoints list
noah checkpoints restore REF .
```

Structured GitHub calls and MCP calls whose tool names are classified as mutating use a durable
effect ledger. A completed identical call returns its recorded result. GitHub PR creation and
comments inspect the remote state after an ambiguous interruption; classified MCP mutations refuse
automatic replay and require the remote system to be checked first. Under NOOA `0.0.13`, MCP tools
returning `structuredContent` preserve typed `dict` values for CodeAct cells while showing concise
previews in the UI, and application-level `MCPToolError` (`isError`) failures are separated from
stdio transport disconnects so the server pool stays alive without spurious teardown or retries.
Per-server `tool_errors` vs. `transport_errors` health is surfaced in `/mcp`, `/health`, and
activity cards.

Long-running foreground shell commands approaching a CodeAct `CellDeadline` (`cell_timeout`) can
cleanly hand over to managed `ProcessTools` background jobs instead of losing work, emitting a TUI
toast pointing to `/work` (`F4`) and preserving clean `BashSession` recovery. When a turn is
interrupted mid-cell, NOOA `0.0.13` `ResultStatus.CANCELLED` partial stdout/stderr is preserved on
the activity card and in `F2` instead of being dropped.

Arbitrary shell commands cannot be made transactionally reversible. Noah marks turns that ran a
mutating shell command as potentially incomplete for `/undo`, and the pre-command Git checkpoint
is the recovery boundary. Commands may also modify untracked, ignored, generated, or external
state that Git cannot restore; inspect those effects explicitly after a crash.

## Provider resilience

Model requests have a deadline and retry only failures classified as transient, such as timeouts,
connection failures, rate limits, and supported 5xx responses. Noah uses exponential backoff with
jitter, respects numeric `Retry-After` values, and never retries authentication, invalid-request,
content-policy, or context-window errors through this path. Unsupported attachment formats and
provider image-count limits bypass transient retries and failover so NOOA `0.0.13` rejected-media
recovery and `ImageLimitRecovery` image collapse run immediately and surface a live recovery notice
in the TUI.

Fallback models are tried in configured order after the primary exhausts its attempts:

```toml
[reliability.retries]
max_attempts = 5
base_delay_seconds = 0.5
max_delay_seconds = 20
jitter_ratio = 0.2
request_timeout_seconds = 180
fallback_models = ["openrouter/anthropic/claude-sonnet-4", "openai/gpt-5-mini"]
```

A successful model response is not replayed by the retry wrapper. Tool execution begins only after
that response returns, and tool-side durability handles structured external mutations separately.

NOOA `0.0.13` CodeAct natively auto-continues truncated cells (`finish_reason == "length"`) up to
`MAX_LENGTH_RECOVERIES`, separates invalid `return_result` retries (`max_result_retries = 3`) from
transient provider retries, detects repeated tool calls via `LoopGuardTriggered` (surfaced as a
live TUI nudge/status notice), and raises typed `IterationLimitExceeded`, `RetryLimitExceeded`, and
`CodeSyntaxError` exceptions rendered with actionable recovery guidance. If a response consumes its
output allowance without producing any text or tool call, Noah's conversational reply adapter adds
an explicitly host-authored continuation notice instead of immediately abandoning the task. The
original response, finish reason, reasoning and usage remain available for audit, and continuation
stays within the existing iteration and budget limits.

## Bounds and unattended-operation controls

The defaults favor long-running work while keeping growth finite:

| Control | Default | Purpose |
| --- | ---: | --- |
| `processes.max_jobs` | `8` | Maximum managed background jobs |
| `processes.max_runtime_seconds` | `86400` | Per-job runtime ceiling (24 hours) |
| Background-job log cap | `4000000` bytes | Durable per-job JSONL log rotates, keeping the newest lines |
| `max_file_bytes` | `512000` | Whole-file reads above this require an explicit line range |
| `undo_blob_limit` | `2000000` | Per-file cap for undo/durable pre-images (larger edits are hash-only) |
| `reliability.interaction_timeout_seconds` | `86400` | Approval/question timeout |
| `reliability.artifact_max_bytes` | `2000000000` | Full-output artifact quota per session |
| `reliability.session_max_bytes` | `5000000000` | Total session-storage ceiling |
| `reliability.max_runtime_events` | `20000` | Retained operational events |
| `checkpoints.max_per_session` | `50` | Rolling Git checkpoint count |

Optional `[budget]` limits cap cumulative model tokens, estimated/provider-reported cost, or session
wall-clock time. Cost is computed per response from the provider's reported cost when present,
falling back to LiteLLM's pricing table (`completion_cost`), so `max_cost_usd` is enforced against
real charges. Counters persist across restarts:

```toml
[budget]
max_tokens = 500000
max_cost_usd = 25
max_seconds = 28800
```

When a session exceeds its storage quota, Noah refuses another model turn rather than allowing
unbounded growth. Delete sessions that are no longer needed with `noah sessions delete SESSION_ID`.

## Observability

### Verification evidence

Foreground and streamed check commands, subagents, background jobs, and persistent-terminal
commands share a bounded verification ledger. The agent can inspect it with
`await self.ws.checks()`. Each record includes the observed exit code, command, source, execution
directory when known, and workspace fingerprints before and after execution. Records persist with
the session and are included in `noah run --json` results.

Turn receipts recompute check status against the current workspace. A check becomes `stale` if
files changed during or after its execution; missing fingerprints produce `unknown`, and an
interrupted check is `incomplete`. A successful rerun supersedes the earlier attempt in the receipt.
Completion and verification are separate: `completed` means the agent finished its turn, while
the check records show the evidence available for its changes.

When the workspace changes during a CodeAct execution, Noah defers `DONE` if the latest observed
attempt for any command/directory in that execution is failed, stale, incomplete, running, or
unknown. A `WAIT` and its in-process continuation share the original workspace fingerprint
and check history, including checks that finish during the pause. Noah asks the model to repair
and rerun the check within the existing iteration and budget limits, or return `NEED_INPUT`
with the blocker. Read-only investigations may report failures and
finish, including read-only children sharing a parent's failed checks. Simple edits with no
recorded checks are not blocked. This guard does not invent tests or
guarantee task correctness. Common test commands, including `python -m unittest`, are recorded.

Fingerprints use file metadata and symlink targets without reading file contents. In Git checkouts
they cover every tracked file and non-ignored untracked files outside common cache, build and
vendor directories. Outside Git those directories are also excluded. Test-generated `__pycache__`
files therefore do not stale their own results, while tracked files in those directories still
count. Ignored artifacts, external dependencies, and metadata-preserving edits are outside this
check. Commands containing shell chaining, redirection, or expansion are
not credited as individual checks because their exit code cannot establish each check's result.

### Runtime status

Use `/health` during idle or active work. It reports runtime database and artifact sizes, pending
inbox items and interactions, live jobs, retained runtime events, the current non-terminal run,
CodeAct sandbox isolation & `env_allowlist` scrubbing posture, and NOOA `0.0.13` harness telemetry
(length recoveries, loop-guard nudges/stops, rejected-media recoveries & image-limit collapses,
MCP `tool_errors` vs. `transport_errors`, and resolved OTLP endpoint with HTTPS-upgrade status).
Use `/status` for workspace/session state plus compact sandbox & harness posture, `/tokens` for
model, cache usage, and harness telemetry counters, `F2` for activity (including cancelled partial
output, MCP error classification, and captured-media badges), `await self.processes.status()` and `await self.processes.logs(job_id)`
for managed jobs, and `/trace` for the resolved tracing destination (including automatic HTTP-to-HTTPS
fallback probing via `nooa.tracing.resolve_otlp_endpoint`) and harness counters.

Tracing is enabled by default. Without an explicit `tracing.jsonl_dir`, JSONL traces are stored
inside the session directory so they follow the same ownership and storage limits. Subagent spans
automatically inherit the parent CodeAct cell's trace context via `capture_trace_context` /
`attach_trace_context` and are named `subagent:<name>`.
