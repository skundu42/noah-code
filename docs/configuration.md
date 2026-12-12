# Configuration, permissions, and updates

## Configuration

Configuration is merged in this order, with later layers taking precedence:

1. Built-in defaults.
2. User config at `~/.config/noah-code/config.toml`.
3. Project config at `.noah-code/config.toml`.
4. `NOAH_CODE_*` environment variables.
5. CLI flags.

### Default permissions and model setup

Noah runs in **Auto** permission mode by default (`auto_approve = true`, `yolo = false`) with no
blocking first-run prompt. Routine actions are approved automatically without prompting on every
step while protective denies and risky-action approvals remain enabled:

| Choice | Behavior |
| --- | --- |
| Auto (default) | Approve routine actions automatically; block interpreters and keep protective denies and risky-action approvals. |
| Normal | Ask before commands that need approval; keep protective blocks enabled. |
| YOLO | Skip permission checks and approval prompts; use only in isolated, trusted workspaces. |

Existing explicit user config settings are respected. Override the permission mode for one launch
with `--permissions normal|auto|yolo`, or `--auto` / `--yolo` (conflicting choices are rejected).
`NOAH_CODE_AUTO=1` / `NOAH_CODE_AUTO=true` selects Auto, and `NOAH_CODE_AUTO=0` /
`NOAH_CODE_AUTO=false` selects Normal; both clear a saved YOLO setting for that launch. Explicit
CLI choices take precedence over the environment. To persist a different default in
`~/.config/noah-code/config.toml`, set both top-level booleans (`auto_approve = false` and
`yolo = false` for Normal, `auto_approve = true` and `yolo = false` for Auto, `auto_approve = false`
and `yolo = true` for YOLO). Model configuration and build/plan mode remain separate, and the
execution sandbox is unchanged.

If no default model is saved yet, Noah first checks whether a supported provider API key is already
exported in the environment (for example `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`,
`OPENROUTER_API_KEY`, or `GEMINI_API_KEY`) or stored in `~/.local/share/noah-code/auth.json`. When a
ready provider is found, Noah auto-selects a sensible coding default for that launch without opening
a setup modal (override anytime with `--model`, `/model`, or `Ctrl+L`). Otherwise, the TUI opens the
1-step Quick Model Picker directly with **Codex / ChatGPT account**, **Google AI Account**, local **Ollama**, popular
coding models, and **+ Configure provider / API key wizard…**. Selecting a model saves it as the
top-level `model` in `~/.config/noah-code/config.toml` and stores provider credentials separately in
Noah's private auth file. The classic `--console` frontend retains a line-oriented model prompt for
environments that cannot open the TUI.

An explicit `noah --model MODEL` on the first launch is saved without prompting. Project config,
`NOAH_CODE_MODEL`, and later `--model` flags still override the user default according to the
precedence above. Non-interactive commands such as `noah run`, `doctor`, and `config show` never
open the onboarding prompt.

Inside an interactive session, switch only the current session or replace the global default:

```text
/model
/model openai/MODEL_NAME
/model --global anthropic/MODEL_NAME
```

Bare `/model` opens a guided TUI flow: search for a provider, connect your Codex account or enter
an API key in a masked field, choose a model, and select reasoning effort. Noah saves API keys in
`~/.local/share/noah-code/auth.json`, using the same provider-keyed record shape as OpenCode.
The containing directory uses mode `0700` and the file uses mode `0600`. If the file cannot be
written, the key remains active only in the current Noah process and the TUI says so. Keys are
never written to Noah configuration or session metadata. `XDG_DATA_HOME` relocates the data root.

Model switches take effect between turns and are stored in the current session metadata, so a
resumed session continues with its most recently selected model. A session-only `/model MODEL`
does not change the user configuration or affect new sessions.

### Google AI Account

Install [Antigravity CLI](https://antigravity.google/docs/cli/installation/) on the machine
running Noah. Check that `agy acp --help` lists `--login`. Run `agy update` if needed.
For a personal Google account, sign in and set the default with

```bash
noah providers login antigravity
```

This runs Google's interactive `agy acp --login` and saves `antigravity/auto` after success.
If already signed in, select **Google AI Account (Antigravity)** under `/model`.
The picker detects the CLI on PATH. Google verifies access when the session starts.
Choose the model in Antigravity. Google controls the available models, limits and billing.

Noah launches [Antigravity over ACP](https://antigravity.google/docs/cli/acp/) with
`--sandbox` in the current workspace. It sends the current prompt with expanded text
references. Antigravity runs its own tools under its own settings. Noah shows tool progress
and asks for one-time approval for requests Antigravity sends to the client. A headless
run rejects those requests. Actions allowed internally by Antigravity can happen without
a Noah prompt. Review Antigravity permissions before using this route in a repository.

Use build mode. Follow-ups share the live agent session. Cancellation, switching agents
or restarting Noah starts a fresh conversation on the next turn. Noah does not replay
previous prompts, forward image attachments or apply its native CodeAct verification,
file journal or token budgets to Antigravity. Use `gemini/MODEL_NAME` with a Gemini API
key for the native Noah harness.

### Codex / ChatGPT account

Choose **Codex / ChatGPT account** in the first-run provider picker or `/model`.
Install the [official Codex CLI](https://learn.chatgpt.com/docs/cli), version 0.153.4 or newer,
and complete the browser sign-in shown by Noah. Then choose a model from Codex's model list
and select reasoning effort. In the console's first-run model prompt, enter `codex`.

```bash
noah providers login codex
# For SSH or a machine without a browser:
noah providers login codex --device-code
# Select a known Codex model explicitly:
noah providers login codex --model MODEL_NAME
```

The saved route is `codex/MODEL_NAME`. This uses your ChatGPT account's Codex access and usage
limits; it does not require `OPENAI_API_KEY`. Available models and reasoning levels depend on
your account and Codex version. Codex account usage is not metered as API-dollar spend by Noah.
Token usage is recorded when Codex reports it; calls handed back to Noah for tool execution may
end before usage arrives. Use a time budget for a local cap, and check Codex for account limits.

Sign-in uses the [official app-server account flow](https://learn.chatgpt.com/docs/app-server#auth-endpoints)
over a local stdio process. Codex stores and refreshes credentials in
`~/.local/share/noah-code/codex` (`$XDG_DATA_HOME/noah-code/codex` when set), with owner-only
access. Noah does not copy credentials from the desktop app or the regular Codex CLI login.
The first connection requires sign-in; subsequent connections reuse Noah's Codex login.
OAuth tokens never enter Noah config, its API-key store, or session history. Cancel the
sign-in dialog to stop a pending login without changing the selected model.

Noah continues running its own tools and enforcing your chosen Normal, Auto, or YOLO mode.
The adapter uses ephemeral Codex threads with environment access disabled; Codex does not
run commands or edit the workspace itself. This integration uses experimental app-server
fields and requires the version check above. Unsupported protocol behavior fails with an
error instead of falling back to a different provider or bypassing Noah permissions.
Sampling overrides (`temperature`, `top_p`, `seed`) and per-call `max_tokens` are not supported
by this transport; remove them from Noah settings when selecting an account model.

### Bring your own API provider

Enter `/model` for the common provider → API key → model flow. Run `noah providers list` or open
`/providers` in the TUI for advanced, secret-free setup. Noah supports
LiteLLM's provider routing and includes guided presets for OpenAI, Anthropic Claude, OpenRouter,
Google Gemini, Groq, Mistral, xAI, DeepSeek, Together AI, Perplexity, Azure OpenAI, Amazon
Bedrock, and local Ollama.

For scripting, export credentials before starting Noah and select a provider/model:

```bash
# OpenAI
export OPENAI_API_KEY="..."
noah providers add openai --model MODEL_NAME

# Anthropic Claude
export ANTHROPIC_API_KEY="..."
noah providers add anthropic --model MODEL_NAME

# OpenRouter
export OPENROUTER_API_KEY="..."
noah providers add openrouter --model PROVIDER/MODEL

# Google Gemini (GOOGLE_API_KEY is also accepted)
export GEMINI_API_KEY="..."
noah providers add gemini --model MODEL_NAME
```

Use `--no-set-default` to print a one-launch command without changing Noah's global default.
Inside Noah, `/providers use openrouter PROVIDER/MODEL` switches the current session and saves the
new global default.

For vLLM, LM Studio, llama.cpp, a company gateway, or another OpenAI-compatible API, create a
secret-free NOOA model alias:

```bash
export COMPANY_LLM_API_KEY="..."
noah providers add custom \
  --alias company-llm \
  --model MODEL_ID \
  --base-url https://llm.example.com/v1 \
  --api-key-env COMPANY_LLM_API_KEY
```

The alias is stored in `~/.config/nooa/llm_config.yaml` with mode `0600`. Only the environment
variable's name is stored. For an unauthenticated local endpoint, omit `--api-key-env`. You can
then use the alias anywhere a model is accepted: `noah --model company-llm .` or
`/model company-llm`.

Live local-runtime model discovery probes Ollama (`/api/tags` + `/api/show`, default
`http://localhost:11434`, override with `OLLAMA_API_BASE`) and OpenAI-compatible local servers
using their standard default ports or environment overrides:

- `LM_STUDIO_API_BASE` (default `http://localhost:1234/v1`)
- `VLLM_API_BASE` (default `http://localhost:8000/v1`)
- `LLAMACPP_API_BASE` (default `http://localhost:8080/v1`)

Example user configuration:

```toml
model = "gpt-4o-mini"
reasoning_effort = "default" # default, none, minimal, low, medium, high, or xhigh
lightweight_model = "gpt-4o-mini"
mode = "build"
auto_approve = true   # Auto mode by default; set false for Normal mode
yolo = false
max_iterations = 40
cell_timeout = 120
command_timeout = 60
max_output_chars = 16000

[efficiency]
profile = "fast"          # "fast", "balanced", or "deep"
strategy = "lean"         # "standard" is the comparison fallback
deterministic_titles = true
memory_distillation = "heuristic" # "off", "heuristic", or "always"
lazy_mcp = true           # catalog servers without attaching them at start; false attaches eagerly
incremental_reads = true
semantic_context = true
adaptive_routing = true
adaptive_reasoning = true
predictive_pruning = true
context_token_budget = 64000 # optional compaction ceiling when explicitly set
max_output_lines = 250
max_search_results = 100
max_file_results = 500
tool_output_retention_hours = 24
subagent_result_max_chars = 4000
max_concurrent_subagents = 3

[lsp]
enabled = true
timeout_seconds = 5
max_symbols = 300
post_edit_diagnostics = true     # fast bounded diagnostics after edit/write/apply_patch
post_edit_timeout_seconds = 1.5  # short per-edit budget (0.05..15s); cold warmup stays async
use_project_binaries = true      # prefer node_modules/.bin and .venv/bin before PATH/toolchains
max_clients = 12                 # LRU cap on concurrent (project_root, server) clients (1..64)
disabled_languages = []          # e.g. ["yaml", "html"] to disable specific languages
# Trusted user config may override any of 35+ language server commands:
# servers.python = ["basedpyright-langserver", "--stdio"]
# servers.typescript = ["vtsls", "--stdio"]

[processes]
max_jobs = 8
max_runtime_seconds = 86400 # 24 hours
max_buffer_chars = 64000
stop_grace_seconds = 2

[sampling]
# Omit values to use provider defaults.
# temperature = 0.2
# top_p = 0.95
# seed = 42

[budget]
# Persistent session-wide limits; omitted values are unlimited.
# max_tokens = 500000
# max_cost_usd = 25
# max_seconds = 28800

[checkpoints]
enabled = true
max_per_session = 50
capture_before_mutation = true

[reliability]
auto_resume_interrupted_runs = true
interaction_timeout_seconds = 86400
artifact_max_bytes = 2000000000
session_max_bytes = 5000000000
max_runtime_events = 20000
workspace_lease = true

[reliability.retries]
max_attempts = 5
base_delay_seconds = 0.5
max_delay_seconds = 20
jitter_ratio = 0.2
request_timeout_seconds = 180
fallback_models = []

[hooks]
# pre_tool = [{ match = "ws_*", command = "./scripts/pre-tool-check" }]
# post_tool = [{ match = "*", command = "./scripts/audit-tool" }]

[ui]
theme = "atom-one-dark" # built-in name, "auto", or custom JSON theme slug
animations = true
frontend = "tui"       # "tui" or "console"
markdown = true
show_reasoning = false
favorite_models = []   # starred models shown first in the 1-step Ctrl+L picker
recent_models = []     # up to 12 most recently selected models
# Optional leader keybind overrides (user config only; see [keybinds] below):
# [ui.keybinds]
# leader = "ctrl+x"

# Top-level [keybinds] (user config only; takes precedence over [ui.keybinds]):
# [keybinds]
# leader = "ctrl+a"
# models = "p"
# diff = "ctrl+a g"
# queue = "unbind"

[summarization]
policy = "token_budget" # or "none"
trigger_ratio = 0.35
preserve_recent = 6
target_chars = 2500

[tracing]
enabled = true
# Local traces remain available without a collector.
jsonl_enabled = true
# jsonl_dir = "~/.local/share/noah-code/traces"
# Send traces, metrics, and structured logs over OTLP/HTTP.
# otlp_endpoint = "http://localhost:4318"
logs_enabled = true
metrics_enabled = true
# Sensitive agent content is excluded unless explicitly opted in.
capture_content = false
max_span_attributes = 256
max_attribute_length = 4096
metric_export_interval_millis = 30000
export_timeout_millis = 5000

[daemon]
enabled = true                 # auto-start and attach to the local AF_UNIX daemon
idle_timeout_seconds = 1200    # auto-shutdown after idle seconds (0 disables idle shutdown)
max_sessions = 16              # maximum concurrent open sessions in the daemon (1..64)
history_limit = 4096           # in-memory SSE replay buffer per open session (1..10000)

[updates]
check_enabled = true           # false disables background PyPI version checks
auto_install = false
interval_hours = 24
```

The background daemon pre-warms agent and LLM modules off the event loop when it starts (pass
`--no-prewarm` when invoking `python -m noah_code.daemon` directly to disable prewarming).

Supported environment overrides include:

- `NOAH_CODE_MODEL`
- `NOAH_CODE_LIGHTWEIGHT_MODEL`
- `NOAH_CODE_REASONING_EFFORT`
- `NOAH_CODE_AUTO` — set to `0`/`false` for Normal mode or `1`/`true` for Auto mode (default is Auto)
- `NOAH_CODE_SESSION_DIR`
- `NOAH_CODE_MODE`
- `NOAH_CODE_EFFICIENCY`
- `NOAH_CODE_MAX_ITERATIONS`
- `NOAH_CODE_UNSAFE_INPROCESS`
- `NOAH_LOCAL` (or `NOAH_CODE_LOCAL`) — bypass the background daemon and run in-process (same as `--local`)
- `NOAH_DAEMON_IDLE_TIMEOUT` (or `NOAH_CODE_DAEMON_IDLE_TIMEOUT`) — override `daemon.idle_timeout_seconds` (`0` disables idle shutdown)
- `NOAH_DAEMON_DIR` — override the daemon runtime directory
- `NOAH_CODE_AUTO_UPDATE`
- `NOAH_CODE_NO_UPDATE_CHECK` — disable background PyPI update checks (same as `updates.check_enabled = false`)
- `NOAH_TERMINAL_THEME` (`dark` or `light` hint when `ui.theme = "auto"`)
- `TAVILY_API_KEY`, `BRAVE_API_KEY`, `EXA_API_KEY`, and `NOAH_SEARCH_PROVIDER` (optional web search API providers)

OpenTelemetry's standard environment variables are also honored. In particular,
`OTEL_EXPORTER_OTLP_ENDPOINT` enables remote traces, metrics, and logs without storing an endpoint
in Noah configuration. Signal-specific endpoint variables and `OTEL_EXPORTER_OTLP_HEADERS` are
supported by the OTLP exporters; keep authentication headers in the environment or a collector
secret store rather than TOML.

Repository-controlled configuration cannot weaken the host trust boundary. Project config is
ignored for `auto_approve`, `yolo`, `budget`, `checkpoints`, `daemon`, `efficiency`,
`enabled_skills`, `hooks`, `keybinds`, `ui.keybinds`, `lsp`, `mcp`, `permission_rules`,
`processes`, `reliability`, `session_dir`, `tracing`, `updates`, and
`unsafe_inprocess_code_execution`. Put those settings in
trusted user config, the environment, or an explicit CLI flag. Language-server overrides and hooks
are user-only because they launch local executables; keybind overrides are user-only so a
repository cannot hijack keyboard shortcuts; reliability, budget, and checkpoint settings are
user-only so repository content cannot weaken host limits or recovery protections. Project config
may select `mode = "plan"`, but choosing build mode requires trusted configuration or an explicit
CLI flag. Newly added settings are user-only unless explicitly approved for project configuration.

A user-configured `permission_rules` array replaces the default rule array. Copy forward every
default you still want before adding overrides. Hard secret, destructive-shell, and plan-mode
gates remain enforced in code.

Inspect the resolved configuration from the CLI or inside an interactive session. `/config`
lists every nested path, while an optional path scopes the output. Values whose names look like
credentials are redacted.

Configuration is validated strictly: unknown keys (including typos such as `theem` under `[ui]`)
and invalid values or TOML syntax fail every command with a one-line error naming the file and
field, never a traceback. Fix the named key or remove it; `noah doctor` reports the same error.

```bash
noah config show .
```

```text
/config
/config summarization
/config updates.auto_install
```

Model and provider configuration follows NOOA conventions, including its model registry,
environment variables, and configuration under `~/.config/nooa/`. Provider strings not shown in
the guided list still pass through to LiteLLM, so additional supported services can be selected
with `--model PROVIDER/MODEL`. Noah's capability registry automatically routes Responses-only
OpenAI/Azure models (such as `gpt-5.3-codex`, `gpt-5.4-pro`, and `o3-pro`) to the OpenAI Responses
API and enables incremental streaming on both Chat Completions and Responses transports.

### Current coding models

Choose a route in `/model` or start with `noah --model openai/gpt-6.3-astra`.
The bundled picker includes these routes even when live discovery is unavailable.
Access depends on the provider account. Codex sign-in uses its own account model list.

| Provider | Direct route IDs | Input budget | Output limit |
| --- | --- | ---: | ---: |
| [OpenAI](https://developers.openai.com/api/docs/models/gpt-6.3-astra) | `openai/gpt-6.3-astra`, `openai/gpt-6.2-astra`, `openai/gpt-6.2-sol` | 922,000 | 128,000 |
| [Anthropic](https://platform.claude.com/docs/en/about-claude/models/overview) | `anthropic/claude-opus-5-5`, `anthropic/claude-sonnet-5-5`, `anthropic/claude-haiku-5-5`, `anthropic/claude-fable-5-2` | 1,000,000 | 128,000 |
| [Google](https://ai.google.dev/gemini-api/docs/models) | `gemini/gemini-4-neon`, `gemini/gemini-4-carbon`, `gemini/gemini-4-hydrogen` | 1,048,576 | 65,536 |

OpenAI reserves output space within a 1,050,000-token window. Gemini shares its
window between input and output. Noah uses the synchronous Gemini output limit.
Use direct API credentials for these routes. OpenRouter uses its own identifiers,
such as `openrouter/anthropic/claude-sonnet-5.5` and `openrouter/google/gemini-4-neon`.

These direct routes accept screenshots. Noah omits sampling controls for them and
uses provider reasoning settings. Gemini 4 Carbon caps `xhigh` at `high`. Explicit
media restrictions on custom aliases still apply.

### Reasoning effort

Reasoning effort is passed through NOOA to LiteLLM only when it is not `default` and the active
model/provider supports it. Supported values are `none`, `minimal`, `low`, `medium`, `high`, and
`xhigh`; unsupported values are safely clamped or omitted per model, and output-token floors are
raised automatically when reasoning is active. Change or cycle reasoning effort for the current
session or the cross-repository default with:

```text
/reasoning
/reasoning cycle
/reasoning high
/reasoning --global low
```

For headless launches use `--reasoning-effort high`, or add
`--reasoning-effort high` to `noah providers add ...` when saving a global model default.

### Themes, custom palettes, and leader keybinds

Set `ui.theme` to any of the **13 built-in themes** (`atom-one-dark`, `noah-ocean`, `graphite`,
`high-contrast`, `daylight`, `tokyo-night`, `catppuccin-mocha`, `catppuccin-latte`, `dracula`,
`nord`, `gruvbox-dark`, `rose-pine`, `one-light`), to `"auto"`, or to a custom theme slug.

- **`theme = "auto"`** detects whether the host terminal prefers a light or dark background
  (checking `NOAH_TERMINAL_THEME`, `TERM_BACKGROUND`, `COLORTERM_THEME`, `VSCODE_THEME_KIND`,
  `COLORFGBG`, and `APPLE_INTERFACE_STYLE`, defaulting safely to dark) and resolves to `daylight`
  or `atom-one-dark`.
- **Custom JSON themes** are loaded automatically from `~/.config/noah-code/themes/*.json`. Each
  file defines a valid slug (`name`, defaulting to the filename stem), optional `label`,
  `description`, `extends` (any built-in theme name to inherit defaults from), `is_light`,
  `code_theme` (Pygments style), and the 10 semantic hex colors (`canvas`, `surface`, `raised`,
  `border`, `text`, `muted`, `accent`, `success`, `warning`, `error`) either at top level or
  nested under `"colors"`:

```json
{
  "name": "midnight-amber",
  "label": "Midnight Amber",
  "extends": "graphite",
  "colors": {
    "canvas": "#0d0f12",
    "accent": "#ffb454"
  }
}
```

- **Model picker lists**: `ui.favorite_models` stores models starred with `Ctrl+F` in the 1-step
  `Ctrl+L` picker, and `ui.recent_models` stores up to 12 most recently selected models.
- **Leader keybind overrides**: Configure `[keybinds]` (or `[ui.keybinds]`; `[keybinds]` takes
  precedence) in trusted user config to change the leader key (default `"ctrl+x"`), rebind by
  action name (`models = "p"` or `diff = "ctrl+x g"`), rebind by key (`g = "diff"`), or unbind an
  action (`queue = ""`, `"none"`, `"unbind"`, or `"off"`). Project `.noah-code/config.toml` files
  cannot override keybinds.

### Web search providers

Use `await self.web.search(query, limit=4)` for ranked public sources and
`await self.web.fetch(url)` to check a page. Search accepts 1–8 results and defaults to eight.
Large outputs use the same `self.ws.read_output` store as workspace tools. Search queries
leave the workspace. Keep private code, identifiers and credentials out of them.

Without an API key Noah uses DuckDuckGo HTML. If DuckDuckGo requests human verification,
Noah reports the block. To use a structured search API, export one of these keys before
starting Noah:

- `TAVILY_API_KEY` — Tavily Search API (`tavily`)
- `BRAVE_API_KEY` — Brave Web Search API (`brave`)
- `EXA_API_KEY` — Exa Search API (`exa`)

When multiple keys are set, Noah picks in the order `tavily` → `brave` → `exa`. Set
`NOAH_SEARCH_PROVIDER` to `tavily`, `brave`, `exa`, or `ddg`/`duckduckgo` to choose explicitly.

An explicit provider with a missing key raises a configuration error. Noah keeps the query
with the selected provider. If you changed environment variables while a daemon was
running, start a local session with `noah --local`.

Use `source="issues"` for public GitHub issues and pull requests or `source="repositories"`
for repository discovery. Both use the [GitHub search API](https://docs.github.com/en/rest/search/search)
without credentials and are subject to its public rate limits.

```python
print(await self.web.search("repo:python/cpython asyncio is:issue", source="issues", limit=3))
print(await self.web.search("playwright language:typescript", source="repositories"))
```

For interactive pages or native apps, see [browser and desktop tools](browser.md).

### Efficiency and model routing

`fast` is the default: 16,000 characters and 250 lines per model-facing tool result.
`efficiency.lazy_mcp` defaults to `true`, cataloging configured MCP servers without eagerly
attaching their tool schemas to every turn; set `efficiency.lazy_mcp = false` to attach trusted
user servers automatically at session start. The agent runs until it finishes; if a provider
reports a context overflow, Noah compacts eligible history and retries that step once.
`balanced` raises the preview to 24,000 characters/400 lines. `deep` permits legacy-sized
80,000-character previews. `max_iterations` is a safety rail (default 40), not an
efficiency-profile cap. Switch without restarting:

```text
/efficiency
/efficiency balanced
/efficiency deep
```

### Reducing context and model work

The five switches below are enabled by default under `[efficiency]`. Set any of them
to `false` independently in your user configuration.

| Setting | Effect |
| --- | --- |
| `incremental_reads` | Repeated direct `ws_read` calls can return a diff or an unchanged marker. Use `full=true` to request the text again. |
| `semantic_context` | Add up to three source outlines to plain text turns, using named files or identifiers matched in a warm index. Respects read and LSP permissions. |
| `adaptive_routing` | Route the built-in read-only `explore` child to the configured `lightweight_model`. Keep the main conversation, implementation and review on the primary model. Explicit child model choices take precedence. |
| `adaptive_reasoning` | With `reasoning_effort = "default"`, request `minimal` or `low` effort for short, single lookup requests on models supporting those settings. Resume normal effort after an error, a Python or edit call, or three tool batches. |
| `predictive_pruning` | Use recent prompt growth to identify stale output before the compaction threshold. Requires token-budget summarization and provider usage data. |

For separate exploration and implementation models, set `lightweight_model` at the
top level of your configuration to a lower-cost model that supports tool calls.
That provider receives the exploration assignment and its tool results, along with
any existing compaction work. Leaving it unset keeps both roles on the main model.
The `deep` profile disables automatic model and reasoning changes.

See [direct reads and checkpoints](reliability.md#coding-checkpoints) for cache
limits, recovery and pruning behavior.

For independent reads and searches, `await self.ws.inspect(files="src/app.py", searches="parse")`
accepts a string or a list for each argument. A batch supports up to eight distinct files and
eight distinct searches. It returns a combined preview. Use `self.ws.read` or `self.ws.search`
when you need an edit anchor.

Git, todos, and managed jobs share a 2,000-character workspace status budget. Short sections
leave room for longer ones, so a large Git status still leaves space for tasks and jobs.

During a durable session Noah writes oversized output to a
private, content-addressed artifact store, returns a bounded head/tail preview, and gives the agent
an output ID for focused line-range retrieval. Artifacts remain available when the session is
resumed and count toward `reliability.artifact_max_bytes` and `session_max_bytes`. A truncated file
preview is never returned as an editable Match anchor. `tool_output_retention_hours` applies to the
fallback cache used when workspace tools are embedded without a durable session runtime.

Set `lightweight_model` to route compaction to a faster or cheaper model. If it is omitted, that
route follows live `/model` switches. Before invoking an LLM summary call, zero-cost soft pruning
compacts superseded context deltas and replaces stale verbose tool/error outputs with recallable
disk-backed `read_output` stubs. By default, adaptive compaction scales with the active model's
context window (targeting 72% up to a 400k-token cap while preserving an output safety reserve,
protecting small/local 8k–32k models from overflow) and preserves the six newest events. Setting
`summarization.max_tokens`, `summarization.trigger_ratio`, or `efficiency.context_token_budget`
explicitly overrides the adaptive threshold.

`memory_distillation = "heuristic"` avoids an auxiliary model call on ordinary coding prompts and
runs only when the user states a likely standing convention (for example “remember”, “we always”,
or “for this project”). Use `"always"` for the earlier every-turn behavior or `"off"` to disable
automatic memory extraction; explicit `await self.memory.save(...)` remains available to the agent.

Noah orders static system blocks ahead of volatile context, emits mutable state changes as
appended deltas, and keeps provider `prompt_cache_key` affinity stable for a durable session,
including after a process restart. Cache namespaces, histories, summaries, memory state, and
telemetry remain independent between sessions. `/tokens` reports provider cache hits plus
route-aware prefix stability and an estimated common-prefix reuse ratio; provider-reported cached
tokens remain the authoritative billing measure.

Auxiliary model work (optional title generation, memory extraction, subagent-result condensation,
and history compaction) uses isolated histories and distinct session-local cache routes. These
calls do not inherit repository/tool context or add their internal Tasks and results to the coding
conversation; only their usage and runtime observability events feed the parent session.

### Budgets, checkpoints, and reliability

`[budget]` limits are cumulative across the parent agent, lightweight route, and custom-model
subagents. Token, cost, and elapsed-time counters survive process restarts. When a configured cap
is exceeded, the breach is sticky and later model calls fail before contacting the provider.

Git checkpoints are enabled by default and use rolling retention: once the configured maximum is
reached, Noah removes the oldest ref and continues capturing instead of silently stopping.
`capture_before_mutation` protects shell-driven changes, and `/checkpoints restore REF` restores a
specific snapshot by ref, sequence number, or commit prefix. Workspace-tool edits additionally use
durable pre-images and the persistent `/undo` journal.

`[reliability.retries]` controls transient model-call retries, sticky per-client circuit-breaker
cooldowns, and ordered `fallback_models` failover (including immediate failover on model-not-found,
billing/quota, or unsupported-parameter 402/404/410/422 responses when fallbacks are configured).
Noah does not retry authentication, content-policy, or context-window failures through this route.
`[reliability]` also controls crash-run resumption, interaction timeouts, session and artifact
quotas, event retention, and the exclusive checkout lease. See
[Reliability and long-running sessions](reliability.md) for the recovery sequence and operational
limits.

## Modes and permissions

| Mode | Behavior |
|------|----------|
| `build` | Routine workspace reads, edits, inspection, web research, skills, and delegation proceed automatically; higher-risk operations ask |
| `plan` | Reads are allowed; file edits and mutating shell commands are denied. `self.plan.write` may pin `.noah-code/plan.md` |

Switch modes with `--mode`, `/mode build`, or `/mode plan`. The agent can propose a switch with
`await self.plan.enter()` / `await self.plan.exit_to_build()` after writing a plan; the transition always asks
for confirmation and is never auto-approved, so in `noah run --auto` it is refused and the session
stays in plan mode. The active mode is stored with the session.

Permission rules are evaluated in order, and the last matching rule wins. The default policy:

- Allows ordinary reads.
- Denies likely secrets, including `.env` variants, private keys, `.git` internals, credential
  stores (`.npmrc`, `.pypirc`, `.netrc`, `.pgpass`, `.kube/config`, `.docker/config.json`,
  `.aws/credentials`), Java/JCEKS key stores, and session databases. `.env.example` remains
  readable. The same denials apply to Git object syntax (`git show HEAD:.env`) and to patch-output
  Git commands with no path scope (`git log -p`, bare `git show`), which ask instead of being
  auto-approved.
- Allows workspace edits, read-only in-workspace shell inspection, web reads, skills, and
  delegated tasks without interrupting the turn.
- Asks before arbitrary shell execution, external paths, MCP access, and remote mutations.
- Allows the question tool so the agent can pause for a structured choice.
- Denies `git push`, `git clean`, `git reset --hard`, and mutating `gh pr`
  (`create`, `checkout`, `merge`, `close`, `ready`, `review`). Push and PR
  mutations go through `/pr` / `self.github` instead.
- Allows listing and viewing pull requests; asks before create, push, checkout,
  or comment.
- Keeps file tools inside the active workspace and asks before MCP access.
- Denies plan-mode mutations regardless of broader allow rules. Plan mode may still run
  read-only subagents. Its shell allowlist accepts only literal, unqualified read-only programs;
  arguments are checked for write-capable options. Test collection and interpreter execution,
  including arbitrary awk programs, are not treated as read-only because they can execute code.

Auto mode (`auto_approve = true` by default, or `--auto` / `--permissions auto`) changes routine ask
decisions to allow but never overrides an explicit deny. Elevated-risk commands such as file
removal, downloads, and package installation still require explicit approval: interactively they
ask, and in non-interactive `noah run` they are rejected outright instead of being silently
approved. Recognized polyglot test, lint, typecheck, and syntax-check commands (`pytest`, `uv run`,
`python -m pytest|mypy|ruff|unittest|py_compile`, `bun test`, `bun run test|lint|typecheck|check|build`,
`deno test|check|lint`, `deno fmt --check`, `node --test`, `node --check`, `cargo`, `go`,
`ruby -c`, `php -l`, `sh -n`) and workspace-internal `&&` verification chains (such as
`cd web && npm test` or `cargo check && cargo test`) proceed in Auto mode while remaining denied in
`plan` mode and asked in Normal mode. Arbitrary compound shell commands, redirects, mutating or
unrecognized Git commands, arbitrary interpreter execution (`python -c`, `node -e`, `deno run`,
`bash -c`), eval/source commands, indirect execution wrappers, and arguments hidden behind
variable, command, ANSI-C, or brace expansion stay denied under Auto mode; switch to Normal mode
(`--permissions normal`, `NOAH_CODE_AUTO=0`, or `auto_approve = false`) when one of these commands
needs explicit approval.

## Installation and updates

The README executes the checked-in bootstrapper directly from GitHub. From a local clone, run the
same installer with:

```bash
sh install.sh
sh install.sh --help
sh install.sh --version 3.0.0
sh install.sh --uninstall
```

On Intel macOS (`x86_64`), the installer defaults to `NOAH_CODE_EXTRAS=tracing` (omitting `mcp`,
which lacks a prebuilt `cryptography` wheel on Intel macOS; set `NOAH_CODE_EXTRAS=mcp,tracing` to
override). `--uninstall` stops any running Noah daemon before removing the tool.

Installs check PyPI in a non-blocking background thread at most once every 24 hours. Disable
background checks with `NOAH_CODE_NO_UPDATE_CHECK=1` or `[updates] check_enabled = false`. When a
newer release is available on startup, the TUI opens an **Update Available** dialog alongside the
notice banner (`F6` opens notice details, and `/update` or `/upgrade` opens the dialog on demand):

- For `uv tool` installs, **Upgrade now** upgrades in place in the background and then offers
  **Restart now** (cleanly relaunching Noah Code) or **Keep working**.
- For other install methods (`pip`, `pipx`, editable, etc.), **Copy command** copies the detected
  upgrade command to your clipboard.
- **Later** dismisses the dialog for the current launch, while **Skip vX.Y.Z** remembers the
  skipped version in `update.json` until a newer release is published.

Run `noah update` (or its alias `noah upgrade`) from the CLI when ready; after upgrading, Noah
restarts an idle background daemon automatically. When an unattended update is installed, Noah exits
before starting the task so it cannot mix old and new runtime modules. Rerun the command to continue
on the new version.

```bash
# Check without changing the installation
noah update --check     # alias: noah upgrade --check

# Update immediately (add --force to reinstall even if current)
noah update             # alias: noah upgrade
```

Updates are notification-only by default. Enable unattended installation from trusted user
configuration or the environment only when that behavior is desired:

```toml
[updates]
check_enabled = true
auto_install = true
interval_hours = 24
```

```bash
export NOAH_CODE_AUTO_UPDATE=1
# Or silence background checks entirely:
export NOAH_CODE_NO_UPDATE_CHECK=1
```
