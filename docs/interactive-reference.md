# Interactive interface and sessions

## TUI keybindings

| Key | Action |
|-----|--------|
| `Enter` | Run the highlighted command, send the current message, or queue a follow-up while a turn is running |
| `Shift+Enter` or `Ctrl+J` | Insert a newline without sending |
| `Alt+Enter` | Expand or collapse the composer |
| `Alt+Z` | Restore the draft saved before a palette or history selection |
| `Tab` / `Shift+Tab` | Move focus forward/back; Tab completes an open suggestion |
| `Ctrl+B` | Switch between build and plan mode |
| `Ctrl+P` / `Ctrl+K` | Open the unified categorized Command Palette (`Ctrl+K` when composer is empty or unfocused) |
| `Ctrl+L` | Open the 1-step Quick Model Picker (`Ctrl+F` toggles favorite) |
| `Alt+V` | Cycle reasoning effort to the next level supported by the active model |
| `Alt+E` | Open the reasoning-effort picker |
| `Ctrl+X <key>` | Leader chord prefix (when no composer text is selected; `Esc` or `Ctrl+G` cancels) |
| `Ctrl+G` | Open the searchable skills picker |
| `Ctrl+O` | Open the session picker |
| `Ctrl+R` | Search prior prompts and recall one into the composer |
| `Ctrl+T` | Expand or collapse live tool output |
| `Alt+Up` | Recall the newest queued prompt into the composer |
| `Ctrl+D` | Review changed files with line gutters and hunk controls, including while work is running |
| `Ctrl+N` | Start a new session |
| `Ctrl+C` | Stop the active turn and pause queued follow-ups, keeping attachments; press twice while idle to quit |
| `Ctrl+Q` | Detach from the daemon session without cancelling active turns (or quit in `--local` mode) |
| `F1` or `?` | Show help |
| `F2` | Search recent execution activity and inspect captured output |
| `F3` | Search loaded conversation history; Ctrl+Home loads older messages |
| `F4` | Open the live work ledger for agents, terminals, and background jobs |
| `F5` | Manage queued prompts: E edit, R resume, X discard all |
| `F6` | Inspect the latest notice or error |
| `F7` | Inspect context sources |
| `F8` | Show or hide the sidebar |
| `F9` | Choose an agent team workflow and prepare its objective in the composer |
| `Shift+F7` | Focus or leave the context rail on wide terminals |
| `Ctrl+]` | Return to live transcript output and clear the new-output counter |

### Leader chords (`Ctrl+X <key>`)

Noah includes a macOS- and tmux-friendly two-key leader chord (`Ctrl+X` by default, with a
2-second timeout). Pressing `Ctrl+X` when no composer text is selected arms the chord and shows
available keys in the footer; press `Esc` or `Ctrl+G` to cancel. The leader key and every binding
can be customized or unbound in user config under `[keybinds]` or `[ui.keybinds]`.

| Chord | Action | Config action name |
|-------|--------|--------------------|
| `Ctrl+X m` | Open the 1-step Quick Model Picker | `models` |
| `Ctrl+X t` | Open the live-preview theme picker | `themes` |
| `Ctrl+X d` | Review changes (`/diff`) | `diff` |
| `Ctrl+X s` | Open the session picker | `sessions` |
| `Ctrl+X l` | Open the message-level session timeline (`/timeline`) | `timeline` |
| `Ctrl+X f` | Fork the current session | `fork` |
| `Ctrl+X u` | Undo the last turn | `undo` |
| `Ctrl+X e` | Export the current session | `export` |
| `Ctrl+X k` | Open the unified Command Palette | `palette` |
| `Ctrl+X n` | Start a new session | `new_session` |
| `Ctrl+X v` | Cycle reasoning effort variant | `cycle_reasoning` |
| `Ctrl+X b` | Show or hide the sidebar | `toggle_sidebar` |
| `Ctrl+X w` | Open the live work ledger | `work_ledger` |
| `Ctrl+X a` | Open execution activity history | `activity` |
| `Ctrl+X q` | Open the prompt queue manager | `queue` |
| `Ctrl+X ?` | Show keyboard help | `help` |

At an approval prompt, press `1` to approve once, `2` to remember the approval for the current
session, or `3`/`Esc` to reject it. The compact dialog sizes itself to the request, keeps the
session pattern visible, renders compact inline edit diffs for file edits, and lets you scroll
long targets. Press `D` or click Show details to expand the reason and matching rule. Reject is
focused by default. Question cards accept numbered choices and show question progress;
`Esc` skips that question.

### Themes, palette, and 1-step model switching

The TUI ships **13 built-in semantic themes** (`atom-one-dark` default, `noah-ocean`, `graphite`,
`high-contrast`, `daylight`, `tokyo-night`, `catppuccin-mocha`, `catppuccin-latte`, `dracula`,
`nord`, `gruvbox-dark`, `rose-pine`, and `one-light`), an `auto` mode that detects dark/light
terminal polarity (`daylight` or `atom-one-dark`), and support for custom user JSON themes in
`~/.config/noah-code/themes/*.json`. Open `/theme` or `Ctrl+X t` to search themes with **live
preview** as you move the highlight; press `Enter` to persist or `Esc` to revert to your prior
palette. Dialogs, inline diffs, reasoning panels, and tool output all share the active palette.

The welcome screen keeps the composer focused. Press `Ctrl+O` to resume work, `Ctrl+D` to
review changes, or `F9` to start a team. Click the change count in the header to review files
or the mode to switch between Build and Plan.

At 128 columns and 24 rows or larger, the sidebar opens automatically when the conversation
starts or a plan, tasks, agents, or running jobs are already present. Press `F8` or `Ctrl+X b`
to show or hide it for the rest of the app run. Below 100 columns the sidebar stays hidden
and `F7` opens context details. Terminals 25 rows high or shorter use compact spacing.
Use `/status` and `/tokens` for full session metadata.

The line below the composer keeps clickable, focused-pane keyboard guidance on the left and, when space permits,
session input/output tokens, cache hit rate, and estimated cost on the right. This telemetry remains
available even when the wide context rail is hidden.

File edits emitted during a turn render as compact **inline edit diff cards** in the transcript
with aligned line numbers and `+N -M` summaries. When `ui.show_reasoning = true`, model thinking
renders inside visually **separated reasoning panels** distinct from the final answer. Fenced
Markdown code blocks include per-block headers (`lang · N lines · Copy #i`), and `Ctrl+F`
highlights search matches inline across the transcript.

During a turn, the status line shows the action, elapsed time, progress, and active task.
When a shell command produces output, a drawer shows up to two lines. Press `Ctrl+T` or
click the drawer title's shortcut to expand or collapse it. Scroll up to pause automatic
following. Press `Ctrl+]` to return to the latest output. After the command finishes,
`F2` opens the captured output with any omissions marked.

Type `/` in the composer to open the inline command list; the list remains visible and filters
continuously. Use `Up`/`Down` to highlight a command, then press `Enter` or click once to run it
or open its picker. `Tab` completes the command for editing, and `Esc` closes the list. Commands
requiring arguments and file mentions remain editable. Typing `/config` expands the list to every
resolved configuration path and its current redacted value.

Press `Ctrl+P` (or `Ctrl+K` when the composer is empty or unfocused, or `Ctrl+X k`) to open the
**unified Command Palette**, which fuzzy-searches deduplicated entries across **Actions**,
**Sessions**, **Models**, **Themes**, **Agents**, and **Tools** with matched-character highlights
and live shortcut hints (`Ctrl+N`/`Ctrl+J` next, `Ctrl+P`/`Ctrl+K` previous).

Press `Ctrl+L` (or `Ctrl+X m`, or bare `/model`) to open the **1-step Quick Model Picker**, grouped
into **Favorites**, **Recent**, **Popular Coding**, and **Configured/Local** sections (including
**Codex / ChatGPT account**, local **Ollama**, and **+ Configure provider / API key wizard…**) with
context-window and reasoning badges. On first launch, Noah runs in **Auto** permission mode by default (`auto_approve = true`, no
blocking first-run prompt; switch to Normal or YOLO anytime with `--permissions normal|yolo`,
`NOAH_CODE_AUTO=0`, or user config). If a supported provider API key is already exported in the
environment or saved in `auth.json`, Noah auto-selects a ready default without opening a setup
splash; otherwise it opens the Quick Model Picker directly. When a newer release is available on
startup, the TUI presents an **Update Available** dialog (also reachable via `/update`, `/upgrade`,
or the Command Palette) offering **Upgrade now** → **Restart now** / **Keep working** for `uv tool`
installs, **Copy command** for other installs, **Later**, and **Skip vX.Y.Z**. Press `Ctrl+F` inside
the picker to star/unstar a model (saved to `ui.favorite_models`), or select **+ Configure provider
/ API key wizard…** to add credentials, connect Codex, or configure Ollama/custom endpoints. Press
`Alt+V` (or `Ctrl+X v`, or `/reasoning cycle`) to cycle reasoning effort directly across the
active model's supported levels without opening a dialog.

Press `Ctrl+R` to search prompts already shown in the current session. Choosing one loads it into
the composer without sending it and saves the displaced draft for `Alt+Z`. Palette choices
use the same draft protection; skill selections insert at the cursor. Pressing `Esc` leaves
the current draft unchanged. Commands blocked while busy remain editable.

Until a session has its first user prompt, the main pane keeps the Noah wordmark centered.
The sidebar scrolls when needed; press Tab to focus it or use `Shift+F7`, then arrows,
Page Up/Down, Home, or End. Git status is collected in a background worker at startup and
turn boundaries, and every five seconds while working with the sidebar visible. Existing
sessions restore their recent transcript. F3 preserves reading position when older pages
load; its search covers the messages loaded so far. F2 searches captured action labels,
commands, results, and output. Failed tool attempts remain visible in the conversation
with an F2 details hint.

Drag across transcript, activity, diff, or history text to select it. `Cmd+C` on macOS or
`Ctrl+Shift+C` in other terminals copies the selection; when there is no selection, the same
shortcut copies Noah's latest reply. Transcript copies are taken from the original message text,
not the rendered screen rows, so soft-wrapped paragraphs stay one line, Markdown keeps its dashes
and code fences, and no padding indents sneak into copied code. A stray click without a drag is
ignored, so the fallback applies. Copy writes to the system clipboard (`pbcopy` on macOS),
with OSC 52 used only as a fallback, so paste works without sending duplicate escape sequences that
can make some terminals flicker. Clipboard helpers run off the UI thread, rapid copies are
coalesced, and `Ctrl+V` reads the system clipboard rather than Textual's private clipboard cache.
Inside the composer, `Cmd+C`/`Ctrl+C` copies the composer's
own selection; `Ctrl+C` with no composer selection keeps its cancel-turn behavior. Selection uses a
high-contrast highlight in every Noah theme.

The prompt input supports mouse placement, drag selection, and normal text editing:

| Prompt control | Action |
| --- | --- |
| Click / arrow keys | Place or move the cursor within the prompt |
| `Shift` + arrow keys | Extend a selection |
| `Ctrl+A` / `Cmd+A` | Select the entire prompt |
| `Ctrl+X` / `Cmd+X` | Cut selected text (`Cmd+X` cuts the line with no selection; `Ctrl+X` with no selection arms the leader chord) |
| `Ctrl+C` / `Cmd+C` | Copy selected prompt text |
| `Ctrl+V` / `Cmd+V` | Paste, replacing selected text; large pastes collapse into paste chips |
| `Ctrl+Z` / `Ctrl+Y` | Undo / redo prompt edits |
| `Home` / `End` | Move to the beginning / end of the current line |
| `Ctrl+Home` / `Ctrl+End` | Move to the beginning / end of the entire prompt |
| `Ctrl+Shift+Home` / `Ctrl+Shift+End` | Select to the beginning / end of the entire prompt |
| `Ctrl+Left` / `Ctrl+Right` | Move by word; hold Shift to select |
| `Alt+Enter` | Expand the prompt for longer edits |

`Ctrl+A` now selects all; use `Home` for the former line-start behavior. Prompt undo is
separate from `/undo`, which reverts workspace edits. A paste waits for an in-progress
cut/copy to reach the clipboard; if the draft, selection, focus, or session changes while
the clipboard is being read, that paste is cancelled to protect the newer input.

### Large-paste chips and persistent `/stash`

Pasting multiline or lengthy text (**6 or more lines** or **500 or more characters**) into the
composer automatically collapses it into a compact inline token such as
`[Pasted text #1 · 42 lines]` so stack traces, logs, and code snippets do not overwhelm the
input box. All paste chips expand losslessly in a single pass when you submit the prompt;
deleting a chip's token from the composer automatically prunes the stored paste.

Save unfinished drafts across sessions with persistent per-workspace prompt stashing (stored in
`.noah-code/prompt_stash.json`, up to 50 LIFO entries):

```text
/stash push Refactor the retry loop after fixing the diff screen
/stash list
/stash apply 0
/stash pop
/stash drop 0
/stash clear
```

`pop`, `apply`, and `drop` accept either a stack index (`0` = newest) or a stash ID/prefix. In
the TUI, `/stash pop` and `/stash apply` load the stashed text directly into the composer.

### Mid-turn follow-ups

While Noah is working, the composer stays open. `Enter` queues the current text instead of starting
a second turn. Chrome shows `queued · n`. When the in-flight `handle()` returns (`DONE`,
`NEED_INPUT`, or `WAIT`), the host injects the next item in the same journaled turn — one persist
and one checkpoint for the whole steered run. `/undo` therefore reverts every follow-up together.
Press `Alt+Up` with an empty composer to pull the newest queued prompt and its attachments back for
editing.

The queue holds at most 100 items. A 101st `Enter` drops the oldest and status-prints
`steer dropped oldest`. `@path` mentions and `/attach` paths expand when the item is injected, not
when it is queued. A follow-up that names files Noah cannot resolve is dropped; later items stay.
Sequenced items are persisted in the session runtime database, so an unexpected process exit does
not lose them. `Ctrl+C` stops the current turn and pauses delivery, keeping queued prompts
and pending attachments. Pause state, order, and attachments survive reopening the session.
F5 lets you edit a selected prompt, resume delivery with R, or explicitly discard everything
with X. Switching or starting a session clears the active queue; durable state belongs to
its originating session.

Approval and `ask.question` modals keep the composer. Queueing resumes after the modal closes.

These slash commands still run while a turn is in progress: `/status`, `/tokens`, `/todos`,
`/health`, `/help`, `/trace`, `/work`, `/tasks`, `/timeline`, `/context`, `/queue`, `/diff`, and
`/terminals` (plus `/stash`, `/resume`, and `/attach` in the TUI). `/attach PATH` remembers the
file for the next queued follow-up.
`/team WORKFLOW OBJECTIVE` queues a team request as a normal follow-up, including pending
attachments. A paused queue stays paused; use F5 to review and resume it.
`/detach` and `Ctrl+Q` detach the TUI from the background daemon while leaving any active turn
running; reopening `noah .` reattaches to the live session and replays buffered events. In
`--local` mode (`NOAH_LOCAL=1`), `Ctrl+Q` and `/exit` cancel any active turn and quit (leaving
queued follow-ups preserved), and `/detach` reports that daemon mode is required. Mutating commands
wait until the turn finishes, including `/undo`, `/redo`, `/mode`, `/model`, `/new`, `/sessions`,
`/worktree`, `/pr`, `/plan`, `/memory`, `/fork`, `/checkpoints restore`, and `/compact`.

Tool and shell output is batched into the unified live turn bar and on-demand shell drawer instead
of forcing one full-screen redraw for every chunk. Completed read-only exploration steps coalesce
into one scannable row (`✓ Explored · Read 2, Search 1, LSP 1`), file edits render as deduplicated
inline diff cards (`✓ Edit src/auth/session.ts  +2 -1`), and turns finish with a compact
single-line receipt. Under NOOA `0.0.13`, activity cards and `F2` also preserve cancelled partial
cell output (`⊘ … · cancelled (partial output)`), distinguish application-level
`MCP tool error (pool alive)` from `MCP transport error`, format structured `structuredContent`
dict previews, and display captured-media badges (`[media: 1 image (png)]`) when sandboxed skills
capture images via `show(Image(...))`. Live notice banners (`F6` for details) surface loop-guard
nudges, rejected-media / image-limit recovery, and cell-deadline background command handovers (with
a quick `/work` hint). `F2` retains the latest 100 activity records, bounded by the configured
`max_output_chars` per activity.


### Reviewing results and diff controls

`Ctrl+D` (`Ctrl+X d`) or `/diff` opens the changed-file list first. Patches and editor diagnostics
load when selected, with separate capture timestamps; `Ctrl+R` refreshes the list. Review is
available during a run, with revert, hunk mutations, and undo disabled until work is idle.

Each patch renders with **syntax highlighting**, **intraline word-diff emphasis**, and aligned
**old/new diff line gutters**. Use these keys inside the diff viewer:

| Key | Action |
| --- | --- |
| `J` / `K` or `Down` / `Up` | Move to the next / previous changed file |
| `N` / `]` and `P` / `[` | Jump to the next / previous hunk (updates the active hunk) |
| `G` | Stage the active hunk (when idle) |
| `H` | Revert the active hunk (when idle) |
| `S` | Toggle side-by-side split view (available at 100+ columns) |
| `W` | Toggle line wrapping |
| `V` | Toggle editor diagnostics |
| `C` | Copy the current patch |
| `O` | Open the selected file in `$VISUAL` or `$EDITOR` (falling back to `vi`) |
| `/` | Filter changed filenames |
| `Ctrl+R` | Refresh the changed-file list |
| `R` | Revert the selected file view (requires typing `REVERT`) |
| `U` | Undo the latest reversible turn |
| `Esc` / `Q` | Close diff review |

Large patch previews explicitly state when truncated. Editor diagnostics describe the current
worktree, including when viewing staged changes.

Completion receipts show recorded check commands and their actual exit statuses, separate
from editor diagnostics. They include observable changed-file counts and advertise journal
undo only when its preflight succeeds. When results are unavailable, the receipt says so;
compound shell expressions are not treated as individual passing test commands.

### Message-level session timeline (`/timeline`)

Open `/timeline` (or `Ctrl+X l`) to browse every user turn in the active session alongside a
preview of the conversation and linked checkpoints. Inside the timeline modal:

| Key | Action |
| --- | --- |
| `J` / `K` or `Down` / `Up` | Navigate turns |
| `/` or `Ctrl+F` | Filter turns |
| `Enter` | Jump to the selected turn in the transcript |
| `F` | Fork a new session starting from the selected turn |
| `R` | Restore the selected turn's prompt into the composer |
| `C` | Restore the Git checkpoint associated with that point |
| `E` | Export the session as Markdown |
| `Esc` / `Q` | Close timeline |

`F2` (`Ctrl+X a`) remains the execution activity inspector for tool calls and captured shell
output, while `/timeline` (`Ctrl+X l`) navigates conversation turns.

## Built-in slash commands

| Command | Purpose |
|---------|---------|
| `/help` | Show interactive help |
| `/config [PATH]` | Show every resolved setting or one nested path |
| `/theme [NAME]` | Open the live-preview theme picker, or apply/persist a built-in, `auto`, or custom JSON theme |
| `/animations [on\|off]` | Enable or disable interface motion |
| `/mode [build\|plan]` | Show or switch between `build` and `plan` |
| `/model [MODEL \| --global MODEL]` | Open the 1-step Quick Model Picker (or provider setup wizard on first run), or switch session/global model |
| `/reasoning [cycle \| EFFORT \| --global EFFORT]` | Show, cycle (`cycle`, `next`, `prev`), or set `default`/`none`/`minimal`/`low`/`medium`/`high`/`xhigh` for this session or globally |
| `/providers [use PROVIDER MODEL]` | Search and securely configure API providers |
| `/session`, `/sessions [SESSION_ID]`, `/new`, `/resume [1\|2\|3\|ID]`, `/continue` | Inspect, switch, create, and resume sessions. `/resume` picks from the last 3 repo chats; `/sessions` lists the whole git-repo family (primary checkout plus isolated copies) and displays `locked by pid@host` badges for sessions actively held by another process |
| `/timeline` | Open the interactive message-level timeline (jump, fork, restore prompt/checkpoint, export) |
| `/fork [TURN]` | Fork the current session at HEAD or at a specific turn (`N` or `#N`) |
| `/export [md\|json] [PATH]` | Export the current session as Markdown or JSON to output or a file path |
| `/stash [push TEXT \| pop [ID] \| list \| apply [ID] \| drop [ID] \| clear]` | Save, browse, apply, pop, or drop persistent per-workspace prompt drafts |
| `/worktree [create\|list\|remove]` | Opt-in isolation: create a linked git worktree and start a new session there. `/new` stays on the current directory. CLI: `noah worktree create` prints a path and does not start a session |
| `/pr [list\|view\|create\|push\|checkout\|comment]` | First-class GitHub pull-request loop. `/pr 12` views PR 12. Create pushes HEAD through the host (never via bash) then opens the PR. CLI: `noah pr` |
| `/plan [clear]` | Show or dismiss the pinned `.noah-code/plan.md`. In plan mode the agent writes this file with `self.plan.write`, then `self.plan.exit_to_build` asks to switch to build and follow it |
| `/memory [save\|forget\|clear]` | Show, save, forget, or clear project conventions in `.noah-code/memory.md` |
| `/compact` | Apply a coding checkpoint to eligible older context |
| `/tokens` | Show tokens, cache hits, cost, model wait, tool-output volume, and NOOA `0.0.13` harness telemetry counters |
| `/efficiency [fast\|balanced\|deep]` | Show or switch live tool-output budgets |
| `/todos` | Show the agent's current task list |
| `/context` | Inspect active instructions, plan, memory, attachments, skills, and MCP sources |
| `/health` | Show durable run, job, inbox, interaction, event, database, and artifact health plus sandbox isolation (`env_allowlist`) and NOOA `0.0.13` harness telemetry |
| `/agents` | List built-in and markdown subagents |
| `/tasks [ID \| cancel ID \| diff ID \| apply ID \| cleanup ID \| follow ID PROMPT]` | Inspect, cancel, diff, apply, clean up, or follow up on persistent child tasks |
| `/team [build\|review\|investigate] [OBJECTIVE]` | Choose a team in the TUI, or list workflows in the console. `/team build OBJECTIVE` analyzes, implements, and reviews; `review` and `investigate` stay read-only |
| `/work` | Show live and recent subagent, terminal, and background-job work |
| `/queue [resume\|discard]` | Inspect, resume, or discard queued prompts and pending attachments |
| `/terminals` | List named persistent terminal sessions |
| `/attach PATH` | Attach a workspace file or image to the next turn |
| `/status` | Inspect the current session, repository, sandbox isolation (`env_scrub`), and harness telemetry state |
| `/diff` | Review staged and unstaged files, patches with line gutters, active-hunk actions, diagnostics, and changed symbols |
| `/undo [--checkpoint\|--conversation]` | Undo the last journaled turn; `--checkpoint` restores the prior Git checkpoint; `--conversation` also rewinds the conversation by forking before the last turn |
| `/redo` | Reapply the last undone journaled turn |
| `/checkpoints [list \| restore REF]` | List rolling Git worktree checkpoints or restore one by ref, sequence number, or commit prefix |
| `/skills [add PATH]` | Search compatible Codex/Claude skills (with `SkillRegistry` conflict and notice badges) or import a skill folder |
| `/mcp [presets\|preset NAME\|import\|connect\|add\|remove]` | Browse 1-click MCP presets, import Claude/Cursor MCPs, inspect per-server `tool_errors` vs. `transport_errors` health, and connect, add, or remove servers |
| `/trace` | Show the active tracing destination, resolved OTLP endpoint (noting HTTPS upgrade if applicable), and NOOA `0.0.13` harness telemetry counters |
| `/detach` | Detach the TUI from the background daemon without cancelling active turns (daemon mode only) |
| `/update` (`/upgrade`) | Check for updates and open the **Update Available** dialog (`Upgrade now` + `Restart now` / `Keep working` for `uv tool` installs, `Copy command` for other installs, `Later`, and `Skip vX.Y.Z`) |
| `/exit` | Detach in daemon mode, or stop the active turn and end the session in `--local` mode |

Examples:

```text
/config
/config ui
/config ui.theme
/reasoning cycle
/checkpoints restore 3
/undo --conversation
/fork 4
/export md session-notes.md
```

Use `/mode build|plan`, `/model MODEL`, `/reasoning EFFORT`, `/theme NAME`, and `/efficiency PROFILE`
for settings that support live switching. Bare `/model` opens the 1-step Quick Model Picker once
configured (or guided provider setup on first run). Use `/model --global MODEL` to make that model
the cross-repository default. Other settings are resolved at startup and should be changed in the
user configuration file.

`/model MODEL` takes effect before the next turn and persists in the current session, including
after resuming it. Other sessions and repositories keep their existing defaults unless the
`--global` form is used.

## Session management

```bash
noah sessions list .
noah sessions show SESSION_ID
noah sessions delete SESSION_ID
noah worktree create [NAME]
noah worktree list
noah worktree remove NAME
noah pr list
noah pr view [N]
noah pr create [TITLE]
noah pr push
noah pr checkout N
noah pr comment N TEXT
```

Each session has a NOOA-backed conversation database, a separate durable host-runtime database,
and metadata for its workspace identity, model, mode, title, remembered permission rules, todos,
and edit journal. The runtime database tracks active runs, steering, interactions, file intents,
external effects, jobs, usage, budgets, and bounded operational events. Session files are created
with private filesystem permissions. `/sessions` lists every session in the same Git repository
family (primary checkout plus Noah worktree copies). Switching or `noah --session` / `--continue`
rebinds the workspace to that session's stored path. A missing copy errors with `worktree missing`
instead of falling back to the current directory. Deleting a session does not remove its worktree.

The latest 24 persisted user, agent, summary, error, and activity events are restored after the
TUI's first paint. `F3` loads older history in read-only pages of 50, so resuming a long session
does not delay input or load the entire database into the transcript.

### Crash recovery and checkout ownership

Only one Noah process can own a canonical checkout. The lease is released by the operating system
if Noah exits or crashes; use `/worktree create` for concurrent coding sessions. When a session is
reopened, Noah rolls back incomplete workspace-tool file operations, cleans verified orphaned
process groups, expires prompts owned by the previous process, restores pending steering and
budget counters, and discovers the latest interrupted run.

Runs that were active or waiting on a managed process resume automatically. Runs waiting for user
input remain paused and continue with the next user message. `/health` exposes the current durable
state. See [Reliability and long-running sessions](reliability.md) for the complete recovery model.

Long conversations compact earlier than the provider limit and preserve a recent tail. The
checkpoint retains the objective, decisions, changed files, validation results, blockers, and
next actions. Force compaction with `/compact`; it reports when there is not yet enough history.

Large model-facing tool results are bounded by characters and lines. The full result remains in
the session's private, content-addressed artifact store and can be fetched by output ID and line
range after a restart, keeping context small without losing diagnostic data.

File edits made through workspace tools record pre-images and post-images with content hashes:

- `/undo` refuses to overwrite a file changed concurrently by the user.
- A failed multi-file restoration is rolled back.
- `/redo` survives process restarts.
- A turn that ran a mutating shell command is marked as not fully reversible because the command
  may have changed files outside the journal.

### Change ledger

`/diff` (`Ctrl+D` or `Ctrl+X d`) opens staged and worktree changes as separate review entries.
Use `J`/`K` or arrow keys to move between files, and `N`/`]` or `P`/`[` to step through hunks.
Each row shows status, additions/deletions, and LSP validation; the inspector shows the
syntax-highlighted unified (or side-by-side split via `S`) patch with aligned old/new line
gutters, intraline emphasis, and a compact declaration summary. Press `G` to stage or `H` to
revert the active hunk, `R` and type `REVERT` to discard the selected file view, `U` to undo the
latest reversible checkpoint, or `Esc`/`Q` to close. Staged reverts also modify the Git index and
are marked as not fully reversible.

### Semantic navigation, pre-write guards, and background jobs

Noah includes built-in LSP support for **35+ languages** (including TypeScript/JavaScript/Deno,
Vue/Svelte/Astro, Python, Go, Rust, C/C++, Java, Kotlin, Swift, C#, Zig, Ruby, PHP, Elixir, Lua,
Bash, YAML, JSON/JSONC, Dockerfile, Terraform, Prisma, CSS/SCSS/LESS, HTML, OCaml, Gleam, Nix,
Haskell, Dart, Scala, and TOML) with monorepo per-package root detection and project-local
(`node_modules/.bin`, `.venv/bin`) + toolchain binary discovery. The agent can use
`self.lsp.definition`, `type_definition`, `implementation`, `references`, `document_symbols`,
`workspace_symbols`, `hover`, `diagnostics`, `code_actions`, `rename_preview`, `rename_apply`,
`call_hierarchy`, `incoming_calls`, `outgoing_calls`, `changed_symbols`, `repository_map`, and
`status`. Run `noah doctor .` to inspect detected workspace languages, resolved server binaries,
and install hints. A language server starts lazily per `(project_root, server)` only when needed;
the local declaration map remains available when no server is installed. `rename_apply` routes
edits atomically through `apply_patch` so workspace boundaries, secret-path guards, journaling,
and rollback all apply.

Before writing or patching files, Noah runs 3-tier zero-false-positive pre-write syntax validation
(in-process parsers for Python, JSON, JSONC, TOML, YAML, and XML/SVG; pure-parse stdin checks for
Shell, Go, Ruby, and PHP; and lexical delimiter/string/comment checks for TS/JS, Rust, C/C++,
Java, Kotlin, Swift, C#, Zig, and CSS/SCSS/LESS), followed by fast, timeout-bounded post-edit LSP
diagnostics prioritizing newly introduced errors (`[new error]`) without stalling edits or adding
noise on non-LSP files.

Long-running commands use `self.processes.start`, `logs`, `status`, `input`, and `stop`. Jobs are
owned by the current session, run in separate process groups, have bounded runtime and durable
JSONL output, and stop when Noah closes unless started with `detach=True`. After an abnormal exit, startup verifies the
recorded process identity before cleaning an orphan. `logs` accepts a cursor and returns only new
output, including output from jobs recovered after restart. Lifecycle updates appear in the TUI
without copying continuous logs into model context. An agent waiting for a job wakes and continues
the same turn when the job finishes.

For command sequences that benefit from retained shell state, the agent can open multiple named
sessions with `await self.processes.open_terminal(name)`, run commands with `terminal_run`, inspect them
with `terminal_status`, and close them with `close_terminal`. Each command passes through the same
permission and checkpoint policy as an ordinary shell command; raw `input` is blocked for managed
terminals so an approved shell cannot become a permission bypass. Terminal stderr is merged into
its ordered output stream, and session state such as the current directory persists between calls.

### Subagents, web, questions, and attachments

The parent agent can run isolated NOOA subagents with `await self.task.run("explore", prompt)` or
`await self.task.run("general", prompt)`. Explore is read-only. General can edit but does not own todos.
Custom agents are markdown files in `.noah-code/agents/` or `~/.config/noah-code/agents/`. List
them with `/agents`. Repository files cannot replace the built-in `explore` or `general` agents,
and unsafe linked or oversized repository definitions are ignored. Plan mode can run read-only
agents only. Read-only agents may run concurrently; mutating agents share one serialized mutation
lane so parallel delegation cannot corrupt the checkout.
For coordinated work, `await self.task.collaborate(objective, assignments, lead="general")` fans out
bounded assignments and then hands all reports to one lead agent for conflict resolution and a
single synthesis. Agent lifecycle records and terminal/job state appear in the context rail and
the live `F4` work ledger. `/work` opens that panel in the TUI and provides text in the console.
The panel prioritizes work needing input or reporting a failure. Use All, Active, or Needs
attention to filter, and `/` to search assignments, agents, and result previews. Selection and
reading position are preserved during live refreshes. On narrow terminals the detail pane
appears below the work list so results stay readable.

Use `F9`, `/team`, or `N` in the `F4` work ledger to choose a ready-made team workflow. Selecting
one prepares `/team WORKFLOW` in the composer so you can edit the objective before sending.
The workflows are:

| Workflow | Phases | Workspace access |
| --- | --- | --- |
| `build` | Analyze → implement → review | Requires build mode; writes use the shared mutation lane |
| `review` | Inspect → synthesize | Read-only; available in build and plan modes |
| `investigate` | Analyze → synthesize | Read-only; available in build and plan modes |

For example, `/team review Check the authentication changes for regressions` sends the objective
through the normal agent turn and asks the parent to run `await self.task.team(objective,
workflow="review")`. Teams use the session's shared budget, permissions, cancellation, and
checkpoint lifecycle. Their reports include blockers and observed validation; a team finishing
does not itself mean tests passed. `/team build` never switches out of plan mode automatically.

`await self.web.fetch(url)` and `await self.web.search(query)` are read-only and allowed by default. Fetch
follows a bounded number of redirects and accepts only public HTTP(S) destinations; private,
loopback, link-local, and mixed public/private DNS results are rejected at every hop. Search uses
Tavily, Brave, or Exa automatically when `TAVILY_API_KEY`, `BRAVE_API_KEY`, or `EXA_API_KEY` is
set (override with `NOAH_SEARCH_PROVIDER`), and falls back to DuckDuckGo HTML without an API key.
Use `source="issues"` or `source="repositories"` to search public GitHub content.
After `noah browser setup`, `await self.browse.open(url)` returns the page tree.
Use `print(self.tools.help("browse"))` to inspect actions. [Desktop access](browser.md#desktop-control)
requires a separate opt-in and one-time approvals.
`await self.ask.question(header, prompt, options)` pauses the turn for a structured choice.

### Fuzzy `@` mentions (`@file`, `@agent`, `@sym:`)

Typing `@` in the composer opens an async, zero-freeze fuzzy suggestion menu backed by an
off-UI-thread workspace file index:

- **`@file` (e.g. `@tapp`)**: Fuzzy subsequence match across workspace files (prioritizing
  git-modified files, path/camelCase boundaries, and basenames). Accepting inlines the text file
  or attaches a PNG/JPEG/WebP/GIF/BMP image as a NOOA `Image` for `show()`.
- **`@agent` (e.g. `@explore`)**: Fuzzy match across built-in and custom subagents (when the query
  contains no `/`).
- **`@sym:<query>` / `@symbol:<query>`**: Fuzzy search across workspace symbols (functions,
  classes, and methods).

`/attach PATH` attaches a workspace file or image from a slash command, and pasting an image path
into the composer also inserts an `@` mention.
