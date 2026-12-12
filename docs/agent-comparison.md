# Noah Code, Pi and OpenCode

December 12, 2026. This comparison covers Noah Code v6.1.0, [Pi Coding Agent](https://pi.dev/)
and [OpenCode v2](https://opencode.ai/docs/). Pi and OpenCode links point to their current
documentation. Features can vary by installed version, configuration and provider.

## Which one fits the job?

- **Noah Code** fits terminal work where you need to review a patch, resume interrupted
  jobs and see which tests still apply to the files on disk.
- **Pi** fits developers who want a small set of default tools and intend to customize
  the agent's behavior, tools or interface in TypeScript.
- **OpenCode** fits teams that want terminal, desktop and web clients, especially for
  frontend work that involves inspecting a running app.

## What you get

| Capability | Noah Code | Pi | OpenCode |
| --- | --- | --- | --- |
| Working with code | [Search anchors, guarded edits and multi-file changes](reliability.md#file-and-external-effect-safety) | [Read, Bash, edit and write by default](https://docs.pi.dev/latest/cli), with additional search tools available | [Search, edit, write and model-specific patch tools](https://opencode.ai/docs/tools/) |
| Combining tool calls | [Direct typed calls and Python cells](reliability.md) share the host permission broker | Optional [JavaScript Codemode](https://docs.pi.dev/latest/codemode) with tool discovery and stored values | [JavaScript Code Mode](https://opencode.ai/docs/tools/) combines built-in and MCP tools |
| Planning and delegation | Plan and build modes, coordinated review and investigation, [persistent child tasks](persistent-tasks.md) and isolated writers | [Extensions and packages](https://pi.dev/) supply plan mode and subagents | [Build and Plan agents](https://opencode.ai/docs/agents/), custom agents and background child sessions |
| Reviewing and resuming | [Timeline, forks, checkpoints, diff review and hunk staging](interactive-reference.md) | [Branching session tree](https://docs.pi.dev/latest/how-pi-works) for revisiting earlier attempts | [Undo and redo in the TUI](https://opencode.ai/docs/cli/tui/) and [session worktrees](https://opencode.ai/docs/tools/) |
| Web and desktop | Web search and fetch, [Playwright MCP after setup](browser.md), optional local desktop control with approval per action | Add browser or search tools through [MCP](https://docs.pi.dev/latest/mcp) or packages | [Web search and fetch, browser interaction, network and console inspection](https://opencode.ai/docs/tools/) with the browser attached through the desktop app |
| Access controls | [Host rules, approvals and a sandbox for Python cells](security.md) | [Project trust](https://docs.pi.dev/latest/how-pi-works) and extensions for action prompts. Enabled shell tools run with the user's permissions | [Allow, ask and deny rules](https://opencode.ai/docs/permissions/) by tool and resource |
| Integration | [MCP, skills and commands](extensions.md), [ACP and HTTP service](service.md) | [TypeScript extensions](https://docs.pi.dev/latest/extensions), packages, SDK and RPC | [Plugins](https://opencode.ai/docs/plugins/), custom tools, MCP and multiple clients |

### What happens if the agent edits a file after tests pass?

All three can run the test suite. Noah's native loop also records observed check commands,
exit codes and workspace fingerprints. If the agent runs tests, edits a tracked file and
then tries to finish, the previous result becomes stale. Noah asks for a rerun or an
explanation of the blocker. You can inspect the evidence in `noah run --json`.
An edit with no recorded check can still finish. The [verification rules](reliability.md#verification-evidence)
explain which commands and files count.

### Which agent runs when you sign in?

All three offer ChatGPT account access, subject to plan eligibility. Noah uses the
[Codex CLI](configuration.md#codex--chatgpt-account). [Pi](https://docs.pi.dev/latest/subscriptions)
and [OpenCode](https://opencode.ai/docs/providers/) also document Google AI Ultra sign-in.
Check the pilot's allowance and data terms before using proprietary code.

Noah's [Google AI Account](configuration.md#google-ai-account) option hands the whole turn
to Antigravity over ACP. Google's agent controls its tools and permissions. Noah's native
verification, file journal and token budgets do not cover that turn. For Gemini with Noah's
own tools and checks, use a Gemini API key and a `gemini/` model.

## What the benchmark establishes

The [December 4 evaluation](evaluation-results.md) used four tasks with 20 acceptance tests,
the same GLM-5.3-Flash endpoint, a 12-request cap and 150 seconds per task. Web tools,
subagents and skills were disabled for both agents. Each row totals all four tasks.

| Round | Build | Tests passed | Clean exits | Requests | Input tokens | Time |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 5 | Noah v2.3.0 | 20/20 | 4/4 | 30 | 184,890 | 285.37 s |
| 5 | OpenCode v2.4.4 | 20/20 | 4/4 | 36 | ≥277,909 | 205.02 s |
| 6 | Noah v2.3.0 with sandbox fix | 20/20 | 4/4 | 31 | 213,255 | 267.90 s |
| 6 | OpenCode v2.4.4 | 20/20 | 2/4 | 40 | ≥349,225 | 336.76 s |

Noah used fewer requests and input tokens in both rounds. The faster agent changed
between rounds. Two OpenCode runs reached the request cap in round 6 after producing
correct edits. Missing usage on some requests makes the OpenCode token totals lower
bounds. **Neither Pi nor Noah v6.1.0 was evaluated in these rounds.**

A current comparison should repeat each task with all three agents on the same model,
provider and budget. Include a stale-test scenario, a large-repository search, a
multi-file refactor and an interrupted job. Measure accepted patches, clean exits,
tool-call errors, manual interventions, median duration and total usage. Run browser
and delegation tasks separately with the appropriate integrations enabled.
