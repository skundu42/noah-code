# Generated-code security

NOOA `0.0.13` CodeAct lets a model express a turn as Python, so Noah Code treats that interpreter
as untrusted. Generated cells always execute in a separate, brokered worker.

On Linux, the worker uses:

- Landlock filesystem confinement.
- seccomp network isolation.
- Environment secret scrubbing via `SandboxConfig.env_allowlist` (`PATH`, `LANG`, `LC_ALL`,
  `LC_CTYPE`, `TERM`, `TMPDIR`, `PYTHONUTF8`, `NO_COLOR`), clearing provider API keys and tokens
  from `os.environ` and zeroing `/proc/self/environ`.
- Memory, CPU, and execution-time limits.
- Restricted imports with custom validator hints (`register_hint`) guiding cells to
  `await self.ws.run(cmd)`.
- Bounded media capture (`max_media_attachments`) for sandboxed `show(Image(...))` calls.
- No direct workspace mount.
- A narrow broker exposing only permission-gated workspace, Git, message, mode, and todo
  operations.

On macOS, the worker starts with Python's clean `spawn` process model rather than forking the
multithreaded TUI, applies the same strict `env_allowlist` environment scrubbing before running
user code, then installs a native deny-by-default Sandbox profile. It blocks repository file
contents and outbound networking, permits reads only from the managed Python runtime, applies CPU
and execution-time limits, and forwards `max_media_attachments` over the worker init handshake.
The workspace is never mounted directly, and approved work still crosses the same narrow parent
broker. Linux additionally enforces an address-space memory limit.

Inspect the active sandbox mode, guard flags, and `env_allowlist` scrubbing posture at any time
with `/health` or `/status`.

Execution fails closed if these controls cannot be installed. For trusted development tests only,
containment can be disabled with either of the following:

```bash
noah --unsafe-inprocess-code-execution .
NOAH_CODE_UNSAFE_INPROCESS=1 noah .
```

Or in trusted user configuration:

```toml
unsafe_inprocess_code_execution = true
```

This removes the generated-code security boundary. Do not use it for untrusted prompts,
repositories, or models.

## Host-side safety

The generated-code sandbox is only one layer. Host-owned tools also enforce:

- canonical workspace path checks and hard secret-file denials that also cover Git object syntax
  (`git show HEAD:.env`), credential stores (`.npmrc`, `.netrc`, `.kube/config`, and similar), and
  short-flag-joined path arguments (`grep -f/etc/passwd`);
- ordered `allow`, `ask`, and `deny` rules that `--auto` cannot use to override explicit denials or
  elevated-risk approval — in non-interactive `noah run --auto`, elevated-risk commands are
  rejected rather than silently approved;
- Git checkpoint capture that never stages secret-classified paths and never executes repository
  clean filters (filter-free plumbing only);
- plan-mode boundaries that cannot be crossed without confirmation: repository custom commands
  cannot flip modes or models via front matter, and `plan.exit_to_build()` is never auto-approved;
- an exclusive checkout lease enabled by default, preventing two Noah processes from mutating the
  same worktree;
- serialized mutating subagents and atomic multi-file patches with exact pre-images;
- durable file intents that restore interrupted workspace-tool writes after a crash;
- public-unicast DNS pinning and redirect validation for web requests; and
- durable effect records for structured GitHub and mutating MCP operations.

Approval and structured-question waits have a configurable timeout and are marked interrupted
rather than silently reused after a process restart. Generic shell commands remain outside the
transactional file journal and may affect ignored files or remote systems; Noah checkpoints Git
state before mutating shell execution, marks the turn as not fully reversible, and reports that
limitation in `/status`.

See [Reliability and long-running sessions](reliability.md) for crash recovery and external-effect
replay behavior.
