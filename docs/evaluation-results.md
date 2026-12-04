# Noah and OpenCode v2 fixture comparison

## 2026-12-04: 4-task suite — Noah `v2.3.0` + sandbox fix (`2576a75`) vs OpenCode `v2.4.4`

Two matched live evaluations ran against **OpenCode `v2.4.4`** (`@opencode/cli@2.4.4`,
installed in an isolated temporary prefix) across all four curated fixtures in
`tests/evals/tasks.json` — both single-file tasks (`page-ranges`, 5 tests;
`config-merge`, 3 tests) and both three-file tasks (`event-pipeline`, 6 tests;
`build-graph`, 6 tests; 20 acceptance tests total).

Both runs used the same `openrouter/z-ai/glm-5.3-flash` model pinned to
`pareto-inference/nvfp4` ($0.0375/M input, $0.0075/M cache read, $0.125/M output)
through the guarded `eval_proxy.py`, with identical caps and parity settings:
150 s per run, 4,096 output tokens per request, 12 requests per run, 32k context
limit, $2.00 total conservative reservation cap ($0.25 per run), `websearch`,
`webfetch`, `subagent`, and `skill` denied symmetrically for both agents, frozen
baselines, and the isolated `-I` unittest scorer. These small curated tasks remain
functional evaluations rather than claims of general coding superiority.

### Round 6: post-sandbox-fix Noah (`2576a75`, `nooa 0.0.13`) vs matched OpenCode `v2.4.4`

Evaluated source commit: `2576a7519918353a00e0031e452c0a7bf55c8d7a`
(`src/noah_code` tree SHA-256
`c5fd4b8466a3b9fb856772c2907b4c53806f11bc4535883b39f98a9636de920d`; local artifacts
in `/tmp/noah-comparison-sandbox-fix-20261204T080923Z/`).

| Task (files, tests) | Agent | Pass (rc) | Time | Reqs | Prompt Tok (Cached %) | Out Tok (Reas) | Known Cost | Reserved |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `page-ranges` (1f, 5t) | **Noah (`2576a75`)** | 5/5 (0) | **63.24 s** | **8** | **45,567** (69.2%) | **3,966** (2,742) | **$0.001258** | **$0.002205** |
| `page-ranges` (1f, 5t) | OpenCode v2.4.4 | 5/5 (0) | 137.07 s | 10 | 110,896 (44.1%) | 6,610 (5,081) | $0.003516 | $0.004985 |
| `config-merge` (1f, 3t) | **Noah (`2576a75`)** | 3/3 (0) | **31.05 s** | **5** | **18,330** (65.3%) | **1,639** (836) | **$0.000533** | **$0.000892** |
| `config-merge` (1f, 3t) | OpenCode v2.4.4 | 3/3 (0) | 39.25 s | 6 | 31,336 (66.0%) | 2,139 (1,601) | $0.000822 | $0.001442 |
| `event-pipeline` (3f, 6t) | **Noah (`2576a75`)** | 6/6 (**0**) | 89.86 s | **9** | **78,656** (77.5%) | 7,059 (**3,962**) | **$0.002004** | **$0.003832** |
| `event-pipeline` (3f, 6t) | OpenCode v2.4.4 | 6/6 (1*) | **77.00 s** | 12* | 103,624* (81.9%) | **5,790*** (4,046) | $0.002064 + 1 unk* | $0.010733 |
| `build-graph` (3f, 6t) | **Noah (`2576a75`)** | 6/6 (**0**) | 83.76 s | **9** | **70,702** (75.4%) | **6,104** (**4,457**) | **$0.001815** | **$0.003414** |
| `build-graph` (3f, 6t) | OpenCode v2.4.4 | 6/6 (1*) | **83.44 s** | 12* | 103,369* (83.2%) | 6,281* (4,853) | $0.002083 + 1 unk* | $0.010559 |
| **Total (4 tasks, 20t)** | **Noah (`2576a75`)** | **20/20 (4/4 rc=0)** | **267.90 s** | **31** | **213,255 (74.0%)** | **18,768 (11,997)** | **$0.005610** | **$0.010343** |
| **Total (4 tasks, 20t)** | OpenCode v2.4.4 | 20/20 (2/4 rc=0) | 336.76 s | 40* | 349,225* (68.9%) | 20,820* (15,581) | $0.008485 + 2 unk* | $0.027719 |

\*Matched OpenCode `v2.4.4` hit the 12-request per-run cap (`rc=1`) on both
`event-pipeline` (1 interrupted request with `usage=None`) and `build-graph`
(1 reserved request with `usage=None`); its on-disk edits passed all 20/20
acceptance tests. Total proxy spend across 71 requests: **$0.014095** known
(+2 unknown), **$0.038062** reserved.

- **Trace audit (all 4 Noah sessions, 31 cells)**: `0` `CellSerializationError`
  (down from 3 in baseline `v2.3.0`), `0` `RestrictedCodeError` (down from 1),
  `0` implicit-return omissions, 100% append-only prefixes (`7/8`, `4/5`, `8/9`,
  `8/9`), `0` test/fixture edits, and `4/4` clean exit-code-0 completions.
- **Head-to-head summary**: Fixed Noah finished **20.4% faster** overall wall time
  (267.90 s vs 336.76 s), used **22.5% fewer requests** (31 vs 40), **38.9% fewer
  prompt tokens** (213,255 vs 349,225+), achieved **+5.1 pp higher cache hit rate**
  (74.0% vs 68.9%), and incurred **33.9% lower known provider cost** ($0.005610 vs
  $0.008485 + 2 unknown).

### Round 5: baseline Noah `v2.3.0` (`50c9c86`, pre-sandbox-fix) vs OpenCode `v2.4.4`

Evaluated source commit: `50c9c865aece40e8ea800c0174426d0bff3ed2d7`
(`src/noah_code` tree SHA-256
`6a01a33aadbdbd0e2eb6cef301c0bc2e39b8927107477267d9837f1c0eaf0dbc`; local artifacts
in `/tmp/noah-comparison-v2.3.0-20261204T064457Z/`).

| Task (files, tests) | Agent | Pass (rc) | Time | Reqs | Prompt Tok (Cached %) | Out Tok (Reas) | Known Cost | Reserved |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `page-ranges` (1f, 5t) | **Noah `v2.3.0`** | 5/5 (0) | 39.13 s | **5** | **20,254** (59.1%) | 2,363 (1,753) | **$0.000696** | **$0.001055** |
| `page-ranges` (1f, 5t) | OpenCode v2.4.4 | 5/5 (0) | **29.92 s** | 7 | 37,548 (66.6%) | 2,437 (1,667) | $0.000962 | $0.001713 |
| `config-merge` (1f, 3t) | **Noah `v2.3.0`** | 3/3 (0) | 56.66 s | 8 | 33,667 (71.1%) | 2,369 (1,525) | $0.000841 | $0.001559 |
| `config-merge` (1f, 3t) | OpenCode v2.4.4 | 3/3 (0) | **16.42 s** | **6** | **28,740** (83.3%) | **929** (535) | **$0.000476** | **$0.001194** |
| `event-pipeline` (3f, 6t) | **Noah `v2.3.0`** | 6/6 (0) | 75.40 s | **8** | **57,536** (68.1%) | **5,779** (4,256) | **$0.001705** | **$0.002880** |
| `event-pipeline` (3f, 6t) | OpenCode v2.4.4 | 6/6 (0) | **75.02 s** | 11* | 94,654* (69.0%) | 6,481* (4,418) | $0.002401 + 1 unk* | $0.010531 |
| `build-graph` (3f, 6t) | **Noah `v2.3.0`** | 6/6 (0) | 114.17 s | **9** | **73,433** (53.3%) | **7,218** (5,330) | **$0.002481** | **$0.003656** |
| `build-graph` (3f, 6t) | OpenCode v2.4.4 | 6/6 (0) | **83.66 s** | 12 | 116,967 (80.9%) | 7,571 (4,464) | $0.002493 | $0.005333 |
| **Total (4 tasks, 20t)** | **Noah `v2.3.0`** | **20/20 (4/4 rc=0)** | 285.37 s | **30** | **184,890** (61.8%) | 17,729 (12,864) | **$0.005722** | **$0.009150** |
| **Total (4 tasks, 20t)** | OpenCode v2.4.4 | 20/20 (4/4 rc=0) | **205.02 s** | 36* | 277,909* (75.2%) | 17,418* (11,084) | $0.006332 + 1 unk* | $0.018770 |

\*`event-pipeline/opencode` had 1 mid-stream interrupted HTTP 200 (`usage=None`,
full $0.006171 reservation retained). Total proxy spend across 66 requests:
**$0.012054** known (+1 unknown), **$0.027920** reserved.

Both agents passed 20/20 tests with exit code 0 and zero test/fixture edits, and
Noah's bounded empty-response recovery naturally recovered on both three-file tasks
when reasoning hit the 4,096 output-token ceiling. Live traces surfaced 3
`nooa 0.0.13` `CellSerializationError` turns (`WorkspaceText`, `FileWrite`,
`list[FileWrite]`) plus 1 `RestrictedCodeError` (`import glob, os`), which directly
motivated the `ce926d7` + `2576a75` sandbox boundary overhaul verified in Round 6
above (cutting wall time by 6.1%, raising cache hits by +12.2 pp to 74.0%, and
eliminating all sandbox boundary errors).

---

## 2026-09-26: 2-task suite — Noah vs OpenCode `2.0.18`

In the final trial, round 4, Noah and OpenCode 2.0.18 both passed both fixture
acceptance suites and completed all four tasks with exit code 0. Earlier failures
remain recorded below. The fixes and harness correction address the reproduced
problems; these small trials do not establish a general coding-quality ranking.

### Round 4: final verification with corrected fixture permissions

Both agents used the same `openrouter/z-ai/glm-5.3-flash` model, `inceptron/fp8`
endpoint, prompts, baseline commits, and frozen acceptance tests. Limits remained
12 requests, 150 seconds per run, and 4,096 output tokens per request, with a $1.50
total conservative reservation cap ($0.375 per run). Noah's launch now uses the
existing explicit trusted-fixture rules without `--auto`; product permission
checks remain enabled. This configuration change means differences from earlier
rounds cannot be attributed solely to product improvements.

| Fixture | Agent | Independent acceptance | Process result | Time | Requests | Known provider cost |
|---|---|---|---|---:|---:|---:|
| Page ranges | Noah | Pass; all 5 tests | Completed, exit 0 | 80.047 s | 5 | $0.00285746 |
| Page ranges | OpenCode v2 | Pass; all 5 tests | Completed, exit 0 | 47.080 s | 6 | $0.00434829 |
| Recursive config merge | Noah | Pass; all 3 tests | Completed, exit 0 | 30.541 s | 6 | $0.00254775 |
| Recursive config merge | OpenCode v2 | Pass; all 3 tests | Completed, exit 0 | 36.241 s | 7 | $0.00383672 plus 1 unknown request |

Noah ran the exact requested unittest command successfully in both fixtures and
retained current passing verification records through completion. Its live traces
had no workspace argument/return-shape mistakes, multiline corruption, or empty
model responses. The new bounded empty-response recovery was validated by
deterministic tests; it was not naturally exercised in this final live sample.
OpenCode retried one HTTP 429 during config merge and still completed. That
request reported no usage; its full $0.014966925 reservation remains counted.
All source fixture hashes remained unchanged, and each worktree changed only its
implementation module.

Round 4 reserved **$0.327859225** across 24 requests, with **$0.01359022** in known
provider charges plus the unknown 429 charge. Across all four closed attempts,
conservative reservations total **$1.477142325**, below the user's $5 limit.
Known provider charges total **$0.06000354**, with seven requests lacking cost
records (six initial 404s and the final 429). Unknown charges are not treated as
zero and remain covered by their reservations. No further paid trial was run.

The evaluated source-tree SHA-256 was
`d8aeea477abddd47f77f9429e79152ecea499d2a97eada0987b342a40533f996`;
tracked diff SHA-256 was
`2530a8ff20b5e7b463d471888aca3edad78eeed4cfeb39f04e6e552257bda05e`.
The final product suite passed **1,388 tests** (1 deselected, 5 existing/upstream
warnings); Ruff, mypy over 69 source files, the package build, and whitespace
checks also passed. See [reliability.md](reliability.md) for the repaired contracts
and their limits.

### Round 3: after the first reliability repairs

Both agents again used `openrouter/z-ai/glm-5.3-flash` on `inceptron/fp8`, with the
same prompts and baseline commits, 150-second limit, 4,096 output tokens per
request, and 12 requests per run. The new conservative reservation cap was $1.50
total, equally divided at $0.375 per run. It was not exhausted.

| Fixture | Agent | Independently verified implementation | Process result | Time | Requests | Provider-reported cost |
|---|---|---|---|---:|---:|---:|
| Page ranges | Noah | Fail; original implementation, 5 tests ran | Empty model response | 57.052 s | 3 | $0.00289856 |
| Page ranges | OpenCode v2 | Pass; all 5 tests | Completed | 42.817 s | 6 | $0.00556682 |
| Recursive config merge | Noah | Pass; all 3 tests | Iteration limit | 31.314 s | 12 | $0.00559455 |
| Recursive config merge | OpenCode v2 | Pass; all 3 tests | Completed | 22.228 s | 6 | $0.00383890 |

Noah made no workspace argument/return-shape errors in these runs, and its
multiline edit remained intact. In page ranges, the third HTTP 200 response used
all 4,096 completion tokens, including 3,953 reported reasoning tokens, and
returned no executable tool call. Noah stopped with an explicit error before
editing; this was an output-budget failure, not a reservation-budget failure.

In config merge, Noah produced an implementation that passed the independent
scorer. Its first attempt to run the user-requested `python -m unittest discover
-s tests -p acceptance.py` was denied by Noah's intentional `--auto` interpreter
restriction. The harness had supplied a broad allow rule and `--auto`, not an
exact prior approval. The model then tried pytest, which failed to import the
fixture module, followed by blocked shell/REPL alternatives. It reached the
iteration limit without claiming completion. Passing the independent acceptance
tests and successfully finishing the agent task are distinct outcomes.

For round 4, the harness omitted Noah's `--auto` flag and relied on its existing explicit
trusted-fixture permission rules. The product's interpreter and secret guards
were not weakened. The later trial with that correction is not a pure comparison
of product changes: the verification permission configuration also changed.

Round 3 reserved **$0.391708325** and reported **$0.01789883** in provider charges
across 27 requests. Its source-tree SHA-256 was
`17f4635fe6d41e21e308195947afc49d0ce12119d08051e71c4edec904d993e4`;
tracked diff SHA-256 was
`7bf538e5fa8fdb2c7bdf166233bb8069bc1ca8513d1f9b3df3427c35e68de92e`.

### Round 2: matched model, before reliability repairs

Both agents used `openrouter/z-ai/glm-5.3-flash`, pinned to the same
`inceptron/fp8` endpoint. Published endpoint prices were $0.11 per million input
and $0.45 per million output tokens. Each run had a 150-second wall limit,
4,096 output-token ceiling per request, 12 requests including retries/auxiliary
calls, and $0.959879075 conservative reservation allocation. Prompts and baseline
commits were identical. Web tools and subagents were denied.

| Fixture | Agent | Independently verified result | Process time | Model requests | Provider-reported cost |
|---|---|---|---:|---:|---:|
| Page ranges | Noah | Fail; 5 tests ran, unchanged faulty implementation | 86.359 s | 12 | $0.00566797 |
| Page ranges | OpenCode v2 | Pass; all 5 tests | 43.484 s | 10 | $0.00845656 |
| Recursive config merge | Noah | Fail; syntax error prevented 3 tests loading | 25.445 s | 12 | $0.00483317 |
| Recursive config merge | OpenCode v2 | Pass; all 3 tests | 11.312 s | 6 | $0.00363315 |

Both Noah runs reached the 12-turn limit, with no failed model requests. In the
page-range run, the model treated string glob results as objects and repeatedly
guessed `apply_patch` argument shapes, then supplied mismatched edit text. In the
merge run it guessed list/replace signatures, eventually applied a malformed
replacement and left a syntax error. The traces exposed missing tool-contract
discovery through the REPL proxy. Subsequent deterministic replay also confirmed
a framework defect: the sandbox's async wrapper inserted indentation inside
multiline string literals. A correct 277-character preimage in the recorded
model code became 349 characters during execution. That explains part of the
page-range edit mismatch; the merge trace also contained malformed generated
code independently. The first repairs added safe tool help, preserved literal
contents, checked Python edit syntax before writing, and prevented completion
with failed or missing verification. Round 3 above records their follow-up
without deleting this earlier evidence. Both rounds used the same `--auto`
verification constraint described above.

OpenCode exited successfully for both tasks; neither agent timed out. Costs here
come from upstream usage records, including auxiliary requests. Noah's native
usage JSON reported zero cost for the custom model alias, so it was not used as
the billing authority.

### Initial attempt excluded from comparison

The first attempt exposed two harness defects. The cheapest endpoint excluded
Noah's `parallel_tool_calls` parameter and returned six HTTP 404 responses across
its two runs. OpenCode inherited a stale `PWD` and edited the harness's authored
source fixtures instead of its assigned worktrees. Tool logs identify only the
two fixture implementation writes; those files were restored byte-for-byte from
the immutable baseline repositories. Its acceptance claims were therefore not
valid worktree results.

| Fixture | Agent | Invalid-attempt outcome | Process time | Requests | Known provider cost |
|---|---|---|---:|---:|---:|
| Page ranges | Noah | Three routing 404s | 4.264 s | 3 | Unknown |
| Page ranges | OpenCode v2 | Edited wrong fixture location | 97.708 s | 9 | $0.00353278 |
| Recursive config merge | Noah | Three routing 404s | 3.633 s | 3 | Unknown |
| Recursive config merge | OpenCode v2 | Edited wrong fixture location | 23.384 s | 7 | $0.00239086 |

Before the valid run, endpoint discovery was changed to require the union of
both clients' tool parameters and pin the exact compatible endpoint. Subprocess
`PWD` was set to its actual worktree; a real, free loopback protocol smoke test
verified that both model contexts contained the intended fixture directory.

The initial attempt reserved $0.160483700. The second proxy's maximum allocation
was reduced to $3.839516300, so the combined allowed reservations never exceeded
$4, below the user's $5 authorization. Actual conservative reservations across
the first two closed attempts totaled **$0.757574775**. Including round 3, that
subtotal was **$1.149283100**. Provider-reported known charges through round 3
totaled **$0.04641332**, including $0.02259085 for round 2 and $0.01789883 for
round 3. Final four-attempt totals appear above. The six initial 404s did
not report usage or cost; their full reservations remain counted. These are not
claimed to be free. The bound assumes provider compliance with the documented
prices and output limits.

### Reproduction and scoring evidence (2026-09-26)

The exact prompts, fixture/source hashes, per-run results and failure details are
in [evaluation-results.json](evaluation-results.json). The complete local logs,
worktrees, requests and independently rescored outputs remain in:

- `/tmp/noah-comparison-live-20260926/`
- `/tmp/noah-comparison-live-20260926-r2/`
- `/tmp/noah-comparison-live-20260926-r3/`
- `/tmp/noah-comparison-live-20260926-r4/`

| Fixture | Immutable baseline commit | Fixture SHA-256 |
|---|---|---|
| Page ranges | `0334dc62576c02afb380f841fd3c6a417dc5bb50` | `7fc01f18a7079accaf48f2b833d79b0d4956b9980d551be7bebd35617957d428` |
| Recursive config merge | `0235ecba65176e3c11097b3681327cfa4d7e9aa5` | `2ca64d736d96a62ab0b7f97198d885ca3e5db26b172456e9fffb63808e797700` |

Noah ran the working source at commit
`8bf3018cacd34ac7f7a26d303f4d211955a4e7a3`, including uncommitted improvements.
The valid run's source-tree SHA-256 was
`343735c6a828898328b3ff94918caefb3b5e71918e3e10387dc6271c341a9c47`;
its tracked diff SHA-256 was
`4c394d37dd58b3ee9ca724e458a17e9f6e6d84f5b1dd2af63e8376bb48e9a71c`.
The initial attempt's distinct hashes are preserved in the JSON artifact.

After both attempts finished, scoring independently copied only the allowed
implementation module and acceptance bytes retrieved from the original Git
commit into a fresh evaluator directory. It ran Python with `-I`, imported the
trusted standard-library test runner before adding the scoring directory, and
required structured success plus the exact expected test count. Both source
fixtures matched their recorded hashes after the valid run. This confirms the
valid-run outcomes without additional model calls.

The current harness freezes all baselines and acceptance bytes before any model
runs, uses that stronger scorer, invalidates source-fixture hash changes, and
captures Git status/diff before scoring. The first two runs predate that final
scoring change and were independently rescored as described above; rounds 3 and 4 used
the stronger scorer directly. Worktrees,
XDG state and per-run configuration separate task state; they are **not an OS
sandbox**. The processes retain normal filesystem access, including their user
home and Noah's source import path. Use a container or separate OS account for
adversarial repositories or agents.

See [evaluation.md](evaluation.md) for commands and methodology. Protocol sources:
[OpenCode v2 models](https://opencode.ai/v2/docs/models),
[OpenRouter endpoint metadata](https://openrouter.ai/api/v1/models/z-ai/glm-5.3-flash/endpoints),
and [provider routing](https://openrouter.ai/docs/guides/routing/provider-selection).
