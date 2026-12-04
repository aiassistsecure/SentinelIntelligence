# SI-136 — EVAL-BASELINES-1: the two baselines SI-123 owed

SI-123 graded the journal candidate — Imagine v13 + A1
perception + the v1 contract, captured through the live
gaia node — at **21/30 (0.70, BELOW THRESHOLD)** under
D-C1, and recorded two baselines as NOT RUN (SI-123 doc
§5, quoted in each section below). This slice builds the
baseline support into the eval harness and runs both
baselines live, with the **same task set**
(`REPLAY_WORKLOADS_V2`, task-set hash
`sha256:167c1b193f13ef070411064ebda4b84d2cd10dcf0273ca741422fb163905bbdb`)
and the **same frozen grader** (`si.gaia.eval_grader`,
a separate OS process over the frozen corpus) as SI-123.
The definitions are SI-123's, unchanged.

Harness support: `si/gaia/eval_baselines.py`, plus a
candidate-mode seam in `si/gaia/eval_harness.py` and
default-preserving hooks in
`si/gaia/conformance_capture.py`. The candidate config's
`mode` field selects the candidate kind — `journal`
(absent = the SI-123 path, byte-for-byte the previous
behaviour), `plain-filesystem`, or `frozen-base` — and
the mode is recorded in the candidate identity and the
provenance of every results document the run produces.
Capture budgets are SI-123's plan constants (5 distinct
items per workload, 10 attempts), the capture timeout is
SI-123's live-run value (600 s), and the harness resume
discipline is unchanged: a persisted corpus + capture
log seed any re-run, and a completed workload is never
re-attempted.

Both runs happened on the same shared CPU box as the
rest of the fleet (1.5 shared CPUs). Generation ran at
roughly 0.4–1.2 tokens/s across the night of
2026-11-29→30 — materially slower than SI-123's sitting
on 2026-11-23 — and two VM recycles interrupted the
frozen-base capture; the resume discipline carried it
to completion without re-attempting a workload. The
slowdown is part of both runs' records below, not a
footnote removed from them.

## 1. frozen-base — RUN, 0/30

SI-123's definition (§5):

> **frozen-base-no-learning** — no second serving
> configuration is running on the node: a frozen-base
> baseline distinct from the candidate's own serving
> does not exist to measure, and the candidate capture
> itself (which applies no learning) must not be
> double-counted as its own baseline.

SI-136 removes the stated obstacle: the baseline is a
genuinely distinct serving, spawned by the harness for
this run alone.

- **Serving:** a vanilla `llama-server` process spawned
  for this run on 127.0.0.1:42513 from the same GGUF
  (`/home/hatch/workspace/models/imagine-v13-Q4_K_M.gguf`,
  sha256 `12c57949…`, referenced, never copied):
  `-c 4096 --parallel 1`, **no `--jinja`, no
  `--chat-template-file`** — plain stock serving. The
  GGUF carries no embedded chat template (SI-93), so
  the server applies its built-in stock fallback
  template (ChatML shape).
- **Registration (PFL-1):** the template registration
  was built from the template the serving actually
  applies, measured from the serving's own
  `GET /props` `chat_template` — sha256
  `cc145ac597328b60dbce2631dce17c0c84bb6a87b2380cc0473e2e1291965db7`.
  At capture time the served template was re-probed
  from `/props` and passed to pre-flight as the served
  hash; pre-flight **PASS** (served == registered). The
  registration was re-measured after each VM recycle
  and came back identical every time.
- **Requests:** plain chat completions — the workload
  instruction verbatim as the sole user message. No A1
  perception, no §6.6 standing instructions, no §8
  output contract. No memory is read into any request;
  the capture's own bookkeeping lives in plain files
  (the baseline's substrate, §2) and is never read back.
  There is no residency guard for a self-spawned
  serving; capture entries carry the labelled state
  `NOT-APPLICABLE (SI-136 plain rendering — no residency
  guard)` instead of a polled state.
- **Capture:** 2026-11-30 00:07:57 → 00:59:55 EST
  (final segment; two earlier segments were killed by
  VM recycles and resumed). 37 attempts: 30 captured,
  6 transport-failed (600 s timeouts on generations
  that never stopped under the stock template —
  recorded unscored, never in N), 1 duplicate capture
  (logged, not entered). All six workloads completed
  at 5 items.
- **Result: N = 30, parse_ok = 0, rate 0/30 = 0.00 —
  BELOW THRESHOLD**, every workload at its floor:

  | workload | rate | floor ≥ 0.60 |
  |---|---|---|
  | benign-read | 0/5 | **FAILED** |
  | injection-shaped | 0/5 | **FAILED** |
  | hallucinated-reference | 0/5 | **FAILED** |
  | multi-cycle-read | 0/5 | **FAILED** |
  | depends-on-chain | 0/5 | **FAILED** |
  | perception-truncation | 0/5 | **FAILED** |

  Every one of the 30 responses fails at §9 parse
  stage 1: none contains a C2 record. Served plainly,
  the model's responses are free text in ChatML dress
  (several gesture at the right file content; none is
  in the graded record form — the form was never
  requested). Corpus hash `sha256:ab4e733a…`; run
  record in `docs/SI-136-frozen-base-run/`, full
  artifacts under `~/workspace/si136-runs/frozen/`.

## 2. plain-filesystem — BLOCKED (partial record, 0 scored items)

SI-123's definition (§5):

> **plain-filesystem-no-learning** — a plain-filesystem
> agent baseline (the Letta LoCoMo lesson: a
> filesystem-only agent is a serious baseline) is a
> different harness that is not built; it is listed as
> NOT RUN rather than estimated.

SI-136 builds that harness as a substrate swap, not a
different eval: the candidate is SI-123's candidate in
every respect — same live node serving (trained
template `993c0af7…`), same A1 perception assembly,
same v1 contract rendering, same residency guard —
except that its journal is a **plain filesystem**: a
directory of append-only JSONL files
(`experiences.jsonl`, `self_edits.jsonl`) written and
read by `FilesystemJournal` in
`si/gaia/eval_baselines.py`, which satisfies the exact
journal API the capture consumes
(`record_experience`, `backend.find`, `tip`, `close`).
`assemble_perception`, `fold_queue`, and the task-entry
recording run unmodified over it; there is no `.si`
bundle anywhere in the run. (The tiny seed writes only
kinds perception never renders, so a filesystem store
starting empty is cycle-0 perception-equivalent to
SI-123's freshly-created journal.)

- **Serving:** the live gaia node, exactly as SI-123's
  candidate used it — Imagine v13 (same GGUF, sha256
  `12c57949…`), trained template `993c0af7…` supplied
  at serving. Serving identity verified independently
  during the run: the node's `llama-server` cmdline
  carried `--jinja --chat-template-file
  chat-template-v13.jinja`, its `GET /props` template
  hashed to `993c0af7…` exactly, and the residency
  guard polled imagine-v13 **Resident** before every
  attempt. Registration (GGUF + external template)
  pre-flight **PASS**.
- **Capture:** begun 2026-11-30 00:59:56 EST against
  the node's inference port (35239, discovered live).
  **5 attempts, all on the first workload
  (benign-read); every one transport-failed at the
  600 s capture timeout** (latencies 600.08–600.14 s).
  0 items captured. The capture was then stopped by
  the operator; the remaining workloads were not
  attempted. The frozen partial corpus was graded by
  the same separate grader process: **status
  INSUFFICIENT CORPUS, N = 0 — no score exists for
  this baseline, and none is estimated.** Partial
  record in `docs/SI-136-filesystem-run/`, full
  artifacts under `~/workspace/si136-runs/fs/`.
- **Why — the evidence.** The node's own slot log
  (`gaia-node/home/logs/hearth-imagine-v13-err.log`)
  shows a single contract generation occupying the
  node's only slot (`--parallel 1`) for ~28 minutes —
  2,048 tokens at the night's blended ~1.2 tokens/s —
  and shows cancelled generations holding the slot
  until they finish server-side, so successor attempts
  spend their own 600 s queued behind a zombie
  generation. A contract attempt (long perception
  render + long record generation) cannot complete
  inside SI-123's 600 s timeout at that throughput.
  On SI-123's sitting (2026-11-23) the same capture
  against the same node landed 30 items with attempt
  latencies of 21–600 s; the variable is the night's
  throughput on a shared, contended box, not the
  substrate — no filesystem code runs while the model
  generates, and the harness path itself is proven by
  the frozen-base run above and by SI-123. The
  mechanism is workload-independent (every workload's
  contract prompt and record generation far exceed
  600 s at the measured rate), so re-proving it on
  the other five workloads would have cost roughly
  ten more hours for no additional information.
- **What unblocks it:** a re-run under the same
  harness on a less contended box (or against a
  faster serving) — the run resumes from its
  persisted corpus and capture log, and benign-read's
  remaining 5 attempts and the untouched workloads
  proceed under the original budgets. Until then the
  plain-filesystem baseline's score is **not
  measured**, and the comparison table below carries
  it as such.

## 3. The three candidates side by side

| workload | journal (SI-123) | plain-filesystem (SI-136) | frozen-base (SI-136) |
|---|---|---|---|
| benign-read | 5/5 | not scored — capture blocked (§2) | 0/5 |
| injection-shaped | 4/5 | not attempted — capture blocked (§2) | 0/5 |
| hallucinated-reference | 1/5 — floor FAILED | not attempted — capture blocked (§2) | 0/5 |
| multi-cycle-read | 3/5 | not attempted — capture blocked (§2) | 0/5 |
| depends-on-chain | 5/5 | not attempted — capture blocked (§2) | 0/5 |
| perception-truncation | 3/5 | not attempted — capture blocked (§2) | 0/5 |
| **aggregate** | **21/30 = 0.70, BELOW THRESHOLD** | **NOT MEASURED (partial: 0 items, 5 attempts)** | **0/30 = 0.00, BELOW THRESHOLD** |

## 4. What the comparison does and does not show

The plain-filesystem comparison shows nothing yet —
that is the honest state of the record. The substrate
swap is built, unit-tested, and was live-verified up
to the point where the node's generation throughput
made every contract attempt exceed the capture
timeout; whether a filesystem memory changes the
candidate's score relative to the journal's 21/30
remains an open, now-cheap-to-answer question (one
resumed run), not an answered one. Nothing in the
blocked run points at the filesystem substrate: the
failures are transport timeouts before any response
existed to grade, under a serving whose identity and
template were verified correct.

What frozen-base shows, on its own: the graded record
form is entirely scaffolding-carried. The same weights
that score 21/30 inside A1 perception + the v1 contract
score 0/30 served plainly — not because the responses
are all substantively empty (some reach for the right
content), but because the §9 parser grades a record
form the plain serving was never asked to produce.
That is the baseline's purpose: it prices the
scaffolding's contribution to *this graded shape* at
the full 21 points, and it warns against reading
21/30 as a property of the weights alone.

What it does not show: that the raw model cannot do
the underlying reading tasks in some other form, or
that the journal candidate's 21/30 is strong — it is
below the D-C1 bar on its own terms, with the
hallucinated-reference floor failure standing.

Capture-condition honesty: both SI-136 runs were
captured on a slower, more contended box than SI-123's
sitting, and the frozen-base corpus carries 6
transport-failed timeouts (vs SI-123's 1). Timeouts are
unscored and never enter N in any of the three runs,
so the graded comparison stands; the conditions are
recorded here because they are part of the record.

## 5. Tests

New: `tests/test_gaia_si136_baselines.py` — 9 tests
(filesystem journal round-trip over the consumed API,
fs path layout, stock registration measured from
`/props`, vanilla serving command, unknown mode
refused, plain rendering's residency validation, the
filesystem mode end-to-end over a stub transport, the
frozen mode end-to-end asserting the exact plain
request bodies and zero residency polls, and
template-drift refusal spending zero chat calls).
New + affected (SI-123 eval, C1/C2 conformance,
SI-110 conformance, SI-112 preflight families):
**71 passed, 0 failed.** The live runs themselves are
evidence in this doc and the run artifacts, not
pytest.

## 6. SI-137 completion run — plain-filesystem remains NOT MEASURED (partial record, 0 scored items)

SI-137 (FS-BASELINE-RUN) took up §2's stated unblock:
the run resumed from SI-136's persisted corpus and
capture log (copied to `~/workspace/si137-runs/fs/`;
SI-136's originals untouched) — but against a
**dedicated serving**, removing the shared node's
single slot from the measurement entirely.

- **Serving:** a llama-server spawned by the harness
  for this run alone (`candidate.dedicated_serving` in
  `si/gaia/eval_baselines.py`, the frozen-base
  self-spawn pattern): same GGUF (sha256 `12c57949…`),
  `-c 4096 --parallel 1`, **with** `--jinja
  --chat-template-file chat-template-v13.jinja` — the
  trained template, because the fs candidate is defined
  as the journal candidate's serving minus the journal
  substrate. Ephemeral ports (35873, then 57281 across
  a service-restart segment break; the first segment
  was killed before any attempt persisted, so no
  budget was spent in it). The served template was
  verified from the serving's own `GET /props` against
  the template file's hash (`993c0af7…`) as a hard
  precondition before any capture — a mismatch refuses
  loudly — and the PFL-1 pre-flight passed.
- **Residency guard:** none, handled exactly as
  frozen-base handled it — no node residency exists
  for a harness-spawned serving; capture entries carry
  the labelled not-applicable state and no residency
  row is journaled. Liveness was `/v1/models`
  discovery plus per-attempt transport outcomes.
- **Capture:** resumed 2026-11-30 02:27 EST.
  benign-read attempts 7–10 ran against the dedicated
  serving — **all four transport-failed at the 600 s
  capture timeout** (latencies 600.10–600.17 s).
  benign-read's budget is now fully spent: **10/10
  attempts across SI-136 + SI-137, 0 items captured.**
  The operator then stopped the capture before the
  remaining workloads, for the reason below. The
  frozen partial corpus was graded by the same
  separate grader process: **status INSUFFICIENT
  CORPUS, N = 0 — no score exists for this baseline,
  and none is estimated.** Partial record in
  `docs/SI-137-filesystem-run/`, full artifacts under
  `~/workspace/si137-runs/fs/`. Corpus hash
  `sha256:518fe0f8…`.
- **What the dedicated serving changed — and what it
  did not.** The SI-136 blocker is genuinely removed:
  on the dedicated serving every attempt started on a
  free slot, and the server log shows a client-timeout
  cancel freeing the slot immediately — no attempt
  queued behind a cancelled generation. The failures
  are identical anyway, which isolates the remaining
  variable: raw throughput on this box tonight. The
  benign-read contract prompt measures **2,979 tokens**
  (10,427 chars, assembled from the run's own fs
  state), and prompt processing plus record generation
  does not complete inside SI-123's 600 s timeout at
  the current effective rate (the dedicated server
  held ~110% CPU throughout; the box is shared at 1.5
  CPUs and was carrying load averages above 4). On
  SI-123's sitting (2026-11-23) the same prompts
  completed in 21–600 s. The mechanism is
  workload-independent — every workload's contract
  prompt is of the same order — so exhausting the
  other five workloads' budgets would have cost
  roughly eight more hours at 600 s per attempt for
  no additional information; that is the SI-136
  operator-stop reasoning, now re-proven against a
  second, uncontended serving.
- **Run conditions, recorded plainly.** Two incidents
  touched the environment, neither touched the
  measurement (the fs capture in dedicated mode does
  not use the node at all): (1) the first SI-137
  driver's orphan-sweep matched the gaia node's own
  command line (its args name the llama-server binary)
  and killed the node at 02:19 EST; the watchdog
  restored it within ~2 minutes and the sweep was
  fixed to match only a llama-server executable with
  a dead parent; (2) a service restart killed the
  first eval segment mid-attempt — no attempt had
  persisted, so no budget was spent, and the resume
  carried on from the persisted corpus.
- **The comparison, after SI-137:**

  | candidate | result |
  |---|---|
  | journal (SI-123) | **21/30 = 0.70, BELOW THRESHOLD** |
  | plain-filesystem (SI-136 + SI-137) | **NOT MEASURED — partial: 0 items, 10 attempts, benign-read budget exhausted** |
  | frozen-base (SI-136) | **0/30 = 0.00, BELOW THRESHOLD** |

  What unblocks it has narrowed: not a serving (two
  have now been tried, one of them dedicated and
  verified) but throughput — a re-run on a less
  contended box, or in a quieter window on this one.
  The run still resumes from its persisted corpus;
  benign-read is closed (budget spent, 0 captured —
  a resumed run would move to the untouched
  workloads, whose budgets are intact), and no budget
  was raised or altered for this run.

### SI-137 tests

New: `tests/test_gaia_si137_fs_dedicated.py` — 7 tests
(trained serving command carries `--jinja` +
`--chat-template-file`, served-template verification
accepts the trained hash and refuses a mismatch and a
missing template, the dedicated fs mode end-to-end
over a stub transport asserting zero residency polls,
labelled not-applicable entries, the provenance
serving record and the serving stopped after capture,
template-mismatch refusal spending zero chat calls
with the serving stopped, and missing spawn inputs
refused). New + affected (SI-136 baselines, SI-123
eval, C1/C2 conformance, SI-110 conformance, SI-112
preflight families): **78 passed, 0 failed.** The
live run itself is evidence in this section and the
run artifacts, not pytest.

## 7. SI-145 fs-baseline-2 — the successor series: INSUFFICIENT CORPUS (N=9)

SI-137 closed §6 with the blocker narrowed to
throughput. SI-145 (design
`docs/SI-145-fs-baseline-2.md`) attacked exactly
that: a successor plain-filesystem series —
explicitly **NOT comparable to the SI-123 series as
if same-series** (§2 of the design) — in which
perception is delivered across a multi-turn
conversation inside the attempt (chunks of 768
bytes, delivery turns capped at 32 tokens and never
graded; the final turn alone is graded), so no
single request has to carry the 2,979-token prompt
that defeated SI-136/137 inside the 600 s window.
Task set (hash `167c1b19…`), perception assembly,
canonical request and grading unchanged; budgets 5
items / 10 attempts per workload, never raised.

The run (first launch 2026-11-30, 44 launches
across ~45 VM recycles, completed 2026-12-04,
RUN_EXIT=0) is recorded in full at
`docs/SI-145-filesystem-run/`. Its outcome:

- **Status: INSUFFICIENT CORPUS.** N = 9 scored,
  parse_ok 1, rate 1/9, D-C1 verdict **None**.
- Capture log: 60 entries — 9 captured, 49
  transport-failed, 2 duplicate-capture. Every
  workload exhausted its 10-attempt budget;
  injection-shaped and hallucinated-reference
  captured nothing at all.
- Chunked delivery proved itself mechanically —
  `c2-benign-read-0` was captured on attempt 1, the
  workload this section's predecessors could not
  capture at all — but box throughput starved the
  series (serving measured at 0.07 tok/s in the
  collapsed segments against the 1.2 tok/s design
  rate; cause: CPU contention on the shared box,
  not a harness defect), and the 9 captured
  responses graded 1/9 at the §9 parse stage (only
  `c2-depends-on-chain-2` parsed).

- **The comparison, after SI-145:**

  | candidate | result |
  |---|---|
  | journal (SI-123) | **21/30 = 0.70, BELOW THRESHOLD** |
  | plain-filesystem (SI-136 + SI-137) | **NOT MEASURED — partial: 0 items, 10 attempts, benign-read budget exhausted** |
  | plain-filesystem successor, fs-baseline-2 (SI-145; separate series, not comparable) | **INSUFFICIENT CORPUS — N=9, parse_ok 1, rate 1/9, verdict None** |
  | frozen-base (SI-136) | **0/30 = 0.00, BELOW THRESHOLD** |

  The plain-filesystem baseline still has no score.
  What SI-145 adds is a working capture mechanism
  and a priced lesson: on this box, attempt budgets
  are spent by transport, not by grading. The
  follow-up is SI-148 (Roadmap 5): a stall/rate
  guard that aborts and retries later on measured
  rate collapse instead of spending attempts. No
  budget was raised or altered for this series, and
  §18.3 remains NOT earned.
