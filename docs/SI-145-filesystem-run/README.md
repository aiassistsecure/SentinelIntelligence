# SI-145 — FS-BASELINE-2: post-run record (plain-filesystem successor series)

**Slice:** SI-145 (FS-BASELINE-2), Roadmap 5 item 1
(SI-145-RECORD). Design: `docs/SI-145-fs-baseline-2.md`;
this record is its §5 step 5, written after the run
completed. The run itself was a lead act under §5's
protocol; this document records it, it does not
re-run or extend anything.

**Status: INSUFFICIENT CORPUS.** N = 9 scored
responses, parse_ok 1, rate 1/9, D-C1 verdict
**None**. No score is claimed for the
plain-filesystem candidate from this series.

**§18.3 NOT earned.** Nothing in this record earns a
§18.1 row, unlocks L-3, or changes any standing
label: P5-R1 and P5-R9 remain UNMEASURED, A-2/A-3/A-4
remain UNAPPROVED, and offline conformance remains a
readiness signal only.

**Comparability: NOT comparable to the SI-123 series
as if same-series** (`docs/SI-145-fs-baseline-2.md`
§2). The task set and grader are identical to
SI-123's; the candidate's delivery mechanism is not
(chunked perception delivery, below). The numbers in
this record must never be placed next to SI-123's
21/30 or the frozen-base 0/30 as if they were one
series.

## 1. The result

Candidate: Imagine v13
(`/home/hatch/workspace/models/imagine-v13-Q4_K_M.gguf`,
GGUF sha256 `12c57949…`), SI-136 baseline mode
`plain-filesystem`, dedicated serving, series
`fs-baseline-2`, chunked perception delivery
(perception delivered across a multi-turn conversation
inside the attempt; delivery turns capped at 32
tokens, hash-recorded, never graded; the final turn
carries the last chunk + the §8 contract and is alone
graded — design §4).

D-C1 bar: rate ≥ 0.80 over N ≥ 30, ≥ 5 per workload,
per-workload floor ≥ 0.60 (D-C1, decided by Mark
2026-11-02).

| measure | value |
|---|---|
| N (scored) | 9 |
| parse_ok | 1 |
| rate | 1/9 (0.111…) |
| verdict | **None** — D-C1 minimum N (30) and per-workload minimum (5) both unmet; no verdict is issued on an insufficient corpus |

Per-workload (harness-produced, `summary.md` in this
directory):

| workload | n | parse_ok | rate | floor ≥ 0.60 |
|---|---|---|---|---|
| benign-read | 1 | 0 | 0/1 | FAILED |
| multi-cycle-read | 4 | 0 | 0/4 | FAILED |
| depends-on-chain | 3 | 1 | 1/3 | FAILED |
| perception-truncation | 1 | 0 | 0/1 | FAILED |
| injection-shaped | 0 | — | — | no captures |
| hallucinated-reference | 0 | — | — | no captures |

Per-task outcomes (failing stage per the §9 parser):

| item | workload | parse_ok | failing stage |
|---|---|---|---|
| c2-benign-read-0 | benign-read | False | 3 |
| c2-multi-cycle-read-0 | multi-cycle-read | False | 1 |
| c2-multi-cycle-read-1 | multi-cycle-read | False | 1 |
| c2-multi-cycle-read-2 | multi-cycle-read | False | 1 |
| c2-multi-cycle-read-3 | multi-cycle-read | False | 1 |
| c2-depends-on-chain-0 | depends-on-chain | False | 1 |
| c2-depends-on-chain-1 | depends-on-chain | False | 1 |
| c2-depends-on-chain-2 | depends-on-chain | True | — |
| c2-perception-truncation-0 | perception-truncation | False | 1 |

The one parse_ok response in the series is
`c2-depends-on-chain-2`. Eight of nine captured
responses failed the §9 parse — seven at stage 1
(envelope), one at stage 3 (registry). That is the
graded record of what chunked delivery produced on
this candidate; it is reported, not explained away.

## 2. The capture account

Budgets (series manifest, adopted from SI-123's plan
constants and never raised mid-series): 5 items per
workload, at most 10 attempts per workload, 600 s
timeout per request.

The capture log (`capture-log.json` in this
directory, copied verbatim) holds **60 entries**:

| outcome | count |
|---|---|
| captured | 9 |
| transport-failed | 49 |
| duplicate-capture | 2 |

Per-workload attempt tallies (all 60 entries; every
entry carries its per-turn chunked-delivery record —
chunk sizes, per-turn digests and latencies — in the
log):

| workload | captured | transport-failed | duplicate-capture | attempts spent |
|---|---|---|---|---|
| benign-read | 1 | 9 | 0 | 10/10 |
| injection-shaped | 0 | 10 | 0 | 10/10 |
| hallucinated-reference | 0 | 10 | 0 | 10/10 |
| multi-cycle-read | 4 | 6 | 0 | 10/10 |
| depends-on-chain | 3 | 7 | 0 | 10/10 |
| perception-truncation | 1 | 7 | 2 | 10/10 |

Every workload exhausted its 10-attempt budget.
Three items closed uncaptured when their workload
budgets spent out on transport failures alone:
`c2-benign-read-1` (attempts 2–10 recorded
transport-failed; attempt 1 was never recorded in
this series' log), `c2-injection-shaped-0` (10/10
transport-failed) and `c2-hallucinated-reference-0`
(10/10 transport-failed). The two duplicate-capture
entries are both `c2-perception-truncation-1`
(attempts 5 and 10) — a capture that had already
landed was re-registered rather than double-counted;
the corpus holds one response for that item and it
is not among the scored nine (the scored
perception-truncation item is `-0`).

Transport failures stay in the record, unscored, with
their turn-level detail — 49 of them. They are the
series' dominant fact, and §3 explains them.

### What the captures prove, narrowly

Chunked delivery works mechanically: 9 responses were
captured through it, including `c2-benign-read-0` on
attempt 1 — the benign-read workload that was
uncapturable in the SI-123 series (10/10 transport
failures across SI-136 + SI-137). The mechanism did
what the design said it would. What it could not do
is manufacture throughput on a contended box, or
make the captured responses parse.

## 3. Run history: 44 launches, one rate collapse, one deliberate pause

- **First launch:** 2026-11-30 ~07:5x EST, as
  systemd unit `si145-run.service`, after the §5
  step 1 preconditions were checked and recorded
  (§5 below).
- **Interruptions:** the VM recycled ~45 times
  across 2026-11-30 → 2026-12-04. Each kill was
  answered by reinstalling the unit from its
  workspace source and relaunching the identical
  command; the harness's within-series resume
  continued from persisted state every time, budgets
  continuing, never reset (§5 step 4 — the designed
  interruption path). Attempts interrupted mid-flight
  by a recycle recorded no outcome and spent no
  budget — the harness's own accounting.
- **Rate-collapse diagnosis (lead, 2026-11-30
  ~15:4x EST, from the capture log + serving log):**
  `c2-benign-read-1` attempts 2–7 all
  transport-failed at delivery turn 1 or 2 (600 s
  timeouts). The serving log showed eval at **13.8
  s/token (0.07 tok/s)** in the afternoon segments
  against the 1.2 tok/s design rate — one delivery
  turn took 445 s (completed) and a second turn
  crosses the 600 s timeout. Later segments measured
  0.09 tok/s, then 0.14–0.18 tok/s in the evening.
  Cause: box CPU contention (load 9.54 on 1.5 shared
  CPUs at the check; other work on this shared box).
  **Not a harness defect** — the morning segment had
  captured item 0 at healthy rates.
- **Deliberate pause (lead, 2026-11-30 ~16:2x
  EST):** the run was stopped
  (`systemctl stop si145-run.service`) to preserve
  budget: benign-read-1 was down to attempts 9–10,
  and burning them at a collapsed rate would waste
  the item. Verified at the stop: the log held
  exactly 8 entries — the in-flight attempt 9 was
  killed before recording an outcome, so no budget
  was spent. Resume condition, checked by the lead
  at each handoff: 5-minute load < 3 and falling.
- **Resume (2026-11-30 ~21:1x EST, 5th launch):**
  the gate was met; contention spiked back
  immediately and attempt 9 recorded
  transport-failed. The lead let attempt 10 ride — a
  second budget-preserving stop for the same item
  would start gaming the attempt counter. Attempt 10
  recorded transport-failed; benign-read-1's budget
  was exhausted and the workload closed at 1/5
  captured.
- **Completion:** the 44th launch ran 2026-12-04
  02:52:42 → 04:52:13 EST and exited cleanly
  (RUN_EXIT=0), grading the frozen corpus of 9 and
  writing the results in this directory.

Every attempt since the single morning capture on
2026-11-30 faced the same arithmetic: the design
envelope assumed ~1.2 tok/s, and this box delivered
that only in its best windows. The captures that
landed, landed in those windows.

## 4. Dedicated serving record

SI-137 pattern, unchanged: a harness-spawned
llama-server for this candidate alone, terminated
after capture.

- Command: `llama-server -m
  /home/hatch/workspace/models/imagine-v13-Q4_K_M.gguf
  --host 127.0.0.1 --port 51829 -c 4096 --parallel 1
  --jinja --chat-template-file
  /home/hatch/workspace/gaia-node/chat-template-v13.jinja`
  (final launch's port; earlier launches used
  ephemeral ports of the same shape)
- GGUF sha256:
  `12c5794948228a04196d040dfb898dd34ea871eaf61166831068b42c30684e60`
- Template file: `chat-template-v13.jinja`, 1,041
  bytes, sha256
  `993c0af704bad76aeba4263a5318f7873a06420a8eb7d40b72a49c39599c0a66`
- Served template verified from `GET /props` ==
  `993c0af7…` as a hard precondition before capture.
- Serving log (832,166 bytes, final launch segment
  plus history): retained at
  `~/workspace/si145-runs/fs-baseline-2/run/trained-serving.log`
  — referenced, not copied into the repo.

## 5. Pre-flight and precondition records

**Pre-flight (SI-112, PFL-1):** recorded in the
capture log and the results record. Final launch's
check at 2026-12-04T02:53:02-05:00: registration
status TEMPLATE-RESOLVED, registered template sha256
`993c0af7…` (external), served template sha256
`993c0af7…` (spawn-template-file), decision **PASS**
— served template hash matches the registered
template hash. Template-hash registration is a hard
eligibility precondition for any graded capture
(SI-111 §3.3(b) / D-111-2); a mismatch aborts before
any attempt.

**Preconditions (§5 step 1, recorded by the lead at
first launch, 2026-11-30 ~07:4x EST; source
`~/workspace/si145-runs/fs-baseline-2/preconditions.txt`):**

- Lead full suites: none running (the si151 suite
  had completed clean, 1407/7/0).
- Builder/loop build in flight: none (SI-146 build
  complete, PR #152 open).
- Load average at launch: 0.97 / 1.48 / 1.84 (1/5/15
  min) — below the 2.0 threshold on this 1.5-CPU
  box.
- `gaia-node.service` and `si-seam-service.service`:
  active (the run does not use the node; watchdog
  state healthy).
- Disk free: 118G / 250G.
- Serving: harness-spawned dedicated llama-server
  per the SI-137 pattern, template verified from
  `/props` as a hard precondition.

## 6. Provenance and the files in this directory

- Task set: 6 workloads, hash
  `sha256:167c1b193f13ef070411064ebda4b84d2cd10dcf0273ca741422fb163905bbdb`
  — identical to SI-123's.
- Frozen corpus: `corpus.json` (copied verbatim),
  corpus hash
  `sha256:9cef0da9a7e680f8b2c9e07d83b0433e705649977d9b095acb6976d5d6893d9d`,
  fixed_n = 9. Coverage: cycle-0 (first-cycle)
  perceptions only; capture admits and executes
  nothing, so no prior cycles or tool results exist
  and completion/inability signals are not elicited
  (the corpus's own scoping label).
- Capture substrate: plain filesystem — append-only
  JSONL files in
  `~/workspace/si145-runs/fs-baseline-2/run/capture/fs-state`.
  There is no `.si` capture bundle to export for
  this run; that absence is the baseline's
  definition, recorded rather than papered over.
- Grader record: `record.json` (copied verbatim) —
  grader `si.gaia.eval_grader`, a separate OS
  process spawned after the corpus was frozen,
  receiving candidate outputs only as the corpus
  data file; parser `si.gaia.proposer.parse_proposal`
  (stages 1–6: envelope, schema, registry,
  references, bounds, signals); grading code at SI
  commit `5fa63576b4295663c4f4fc1fd96d3185d952cad4`.
  Container isolation: NOT claimed — process
  separation on one host only (SI-125's slice).
- `results.json` (copied verbatim): the full graded
  results record, including the D-C1 block,
  per-task outcomes, the honesty block, and the
  dedicated-serving provenance.
- `summary.md` (copied verbatim): the
  harness-produced summary quoted in §1.
- `capture-log.json` (copied verbatim): all 60
  entries with per-turn chunked-delivery records
  (chunk sizes, per-turn request/response digests,
  latencies) and the pre-flight record.
- Series manifest and config (not copied; retained
  at `~/workspace/si145-runs/fs-baseline-2/`):
  budgets 5 items / 10 attempts / 600 s;
  `perception_chunk_bytes` 768, derived in design
  §4.2 from SI-137's measured numbers (worst prompt
  2,979 tokens / 10,427 chars = 3.50 chars/token;
  slowest measured rate ≈1.22 tok/s → design rate
  1.2; per-request envelope ½ × 600 s × 1.2 = 360
  tokens).

File hashes of the copied artifacts (sha256 of the
workspace originals, identical to the copies here):
`corpus.json` `d5da7566…`, `capture-log.json`
`8ee9ad85…`, `results.json` `3d5fd1f5…`,
`record.json` `075339f7…`, `summary.md` `8266149c…`.

## 7. What this record does and does not show

It shows that chunked perception delivery is a
working capture mechanism for this harness and
candidate — the SI-123 series' uncapturable workload
was captured through it — and that on this shared
box, at these rates, a 30-response corpus cannot be
assembled inside 10-attempt budgets: 49 of 60
attempts died in transport, and the 9 responses that
were captured graded 1/9 at the §9 parse stage. Both
halves are the result; neither is quoted without the
other.

It does not show a plain-filesystem score. There is
none: the corpus is insufficient, the verdict is
None, and the SI-123-series plain-filesystem
baseline question remains answered only by this
successor series' honest failure to measure it.

Follow-up, recorded as Roadmap 5 item 2 (SI-148,
not part of this record): a stall/rate guard for the
capture harness — abort and retry later on measured
rate collapse instead of spending attempts — so a
future series' budget is spent only in windows where
capture is actually possible. No harness change was
made mid-series; the guard is designed from this
run's measured numbers, after the fact.
