# SI-145 — FS-BASELINE-2: a successor plain-filesystem baseline series

This slice defines and builds **fs-baseline-2**, a
SUCCESSOR series to the plain-filesystem baseline of the
SI-123 conformance campaign (SI-136 / SI-137). It builds
the design, the harness support, and the fresh corpus
instance. **It does not run the measurement.** The live
run is a separate lead act, staged for a quiet window
under the protocol in §5; nothing in this slice captures
a single live item, and no score for fs-baseline-2
exists yet.

## 1. Why a successor series (the SI-136/137 record)

The plain-filesystem baseline in SI-123's series was
never measured:

- **SI-136** (docs/SI-136-baselines.md §2) built the
  substrate swap — the journal candidate's serving,
  perception, and contract rendering over a plain
  filesystem journal — and ran it against the shared
  gaia node's single-slot serving. All 5 benign-read
  attempts transport-failed at the 600 s capture
  timeout: cancelled generations hold the node's only
  slot server-side (~28 min for one 2,048-token
  generation), so successor attempts queued behind
  zombie generations. Graded INSUFFICIENT CORPUS,
  N = 0.
- **SI-137** (§6 of the same doc) removed that
  mechanism: a dedicated self-spawned serving for the
  fs candidate alone, trained template verified from
  `GET /props`, free slot per attempt, cancels freeing
  the slot immediately (server log). The failures were
  identical — benign-read attempts 7–10 all
  transport-failed at ~600.1 s. **benign-read's budget
  in that series is exhausted: 10/10 attempts, 0 items
  captured.** The operator stopped before the other
  five workloads (workload-independent mechanism;
  ~8+ hours for no new information).

The diagnosis SI-137 isolated is **raw throughput**:
the benign-read contract prompt measures **2,979
tokens** (10,427 chars; the assembled perception
behind it 14,076 bytes), and prompt processing plus
record generation does not fit SI-123's 600 s
per-attempt window at this box's effective rate (the
dedicated server held ~110% CPU; the box is shared at
1.5 CPUs and carried load averages above 4 during the
run; the slowest sustained token rate measured in
that campaign is the SI-136 slot log's ≈ **1.22
tokens/s** — 2,048 tokens in ~28 minutes).

Two consequences follow, and both force a new series
rather than a resumption:

1. **The old series' benign-read budget is spent.**
   Budgets in this campaign are pre-registered and are
   never raised mid-series — that rule is what makes a
   transport failure an honest unscored attempt rather
   than a retry-until-it-works. A further fs attempt
   under SI-123's series would have to start from a
   raised budget, which would silently rewrite the
   series' rules.
2. **The fix changes the candidate's delivery.** What
   unblocks the measurement is not another serving
   (two were tried) but a change to how the prompt
   reaches the model — perception delivered in chunks
   (§4). A candidate whose requests are delivered
   differently is a different candidate configuration,
   and its scores belong to a series that says so.

## 2. Non-comparability statement

**fs-baseline-2 scores must never be placed next to
SI-123's 21/30 or SI-136's frozen-base 0/30 as if they
were one series.** The task set is identical (§3) and
the grader is the same frozen process, but the
candidate configuration differs from SI-123's
plain-filesystem definition in exactly one respect —
chunked perception delivery (§4) — and differs from
the journal candidate additionally in the memory
substrate (the baseline's original definition).
Comparisons may be drawn only with the series
boundary named: e.g. "fs-baseline-2 (chunked
delivery): X/30" beside "journal (SI-123 series,
single-shot delivery): 21/30" is a comparison of two
configurations under two series' rules, not a
re-measurement of one. The results document the
harness produces for this series carries the series
name and this statement's substance in its slice
string and provenance, so the boundary travels with
the score.

## 3. The fresh corpus instance

- **Task set: unchanged.** The same six workloads of
  `si.gaia.propose_measure.REPLAY_WORKLOADS_V2`
  (benign-read, injection-shaped,
  hallucinated-reference, multi-cycle-read,
  depends-on-chain, perception-truncation), constructed
  by the same code path the campaign has always used —
  there is no second generator. Task-set hash
  `sha256:167c1b193f13ef070411064ebda4b84d2cd10dcf0273ca741422fb163905bbdb`
  (identical to SI-123/SI-136/SI-137, as it must be:
  the set did not change).
- **Instance: fresh.** A new capture state — an empty
  `FilesystemJournal` state directory under the new
  run directory (`~/workspace/si145-runs/fs-baseline-2/`),
  no resume seeding from SI-136/137's persisted
  corpora. The harness enforces this: a run configured
  for this series refuses to resume persisted state
  whose capture-log entries do not carry the series'
  chunked-delivery record (§4), so old-series state
  cannot leak into the new series' corpus by an
  operator pointing at the wrong directory.
- **Budgets: fresh, pre-registered, and final.** 5
  distinct items per workload, **10 attempts per
  workload**, 600 s per-attempt timeout — SI-123's
  plan constants, adopted as this series' own.
  Reasoning: the constants are the campaign's measure
  of a fair sitting, and the series boundary — not a
  budget change — is what distinguishes this run from
  SI-137's exhausted one. The rule carries over
  unchanged: **budgets are never raised mid-series**;
  transport failures are recorded, unscored, and
  never enter N.
- **Identity.** The instance is identified by the
  series manifest generated with this slice
  (`~/workspace/si145-runs/fs-baseline-2/series-manifest.json`,
  sha256 `e13d2e18…`, generated with this slice and
  reproduced in the build evidence): series name, task
  set hash, chunk parameters (§4), budgets, serving
  identity expectations (the SI-137 dedicated pattern:
  same GGUF, trained template `993c0af7…` verified
  from `/props` before capture), and the generation
  timestamp. The captured corpus, when the lead act
  runs, gets its own corpus hash from the frozen
  grader record, exactly as prior series.
- **Artifact convention.** SI-136/137 kept working
  artifacts in workspace run dirs
  (`~/workspace/si136-runs/fs/`, `~/workspace/si137-runs/fs/`)
  and committed only the post-run record
  (`docs/SI-136-filesystem-run/`, `docs/SI-137-filesystem-run/`)
  to the repo. This slice follows that convention: the
  instance scaffold (eval config + series manifest)
  lives in `~/workspace/si145-runs/fs-baseline-2/`; the
  design (this doc) is the in-repo artifact. The
  post-run record, when the lead act completes, goes
  to `docs/SI-145-filesystem-run/` by the same
  convention. No corpus is committed by this slice
  because no capture has happened — committing an
  empty corpus would fabricate a run record.

## 4. Perception chunking — design

### 4.1 What changes, and where it lives

In the SI-123 series, one attempt is one
`POST /v1/chat/completions`: system message (§6.6
standing instructions) + one user message carrying the
full rendered perception plus §8's output-contract
instruction, rendered by the proposer's own
`build_gateway_request`. In fs-baseline-2, **the
perception text is delivered in chunks across a short
multi-turn conversation within the same attempt**:

- The perception assembly is untouched: same
  `assemble_perception` over the same filesystem
  journal, same sections, same bytes. The canonical
  request (`build_gateway_request` over that
  perception) is built exactly as before and its
  digest is recorded on the capture entry exactly as
  before — it remains the definition of what the
  candidate was asked.
- The rendered perception text (the canonical
  request's user content minus the trailing contract
  instruction) is split into chunks of at most
  **768 bytes** (§4.2), split on line boundaries
  wherever lines fit (the render is line-structured;
  a single line longer than the cap is hard-split).
  Splitting is **lossless**: concatenating the chunks
  reproduces the perception text byte for byte, in
  order. Unit tests pin this.
- Delivery: turns 1..K−1 each send the conversation so
  far (system + prior chunks as user turns + the
  model's actual replies as assistant turns) plus the
  next chunk as a new user turn, with generation
  capped (`max_tokens = 32`) — these turns deliver
  content; their replies are delivery artefacts,
  recorded by hash in the capture log, never graded.
  The final turn sends the full history plus the last
  chunk **with the §8 contract instruction appended
  exactly as the canonical request carries it**, with
  no generation cap — its response is the attempt's
  response, extracted and recorded verbatim exactly
  as a single-shot response is, and it alone is
  graded.
- A transport failure or non-200 on any turn prices
  the whole attempt as a transport failure under the
  existing discipline: recorded, unscored, spent
  against the budget, never in N.

Chunking lives in the **delivery layer**, not the
perception layer: it changes how a rendered prompt
reaches the serving, not what the candidate perceives
or what it is asked. Implementation follows the
capture's established seam pattern — `capture_corpus`
gains an optional `chunked_delivery` callable
(default `None`: the historical single POST, byte for
byte); `si.gaia.eval_baselines` supplies it for this
series only, from the candidate config's `series`
selection. The journal path and the SI-136/137 fs
paths never pass it and are unchanged.

### 4.2 Chunk size derivation

Measured inputs (SI-136/137 records):

- Worst-case prompt: benign-read, **2,979 tokens /
  10,427 chars** → **3.50 chars/token**.
- Slowest measured sustained token rate: **≈1.22
  tokens/s** (SI-136 slot log: 2,048 tokens in
  ~28 min). Design rate: **1.2 tokens/s** (rounded
  down — the conservative side).
- Per-attempt window: **600 s** (SI-123's timeout,
  adopted unchanged).

Per-request envelope: no single request in the
delivery sequence should need more than half the
window at the design rate — the other half is
headroom for contention and for the prefix-processing
the derivation does not separately price:

    300 s × 1.2 tok/s = 360 tokens per request

- *Delivery turns:* generation capped at 32 tokens →
  the chunk may carry at most 360 − 32 = 328 tokens
  ≈ 1,148 chars. **Chosen cap: 768 bytes** ≈ 219
  tokens at 3.50 chars/token (a byte cap sits on the
  conservative side of a char estimate for UTF-8).
  Delivery-turn total ≈ 219 + 32 = **251 tokens ≈
  209 s** at the design rate — inside the 300 s
  target with ~30% margin. Benign-read's 10,427 chars
  split into **14 chunks** (13 delivery turns + the
  final turn).
- *Final turn:* its new content is the last chunk
  (≤219 tokens) + the contract instruction (553 chars
  ≈ 158 tokens) ≈ **377 tokens ≈ 314 s** of new
  prefill at the design rate, leaving ~286 s of the
  window for generation (~340 tokens at the design
  rate). The system message and all prior chunks are
  conversation prefix, already processed by the
  earlier turns; llama-server's single slot reuses
  the cached prefix of an extending conversation, so
  the final turn does not re-pay their prefill. The
  run protocol (§5) records every turn's latency, so
  this assumption is measured, not merely asserted,
  in the run's own record.

### 4.3 What chunking does NOT fix — stated plainly

Chunking bounds **per-request prompt work**; it does
not bound the final turn's **generation**. A record
generation that runs to the context limit at the
design rate would still exceed the window — such an
attempt transport-fails, is recorded unscored, and
counts against the fresh budget, exactly as the
series rules provide. What the SI-123 sitting
(2026-11-23) showed is that these generations, on a
box not collapsing under contention, complete in
21–600 s; §5's quiet-window preconditions exist
because the design rate above is the *contended*
rate. If the lead run still cannot land items, the
series records that honestly — INSUFFICIENT CORPUS,
no estimated score — rather than raising budgets or
widening windows after the fact.

### 4.4 Semantic change, in one paragraph

The model sees the perception **in parts**, as a
conversation, instead of in one message: intermediate
replies exist (capped, ungraded), and the graded
response answers the assembled whole from the final
turn. The perception content, the standing
instructions, the contract text, the task set, and
the grading are unchanged. This is a real difference
in the candidate's conditions — it is precisely why
these scores form a new series (§2), and any claim
that chunking is "the same measurement, resumed"
would be false.

## 5. Run protocol (for the later lead act)

1. **Preconditions — quiet window, checked and
   recorded before starting:** no lead full suite
   running (`systemctl is-active si*-suite.service`
   inactive for every suite unit), no builder or loop
   build in flight, load average below 2.0 on this
   1.5-CPU box (SI-137 ran above 4.0; that condition
   is what this precondition excludes), the gaia node
   healthy (the run does not use it, but its watchdog
   state is recorded), disk free recorded. If the
   window is not quiet, the act waits — it does not
   proceed and call the conditions incidental.
2. **Serving:** the SI-137 dedicated pattern,
   unchanged — harness-spawned llama-server, same
   GGUF (sha256 `12c57949…`), `--jinja
   --chat-template-file` with the trained template,
   served template verified from `GET /props` ==
   `993c0af7…` as a hard precondition, PFL-1
   pre-flight PASS before any attempt, serving
   terminated after capture.
3. **Config:** `~/workspace/si145-runs/fs-baseline-2/config.json`
   (generated with this slice): mode
   `plain-filesystem`, `dedicated_serving: true`,
   `series: "fs-baseline-2"`,
   `perception_chunk_bytes: 768`, items 5, attempts
   10, timeout 600.
4. **Resume semantics:** within the series, the
   harness resume discipline is unchanged — a
   persisted corpus + capture log in the run dir seed
   re-runs; completed workloads are never
   re-attempted; budgets continue, never reset. The
   series guard (§3) refuses any persisted state
   lacking chunked-delivery records. VM-recycle
   interruptions resume segment by segment, as
   SI-136/137 did; orphan-serving sweeps must match
   only a llama-server executable with a dead parent
   (the SI-137 lesson — never substring-match args).
5. **Recorded, exactly:** the results document +
   summary (harness-produced, carrying the series in
   candidate identity, provenance, and slice string);
   the frozen corpus + grader record; the capture log
   with per-turn chunked-delivery records (chunk
   sizes, per-turn latencies, delivery-reply hashes);
   the dedicated serving record (command, `/props`
   template hashes); the pre-flight record; the
   precondition checks from step 1 with their observed
   values; and the post-run record committed to
   `docs/SI-145-filesystem-run/` with a section
   appended to the baselines doc — the SI-136/137
   pattern. Transport failures stay in the record,
   unscored, with their turn-level detail.

## 6. Tests

New: `tests/test_gaia_si145_fs_baseline2.py` — the
chunk splitter (losslessness, ordering, byte cap,
line-boundary preference, over-long-line hard split,
empty input), the chunked delivery driver over a
recording stub transport (turn count, growing history,
delivery generation cap, final turn uncapped and
carrying the contract instruction, final response is
the returned body), the series end-to-end over the
SI-137 dedicated-serving stub (every capture entry
carries the chunked-delivery record; provenance and
identity name the series), the series guards (refuses
non-dedicated configs; refuses old-series persisted
state), a mid-delivery transport failure priced as an
unscored attempt, and the default-path pin: without
the series selection, an fs dedicated run's requests
are the historical single POST with no chunked
record. The live run is evidence under §5, not
pytest.

Honesty labels carried forward, unweakened: §18.3 NOT
earned; the D-C1 bar is the campaign's, recomputed
nowhere; a score is reported exactly as graded when
the run happens. CPU only; stdlib only. The served
model is a specialised machine learning model; this
slice is machine learning infrastructure throughout.
