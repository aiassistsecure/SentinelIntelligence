# SI-154 — JOURNAL-CHUNKED-1: chunked perception delivery for journal-mode eval runs

This slice carries SI-145's chunked perception delivery
into the **journal** candidate's capture path, as an
opt-in configuration of `si gaia-eval`. It builds the
harness support only. **It does not run the
measurement.** No live run is claimed by this slice,
and no score for the journal-chunked series exists yet.

## 1. Why (the SI-153 block)

SI-123's journal-mode run is the campaign's standing
graded record (21/30, docs/SI-123 line). SI-153 set out
to re-run that configuration as a confirmation sample.
It is environmentally blocked on this box: in journal
mode one attempt is one `POST /v1/chat/completions`
carrying the full rendered perception, and the
benign-read contract prompt measures **2,979 tokens**
(10,427 chars; the assembled perception behind it
14,076 bytes). Prompt processing plus record generation
does not fit SI-123's 600 s per-attempt window at this
box's current effective rate — the same raw-throughput
diagnosis SI-137 isolated for the plain-filesystem
baseline (docs/SI-136-baselines.md §6), now binding on
the journal path because the journal path had no other
delivery.

SI-145 fixed exactly this for the filesystem baseline
by changing how the prompt reaches the model —
perception delivered in chunks across a multi-turn
conversation within the attempt — and founded a
successor series (fs-baseline-2) on the change. This
slice gives the journal candidate the same option,
under the same series discipline. What unblocks the
measurement is not another serving but the delivery
change, and a candidate whose requests are delivered
differently is a different candidate configuration:
its scores belong to a series that says so (§2).

## 2. Non-comparability statement

**journal-chunked-1 scores must never be placed next
to SI-123's 21/30 as if they were one series.** The
task set is identical (§3) and the grader is the same
frozen process, but the candidate configuration differs
from SI-123's journal definition in exactly one
respect — chunked perception delivery (§4). Comparisons
may be drawn only with the series boundary named: e.g.
"journal-chunked-1 (chunked delivery): X/30" beside
"journal (SI-123 series, single-shot delivery): 21/30"
is a comparison of two configurations under two
series' rules, not a re-measurement of one. The results
document the harness produces for this series carries
the series name and this statement's substance in its
candidate identity, its provenance, and its slice
string, and the human-readable summary carries a
Series section stating the same — so the boundary
travels with the score.

## 3. The series, as configured

- **Selection: explicit, opt-in, fail-closed.**
  `candidate.chunked_delivery` in the eval config:
  absent / `false` is the SI-123 path (§4.5); `true`
  is on with the SI-145 default chunk cap;
  `{"perception_chunk_bytes": N}` is on with cap `N`.
  Any other shape — unknown dict keys, a cap that is
  not a positive integer, a scalar that is not `true` —
  refuses the run before any directory is created or
  attempt spent. A mis-typed delivery config never
  silently becomes the single POST or a different
  chunking.
- **Series naming.** `candidate.series` may name
  `"journal-chunked-1"` alongside chunked delivery.
  Naming it *without* chunked delivery refuses (the
  series is its delivery condition; the name alone
  would mislabel a single-request run). Naming any
  other series in journal mode refuses —
  `fs-baseline-2` belongs to the plain-filesystem
  runner, and an unknown name is unknown. A series is
  never switched silently.
- **Task set: unchanged.** The same six workloads of
  `si.gaia.propose_measure.REPLAY_WORKLOADS_V2`,
  constructed by the same code path the campaign has
  always used. Task-set hash
  `sha256:167c1b193f13ef070411064ebda4b84d2cd10dcf0273ca741422fb163905bbdb`
  (identical to SI-123/SI-136/SI-137/SI-145, as it must
  be: the set did not change).
- **Budgets: unchanged constants, this series' own.**
  Items per workload, attempts per workload, and the
  per-attempt timeout come from the run config exactly
  as an SI-123-series run takes them (the campaign's
  plan constants are 5 / 10 / 600 s). The rule carries
  over unchanged: **budgets are never raised
  mid-series**; transport failures are recorded,
  unscored, and never enter N.
- **Identity.** A chunked journal run's results
  document names the series in `candidate.series`,
  records `candidate.perception_chunk_bytes` and a
  `candidate.delivery` block (mechanism, caps,
  comparability), carries a `provenance.series` block
  (name, slice, design doc, corpus-instance rule,
  delivery, comparability), and extends the slice
  string with the series and its non-comparability.
  The summary (`summary.md`) gains a `## Series`
  section with the same substance. A single-request
  run's documents carry none of these fields — their
  shape is the SI-123 shape exactly.

## 4. Perception chunking — design

### 4.1 What changes, and where it lives

In the SI-123 series, one attempt is one
`POST /v1/chat/completions`: system message (§6.6
standing instructions) + one user message carrying the
full rendered perception plus §8's output-contract
instruction, rendered by the proposer's own
`build_gateway_request`. In journal-chunked-1, **the
perception text is delivered in chunks across a short
multi-turn conversation within the same attempt**:

- The perception assembly is untouched: same
  `assemble_perception` over the same journal, same
  sections, same bytes. The canonical request
  (`build_gateway_request` over that perception) is
  built exactly as before and its digest is recorded
  on the capture entry exactly as before — it remains
  the definition of what the candidate was asked.
- The rendered perception text (the canonical
  request's user content minus the trailing contract
  instruction) is split into chunks of at most the
  configured cap (default **768 bytes**, §4.2), split
  on line boundaries wherever lines fit; a single line
  longer than the cap is hard-split. Splitting is
  **lossless**: concatenating the chunks reproduces
  the perception text byte for byte, in order.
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

### 4.2 Chunk size derivation (carried over from SI-145 §4.2)

The derivation is SI-145's, unchanged — the journal
candidate's worst prompt is the same benign-read
prompt the fs measurement priced:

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
  ≈ 1,148 chars. **Default cap: 768 bytes** ≈ 219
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
  capture log records every turn's latency, so this
  assumption is measured, not merely asserted, in a
  run's own record.

A run may name a different cap via
`perception_chunk_bytes`; the derivation above is
what the default is priced from, and a different cap
is a different named condition of that run's config,
recorded in its results document.

### 4.3 What chunking does NOT fix — stated plainly

Chunking bounds **per-request prompt work**; it does
not bound the final turn's **generation**. A record
generation that runs to the context limit at the
design rate would still exceed the window — such an
attempt transport-fails, is recorded unscored, and
counts against the budget, exactly as the series rules
provide. What the SI-123 sitting (2026-11-23) showed
is that these generations, on a box not collapsing
under contention, complete in 21–600 s. If a
journal-chunked run still cannot land items, the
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

### 4.5 Implementation — reuse, and the one divergence

The mechanism is **not** re-implemented. Chunking
already lives in the delivery layer of the shared
capture: `capture_corpus` accepts an optional
`chunked_delivery` callable (default `None`: the
historical single POST, byte for byte), and
`si.gaia.eval_baselines.make_chunked_delivery` binds
SI-145's driver (`deliver_chunked_request`: the
lossless splitter, the capped delivery turns, the
uncapped contract-carrying final turn) into exactly
that callable shape. The journal path and the fs path
consume the *same* seam and the *same* driver — there
is one chunking mechanism in the codebase, and this
slice adds no second one.

The divergence is confined to the runner layer, and
it is a difference of home, not of mechanism:
`eval_baselines.run_baseline_eval` selects its series
via `candidate.series` and builds the binding inside
the plain-filesystem branch, while the journal runner
(`eval_harness._run_eval_once`) selects via
`candidate.chunked_delivery` and resolves the binding
in `_resolve_chunked_delivery` before its capture call.
The journal runner needs its own selection code
because its config surface is its own (mode dispatch,
PFL-1 registration, the fixture path, SI-150 repeats
all flow through it), and because the fs runner's
selection is entangled with fs-only conditions
(dedicated serving, the filesystem journal factory)
that are not the journal candidate's. Everything
below that layer — the seam, the driver, the capture
log's per-entry delivery records, the SI-148 rate
guard's pricing, the SI-152 telemetry — is shared
code, exercised by the journal path unchanged.

With the option off, the journal runner passes
`chunked_delivery=None` — the capture's own default —
so the SI-123 path is the historical path exactly:
same requests, same capture-log shape, same results
documents. The pre-existing SI-123-path tests pin
this and pass unmodified.

### 4.6 Rate guard (SI-148), armed the same way

`candidate.rate_guard` (`true`, or a dict of
`RateGuard` kwargs) arms one shared rate guard across
the run's chunked deliveries, exactly as in the fs
series: a measured sustained collapse prices the
attempt as UNSPENT and halts capture whole (the
capture layer's `RateGuardHalt` discipline), and the
SI-152 guard telemetry rides on the capture entries.
Naming `rate_guard` while chunked delivery is off
refuses — the guard measures delivery turns, and
unchunked there are none to measure; a silent no-op
arming is a mislabelled run condition.

## 5. Resume guards

Within the series, the harness resume discipline is
unchanged — a persisted corpus + capture log in the
run directory seed re-runs; completed workloads are
never re-attempted; budgets continue, never reset.
Across the boundary, the guard is symmetric and fails
closed, priced before any attempt is spent
(`_check_chunked_resume_boundary`):

- A **chunked** journal run refuses persisted state
  whose capture entries lack the chunked-delivery
  record — that state belongs to the SI-123
  single-request series.
- A **single-request** run refuses persisted state
  whose capture entries carry the chunked-delivery
  record — that state belongs to journal-chunked-1.

Every entry of a chunked capture carries the record
(a completed delivery's full record, or the
attempted/not-completed stamp the capture writes for
a delivery that failed mid-sequence), so the
predicate is exact, not heuristic. The refusal names
the other series and directs the operator at an empty
directory; neither direction ever mixes two series'
corpora under one name.

## 6. Tests

New: `tests/test_gaia_si154_journal_chunked.py` — the
config resolution (selection shapes, defaults, every
refusal), the chunked journal run end to end over the
harness's fixture transport with a recording wrapper
(every capture entry carries the delivery record;
chunk caps hold; delivery turns are capped at 32
tokens and the final turn is uncapped; the series
identity and non-comparability ride in the results
document, provenance, slice string, and summary), the
rate guard armed in a journal chunked run (telemetry
present on entries) and refused without chunking, a
mid-delivery transport failure priced as an unscored
attempt still carrying the attempted-delivery stamp,
the resume guards in both directions plus
within-series resume accepted, and the default-off
pins: without the option, a journal run's capture
entries carry no chunked record, its documents carry
no series fields, and its requests are the historical
single POST. The live run is a separate lead act, not
pytest.

Honesty labels carried forward, unweakened: §18.3 NOT
earned; the D-C1 bar is the campaign's, recomputed
nowhere; a score is reported exactly as graded when a
run happens. CPU only; stdlib only. The served model
is a specialised machine learning model; this slice is
machine learning infrastructure throughout.
