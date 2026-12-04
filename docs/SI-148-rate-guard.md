# SI-148 — RATE-GUARD: a stall/rate guard for the capture harness

Roadmap 5 item 2. Status: implemented in this slice
(`si/gaia/rate_guard.py`, guard hooks in
`si/gaia/eval_baselines.py` chunked delivery and
`si/gaia/conformance_capture.py`); **not yet exercised
by a live capture series** — no series has run with the
guard armed, and this doc claims none. §18.3 remains
NOT earned. SI-149 is conditional and is not part of
this slice.

## 1. The problem, priced from SI-145's record

fs-baseline-2 (SI-145) closed **INSUFFICIENT CORPUS**:
N = 9 scored, parse_ok 1, rate 1/9, D-C1 verdict None
(`docs/SI-145-filesystem-run/`,
`docs/SI-136-baselines.md` §7). Its capture log holds
60 entries:

| outcome | count |
|---|---|
| captured | 9 |
| transport-failed | 49 |
| duplicate-capture | 2 |

Every workload exhausted its 10-attempt budget, and the
budget was spent by transport, not by grading:

- 11 attempts died on delivery **turn 1** at the
  600 s per-request timeout (latency ≈ 600.1 s each).
- The transport-failed attempts' recorded latencies
  sum to ≈ 143,800 s (≈ 40 hours of attempt time
  across the series' launches); the 9 captured
  attempts sum to ≈ 38,300 s.
- The lead's rate-collapse diagnosis (2026-11-30,
  from the capture log + serving log, recorded in
  `docs/SI-145-filesystem-run/README.md`): serving
  eval measured **13.8 s/token (0.07 tok/s)** in the
  afternoon segments against the **1.2 tok/s design
  rate**; later segments measured 0.09 tok/s, then
  0.14–0.18 tok/s in the evening. One delivery turn
  took 445 s (completed); a second such turn crosses
  the 600 s timeout. Cause: CPU contention on the
  shared box — not a harness defect.
- The lead stopped the run **by hand** to preserve
  budget (2026-11-30 ~16:2x EST: "burning them at a
  collapsed rate would waste the item"), verified the
  in-flight attempt had recorded no outcome and spent
  no budget, and resumed only when a load gate was
  met.

SI-148 automates exactly that discipline: measure the
rate during an attempt, and when it has collapsed,
stop spending — instead of discovering the collapse
49 attempts later.

## 2. What is measured

The guard observes **completed delivery turns** of
SI-145 chunked delivery
(`deliver_chunked_request`). For each one:

```
rate = (usage.prompt_tokens + usage.completion_tokens)
       / latency_seconds
```

- `usage` is the serving's own reported token usage
  in the turn's response body; `latency_seconds` is
  the client-observed turn latency. This is the same
  kind of rate SI-145 §4.2 sized its chunks with —
  tokens processed inside a time window (its envelope
  math is `300 s × 1.2 tok/s = 360 tokens` per
  request) — because prefill of the growing
  conversation history, not generation alone, is what
  fills a delivery turn on this harness.
- The sample is stamped on the turn's delivery record
  under `"rate_guard"`, so a guarded series' capture
  log carries the measured evidence per turn.
- A response that reports **no usable usage** makes
  the turn **unmeasured**: the guard records
  `measured: False, rate_tok_s: None`, the turn
  neither counts toward nor resets the
  sustained-below run, and it can never trigger an
  abort. Unmeasured is not collapsed, and a rate is
  never invented or estimated from the generation
  cap.
- The **final turn** is never guarded: its response is
  the attempt's graded response, and a completed final
  turn is a capture whatever its rate was.
- The single-POST path and the degenerate one-chunk
  delivery have no delivery turns, so the guard takes
  no samples there and cannot abort them (§5).

## 3. The floor, derived — not invented

Constants, all traceable to the record above:

| quantity | value | source |
|---|---|---|
| design rate | 1.2 tok/s | SI-145 §4.2 (slowest sustained rate measured in the SI-136 campaign ≈ 1.22 tok/s, rounded) |
| collapsed segments | 0.07, 0.09, 0.14–0.18 tok/s | SI-145 run README, lead diagnosis 2026-11-30 |
| per-request window | 600 s | SI-123 timeout, carried by SI-145 |
| per-request envelope | 360 tokens in ½ window (300 s) at the design rate | SI-145 §4.2 |

**Floor = 0.60 tok/s = exactly half the design rate.**

Derivation: SI-145's sizing guarantees a request fits
only if its token work completes inside the window at
the serving rate. At 0.60 tok/s, the §4.2 envelope's
360 tokens take the full 600 s for one request — and
chunked delivery re-sends the growing history on every
turn, so later turns carry strictly more than the
envelope. Below 0.60 tok/s, capture inside the window
is therefore not merely slow but arithmetically
impossible for the design-sized request; above it, a
design-sized request still fits with margin. The
floor also sits clear of both measured regimes: 3.3×
above the worst evening collapsed segment (0.18 tok/s)
and 8.6× above the 0.07 tok/s collapse, and 2× below
the design rate — it is not inside the noise of
either side.

**Sustained = 2 consecutive measured turns below the
floor.** One slow turn is jitter on a shared box (the
healthy captured attempts of fs-baseline-2 themselves
contain individual delivery turns of 400–558 s);
SI-145's collapses persisted for hours and across
every attempt launched into them. Two consecutive
below-floor measurements is the smallest window that
separates those regimes in the record.

## 4. Abort / backoff semantics — spent vs unspent

Vocabulary, matching the harness's existing accounting:

- **Spent outcome** — an attempt that reached a
  serving model and produced a priced result:
  `captured`, `duplicate-capture`, or
  `transport-failed`. It is written to the capture
  log, counts against `max_attempts_per_workload`,
  and (for transport failures) appends the
  transport-failed corpus item. Unchanged by SI-148.
- **Unspent attempt** — an attempt that never
  produced a priced result. The harness already
  knows two: a residency-guard halt (SI-79: poll
  before spending) and an attempt interrupted before
  its outcome was recorded (SI-145's resume
  accounting: "Attempts interrupted mid-flight by a
  recycle recorded no outcome and spent no budget").
  A rate-guard abort is the third, of the same kind.

On sustained collapse during a delivery turn:

1. `deliver_chunked_request` raises `RateGuardAbort`
   carrying the partial delivery record and the
   guard's measured summary (floor, every measured
   rate, consecutive-below count).
2. `capture_corpus` converts it to `RateGuardHalt` —
   the residency guard's discipline: **no capture-log
   entry, no corpus item, no attempt spent, and the
   whole capture halts** rather than burning the
   remaining workloads' budgets against the same
   collapsed serving.
3. **Backoff**: the halt names a recommended backoff —
   900 s for the first abort in a process, doubling
   per consecutive abort, capped at 7200 s
   (`RateGuard.backoff_s`). The guard never sleeps
   and never relaunches anything; the operator /
   launcher relaunches after the backoff, exactly as
   SI-145's lead relaunched by hand after a pause.
   900 s is the loop's own 15-minute cadence and is
   deliberately far shorter than the multi-hour
   manual pauses of SI-145: the guard's abort costs
   no budget, so an early retry is cheap, and the
   doubling cap keeps a persistently collapsed box
   from being hammered.
4. On resume, attempt counts are re-derived from the
   persisted capture log (the existing SI-79 resume
   mechanism), so the aborted attempt is retried
   within its **original remaining budget** — the
   budget is neither consumed by the abort nor
   extended by it.

Arming the guard is explicit and off by default:
`make_chunked_delivery(chunk_bytes, rate_guard=…)`,
or `"rate_guard": true` (or a kwargs dict) in an
fs-baseline-2 series config. A series must name the
guard the way it names its chunk cap, because the
guard changes when attempts are spent; nothing arms
it silently, and an unguarded run is the SI-145 path
byte for byte.

## 5. Honesty limits

- The guard **never fabricates a capture**: an abort
  produces no corpus item and no response body; there
  is nothing to grade.
- It **never extends or resets a budget**: aborted
  attempts are unspent, spent attempts stay spent,
  and `max_attempts_per_workload` is read, never
  written, by the guard.
- It **never changes scoring**: the grader, the
  corpus shape, and the D-C1 comparison are untouched;
  a guarded series is graded exactly as an unguarded
  one.
- It **never masks a genuine failure**: a transport
  exception or non-200 on a delivery turn propagates
  exactly as before SI-148 — recorded
  transport-failed and spent — whatever the guard
  measured on earlier turns. Only a *measured,
  sustained* rate collapse aborts; a dead serving is
  a failure, not a collapse measurement.
- It **cannot save an attempt whose first delivery
  turn never completes**: with no completed turn there
  is no measurement, so a turn-1 timeout is still
  recorded transport-failed and spent, exactly as
  fs-baseline-2 recorded its eleven. What the guard
  saves is everything *after* the first measured
  collapse — in SI-145's afternoon segment, that was
  the difference between stopping after the first
  workload's early attempts and spending 49.
- It **does not run** on the single-POST path or on
  one-chunk deliveries (no delivery turns exist to
  measure), and it takes no samples from responses
  without reported usage. A serving that reports no
  usage is unguarded in effect, and the delivery
  record says so turn by turn (`measured: False`).
- The floor is derived from **this box's** SI-145
  measurements. It is a harness constant with its
  derivation attached, not a universal constant; a
  different serving class re-derives it from its own
  record before arming the guard.

## 6. Tests

`tests/test_gaia_si148_rate_guard.py`: the floor's
derivation arithmetic against the recorded numbers;
observe/collapse/backoff units (including unmeasured
turns); delivery-level abort with the partial record
carried; healthy delivery proceeding untouched;
capture-level proof that a collapse abort leaves the
attempt budget unspent (no entries, no items, halt
raised) while a genuine transport failure after
healthy measured turns is still recorded
transport-failed and spent.
