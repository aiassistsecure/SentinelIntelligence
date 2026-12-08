# SI-152 — GUARD-TELEMETRY-1: the rate guard's measured rates, persisted in the capture log

Roadmap 6 item 3. Status: implemented in this slice
(`si/gaia/eval_baselines.py` chunked delivery and
`si/gaia/conformance_capture.py` capture glue; the guard
itself in `si/gaia/rate_guard.py` is unmodified).
**Not exercised by a live run** — no guarded series has
run with this telemetry, and this doc claims none.
§18.3 remains **NOT earned**; L-3 remains **LOCKED**;
A-2/A-3/A-4 remain **UNAPPROVED**.

## 1. The gap, priced from SI-149's record

SI-149's guarded fs-baseline-2 run completed
INSUFFICIENT (N = 16 of 30) and its record
(`docs/SI-149-fs-baseline-2-record.md`) could account
for the SI-148 rate guard only from absence. Its §6
says it plainly:

- "No halt occurred" — established from the run log
  carrying no `RateGuardHalt` and from all 58
  capture-log attempts being priced captured or
  transport-failed.
- "Measured delivery-turn rates were not persisted by
  the run, so this record makes no claim about them
  either; the absence of a halt is the whole of the
  guard evidence this run produced."

Two distinct holes sat under that paragraph:

1. **A halt left no trace in the capture log at all.**
   SI-148 priced a guard abort as unspent — no
   capture-log entry, no corpus item — by design, and
   nothing else recorded it in the log. A record could
   only infer "no halt" from the absence of entries it
   could not see.
2. **Measured rates survived only on the success
   path.** SI-148 stamps each completed delivery turn's
   sample on the delivery record, and a captured
   attempt's entry carries that record — but an attempt
   whose delivery failed mid-sequence was stamped with
   the attempted/not-completed stub, discarding the
   turns measured before the failure, and a
   one-chunk or final-turn outcome carried no
   per-attempt account of what the guard had measured.

SI-152 closes both holes by extending the paths the
guard already lives on. There is no parallel telemetry
path, no new store, and no new dependency (stdlib
only).

## 2. What is persisted, and where

### 2.1 Per attempt: `rate_guard_telemetry` on the entry

When the guard is armed, every capture-log entry for
an attempt the delivery reached carries that attempt's
telemetry under the entry key
`"rate_guard_telemetry"`:

```json
{
  "armed": true,
  "scope": "completed chunked-delivery turns only (SI-148 §2): …",
  "floor_tok_s": 0.6,
  "sustained_turns": 2,
  "samples": [{"rate_tok_s": …, "latency_ms": …,
               "total_tokens": …, "measured": true}, …],
  "measured_turns": 3,
  "unmeasured_turns": 0,
  "rates_tok_s": […]
}
```

- `samples` is exactly the slice of the guard's own
  samples taken during this attempt (the guard is
  shared across attempts; the slice is this attempt's),
  copied from `RateGuard.samples` — the same objects
  SI-148 stamps per turn under `"rate_guard"` in the
  delivery record, which the record now also carries in
  aggregate under its own `"rate_guard_telemetry"` key.
- It rides on **captured**, **duplicate-capture**, and
  **transport-failed** entries alike. For a delivery
  that fails mid-sequence, `deliver_chunked_request`
  now attaches its partial record to the raised error
  (`delivery_record` attribute; the error's type,
  message, and the caller's transport-failed pricing
  are unchanged), and the capture layer stamps the
  telemetry from it — while the entry's
  `"chunked_delivery"` stamp stays the historical
  attempted/not-completed stub, exactly as SI-145
  priced it.
- A delivery callable that stamps only the SI-148
  per-turn `"rate_guard"` samples (and no aggregate) is
  still read: the capture layer derives the same field
  from exactly those stamps and marks it
  `"derived_from"`. No other source is ever consulted.

### 2.2 A halt: `rate_guard_halts` in the capture log

A `RateGuardAbort` converted to `RateGuardHalt` is now
persisted **before the halt propagates**, through the
existing `on_progress` channel (the only persistence a
halting capture has — both drivers, the eval harness
and the capture CLI, persist through it). The capture
log gains a top-level `"rate_guard_halts"` list; each
halt record carries:

```json
{
  "outcome": "rate-guard-halt",
  "workload": "…", "item_id": "…",
  "unspent_attempt": 1,
  "at_america_new_york": "…",
  "detail": "rate guard halt — …",
  "rate_guard_summary": {… the guard's measured summary …},
  "rate_guard_telemetry": {… this attempt's telemetry …}
}
```

A halt record is **not a capture-log entry**. SI-148's
accounting is untouched: no entry, no corpus item, no
attempt spent, budgets re-derived from entries on
resume exactly as before — a test pins that the halt
snapshot's `entries` and corpus `items` are both empty.
On resume, persisted halts are carried forward into
the new capture log, so relaunching a halted run does
not erase the halt from the run's account.

### 2.3 When the guard is not armed

Nothing appears. No `rate_guard_telemetry` key on any
entry or delivery record, no per-turn `"rate_guard"`
stamps (as before), and no `"rate_guard_halts"` key in
the capture log (the key exists only once a halt has
actually been recorded). The one explicitly-defaulted
field is therefore: **none** — unarmed output is the
historical shape exactly, pinned by tests, rather than
an armed-shaped record with defaulted values.

## 3. Honesty limits

- **Telemetry is measured-only.** A rate appears in
  `rates_tok_s` / `samples` only where the guard
  actually measured one, from the serving's own
  reported usage over the client-observed turn latency
  (SI-148 §2). Nothing is fabricated, estimated from a
  generation cap, or defaulted.
- **Unmeasured stays unmeasured.** A turn whose
  response reported no usable usage carries
  `measured: false, rate_tok_s: null` in `samples` and
  counts only under `unmeasured_turns`.
- **An attempt with no delivery turns reports zero.**
  The final turn is never measured (SI-148 §2) and a
  one-chunk delivery has no delivery turns, so such an
  attempt's telemetry states `measured_turns: 0` with
  empty `samples`/`rates_tok_s` — an honest zero, not
  a presented-as-measured default. The `scope` field
  in every telemetry record states this limit in the
  record itself.
- **The guard's behaviour is unchanged.** Floor,
  sustained window, abort, and backoff are SI-148's,
  unmodified (`si/gaia/rate_guard.py` is not touched by
  this slice); telemetry observes the guard, it does
  not feed back into it. Scoring, budgets, and the
  spent/unspent pricing of every outcome are unchanged.
- **No live run is claimed.** This slice was built and
  tested offline over stub transports. Whether a
  future guarded run's record can now state guard
  behaviour from data is for that run's record to
  show, from its own persisted log.
- §18.3 is **NOT earned** by this slice; no readiness
  row is claimed, L-3 stays **LOCKED**, and
  A-2/A-3/A-4 stay **UNAPPROVED**. CPU only;
  terminology is machine learning infrastructure
  throughout.

## 4. Tests

`tests/test_gaia_si152_guard_telemetry.py` (9 tests),
offline over stub transports:

- **Armed → persisted per attempt:** a healthy guarded
  capture's every entry carries telemetry whose
  samples and rates are exactly the measured per-turn
  stamps; the delivery record carries the same
  aggregate; a no-usage capture persists its turns as
  unmeasured with an empty rate list; a one-chunk
  delivery reports zero measured turns; and a
  transport failure after healthy measured turns keeps
  its historical stub and pricing while the measured
  rates persist on the entry.
- **Unarmed → unchanged:** a chunked capture with no
  guard carries no telemetry field anywhere — entries,
  delivery records, per-turn records — and no halts
  key; the delivery record's shape is the historical
  one.
- **Halt → persisted:** a sustained-collapse capture
  raises `RateGuardHalt` with the halt already in the
  persisted capture log — measured summary and
  per-attempt telemetry attached, entries and corpus
  items empty (unspent) — and a resumed healthy capture
  carries the halt forward in its log.

Alongside it, the SI-148 suite passes with one test's
assertion updated: `test_capture_collapse_abort_leaves_budget_unspent`
previously asserted no progress payload at all on a
halt; it now asserts the payloads carry no entries and
no items (the unspent claim itself, unchanged) — the
halt record they now also carry is SI-152's subject.
The SI-145 and SI-150 harness suites pass unmodified.
