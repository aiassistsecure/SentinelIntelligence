# SI-159 — Diagnosis: perception-truncation chunked-delivery
# late-turn HTTP 400 (SI-154 journal-chunked-1)

> **Status: DIAGNOSIS RECORD (docs only). No code changed,
> no fix claimed, no re-run performed.**
> This document diagnoses the failure that
> docs/SI-154-journal-chunked-record.md §5/§8 recorded but
> deliberately did not diagnose: in the SI-154
> journal-chunked-1 run, the perception-truncation workload
> was never captured — 0/10 attempts, all transport-failed,
> the final attempt dying at chunked delivery turn 18 of 20
> with HTTP 400 from the gateway.
> **Diagnosis outcome: the failure lands at the serving
> layer, not in SI's own code.** The served per-slot context
> was 4,096 tokens; SI's chunked delivery accumulates the
> full conversation history, and for this workload — the
> only one whose delivery runs to 19–20 chunks — the
> accumulated prompt crosses the 4,096-token served context
> at delivery turn 18 (19 in one attempt), where
> llama-server rejects the request with HTTP 400. SI's
> delivery code behaved as designed (it reported the
> transport failure faithfully); no SI-code defect causing
> the 400 was found, so per the SI-159 task rule this PR is
> a docs-only record, not a fix. Remediation options are
> listed in §7 as future decisions, none taken here.
> **Honesty labels carried forward verbatim, unweakened:**
> §18.3 **NOT earned**; L-3 **LOCKED**; A-2/A-3/A-4
> **UNAPPROVED**; SI-154's status remains INSUFFICIENT
> CORPUS with verdict None; no verdict is claimed by this
> document.

## Table of contents

- [1. The failure, exactly as recorded](#1-the-failure-exactly-as-recorded)
- [2. Evidence examined](#2-evidence-examined)
- [3. How chunked delivery accumulates context](#3-how-chunked-delivery-accumulates-context)
- [4. The served context was 4,096 tokens per slot](#4-the-served-context-was-4096-tokens-per-slot)
- [5. Token arithmetic: the crossing happens at turn 18](#5-token-arithmetic-the-crossing-happens-at-turn-18)
- [6. Corroboration from the other workloads](#6-corroboration-from-the-other-workloads)
- [7. What would remediate it (future decisions, none taken)](#7-what-would-remediate-it-future-decisions-none-taken)
- [8. What remains unknown](#8-what-remains-unknown)
- [9. Sources](#9-sources)

## 1. The failure, exactly as recorded

From the run's own capture log
(`capture-log.json`, 56 entries; lead recount in
docs/SI-154-journal-chunked-record.md §5), the ten
perception-truncation attempts (`c2-perception-truncation-0`,
the workload's only item reached) ended:

| attempt | detail recorded in the capture log |
|---|---|
| 1 | chunked delivery turn 10 of 19 transport-failed: RemoteDisconnected |
| 2 | chunked delivery turn 18 of 20: HTTP 400 from gateway |
| 3 | chunked delivery turn 18 of 20: HTTP 400 from gateway |
| 4 | chunked delivery turn 18 of 20: HTTP 400 from gateway |
| 5 | chunked delivery turn 18 of 20: HTTP 400 from gateway |
| 6 | chunked delivery turn 18 of 20: HTTP 400 from gateway |
| 7 | chunked delivery turn 18 of 20: HTTP 400 from gateway |
| 8 | chunked delivery turn 19 of 20: HTTP 400 from gateway |
| 9 | chunked delivery turn 18 of 20: HTTP 400 from gateway |
| 10 | chunked delivery turn 18 of 20: HTTP 400 from gateway |

Eight of ten attempts fail at exactly turn 18 of 20, one
at turn 19, across different launches, different
llama-server ports, and different days of the run
(2026-12-11 → 2026-12-12). A failure that repeats at the
same turn of the same item, independent of which server
instance is up, is a function of the request's size at
that turn — not of load, port state, or a transient
gateway fault. Attempt 1 is the exception: a
RemoteDisconnected at turn 10, the run's familiar
node-restart transport pattern, unrelated to the 400s.

## 2. Evidence examined

- The SI-154 run artifacts on the development VM:
  `~/workspace/si154-runs/journal-chunked-1/run/`
  (`capture-log.json`, `corpus.json`, `results.json`,
  `summary.md`) and the run `config.json`.
- docs/SI-154-journal-chunked-record.md (§5, §8) and
  docs/SI-154-journal-chunked.md (the mechanism:
  perception_chunk_bytes=768, delivery turns capped at
  32 tokens, final turn's response is the graded response).
- The chunked delivery implementation,
  `si/gaia/eval_baselines.py`
  (`deliver_chunked_request`), and the capture layer's
  error handling in `si/gaia/conformance_capture.py`.
- The gaia node's own log (`~/workspace/gaia-node/gaia.log`)
  for the served context shape, and the candidate GGUF's
  header metadata for its native context length.
- The loop's STATE.md monitoring history of the run
  (46 launches; the 400 pattern was visible from the 42nd
  launch onward).

No live re-run was performed for this diagnosis: the
evidence above is sufficient for the conclusion in §5,
and a re-run would spend a fresh capture budget this
record does not authorise.

## 3. How chunked delivery accumulates context

`deliver_chunked_request` (SI-145's mechanism, carried
into the journal path by SI-154) splits the canonical
request's perception text into ≤768-byte chunks and
delivers them as a multi-turn conversation. The code
keeps the **entire** history: it starts from the system
message and, after every delivery turn, appends both the
user chunk just sent and the assistant reply it received
(`history = history + [user chunk, assistant reply]`),
then sends the whole history again with the next chunk.
Nothing is truncated, summarised, or windowed — by
design: the candidate is meant to have received the
whole perception by the final turn.

Consequently the prompt of delivery turn *k* contains
the system message plus *k* chunks plus *k−1* assistant
replies, and grows monotonically. Each turn's increment,
measured in the run's own rate-guard telemetry (§5), is
roughly 230–290 tokens (one ≤768-byte chunk plus one
≤32-token reply plus template overhead). Whether a
chunked attempt can complete is therefore decided by one
inequality: (total perception + all replies + system +
contract suffix) must fit inside the served context.
The delivery code performs no token-budget pre-check
against any context limit — it discovers the limit only
by being rejected by it. That is a design property to
record honestly (§7), not the defect that produced the
400: the rejection itself is issued by the server.

## 4. The served context was 4,096 tokens per slot

- The candidate GGUF's native context length is 16,384
  (`llama.context_length` in the GGUF header of
  imagine-v13-Q4_K_M.gguf, read directly for this
  diagnosis). The model was **not** served at its native
  length.
- The gaia node's log records the actual serving shape
  for the imagine-v13 seat: **"ctx pool 4096, parallel 1,
  per-slot 4096"** — a 4,096-token context pool, one slot,
  so each request had a 4,096-token context.
- llama-server rejects a request whose prompt (plus the
  generation it must leave room for) exceeds the slot's
  context with HTTP 400. SI's capture layer records only
  the status for a non-200 turn — the response body is
  not persisted (§8) — so the server's own wording of the
  rejection is not in the run's artifacts; the status,
  the turn, and the token counts are.

## 5. Token arithmetic: the crossing happens at turn 18

Every capture-log entry carries the SI-148 rate guard's
telemetry: one sample per completed delivery turn, whose
`total_tokens` is the serving usage (prompt + completion)
of that turn's request. For the perception-truncation
attempts that reached the 400:

| attempt | completed delivery turns | last measured total_tokens |
|---|---|---|
| 2 | 17 | 3,843 |
| 3 | 17 | 3,898 |
| 4 | 17 | 3,904 |
| 5 | 17 | 3,939 |
| 6 | 17 | 3,980 |
| 7 | 17 | 3,960 |
| 8 | 18 | 4,055 |
| 9 | 17 | 3,905 |
| 10 | 17 | 3,855 |

After turn 17 the accumulated usage stands at
3,843–3,980 tokens. The next turn adds one more chunk
plus the previous reply plus template overhead — the
observed per-turn increment throughout these attempts is
~230–290 tokens — putting turn 18's request at roughly
4,070–4,270 tokens, straddling the 4,096 served limit.
Attempts whose earlier replies ran long cross at turn
18; attempt 8, whose replies ran slightly short (turn 18
completed at 4,055 total tokens), crossed one turn
later, at turn 19. The one-turn variance is exactly what
reply-length variance predicts, and it is the only
variance observed. No other hypothesis examined
(gateway fault, port staleness, rate guard, template)
predicts a fixed failure turn with a one-turn jitter;
the context-crossing hypothesis predicts both.

Perception-truncation is the only workload that reaches
this crossing during delivery: it is the largest
perception in the task set — 19 chunks on attempt 1,
20 chunks on attempts 2–10 (its perception text varies
slightly between attempts, as the journal state it reads
grows) — while every other workload's perception runs
to 15–17 chunks (9,042–10,071 bytes in their captured
delivery records).

## 6. Corroboration from the other workloads

The same ceiling is visible, at the margin, in the
workloads that did capture. Every other workload's
delivery completes its 16 delivery turns at
3,419–3,903 total tokens — just under the limit — and
their remaining failures include repeated plain
"HTTP 400 from gateway" entries with all 16 delivery
turns measured: those are rejections of the **final**
turn (last chunk + §8 contract suffix + uncapped
generation), whose prompt is the largest of the attempt.
multi-cycle-read failed its final turn with HTTP 400
nine times and captured on the tenth; hallucinated-
reference and depends-on-chain show the same pattern
(400s on some attempts, capture on a later one). That
intermittency is the same phenomenon as §5, one chunk
earlier: a request sitting within reply-length variance
of the 4,096 ceiling sometimes fits and sometimes does
not. Perception-truncation, one-to-three chunks larger,
never fits.

This also bounds the claim: the 400s did not make the
other workloads uncapturable, and this diagnosis does
not re-grade, re-score, or change any SI-154 outcome.
The frozen corpus, its hashes, and its INSUFFICIENT
CORPUS status stand exactly as recorded.

## 7. What would remediate it (future decisions, none taken)

Recorded for the next slice decision; this PR takes
none of these steps:

1. **Serve the candidate with a larger context pool**
   (serving-side, in the gaia node / Hearth layer, not
   this repo): the GGUF's native length is 16,384, four
   times the served pool. This changes the measured
   serving configuration, so any re-measurement under it
   is a new configuration and a new series, not a
   continuation of journal-chunked-1.
2. **A token-budget pre-check in the delivery path**
   (SI-side): estimate the accumulated prompt before each
   turn and fail the attempt with an explicit
   over-context record instead of a bare HTTP 400. This
   improves diagnosability; it does not make the workload
   capturable at a 4,096 served context.
3. **Persist the server's response body on a non-200
   delivery/final turn** (SI-side, small): the capture
   layer currently records status only, which is why the
   server's own rejection wording is absent from the
   SI-154 artifacts (§8).
4. **A delivery design that does not resend the full
   history** would change what the candidate receives
   and is a new mechanism requiring its own RFC — not a
   fix to this one.

## 8. What remains unknown

- The exact text of llama-server's 400 response body in
  these rejections: it was never persisted (status
  only), and no serving-side log of the rejection was
  found on the VM. The diagnosis rests on the served
  context size, the per-turn usage telemetry, and the
  fixed failure turn — not on the server's wording.
- The perception-truncation item's exact perception
  byte count per attempt: failed attempts' delivery
  records are stubs that do not carry
  `perception_bytes`/`n_chunks`; the chunk totals
  (19, then 20) come from the error strings themselves,
  and the token totals from the rate-guard telemetry.
- Whether a larger served context would let the
  workload *capture*, and if captured, how it would
  grade: untested, and not claimed here.

## 9. Sources

- docs/SI-154-journal-chunked-record.md (§5, §8) and
  docs/SI-154-journal-chunked.md — the run record and
  the mechanism this diagnosis examines.
- SI-154 run artifacts (development VM, not in this
  repo): `~/workspace/si154-runs/journal-chunked-1/run/
  capture-log.json` (56 entries; per-attempt details and
  rate-guard telemetry quoted in §1/§5/§6),
  `config.json`, `summary.md`, `results.json`,
  `corpus.json` (corpus sha256:1c10e7b5…, task-set
  sha256:167c1b19…, as recorded in the SI-154 record).
- `si/gaia/eval_baselines.py` —
  `deliver_chunked_request` (history accumulation, §3);
  `si/gaia/conformance_capture.py` (status-only error
  record, §4/§8).
- gaia node log `~/workspace/gaia-node/gaia.log`
  ("ctx pool 4096, parallel 1, per-slot 4096", §4) and
  the imagine-v13 GGUF header (`llama.context_length`
  = 16384, §4), both read on the development VM for
  this diagnosis.
- STATE.md monitoring history of the SI-154 run
  (46 launches; final segment 2026-12-12
  09:12:05→10:12:34 EST, RUN_EXIT=0).

This is a machine learning evaluation diagnosis,
produced and checked on CPU only. It changes no code,
no gate, no budget, and no label.
