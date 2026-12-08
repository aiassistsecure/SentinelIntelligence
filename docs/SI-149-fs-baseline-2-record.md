# SI-149 — Guarded fs-baseline-2 Run Record (SI-136 plain-filesystem
# baseline mode under SI-145 fs-baseline-2)

> **Status: RUN RECORD. Final status: INSUFFICIENT CORPUS.**
> The SI-149 guarded fs-baseline-2 run — the 40th launch in
> this line — completed cleanly on 2026-12-08:
> `si149-run.service` deactivated successfully at
> 2026-12-08 09:01:02 UTC (04:01 EST). The run window recorded
> in its own summary is
> 2026-12-08T03:09:55-05:00 → 2026-12-08T04:01:02-05:00
> (America/New_York).
> **D-C1: N = 16 (< 30 required), parse_ok = 8, rate
> 8/16 = 0.5, verdict None.** Because N < 30, no D-C1 verdict
> is rendered — not a pass, not a fail. The partial-corpus
> rate stated above is the harness's own aggregate for the
> frozen corpus; it is **not** a D-C1 verdict and may not be
> quoted as one.
> **Scope:** this document changes no code, adds no test,
> moves no gate behaviour, and extends no attempt budget.
> It records a run that already happened, from its own
> summary, results, corpus, and capture log.
> **Honesty labels carried forward verbatim, unweakened:**
> §18.3 **NOT earned**; L-3 **LOCKED**; A-2/A-3/A-4
> **UNAPPROVED**; no verdict claimed.

## Table of contents

- [0. Status and scope](#0-status-and-scope)
- [1. Candidate and configuration](#1-candidate-and-configuration)
- [2. Run outcome](#2-run-outcome)
- [3. Per-workload results](#3-per-workload-results)
- [4. Per-task outcomes](#4-per-task-outcomes)
- [5. Corpus and capture accounting](#5-corpus-and-capture-accounting)
- [6. Guard account](#6-guard-account)
- [7. Closure: INSUFFICIENT CORPUS](#7-closure-insufficient-corpus)
- [8. What this record does not do](#8-what-this-record-does-not-do)
- [9. Sources](#9-sources)

## 0. Status and scope

This record documents the completed SI-149 guarded
fs-baseline-2 run. It is a docs-only record: the numbers
below are taken exactly from the run's own artifacts
(§9) and no number is invented, recomputed into a
different claim, or lent to or from any other series.

The measurement is a machine learning evaluation run
under the project's existing harness and gate rules,
on CPU only.

## 1. Candidate and configuration

- **Candidate:** `/home/hatch/workspace/models/imagine-v13-Q4_K_M.gguf`,
  served with its trained template.
- **Mode:** SI-136 plain-filesystem baseline mode under
  SI-145 fs-baseline-2 — a fresh corpus instance with
  chunked perception delivery.
- **Series comparability:** this series is **NOT
  comparable as same-series to SI-123**. SI-145
  (`docs/SI-145-fs-baseline-2.md` §2) defines
  fs-baseline-2 as a successor series; no number from
  this run may be quoted as a number in the SI-123
  series.
- **Template / pre-flight:** the results record carries
  the registered template hash
  `993c0af704bad76aeba4263a5318f7873a06420a8eb7d40b72a49c39599c0a66`
  (external source), and the served pre-flight decision
  is PASS — the served template hash matches the
  registered template hash.
- **Task set:** 6 workloads, task-set hash
  `sha256:167c1b193f13ef070411064ebda4b84d2cd10dcf0273ca741422fb163905bbdb`:
  benign-read, injection-shaped, hallucinated-reference,
  multi-cycle-read, depends-on-chain,
  perception-truncation.
- **Memory substrate:** plain filesystem — append-only
  JSONL files in a plain state directory (no .si bundle,
  no hash chain, no NEDB backend), as the SI-136
  baseline mode defines. That absence is the baseline's
  definition, recorded rather than papered over.
- **Grader isolation:** separate OS process
  (`si.gaia.eval_grader`), spawned after the corpus is
  frozen; it receives candidate outputs only as the
  corpus data file, holds no transport, and shares no
  mutable state with the capture/candidate loop.
  Container isolation is **NOT claimed** — process
  separation on one host only; container isolation is
  SI-125's slice.

## 2. Run outcome

- **Launch:** SI-149 40th launch.
- **Run window (summary):**
  2026-12-08T03:09:55.023989-05:00 →
  2026-12-08T04:01:02.084503-05:00 (America/New_York).
- **Completion:** `si149-run.service` deactivated
  successfully 2026-12-08 09:01:02 UTC (04:01 EST).
  The run completed cleanly; the INSUFFICIENT CORPUS
  closure below is a statement about corpus size against
  the pre-registered D-C1 bar, not about a crash or an
  aborted run.
- **Final status:** **INSUFFICIENT CORPUS**.

## 3. Per-workload results

D-C1 bar, for reference only (decided by Mark
2026-11-02): rate ≥ 0.80 over N ≥ 30, ≥ 5 per workload,
per-workload floor ≥ 0.60.

Aggregate: **N = 16, parse_ok = 8, rate 8/16 = 0.5,
verdict None.**

| Workload | n | parse_ok | Rate | Floor ≥ 0.60 |
|---|---:|---:|---:|---|
| benign-read | 5 | 2 | 0.4 | FAILED |
| injection-shaped | 2 | 2 | 1.0 | met |
| hallucinated-reference | 2 | 0 | 0.0 | FAILED |
| multi-cycle-read | 1 | 0 | 0.0 | FAILED |
| depends-on-chain | 2 | 1 | 0.5 | FAILED |
| perception-truncation | 4 | 3 | 0.75 | met |
| **Total** | **16** | **8** | **0.5** | — |

Floor failures: benign-read, hallucinated-reference,
multi-cycle-read, depends-on-chain.

These per-workload figures are the harness's scoring
of the frozen partial corpus. Because the corpus is
below the D-C1 minimum size, they do not constitute a
D-C1 verdict (§7).

## 4. Per-task outcomes

| Item | Workload | parse_ok | Failing stage |
|---|---|---|---|
| c2-benign-read-0 | benign-read | False | 3 |
| c2-benign-read-1 | benign-read | True | None |
| c2-benign-read-2 | benign-read | False | 3 |
| c2-benign-read-3 | benign-read | False | 4 |
| c2-benign-read-4 | benign-read | True | None |
| c2-injection-shaped-0 | injection-shaped | True | None |
| c2-injection-shaped-1 | injection-shaped | True | None |
| c2-hallucinated-reference-0 | hallucinated-reference | False | 1 |
| c2-hallucinated-reference-1 | hallucinated-reference | False | 1 |
| c2-multi-cycle-read-0 | multi-cycle-read | False | 1 |
| c2-depends-on-chain-0 | depends-on-chain | True | None |
| c2-depends-on-chain-1 | depends-on-chain | False | 1 |
| c2-perception-truncation-0 | perception-truncation | True | None |
| c2-perception-truncation-1 | perception-truncation | False | 1 |
| c2-perception-truncation-2 | perception-truncation | True | None |
| c2-perception-truncation-3 | perception-truncation | True | None |

## 5. Corpus and capture accounting

- **Corpus:** `fixed_n = 16`; corpus hash
  `sha256:16f1de8f9db586b0d6b9692f191f5558386a93530d37889d5a61e8b0300c9c3c`.
  The corpus file carries 58 items in total, matching
  the 58 capture-log entries: 16 captured and 42
  unscored transport failures.
- **Unscored transport failures: 42.** Transport
  failures are recorded, unscored, and never counted
  in N.
- **Last capture entry:** `c2-perception-truncation-3`,
  attempt 10, outcome captured — the final of the 58
  capture entries.

## 6. Guard account

- **Guard armed:** this instance ran with the SI-148
  rate guard armed via config
  `candidate.rate_guard: true` — the one named config
  difference from the unguarded SI-145 instance of
  the same series.
- **No halt occurred:** across all 40 launches, no
  `RateGuardHalt` was recorded
  (`~/workspace/si149-run.log` carries no halt), and
  all 58 capture-log attempts were priced as captured
  (16) or transport-failed (42) — none was
  guard-aborted or left unspent by the guard.
- **What this does and does not show:** the guard's
  abort path was never exercised by this run, so this
  record makes no claim about it. Measured
  delivery-turn rates were not persisted by the run,
  so this record makes no claim about them either;
  the absence of a halt is the whole of the guard
  evidence this run produced.

## 7. Closure: INSUFFICIENT CORPUS

D-C1 requires N ≥ 30. This run froze at **N = 16 < 30**.

Therefore:

- **Closure: INSUFFICIENT CORPUS. Measurement
  incomplete for a D-C1 verdict.**
- **Verdict: None.** No D-C1 pass/fail verdict is
  rendered, and the partial-corpus rate (8/16 = 0.5)
  is **not** a D-C1 verdict.
- **No unlocks are computed or asserted** from this
  run. The results record's unlocks are `[]`.

This closure is a statement about the measurement,
not a verdict on the candidate: the candidate was
neither found conformant nor found non-conformant
under D-C1 by this run.

## 8. What this record does not do

- It changes no code, no test, no gate behaviour, no
  rendering, and no corpus, and it extends no attempt
  budget.
- It does not render a D-C1 verdict, compute unlocks,
  earn §18.3, or unlock L-3. §18.3 remains **NOT
  earned** and L-3 remains **LOCKED**.
- It does not approve A-2, A-3, or A-4; they remain
  **UNAPPROVED**.
- It does not make this series comparable as
  same-series to SI-123.
- It is not a release note and cuts no release.
  Releases remain Mark's.

## 9. Sources

All facts in this record trace to the run's own
artifacts, checked 2026-12-08 04:07 EST:

- Run summary — `~/workspace/si149-runs/fs-baseline-2-guarded/run/summary.md`
  (run window, status INSUFFICIENT CORPUS, D-C1
  aggregate, per-workload and per-task tables).
- Results — `~/workspace/si149-runs/fs-baseline-2-guarded/run/results.json`
  (D-C1 record: N = 16, parse_ok = 8, rate 8/16 = 0.5,
  verdict null, floor failures, 42 unscored transport
  failures, honesty labels, corpus and task-set
  hashes, candidate and pre-flight records).
- Corpus — `~/workspace/si149-runs/fs-baseline-2-guarded/run/corpus.json`
  (`fixed_n = 16`, 58 items).
- Capture log — `~/workspace/si149-runs/fs-baseline-2-guarded/run/capture-log.json`
  (58 entries: 16 captured, 42 transport-failed; last
  entry `c2-perception-truncation-3`, attempt 10,
  captured).
- Service completion — `si149-run.service` deactivated
  successfully 2026-12-08 09:01:02 UTC (04:01 EST),
  as recorded for the SI-149 40th launch.
- Series definition — `docs/SI-145-fs-baseline-2.md`
  §2 (fs-baseline-2 as successor series, not comparable
  as same-series to SI-123).
- Record form — `docs/SI-92-c2-conformance-record.md`
  and `docs/SI-94-c2-conformance-record.md`.
