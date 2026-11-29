# SI-131 — RESUME-1: explicit cross-process resume-from-journal

Roadmap gap #6 (2026-11-23 competitive roadmap): SI's journal
supports rollback and audit, and any prefix of it folds to the
state as of that prefix — but there was no explicit *resume
story*. This slice adds one.

## What resume is

A fresh process, given **only a `.si` bundle**, folds the
journal with the existing queue fold
(`si.gaia.queue.fold_queue` — no second fold was written) and
reports exactly where work stopped:

- the journal tip (seq + hash) and the hash-chain
  verification result (the chain is verified before anything
  is folded; a broken chain refuses, fail closed);
- per task: counts of intents by folded state — the headline
  `queued` / `claimed` / `executed` counts, the terminal
  count (folded states in `queue.TERMINAL_STATES`: `executed`,
  `rejected`, `escalated`, `refused-at-claim`, `skipped`,
  `outcome-unknown`), the full count by state — and the
  journal seq of the last activity touching the task.

With `--drain`, the same process then continues the work:
it constructs the existing `si.gaia.drain.Drainer` — one per
task that still has queued or claimed intents, over the work
root that task's journaled task entry names — and drains
exactly as the normal path does. Same claims, same
gate/journal semantics, same executor; nothing is bypassed
or executed off the journal. The report then also carries
what was drained and the folded state after the drain.

One mechanical note: a bundle left mid-queue has a journal
tip *ahead* of its manifest anchor — that lag is the resume
case itself. The drain path accepts it only when the hash
chain verifies and the manifest verification fails solely
on that anchor mismatch, and it re-anchors the manifest
after draining (the SI-113 pattern), leaving the bundle
fully verified for its next opener. Any other verification
failure refuses.

## What resume is not

- **Not cross-machine.** The bundle must be on this machine;
  nothing is transferred or synchronised.
- **Not a fleet.** One process drains; there is no worker
  pool, no assignment, no lease service beyond the journal's
  own claim leases (which the existing Drainer recovery
  already honours).
- **Not a checkpointer.** No state is stored anywhere new —
  the fold *is* the state, derived from the journal every
  time, in whatever process asks.

## CLI

```console
# Where did work stop? (read-only — writes nothing)
si gaia-resume <bundle>
si gaia-resume <bundle> --json

# Report, then continue draining the journal's own queue
si gaia-resume <bundle> --drain
```

Exit code is 0 on success and 1 on a refused resume (for
example, a journal whose hash chain does not verify).

## Proof

`tests/test_gaia_si131_resume.py` proves the cross-process
property as far as a test can: a bundle is built and its
journal closed; a fresh interpreter is spawned with only the
bundle path and its JSON report is asserted against the
journaled state; a second fresh interpreter run with
`--drain` executes the queued intents (files land with the
journaled args), the intents reach their journaled terminal
state (`executed`), and the bundle is left re-anchored so a
plain verified `load_bundle` succeeds afterwards. A
report-only run is proven byte-for-byte read-only over the
bundle.
