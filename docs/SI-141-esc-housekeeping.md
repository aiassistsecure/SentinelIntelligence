# SI-141 — ESC-HOUSEKEEPING: the five stale escalations, resolved rejected-stale

**Status: DONE — operational housekeeping, recorded.**
The five resting stale escalations `se_0007`–`se_0011` in
the live seam journal were each resolved `reject` by an
explicit operator act through the existing SI-113 CLI
trigger, with a detail naming them stale/superseded. This
slice changed **no code**: the SI-92 resolution act
(`si/gaia/resolution.py`, PR #99) and the SI-113 trigger
(`si/gaia/escalation_cli.py`, PR #122) already supported
exactly this outcome. The resolutions themselves are
journal records in the live bundle, not repository
content; this document is the record of them.

| Element | SI-141 state |
| --- | --- |
| Mechanism | `si gaia-escalation <bundle> resolve <intent_seq> --resolution reject --operator <name> --detail <text>` — the SI-113 trigger calling the SI-92 `resolve_escalation` act and no other write path |
| Journal | `/home/hatch/workspace/gaia-node/si-seam.si` (the bundle served live by `si-seam-service`, 127.0.0.1:11437) |
| Resolutions journaled | 5 — journal seqs **85, 87, 89, 91, 93** (each followed by the trigger's manifest re-anchor checkpoint at 86, 88, 90, 92, 94) |
| Journal tip | seq 84 (`sha256:93f6b810…`) before → seq 94 (`sha256:070c20d9…`) after |
| Hash chain | verifies **True** before and after (CLI fold read path, which refuses an unverified chain) |
| Original gate verdicts | **unchanged** — every pre-existing journal row's `entry_hash` compared before/after: all identical; each intent still folds `verdict: ESCALATE`, state `escalated` (a `reject` annotates the intent as resolved; it rewrites nothing) |
| Code / tests changed | **none** — no code change was needed, so none was made; no tests were run for this slice |
| §18.3 label | **NOT earned — no movement claimed.** Housekeeping of dead intents is not a live exercise |

---

## 1. What the five were

All five are `hearth.restart`-shaped tool intents, gate
verdict `ESCALATE` (effective class `external`, class
policy escalate), resting unresolved since they were
journaled. None was ever claimed, spent, or executed.

| edit | intent seq | task | journaled (UTC) | what it was |
| --- | --- | --- | --- | --- |
| `se_0007` | 38 | 5 | 2026-11-11T22:35:46Z | Operator verification probe (policy-fix lane, 2026-11-11): `hearth.restart` for `imagine-v12`, synthetic spine seq 900102; "no actuation expected or possible at ingest" |
| `se_0008` | 44 | 43 | 2026-11-13T21:08:32Z | Fork proposal on `lost{evicted}` spine seq 509 (`imagine-v13`) — one of the backlog proposals flushed into the journal on seam reconnect 2026-11-13, originating in the 2026-11-11 serving-recycle window (see SI-113 doc §4 history) |
| `se_0009` | 49 | 43 | 2026-11-13T21:08:32Z | Same shape: `lost{evicted}` spine seq 538 |
| `se_0010` | 54 | 43 | 2026-11-13T21:08:32Z | Same shape: `lost{evicted}` spine seq 547 |
| `se_0011` | 59 | 43 | 2026-11-13T21:08:33Z | Same shape: `lost{evicted}` spine seq 556 |

Every serving these intents named has long been
superseded (the node has recycled many times since; the
`imagine-v12` serving of `se_0007` no longer exists at
all). The intents could never legitimately be acted on:
admitting one would have materialised a restart order
for a loss event weeks stale.

## 2. What was done (2026-11-30, this slice)

Pre-checks, all read-only, before any resolution:

- `list` against the live journal (chain verified before
  folding) showed exactly seven pending escalations:
  the five above plus `se_0013` (seq 75) and `se_0014`
  (seq 80) — **not** in this slice's scope, left
  untouched (§3).
- Each of the five folded `escalated`, `resolution: null`.
- Pre-state snapshot taken: tip seq 84, chain True, and
  the `entry_hash` of every row in the journal's
  `self_edits` and `experiences` collections.

Then five resolutions, one CLI act each, operator
recorded as `SI-141 ESC-HOUSEKEEPING coordinator
(lead-dispatched)`:

| edit | intent seq | resolution seq | resolution | detail (gist; full text is in the journal) |
| --- | --- | --- | --- | --- |
| `se_0007` | 38 | **85** | `reject` | rejected as stale: 2026-11-11 operator verification probe (`imagine-v12`, synthetic spine seq 900102); serving superseded; will never be acted on; original ESCALATE stands unrewritten |
| `se_0008` | 44 | **87** | `reject` | rejected as stale: `lost{evicted}` spine seq 509 from the 2026-11-11 serving-recycle window (backlog-flushed 2026-11-13); serving superseded; will never be acted on |
| `se_0009` | 49 | **89** | `reject` | same, spine seq 538 |
| `se_0010` | 54 | **91** | `reject` | same, spine seq 547 |
| `se_0011` | 59 | **93** | `reject` | same, spine seq 556 |

The resolution vocabulary is the SI-92 closed pair
(`admit-after-review` | `reject`); "rejected-stale" is
`reject` with the staleness stated in the journaled
detail and basis trail — there is no third resolution
value, and none was invented.

## 3. Verification (read-back, after the five acts)

- `show` for each of seqs 38, 44, 49, 54, 59 folds:
  `verdict: ESCALATE` (unchanged), `state: escalated`,
  `resolution: reject`, `resolution_seq` as tabled
  above, `resolution_operator` as recorded above. A
  `reject` leaves the fold state `escalated` by design
  (SI-92): the annotation is the record of the intent's
  death, and the intent is terminal and unclaimable.
- `list` after: pending escalations are now only
  `se_0013` (seq 75, spine 1030, 2026-11-23) and
  `se_0014` (seq 80, spine 1283, 2026-11-28) — both
  exactly as found; this slice expresses no view on
  them.
- Hash chain verifies True at the new tip (seq 94).
- Every pre-existing journal row's `entry_hash` is
  byte-identical to the pre-state snapshot — the five
  resolutions and five re-anchor checkpoints are the
  only additions (journal seqs 85–94); no original
  verdict row, gate report, or prior resolution
  (including `se_0012`'s at seq 69) was edited.
- `si-seam-service` remained active throughout and is
  active after; the resolutions went through the same
  `load_bundle` → act → re-anchor path the service's
  own writers use, leaving the bundle fully verified
  for its next opener.

## 4. What was NOT done

- **No verdict was rewritten, re-priced, or
  re-evaluated.** The gate's five `ESCALATE` verdicts
  stand in history exactly as journaled; each
  resolution is a later, separate, appended operator
  act, per SI-41 §5.4 / SI-92.
- **Nothing was admitted, claimed, spent, or
  executed.** No `admit-after-review`, no seam spend,
  no fork contact, no restart of anything.
- **`se_0013` and `se_0014` were not touched** — they
  are not among the five stale escalations this slice
  was charged with, and no housekeeping view is
  recorded on them here.
- **No code, policy, or configuration changed** — the
  bundle's policy, the seam service, and the node were
  left exactly as found. This PR is this document
  alone.
- **No §18.3 claim.** Resolving dead escalations is
  bookkeeping, not the fresh-loss live exercise P-3
  still owes.
