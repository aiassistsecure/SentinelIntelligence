# SI-134 — COST-1: cost accounting from the journal

**Slice:** SI-134 / COST-1 (Phase 2, Roadmap Completion lane)
**Module:** `si/gaia/cost.py` · **CLI:** `si gaia-cost <bundle> [--json]`

Gaia's journal already records what ran: tool intents and their gate
verdicts, claims, executions and their outcomes, and the proposer's
gateway attempts and responses. COST-1 is a read-only rollup over that
record. It answers "what did this bundle's work cost?" **only in the
units the journal actually carries** — and it names, explicitly, the
quantities the journal does not carry. A number without a journal
source does not appear.

## The rollup

Dimensions: **per task**, **per tool**, **per verdict**, and
**totals**. The chain is verified before anything is folded (a broken
chain refuses, fail closed — the resume / diff view discipline), and
the intent counts come from the existing queue fold
(`si.gaia.queue.fold_queue`); there is no second fold and no second
hash scheme. The command writes nothing to the bundle.

## Measures — and where each one comes from

| Measure | Journal source |
|---|---|
| intents | `self_edits` rows of kind `tool`, folded by `fold_queue` |
| intents by verdict | the folded intent's gate verdict |
| intents by state | the folded intent's queue state |
| outcomes / outcomes by status | the folded intent's current outcome (`tool_result` records, via the fold) |
| claims | `experiences` rows of kind `queue_claim` |
| recovery re-claims | `experiences` rows of kind `queue_recovery_reclaim` |
| execution events | `experiences` rows of kind `tool_result` whose execution dict is a genuine executor record (not a journaled non-execution — the fold's own distinction) |
| execution wall time (s) | sum of `record.execution.wall_time_seconds` over genuine `tool_result` records — the executor's own measurement, as recorded |
| execution result bytes | sum of `record.execution.result_bytes` over genuine `tool_result` records |
| model attempts | `experiences` rows of kind `gaia_proposal_attempt` |
| model responses / by outcome | `experiences` rows of kind `gaia_proposal_response` (`record.outcome`) |
| prompt / completion / total tokens | sum of `record.transport.usage.<key>` over the responses that reported usage (gateway-reported, journaled as reported, §10.3); **null when no response reported the key — absent, not zero** |
| model latency (ms) | sum of `record.transport.latency_ms` over the responses that recorded one (client-observed on the single call, as labelled in the record), with the observation count printed beside it |

Token and latency sums carry their coverage with them: the report
always shows how many responses reported usage (and how many carried
the labelled absence instead), so a sum over a subset is never
mistaken for a complete total. Execution events a journal carries
without a folded intent to attribute them to are counted in the
totals and reported as unattributed — nothing silently vanishes.

## Not recorded — named, never estimated

These appear in every report as explicit `not_recorded` entries:

- **Monetary cost.** No journal record of any kind carries a price, a
  rate, a currency, or a dollar amount, and no price table exists in
  this codebase. (The codebase's "priced" language is the gate's
  verdict pricing — ADMIT / REJECT / ESCALATE — not money.) A dollar
  figure is therefore never computed: never tokens multiplied by an
  imagined rate.
- **Per-execution token usage.** `tool_result` execution records
  carry no token/usage fields; tokens exist only on
  `gaia_proposal_response` records, as gateway-reported usage.
- **Execution wall time for non-executed intents.** Non-execution
  records deliberately carry no measured fields: nothing ran, so no
  wall time exists to record (executor discipline).
- **Model-call server time.** The only model-call duration in the
  journal is the client-observed `latency_ms`; no server-side
  generation time is recorded.

And dynamically, per journal: when a bundle's journal contains no
response that reported usage (or no response at all), **token usage**
is named not recorded for that journal and the token fields are null;
likewise for **model-call latency** when no response recorded one.

## Honest scope

This is accounting of **what the journal saw** — not billing, not
pricing, not a budget system. It sets no budgets, enforces no limits,
and prices nothing. A run whose model calls or executions happened
outside the journaled paths is invisible to it. Executions the seam
journaled without an executor record contribute their counts through
the fold but no wall time — none was recorded for them. Replay-path
proposal responses carry labelled absences for usage and latency
(a scripted response has no meaningful latency and none is invented),
so a replay-only journal reports counts and names tokens/latency not
recorded.

## Usage

```
si gaia-cost <bundle> [--json]
```

Prints the scope label, the journal tip and chain result, the totals
(with per-verdict, per-state, and per-outcome-status breakdowns),
per-task and per-tool sections, and the not-recorded list. Exit 1 on
a refused rollup (broken chain).
