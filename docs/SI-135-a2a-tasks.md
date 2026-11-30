# SI-135 — A2A-TASK-1: task endpoints behind the Agent Card

SI-129 shipped the Gaia Agent Card (`/.well-known/agent-card.json`)
as **discovery only**: no task endpoints existed, and the card said
so. SI-135 adds the smallest real task surface behind that card,
served by the existing Gaia service (`si gaia-serve`,
`si/gaia/service.py` — same bind, same process, no new server),
implemented in `si/gaia/a2a_tasks.py`. The card now advertises
exactly — and only — what this surface does.

**A2A here means agent-to-agent in the plain sense** (Mark's
standing definition). The Linux Foundation A2A specification is
**not** a dependency of this project, and **no spec compliance is
claimed**: there are no JSON-RPC `tasks/send` / `tasks/get`
methods. What is borrowed is the spec's task-state *vocabulary*,
mapped onto folded journal states (table below).

## Endpoints

| Route | What it does |
|---|---|
| `POST /a2a/tasks` | Submit ONE tool intent as a task. Body: `{"tool", "args", "reason", "submitter"?, "instruction"?, "work_root"?}`. Returns the task handle (the journal task seq), the gate verdict, and the folded state. |
| `GET /a2a/tasks/<seq>` | That task's current folded state, folded fresh from the journal. `404` when no task entry exists at `<seq>`. |
| `GET /a2a/tasks` | Every journaled task's folded state, in task-seq order. |

Response shape (submit and get): `task_seq`, `task_ref`
(`task@<seq>`), `a2a_state`, `verdict` / `verdicts`, `submitter`,
`submitted_via`, `instruction`, the full folded `queue` view
(SI-50 §5.2 state names, per-intent states, verdicts, outcome
statuses), and the scope `label`.

Status codes on submit:

- **200** — journaled; the task rests `queued` (ADMIT) or
  `escalated` (ESCALATE).
- **422** — gate **REJECT**: the work is refused, the verdict is
  visible in the body, and the rejection itself is journaled
  (gate verdicts always are).
- **400** — validation refusal: **nothing was journaled**.

## The governance path

A submission is validated *before* anything is journaled — the
same order as SI-132's governed MCP call. Unknown tool, args that
fail the registry schema, a non-object `args`, or an empty
`reason` are refused with every problem itemised, and the journal
is untouched.

A valid submission then travels the existing path, unchanged:

1. a task entry is journaled (`si.gaia.task.record_task_entry`),
   carrying the submitter as an asserted provenance field;
2. the single tool intent — chained to the task (`parents` /
   `source_seqs`, gate check 5) — is gated and journaled by the
   existing admission act (`si.gaia.drain.admit_tool_intent`):
   the gate prices it and the verdict lands in the journal
   before anything could run. The gate context is built exactly
   as the B-3 task loop builds it (live `ProbeContext` pricing
   on a miniature bundle, non-live `ToolContext` otherwise);
3. the manifest checkpoint is re-anchored, as SI-121's submit
   does.

**There is no executor in this surface and no execution
endpoint.** On ADMIT the intent rests `queued`: execution, when
it happens at all, happens only through the existing queue/drain
machinery (the Q-1 Drainer, driven by the task loop or an
operator). On ESCALATE the task rests `escalated` — visible,
unresolved, NOT executed — awaiting the existing operator
resolution path (SI-113/SI-92). Nothing about an A2A request can
make an intent run.

## State vocabulary mapping

Per intent, folded journal state (§5.2) → borrowed A2A-style
name:

| Folded state | A2A-style state | Why |
|---|---|---|
| `proposed` | `submitted` | journaled, not yet priced into the queue |
| `queued`, `claimed`, `held` | `working` | in flight in the queue/drain machinery |
| `executed` | `completed` | ran, outcome journaled |
| `escalated` | `input-required` | rests awaiting an operator resolution |
| `outcome-unknown` | `input-required` | rests awaiting an operator disposition |
| `rejected` | `rejected` | the gate refused the intent |
| `refused-at-claim` | `failed` | claimed, then refused at claim time |
| `skipped` | `canceled` | skipped by the drainer, never ran |

A task's state aggregates its intents deterministically
(`a2a_state_for_states`): no intents → `submitted`; any intent in
flight → `working`; otherwise the strongest resting signal wins —
`input-required` over `failed` over `rejected` over `completed`
over `canceled`. The mapping is a *reading* of the fold, never a
second store: the journal stays the source of truth, and the
response carries the folded queue view alongside the borrowed
name so nothing is hidden by the translation.

## Trust model — a limitation, not a feature

The Gaia service has **no authentication** and binds loopback by
default; these endpoints inherit that exactly. The `submitter`
field is an asserted provenance identity journaled verbatim — it
is **not** authentication, no credential is checked, and anyone
who can reach the port can submit. **Do not expose the service
beyond localhost** without your own controls in front of it.

## Not in scope

- No A2A spec compliance claim; no JSON-RPC task methods.
- No streaming task updates (the Gaia-native SSE spine at
  `GET /events` exists and is labelled Gaia-native, not A2A
  streaming; the card's `streaming` capability stays `false`).
- No push notifications (`pushNotifications` stays `false`).
- No state-transition-history endpoint
  (`stateTransitionHistory` stays `false`; Gaia's provenance
  trail at `GET /tasks/<seq>` is the Gaia-native surface for
  history).
- No remote or federated agents: submissions name tools in this
  node's own registry only.
- No execution endpoint, no cancel endpoint: a queued intent is
  worked only by the existing queue/drain machinery, and an
  escalated one only by the existing operator resolution path.

## Tests

`tests/test_gaia_si135_a2a_tasks.py` drives the real server over
real HTTP on an ephemeral loopback port: an ADMIT submission
resting queued and read back by handle and list; an ESCALATE
submission resting escalated and unexecuted; a REJECT at 422 with
the verdict visible and the rejection folded; validation refusals
at 400 with the journal's collection counts byte-identical before
and after; unknown task 404; and the served card advertising
exactly this surface with streaming still false.
