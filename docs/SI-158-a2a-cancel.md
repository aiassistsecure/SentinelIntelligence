# SI-158 — A2A-CANCEL-1: the explicit cancel act behind the A2A task surface

**Slice:** SI-158 (A2A-CANCEL-1), building on SI-135
(A2A-TASK-1, the task surface), SI-139 (A2A-STREAM-1, the
transition stream) and SI-143 (A2A-EXEC-1, the execute act
this one mirrors). Code: `si/gaia/a2a_cancel.py` (new), the
`queue_cancel` writer + fold rule in `si/gaia/queue.py`,
one new route in `si/gaia/service.py`, honesty updates in
`si/gaia/a2a_tasks.py`, `si/gaia/agent_card.py`,
`si/gaia/events.py`, `si/gaia/diffview.py`. Tests:
`tests/test_gaia_si158_a2a_cancel.py`.

**A2A here means agent-to-agent in the plain sense** (Mark's
standing definition). The Linux Foundation A2A specification
is NOT a dependency of this project and **no spec compliance
is claimed** — before SI-158 or after it. The cancel act is
a Gaia-native POST on the task surface; it is **not** the
spec's `tasks/cancel` JSON-RPC method, and no JSON-RPC
method is added by this slice.

## The gap this closes

SI-135 gave a client submit / get / list; SI-143 gave it an
execute act. A task that rested `queued` therefore had
exactly two fates: be executed, or rest queued forever.
There was no way for the client that submitted work to
retire it when it stopped wanting it — the queue's only
"never runs" conclusions were the drainer's own (a §7.3
dependency skip, a claim-time refusal) and the operator's
leash (`queue_stop`, which holds but does not conclude).
SI-158 gives the surface its own cancel act, the execute
act's sibling.

## The act

```
POST /a2a/tasks/<seq>/cancel
```

backed by `si.gaia.a2a_cancel.cancel_a2a_task(bundle_dir,
task_seq)`. The act folds the task's state fresh from the
journal (hash chain verified first — fail closed, the
SI-135/SI-143 read discipline) and then, by folded state:

| Folded intent state | Result | Journals | HTTP |
|---|---|---|---|
| `queued` or `held` (admitted, unexecuted, unclaimed) | `cancelled` — one `queue_cancel` entry is journaled, the manifest is re-anchored (SI-113 pattern), the reply is the fresh fold with the intent `cancelled` and the task's A2A state `canceled` | the one `queue_cancel` entry + the re-anchor checkpoint | 200 |
| `cancelled` (every intent) | `already-cancelled` — the resting state is reported back | nothing | 200 |
| `executed` | `not-cancellable` — resting states named; what ran, ran | nothing | 409 |
| `escalated` | `not-cancellable` — rests for the operator resolution path; this act is not a resolution and never spends one | nothing | 409 |
| `rejected` | `not-cancellable` — a REJECT is already the gate's refusal | nothing | 409 |
| `claimed` | `not-cancellable` — a claim means a drainer may be executing the intent now; the act does not pretend to pre-empt an in-flight execution | nothing | 409 |
| any other resting state (`proposed`, `refused-at-claim`, `skipped`, `outcome-unknown`) | `not-cancellable` — resting states named | nothing | 409 |
| no task entry at `<seq>` | error | nothing | 404 |
| non-integer `<seq>` | error | nothing | 400 |

An A2A task carries exactly one tool intent (SI-135's
scope), so "one cancellation entry for the task" is one
`queue_cancel` entry naming that intent (`task_seq`,
`edit_id`, `intent_seq`, the act's cause, and an asserted
actor label — provenance, never a verified identity).

## Design choice: the shared fold learns one new state

Cancellation had to land in **the one fold** —
`si.gaia.queue.fold_queue` — because three surfaces derive
task state from it and must never disagree:

- the cancel act itself decides from the fold (queued /
  held → cancellable; anything else → refuse or report);
- the SI-143 execute act must see the cancellation: a
  cancelled intent folds `cancelled`, which is not in the
  execute act's drainable set, so execute-after-cancel is
  refused `not-executable` with **no change to
  `a2a_exec.py`** — the refusal is the shared fold working,
  not a second check bolted onto the execute route;
- the SI-139 stream re-folds at each journal row that moves
  the task, so the `queue_cancel` entry produces the
  `canceled` transition at its own journal seq (the row is
  a task member by its record's `task_seq`, and
  `queue_state_for_row` now maps it to `cancelled`).

The fold's change is one new terminal state, `cancelled`,
reached only from a `queue_cancel` entry naming a
still-resting intent (a cancel naming a terminal intent
leaves the terminal state standing — the same defensive
reading the fold gives a skip). The drainer needs no
change: it claims only `queued` intents, and a cancelled
intent never folds `queued` again, so no drain path —
execute act, task loop, `gaia-resume --drain` — can ever
run it.

**Cancellation is a new journaled fact, never a rewrite.**
The gate's admission — verdict ADMIT, the gate report, the
intent itself — stays in the journal exactly as submitted;
the `queue_cancel` entry is a later, separate act standing
beside it, in the pattern of the §13.4 disposition and the
SI-92 resolution. The fold's intent view carries the
cancellation as its own fields (`cancel_seq`,
`cancel_cause`) alongside the untouched verdict. Nothing is
edited, nothing is un-journaled, and no verdict is ever
rewritten by this act.

**Why an explicit act, mirroring SI-143.** Submission
prices and journals, the execute act runs, the cancel act
retires — three distinct journaled acts, none folded into
another. A cancel is not a submission flag (a submission
cannot know its own future) and not a drainer side effect
(the drainer concludes work for its own reasons — a
dependency concluding otherwise — never because a client
changed its mind). It is a deliberate POST against a task
handle, taken only after the folded state has been read
back. The request carries no tool, no args, no reason: any
body sent with it is ignored (never read), exactly as the
execute act ignores its body — pinned by test.

## Idempotency

Exactly-once is a fold fact, not a lock — the mirror of
SI-143's `already-executed`. Once an intent folds
`cancelled`, every later cancel act — repeat trigger,
service restart, second caller — reads the same fold and
returns `already-cancelled`, journaling nothing. There is
no in-memory "already cancelled" flag to lose, and the
journal gains exactly one `queue_cancel` entry per task,
ever.

## Agent Card honesty

`x-gaia-a2a-tasks` gains exactly one key —
`"cancel": "POST /a2a/tasks/<seq>/cancel"` — because that
endpoint now exists. The A2A spec `capabilities` stay **all
false**: `streaming` is about the spec's
`tasks/sendSubscribe` (not implemented),
`pushNotifications` has no endpoint,
`stateTransitionHistory` has no A2A history endpoint.
`authentication.schemes` stays the empty list. The scope
label now names the cancel act as what it is — a
Gaia-native POST, the execute act's sibling — and continues
to state that no JSON-RPC `tasks/cancel` method exists.

## Trust model — a limitation, stated plainly

The Gaia service has **no authentication** and binds
loopback by default. The cancel act inherits that exactly:
anyone who can reach the port can cancel a queued task.
That is a real (if lesser) widening beside SI-143's: a
port-reacher can retire admitted work before it runs — a
denial of the task, never an execution of anything — and
cannot touch work that already ran, rests escalated, or is
in flight. **Do not expose the service beyond localhost
without your own controls in front of it.**

## What this slice does not do

- **No spec-level cancel semantics**: no JSON-RPC
  `tasks/cancel` method, no spec task-state machine, no
  spec compliance claim of any kind.
- **Cancellation does not un-execute anything.** An
  executed task is not-cancellable; there is no rollback,
  no compensation act, and no "undo" in this slice.
- No cancelling of claimed (in-flight) intents, and no
  pre-emption of a running execution.
- No cancellation of escalated tasks: an ESCALATE rests
  for the existing operator resolution path (SI-92/SI-113),
  which this act neither replaces nor spends.
- No batch/multi-intent tasks: an A2A task is still
  exactly one tool intent (SI-135's scope).
- No auth, no non-loopback hardening, no spec methods.
- **§18.3 is NOT earned by this slice.** Cancellation is
  surface completeness on the road to it, not the thing
  itself.

## Tests

`tests/test_gaia_si158_a2a_cancel.py` (14 tests, real HTTP
round-trips against the real server, the real queue
writers and the one shared fold):

- queued task cancelled end to end — exactly one
  `queue_cancel` entry journaled naming the task and the
  intent; the GET fold shows the intent `cancelled` (with
  `cancel_seq` / `cancel_cause`, verdict still ADMIT) and
  the task `canceled`; the SI-139 stream replay is
  `submitted → working → canceled`; no claim, no outcome,
  the fixture file untouched;
- second cancel act → `already-cancelled`, collection
  counts byte-identical before/after, still exactly one
  `queue_cancel` entry;
- executed task → 409 `not-cancellable`, counts unchanged,
  the task still folds `completed`;
- escalated task → 409 `not-cancellable`, counts unchanged,
  rests `escalated` / `input-required`;
- rejected task → 409 `not-cancellable`, counts unchanged,
  rests `rejected`;
- execute-after-cancel → 409 `not-executable` with resting
  state `cancelled`, counts unchanged, no claim ever made;
- hostile cancel body (`fs_write` + target) is ignored —
  the task is simply cancelled, no file written;
- unknown task 404, non-integer handle 400;
- card advertises `cancel`, spec capabilities still all
  false, service description carries the SI-158 label;
- library level: `cancel_a2a_task` on an escalated task
  returns `not-cancellable` journaling nothing; unknown
  task raises `KeyError`; a held (operator-stopped) task
  is cancellable and folds `cancelled`; a chain-tampered
  bundle fails closed (`ValueError`, counts unchanged).
